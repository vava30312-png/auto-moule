"""Chargement STL / OBJ / 3MF, contrôle d'échelle et réparation."""
from __future__ import annotations

import io
import re
import struct
import zipfile
from dataclasses import dataclass, field

import manifold3d as m3
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from . import meshops as mo
from .i18n import Text
from .params import MoldError

EXTENSIONS = ("stl", "obj", "3mf")
UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "inch": 25.4}
MAX_TRIANGLES = 2_000_000
WORK_TRIANGLES, WORK_ERROR_MM = 200_000, 0.02  # au-delà : allégé, sans s'écarter de plus de 0,02 mm
MAX_FRAGMENTS = 300
MAX_3MF_UNCOMPRESSED = 400 * 1024 * 1024
WARN_MIN_MM, WARN_MAX_MM = 5.0, 300.0
HARD_MIN_MM, HARD_MAX_MM = 2.0, 1000.0


@dataclass
class LoadedPart:
    mesh: trimesh.Trimesh  # fermé, orienté, centré, en mm
    warnings: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    source_triangles: int = 0


def load_part(data: bytes, extension: str, unit: str = "mm") -> LoadedPart:
    extension = extension.lower().lstrip(".")
    if extension not in EXTENSIONS:
        raise MoldError(Text("err.format"))
    if unit not in UNITS:
        raise MoldError(Text("err.setting", name="unit"))
    sniff(data, extension)
    raw = _parse(data, extension)
    raw.apply_scale(UNITS[unit])
    size = float(raw.extents.max())
    if size < HARD_MIN_MM:
        raise MoldError(Text("err.tiny", size=size))
    if size > HARD_MAX_MM:
        raise MoldError(Text("err.huge", size=size, max=HARD_MAX_MM))
    part = LoadedPart(mesh=raw, source_triangles=len(raw.faces))
    if size < WARN_MIN_MM:
        part.warnings.append(Text("warn.small", size=size))
    if size > WARN_MAX_MM:
        part.warnings.append(Text("warn.large", size=size))
    part.mesh = _repair(raw, part)
    part.mesh.apply_translation(-part.mesh.bounds.mean(axis=0))
    return part


# --- Validation du contenu ----------------------------------------------------------------

def sniff(data: bytes, extension: str) -> None:
    """Vérifie que le contenu correspond à l'extension avant d'appeler un parseur."""
    if len(data) < 15:
        raise MoldError(Text("err.empty"))
    head = data[:4096]
    if extension == "3mf":
        _check_3mf(data)
    elif extension == "stl":
        if not _is_binary_stl(data) and not (head.lstrip().lower().startswith(b"solid") and b"facet" in head.lower()):
            raise MoldError(Text("err.bad_stl"))
    elif b"\0" in head or not re.search(rb"(?m)^\s*v\s+[-+.\d]", data[: 1 << 20]):
        raise MoldError(Text("err.bad_obj"))


def _is_binary_stl(data: bytes) -> bool:
    if len(data) < 84:
        return False
    count = struct.unpack_from("<I", data, 80)[0]
    if count > MAX_TRIANGLES and len(data) == 84 + 50 * count:
        raise MoldError(_too_many(count))
    return count > 0 and len(data) >= 84 + 50 * count and len(data) - (84 + 50 * count) < 1024


def _check_3mf(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if sum(i.file_size for i in infos) > MAX_3MF_UNCOMPRESSED or len(infos) > 500:
                raise MoldError(Text("err.3mf_heavy"))
            models = [i for i in infos if i.filename.lower().endswith(".model")]
            if not models:
                raise MoldError(Text("err.3mf_empty"))
            for info in models:
                xml = archive.read(info)
                if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml or xml[:2] in (b"\xff\xfe", b"\xfe\xff"):
                    raise MoldError(Text("err.3mf_xml"))
                if xml.count(b"<component ") + xml.count(b"<item ") > 200:
                    raise MoldError(Text("err.3mf_instances"))
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, ValueError) as exc:
        if isinstance(exc, MoldError):
            raise
        raise MoldError(Text("err.bad_3mf")) from exc


def _too_many(count: int) -> Text:
    return Text("err.triangles", n=count, max=MAX_TRIANGLES)


def _parse(data: bytes, extension: str) -> trimesh.Trimesh:
    try:
        options = {"skip_materials": True} if extension == "obj" else {}
        loaded = trimesh.load(io.BytesIO(data), file_type=extension, process=False, **options)
        if isinstance(loaded, trimesh.Scene):
            count = sum(
                len(getattr(loaded.geometry[loaded.graph[n][1]], "faces", ())) for n in loaded.graph.nodes_geometry
            )
            if count > MAX_TRIANGLES:
                raise MoldError(_too_many(count))
            units = loaded.units
            loaded = loaded.to_mesh()
            if extension == "3mf" and units:
                loaded.apply_scale(trimesh.units.unit_conversion(units, "millimeters"))
        mesh = trimesh.Trimesh(loaded.vertices, loaded.faces, process=False)
    except MoldError:
        raise
    except Exception as exc:
        raise MoldError(Text("err.unreadable")) from exc
    if len(mesh.faces) > MAX_TRIANGLES:
        raise MoldError(_too_many(len(mesh.faces)))
    finite = np.isfinite(mesh.vertices).all(axis=1)
    if not finite.all():
        mesh.update_faces(finite[mesh.faces].all(axis=1))
        mesh.remove_unreferenced_vertices()
    if len(mesh.faces) < 4 or mesh.extents is None:
        raise MoldError(Text("err.no_solid"))
    return mesh


# --- Réparation ---------------------------------------------------------------------------

def _repair(mesh: trimesh.Trimesh, part: LoadedPart) -> trimesh.Trimesh:
    extent = float(mesh.extents.max())
    # Soudure à ~1e-6 de la taille : absorbe l'arrondi float32 sans écraser de détail.
    mesh.merge_vertices(digits_vertex=int(np.clip(6 - np.floor(np.log10(extent)), 3, 7)))
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-9 * extent) & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()

    shells = _drop_debris(mesh, part)
    solids, holes, flipped = [], 0, False
    try:
        for shell in shells:
            flipped |= not shell.is_winding_consistent
            holes += fill_holes(shell)
            trimesh.repair.fix_winding(shell)
            if shell.volume < 0:
                shell.invert()
            solid = mo.to_manifold(shell)
            if solid.is_empty() or solid.volume() <= 0:
                raise MoldError("volume nul")
            solids.append(solid)
    except (m3.ManifoldError, MoldError):
        part.repairs.append(Text("repair.wrap"))
        part.warnings.append(Text("warn.rebuilt"))
        solids = [shrinkwrap(trimesh.util.concatenate(shells))]
    else:
        if holes:
            part.repairs.append(Text("repair.holes", n=holes))
        if flipped:
            part.repairs.append(Text("repair.flipped"))

    solid = mo.union(solids)
    if len(solids) > 1 and abs(solid.volume() - max(s.volume() for s in solids)) < 1e-6 * solid.volume():
        part.warnings.append(Text("warn.cavity"))
    pieces = solid.decompose()
    if len(pieces) > 1:
        part.warnings.append(Text("warn.volumes", n=len(pieces)))
    result = mo.reduce(mo.to_trimesh(solid), WORK_TRIANGLES, start=0.0025, limit=WORK_ERROR_MM)
    if not result.is_watertight or result.volume <= 1e-6 * extent**3:
        raise MoldError(Text("err.flat"))
    return result


def _drop_debris(mesh: trimesh.Trimesh, part: LoadedPart) -> list[trimesh.Trimesh]:
    """Sépare les coques et retire les éclats flottants (< 2 % de la taille, < 0,1 % de l'aire)."""
    groups = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    if len(groups) > MAX_FRAGMENTS:  # poussière de scan : on garde les gros morceaux, ou on refuse tout de suite
        sizes = np.array([mesh.area_faces[g].sum() for g in groups])
        order = np.argsort(-sizes)[:MAX_FRAGMENTS]
        if sizes[order].sum() < 0.98 * sizes.sum():
            raise MoldError(Text("err.fragments", n=len(groups)))
        part.repairs.append(Text("repair.fragments", n=len(groups) - MAX_FRAGMENTS))
        groups = [groups[i] for i in order]
    diagonal, area = np.linalg.norm(mesh.extents), mesh.area
    kept, dropped = [], 0
    for group in groups:
        shell = mesh.submesh([group], append=True, repair=False)
        if np.linalg.norm(shell.extents) < 0.02 * diagonal and shell.area < 0.001 * area:
            dropped += 1
        else:
            kept.append(shell)
    if dropped:
        part.repairs.append(Text("repair.fragments", n=dropped))
    return kept


def fill_holes(mesh: trimesh.Trimesh) -> int:
    """Rebouche chaque contour ouvert (surface minimale, sinon éventail). Renvoie le nombre de trous."""
    edges = mesh.edges_sorted
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    border = mesh.edges[counts[inverse.reshape(-1)] == 1]
    if not len(border):
        return 0
    neighbours: dict[int, list[int]] = {}
    for a, b in border:  # non orienté : le sens des triangles n'est pas encore fiable
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    if any(len(n) != 2 for n in neighbours.values()):
        raise MoldError("contours ouverts ramifiés")
    used = set(map(tuple, unique.tolist()))
    vertices, faces, visited, loops = list(mesh.vertices), list(mesh.faces), set(), 0
    for start in neighbours:
        if start in visited:
            continue
        loop, previous, current = [start], None, start
        while True:
            visited.add(current)
            step = [n for n in neighbours[current] if n != previous]
            previous, current = current, step[0] if step else start
            if current == start:
                break
            loop.append(current)
        if len(loop) < 3:
            raise MoldError("contour dégénéré")
        loops += 1
        if len(loop) == 3:
            faces.append(loop)
            continue
        patch = _smallest_patch(loop, mesh.vertices, used)
        if patch:
            faces += patch
            continue
        vertices.append(np.mean([mesh.vertices[i] for i in loop], axis=0))
        centre = len(vertices) - 1
        faces += [[a, b, centre] for a, b in zip(loop, loop[1:] + loop[:1])]
    mesh.vertices, mesh.faces = np.array(vertices), np.array(faces)
    return loops


def _smallest_patch(loop: list[int], vertices: np.ndarray, used: set) -> list[list[int]] | None:
    """Triangulation d'aire minimale d'un petit contour : respecte les arêtes d'un trou non plan."""
    n = len(loop)
    if n > 120:
        return None
    p = np.asarray(vertices)[loop]
    cost, split = np.zeros((n, n)), np.zeros((n, n), dtype=int)
    for gap in range(2, n):
        for i in range(n - gap):
            j = i + gap
            if gap < n - 1 and tuple(sorted((loop[i], loop[j]))) in used:
                cost[i, j] = np.inf  # cette diagonale est déjà une arête du maillage
                continue
            k = np.arange(i + 1, j)
            area = 0.5 * np.linalg.norm(np.cross(p[k] - p[i], p[j] - p[i]), axis=1)
            total = cost[i, k] + cost[k, j] + area
            best = int(np.argmin(total))
            cost[i, j], split[i, j] = total[best], k[best]
    if not np.isfinite(cost[0, n - 1]):
        return None
    faces, stack = [], [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i > 1:
            k = int(split[i, j])
            faces.append([loop[i], loop[k], loop[j]])
            stack += [(i, k), (k, j)]
    return faces


def shrinkwrap(mesh: trimesh.Trimesh) -> m3.Manifold:
    """Reconstruction topologiquement sûre : enveloppe à distance constante, puis reprojection."""
    pitch = max(float(mesh.extents.max()) / 150, float(np.cbrt(np.prod(mesh.extents + 1e-9) / 3e6)))
    level = 0.9 * pitch
    count = int(np.clip(12 * mesh.area / pitch**2, 20_000, 600_000))
    points = surface_samples(mesh, count)[0]
    tree = cKDTree(np.vstack([points, mesh.vertices]))
    origin = mesh.bounds[0] - 3 * pitch
    shape = np.ceil((mesh.extents + 6 * pitch) / pitch).astype(int) + 1
    axes = [origin[i] + pitch * np.arange(shape[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = tree.query(grid, distance_upper_bound=4 * pitch, workers=-1)[0].reshape(shape)
    distance = np.minimum(distance, 4 * pitch)
    labels, _ = ndimage.label(distance > level)
    field_ = np.where((labels == labels[0, 0, 0]) | (distance <= level), distance - level, -level)
    vertices, faces, _, _ = measure.marching_cubes(field_, 0.0, spacing=(pitch,) * 3)
    vertices = vertices + origin
    nearest = tree.data[tree.query(vertices, workers=-1)[1]]
    wrapped = trimesh.Trimesh(vertices + 0.96 * (nearest - vertices), faces, process=False)
    trimesh.smoothing.filter_taubin(wrapped, iterations=4)
    if wrapped.volume < 0:
        wrapped.invert()
    pieces = [p for p in mo.to_manifold(wrapped).decompose() if p.volume() > 0]
    if not pieces:
        raise MoldError(Text("err.flat"))
    biggest = max(p.volume() for p in pieces)
    solid = mo.union([p for p in pieces if p.volume() > 0.001 * biggest])
    if 2 * solid.volume() / solid.surface_area() < 0.35 * pitch:  # simple peau : rien à l'intérieur
        raise MoldError(Text("err.flat"))
    return solid


def surface_samples(mesh: trimesh.Trimesh, count: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Échantillonnage stratifié déterministe : (points, index de triangle)."""
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(mesh.area_faces)
    picks = (np.arange(count) + rng.random(count)) / count * cumulative[-1]
    index = np.minimum(np.searchsorted(cumulative, picks), len(mesh.faces) - 1)
    u, v = rng.random((2, count))
    root = np.sqrt(u)
    a, b, c = np.moveaxis(mesh.triangles[index], 1, 0)
    points = (1 - root)[:, None] * a + (root * (1 - v))[:, None] * b + (root * v)[:, None] * c
    return points, index
