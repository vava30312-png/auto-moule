"""Passerelles trimesh / manifold3d / shapely et petites primitives CAO."""
from __future__ import annotations

import io

import manifold3d as m3
import numpy as np
import shapely
import shapely.geometry as sg
import shapely.ops
import trimesh

from .i18n import Text
from .params import MoldError

M = m3.Manifold
SEGMENTS = 64


def to_manifold(mesh: trimesh.Trimesh) -> M:
    """Convertit un maillage fermé ; lève m3.ManifoldError s'il n'est pas une variété."""
    return M(
        m3.Mesh64(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.uint64),
        )
    )


def to_trimesh(solid: M) -> trimesh.Trimesh:
    mesh = solid.to_mesh64()
    return trimesh.Trimesh(
        np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts).astype(np.int64), process=False
    )


def reduce(mesh: trimesh.Trimesh, faces: int, start: float | None = None, limit: float | None = None) -> trimesh.Trimesh:
    """Allège un maillage fermé sans l'écarter de plus de `limit` mm de sa surface.

    Tolérance doublée jusqu'au nombre de triangles voulu, en repartant du maillage déjà allégé : les écarts
    s'ajoutent, leur somme reste sous la limite. Il peut rester plus de triangles si la limite l'impose.
    """
    if len(mesh.faces) <= faces:
        return mesh
    extent = float(mesh.extents.max())
    tolerance, limit = start or 5e-5 * extent, limit or 0.01 * extent
    lighter, spent = to_manifold(mesh), 0.0
    while lighter.num_tri() > faces and spent + tolerance <= limit:
        lighter = lighter.simplify(tolerance)
        spent, tolerance = spent + tolerance, 2 * tolerance
    return to_trimesh(lighter)


def stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    return mesh.export(file_type="stl")


def reload_stl(data: bytes) -> trimesh.Trimesh:
    return trimesh.load(io.BytesIO(data), file_type="stl", force="mesh")


def printable(solid: M, name: str) -> trimesh.Trimesh:
    """Maillage final tel qu'un slicer le relira.

    Le STL binaire arrondit en float32 et perd la topologie : deux sommets distincts mais
    quasi confondus fusionnent et écrasent un triangle. On retire ces triangles d'aire nulle,
    puis on contrôle l'étanchéité APRÈS aller-retour STL, en simplifiant de quelques microns
    si nécessaire.
    """
    if solid.is_empty():
        raise MoldError(Text("err.void", part=name))
    for tolerance in (0.0, 0.002, 0.005, 0.01, 0.02, 0.04):
        candidate = solid.simplify(tolerance) if tolerance else solid
        welded = reload_stl(stl_bytes(to_trimesh(candidate)))
        a, b, c = welded.faces.T
        welded.update_faces((a != b) & (b != c) & (c != a))
        mesh = reload_stl(stl_bytes(welded))
        if mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0:
            return mesh
    raise MoldError(Text("err.thin", part=name))


# --- 2D -----------------------------------------------------------------------------------

def polygons(geom) -> list[sg.Polygon]:
    """Aplati une géométrie shapely quelconque en liste de polygones non vides."""
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in polygons(g)]


def section(solid: M, z: float) -> sg.base.BaseGeometry:
    """Coupe horizontale exacte, en polygones shapely."""
    return cross_to_shapely(solid.slice(z))


def cross_to_shapely(cross) -> sg.base.BaseGeometry:
    rings = [sg.Polygon(r) for r in cross.to_polygons() if len(r) >= 3]
    result = sg.Polygon()
    # Règle pair-impair : les contours issus de Manifold sont disjoints et emboîtés.
    for ring in sorted((r.buffer(0) for r in rings), key=lambda r: -r.area):
        result = result.symmetric_difference(ring)
    return result


def to_cross(geom) -> m3.CrossSection:
    contours = []
    for poly in polygons(geom.simplify(0.004)):  # retire les points quasi confondus des buffers
        poly = sg.polygon.orient(poly)
        contours.append(np.asarray(poly.exterior.coords)[:-1])
        contours += [np.asarray(r.coords)[:-1] for r in poly.interiors]
    return m3.CrossSection(contours) if contours else m3.CrossSection()


def extrude(geom, z0: float, z1: float) -> M:
    return M.extrude(to_cross(geom), z1 - z0).translate([0, 0, z0])


def extrude_xz(geom, y0: float, y1: float) -> M:
    """Extrude un profil dessiné dans le plan (x, z) entre y0 et y1."""
    return M.extrude(to_cross(geom), y1 - y0).rotate([90, 0, 0]).translate([0, y1, 0])


def section_xz(solid: M, y: float) -> sg.base.BaseGeometry:
    """Coupe verticale exacte par le plan y = cste, en coordonnées (x, z)."""
    # rotation -90° autour de X : (x, y, z) -> (x, z, -y)
    return cross_to_shapely(solid.rotate([-90, 0, 0]).slice(-y))


def cylinder(x: float, y: float, z0: float, z1: float, r0: float, r1: float | None = None) -> M:
    return M.cylinder(z1 - z0, r0, r0 if r1 is None else r1, SEGMENTS).translate([x, y, z0])


def rounded_rect(x0, y0, x1, y1, r) -> sg.Polygon:
    return sg.box(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=12)


def union(solids: list[M]) -> M:
    solids = [s for s in solids if not s.is_empty()]
    return M.batch_boolean(solids, m3.OpType.Add) if solids else M()


def bounds(solid: M) -> tuple[np.ndarray, np.ndarray]:
    box = np.asarray(solid.bounding_box())
    return box[:3], box[3:]


def rotation_to_z(direction: np.ndarray) -> np.ndarray:
    """Matrice 3x3 qui amène `direction` sur +Z (nettoyée pour les axes canoniques)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    if d[2] < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    rot = trimesh.geometry.align_vectors(d, [0, 0, 1])[:3, :3]
    rounded = np.round(rot)
    if np.abs(rot - rounded).max() < 1e-7:
        rot = rounded
    return rot if np.linalg.det(rot) > 0 else np.diag([-1.0, 1.0, 1.0]) @ rot
