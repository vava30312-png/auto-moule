"""Axe de démoulage, plan de joint et contre-dépouilles.

Passe 1 (normales) : une facette de la moitié haute bloque si n·d < -sin(tol), une facette de
la moitié basse si n·d > sin(tol). Passe 2 (rayons) : pour les 5 meilleures directions, chaque
point doit pouvoir quitter la pièce en ligne droite, ce qui révèle les occlusions globales
qu'aucune normale locale ne montre (anse, trou traversant oblique).

Noyaux : si le plan de joint passe au bord d'un creux (tasse, bol), la matière du moule qui
remplit ce creux est solidaire de l'autre moitié. Le creux n'est alors pas une contre-dépouille.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
import trimesh

from . import meshops as mo
from .loader import surface_samples
from .rays import first_hit
from .vents import PEAK_FACES, find_peaks, top_area

TOLERANCE_DEG = 1.0
DIRECTIONS = 128
SAMPLES = 16_000
RIGID_MAX_BLOCKED = 0.006   # part d'aire bloquée tolérée pour un moule rigide
LIMIT_MAX_BLOCKED = 0.025
STRAIGHT_MAX = 0.45          # part d'aire sans dépouille au-delà de laquelle le démoulage est délicat


@dataclass
class Analysis:
    direction: np.ndarray        # axe de démoulage unitaire, moitié haute vers +d
    parting: float               # position du plan de joint : p·d = parting
    score: int                   # 0-100
    blocked_fraction: float      # part de l'aire en contre-dépouille
    occluded_fraction: float     # dont : invisible aux normales, vue par les rayons
    no_draft_fraction: float     # part de l'aire sans dépouille (parois droites)
    undercut: np.ndarray         # masque booléen par triangle
    verdict: str                 # "rigid" | "limit" | "silicone"
    slender: bool = False        # pion ou pied long sans dépouille


def fibonacci_hemisphere(count: int) -> np.ndarray:
    """Demi-sphère suffisante : d et -d décrivent le même moule en deux parties."""
    k = np.arange(count) + 0.5
    z = k / count
    theta = np.pi * (1 + np.sqrt(5)) * k
    radius = np.sqrt(1 - z**2)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])


def analyze(mesh: trimesh.Trimesh) -> Analysis:
    points, index = surface_samples(mesh, SAMPLES)
    normals = mesh.face_normals[index]
    extent = float(mesh.extents.max())
    tol = np.sin(np.radians(TOLERANCE_DEG))

    directions = _candidate_directions(mesh)
    bonus = np.zeros(len(directions))  # à démoulabilité égale, on garde l'orientation du fichier
    bonus[-3:] = (0.002, 0.002, 0.003)
    tilt = len(directions) - 6  # axes principaux et axes du fichier : toujours examinés en passe 2
    rough = np.array([_best_plane(points @ d, normals @ d >= -tol, normals @ d <= tol, extent)[0] for d in directions])

    best = None
    solid = mo.to_manifold(mesh)
    for i in _distinct(directions, np.argsort(rough - bonus, kind="stable"), 5) + list(range(tilt, len(directions))):
        d = directions[i]
        up, down = (_escapes(mesh, points, normals, s * d, tol, extent) for s in (1, -1))
        preferred = _preferred_planes(mesh, d)
        blocked, plane = _best_plane(points @ d, up, down, extent, preferred)
        for level in preferred:
            cored = 1 - _free(points, d, level, up, down, solid, extent).mean()
            if cored < blocked - 0.004:
                blocked, plane = cored, level
        height = np.ptp(mesh.vertices @ d) / extent
        cost = blocked - bonus[i] + 0.002 * height
        if best is None or cost < best[0]:
            best = (cost, blocked, plane, d)
    _, blocked, plane, d = best

    d, plane = _fewest_vents_up(mesh, d, plane)
    up, down = (_escapes(mesh, points, normals, s * d, tol, extent) for s in (1, -1))
    stuck = ~_free(points, d, plane, up, down, solid, extent)
    facing = np.where(points @ d >= plane, normals @ d, -(normals @ d))
    occluded = float((stuck & (facing >= -tol)).mean())  # la normale est bonne, mais le trajet est barré
    flat = float((np.abs(normals @ d) < tol).mean())
    verdict = "rigid" if blocked <= RIGID_MAX_BLOCKED else "limit" if blocked <= LIMIT_MAX_BLOCKED else "silicone"
    slender = _slender(mesh, d, tol)
    if verdict == "rigid" and (flat > STRAIGHT_MAX or slender):
        verdict = "limit"  # rien n'accroche, mais tout frotte : une matière dure peut rester coincée
    score = 100 * np.exp(-blocked / 0.06) - 40 * flat - 20 * slender
    return Analysis(
        direction=d,
        parting=float(plane),
        score=int(np.clip(round(score), 0, 100)),
        blocked_fraction=float(blocked),
        occluded_fraction=occluded,
        no_draft_fraction=flat,
        undercut=undercut_mask(mesh, mesh, d, plane, solid),
        verdict=verdict,
        slender=slender,
    )


def _slender(mesh, d, tol: float) -> bool:
    """Pion, pied ou puits droit de plus de 20 mm et plus de 3 fois plus long que large : il casse au démoulage."""
    straight = np.abs(mesh.face_normals @ d) < tol
    pairs = mesh.face_adjacency[straight[mesh.face_adjacency].all(axis=1)]
    labels = trimesh.graph.connected_component_labels(pairs, node_count=len(straight))
    area = np.bincount(labels, weights=mesh.area_faces * straight)
    heights = mesh.triangles @ d
    for group in np.flatnonzero(area > 60):
        members = (labels == group) & straight
        around = np.linalg.norm((mesh.face_normals[members] * mesh.area_faces[members, None]).sum(axis=0)) / area[group]
        if around > 0.2:  # simple bande d'un flanc courbe, pas une paroi qui fait le tour
            continue
        height = np.ptp(heights[members])
        if height > 20 and height > 3 * area[group] / height / np.pi:
            return True
    return False


def undercut_mask(display: trimesh.Trimesh, mesh: trimesh.Trimesh, d, plane: float, solid=None) -> np.ndarray:
    """Masque des contre-dépouilles pour chaque triangle de `display` (éventuellement subdivisé)."""
    solid = solid or mo.to_manifold(mesh)
    centres, normals = display.triangles_center, display.face_normals
    tol, extent = np.sin(np.radians(TOLERANCE_DEG)), float(mesh.extents.max())
    up, down = (_escapes(mesh, centres, normals, s * d, tol, extent) for s in (1, -1))
    stuck = ~_free(centres, d, plane, up, down, solid, extent, band=max(0.2, 3e-3 * extent))
    # Les mouchetures le long du plan de joint n'accrochent pas : seules les vraies plages restent en rouge.
    pairs = display.face_adjacency[stuck[display.face_adjacency].all(axis=1)]
    labels = trimesh.graph.connected_component_labels(pairs, node_count=len(stuck))
    area = np.bincount(labels, weights=display.area_faces * stuck)
    return stuck & (area[labels] > 1e-3 * display.area)


def _free(points, d, plane: float, up, down, solid, extent: float, band: float = 0.0) -> np.ndarray:
    """Points démoulables pour ce plan, noyaux compris. À moins de `band` du plan, un seul côté suffit."""
    z = points @ d
    eps = 2e-4 * extent
    near = max(eps, band)
    free = np.where(z > plane + near, up, np.where(z < plane - near, down, up | down))
    rotation = mo.rotation_to_z(d)
    turned = solid.transform(np.hstack([rotation, np.zeros((3, 1))]))
    flat = points @ rotation.T
    for sign, escapes in ((-1, up), (1, down)):  # creux sous le plan : sort par le haut, et inversement
        holes = [shapely.Polygon(r) for p in mo.polygons(mo.section(turned, plane + sign * 3 * eps)) for r in p.interiors]
        if holes:
            area = shapely.union_all(holes).buffer(2 * eps)
            shapely.prepare(area)  # sans index, une pièce ajourée prend plus d'une minute
            inside = shapely.contains_xy(area, flat[:, 0], flat[:, 1])
            free |= inside & escapes & (sign * (z - plane) >= -eps)
    return free


def _candidate_directions(mesh) -> np.ndarray:
    dominant = _dominant_normals(mesh, 6)
    principal = np.linalg.eigh(np.cov(mesh.vertices.T))[1].T
    return np.vstack([fibonacci_hemisphere(DIRECTIONS), dominant, principal, np.eye(3)])


def _dominant_normals(mesh, count: int) -> np.ndarray:
    """Normales des plus grandes zones planes (à ± près)."""
    keys = np.round(mesh.face_normals, 2)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    area = np.bincount(inverse.reshape(-1), weights=mesh.area_faces)
    chosen = unique[np.argsort(-area)[:count]]
    return chosen / np.linalg.norm(chosen, axis=1, keepdims=True)


def _distinct(directions, order, count: int) -> list[int]:
    chosen: list[int] = []
    for i in order:
        if all(abs(directions[i] @ directions[j]) < np.cos(np.radians(8)) for j in chosen):
            chosen.append(int(i))
            if len(chosen) == count:
                break
    return chosen


def _escapes(mesh, points, normals, direction, tol: float, extent: float) -> np.ndarray:
    """Vrai si le point sort de la pièce en ligne droite. Un contact rasant (< tol) est ignoré."""
    facing = normals @ direction
    origins = points + normals * (1e-4 * extent)
    hit = first_hit(mesh, origins, direction)[0]
    struck = hit >= 0
    struck[struck] = mesh.face_normals[hit[struck]] @ direction < -tol
    return (facing >= -tol) & ~struck


def _best_plane(z, up, down, extent, preferred=()) -> tuple[float, float]:
    """Plan de joint minimisant l'aire bloquée ; renvoie (fraction bloquée, position)."""
    eps = 2e-4 * extent
    low, high = z.min(), z.max()
    blocked_above = np.sort(z[~up])     # bloque si le point est au-dessus du plan
    blocked_below = np.sort(z[~down])   # bloque s'il est en dessous
    grid = np.concatenate([np.linspace(low, high, 161), np.clip(preferred, low, high)])
    above = len(blocked_above) - np.searchsorted(blocked_above, grid + eps, side="right")
    below = np.searchsorted(blocked_below, grid - eps, side="left")
    cost = (above + below) / len(z)
    minimum = cost.min()
    good = cost[:161] <= minimum + 0.0015
    # Plus longue plage quasi optimale : si elle est large, on coupe en son milieu.
    runs = np.split(np.flatnonzero(good), np.flatnonzero(np.diff(np.flatnonzero(good)) > 1) + 1)
    longest = max(runs, key=len) if good.any() else []
    if len(longest) > 16:
        plane = grid[(longest[0] + longest[-1]) // 2]
    elif len(preferred) and cost[161:].min() <= minimum + 0.003:
        plane = grid[161 + int(np.argmin(cost[161:]))]
    else:
        plane = grid[int(np.argmin(cost))]
    return float(cost[np.flatnonzero(grid == plane)[0]]), float(plane)


def _preferred_planes(mesh, d) -> np.ndarray:
    """Hauteurs naturelles : ligne de silhouette (équateur) et grandes faces planes."""
    facing = mesh.face_normals @ d
    pairs = mesh.face_adjacency
    crossing = np.sign(facing[pairs[:, 0]] + 1e-9) != np.sign(facing[pairs[:, 1]] + 1e-9)
    planes = []
    if crossing.any():
        ends = mesh.vertices[mesh.face_adjacency_edges[crossing]]
        heights, weights = (ends @ d).mean(axis=1), np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        order = np.argsort(heights)
        planes += [np.average(heights, weights=weights), heights[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]]
    flat = np.abs(facing) > 0.9999
    if flat.any():
        heights = np.round(mesh.triangles_center[flat] @ d, 4)
        levels, inverse = np.unique(heights, return_inverse=True)
        planes += list(levels[np.argsort(-np.bincount(inverse, weights=mesh.area_faces[flat]))[:6]])
    return np.array(planes)


def _fewest_vents_up(mesh, d, plane) -> tuple[np.ndarray, float]:
    """Oriente l'axe pour couler par la face la moins détaillée (moins d'évents, moins de traces)."""
    coarse = mo.reduce(mesh, PEAK_FACES)
    counts = [len([p for p in find_peaks(coarse, s * d) if p.kind == "peak"]) for s in (1, -1)]
    flip = counts[1] < counts[0]
    if counts[0] == counts[1]:  # plutôt couler par une base large que par une pointe
        here, there = top_area(mesh, d), top_area(mesh, -d)
        flip = here < 20 and there > 2 * here
    return (-d, -plane) if flip else (d, plane)
