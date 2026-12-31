"""Poches d'air : maxima locaux en hauteur, évents et cheminée de coulée."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
import shapely.geometry as sg
import trimesh
from shapely.ops import polylabel

from . import meshops as mo
from .i18n import Text
from .params import MoldError

MIN_PROMINENCE_MM = 0.8
PEAK_FACES = 40_000     # assez fin pour les sommets, assez léger pour les chercher dans chaque pose
VENT_RADIUS = 1.0
MAX_VENTS = 24
MAX_BODIES = 12
WEB = 1.2              # paroi minimale entre un entonnoir et une empreinte voisine
FAR_FROM_VENT = 45.0  # mm : au-delà, un grand plafond plat reçoit des évents supplémentaires


@dataclass
class Peak:
    position: np.ndarray  # repère du maillage
    height: float         # le long de l'axe
    prominence: float
    kind: str             # "peak" : sommet de matière ; "ceiling" : plafond d'un creux


@dataclass
class Vent:
    x: float
    y: float
    z0: float
    z1: float
    radius: float


@dataclass
class Sprue(Vent):
    funnel_height: float = 1.0
    funnel_radius: float = 0.0


@dataclass
class Venting:
    sprues: list[Sprue]
    vents: list[Vent]
    trapped: int  # poches d'air sans issue verticale

    def solids(self) -> list[mo.M]:
        parts = []
        for s in self.sprues:
            parts.append(mo.cylinder(s.x, s.y, s.z0, s.z1 + 1, s.radius))
            parts.append(
                mo.cylinder(s.x, s.y, s.z1 - s.funnel_height, s.z1 + 1, s.radius,
                            s.funnel_radius + (s.funnel_radius - s.radius) / s.funnel_height)
            )
        # Léger cône (1,5°) : la carotte se retire vers le haut sans casser dans le moule.
        parts += [mo.cylinder(v.x, v.y, v.z0, v.z1 + 1, v.radius, v.radius + min(0.026 * (v.z1 - v.z0), 0.6)) for v in self.vents]
        return parts


def find_peaks(mesh: trimesh.Trimesh, direction, min_prominence: float = MIN_PROMINENCE_MM) -> list[Peak]:
    """Maxima locaux de hauteur, filtrés par proéminence (persistance topologique).

    On inonde la surface de haut en bas : chaque composante naît sur un maximum et meurt en
    rejoignant une plus haute. Le bruit de maillage et les plateaux ne créent pas de faux pics.
    """
    mesh = mo.reduce(mesh, PEAK_FACES)
    height = np.round(mesh.vertices @ np.asarray(direction, float), 5)
    order = np.argsort(-height, kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    edges = mesh.edges_unique
    first, second = rank[edges[:, 0]], rank[edges[:, 1]]
    later, earlier = np.maximum(first, second), np.minimum(first, second)
    sort = np.argsort(later, kind="stable")
    later, earlier = later[sort], earlier[sort]
    starts = np.searchsorted(later, np.arange(len(order) + 1)).tolist()
    earlier, sorted_height = earlier.tolist(), height[order].tolist()
    parent = list(range(len(order)))
    found: list[tuple[int, float]] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(order)):
        roots = sorted({root(j) for j in earlier[starts[i]:starts[i + 1]]})  # rang bas = plus haut
        if not roots:
            continue
        parent[i] = roots[0]
        for other in roots[1:]:
            prominence = sorted_height[other] - sorted_height[i]
            if prominence >= min_prominence:
                found.append((other, prominence))
            parent[other] = roots[0]
    referenced = np.zeros(len(order), bool)
    referenced[rank[np.unique(mesh.faces)]] = True
    span = float(np.ptp(height))
    found += [(i, span) for i in range(len(order)) if parent[i] == i and referenced[i]]

    facing = mesh.face_normals @ direction
    face_low = height[mesh.faces].min(axis=1)
    peaks = []
    for i, prominence in found:
        vertex = order[i]
        near = (mesh.faces == vertex).any(axis=1)
        flat = near & (face_low >= height[vertex] - 1e-4)  # un plateau tranche ; sinon, moyenne du sommet
        near = flat if flat.any() else near
        upward = float((facing[near] * mesh.area_faces[near]).sum())
        peaks.append(Peak(mesh.vertices[vertex], float(height[vertex]), float(prominence), "peak" if upward > 0 else "ceiling"))
    return sorted(peaks, key=lambda p: -p.height)


def _spot(solid: mo.M, peak: Peak, depth: float) -> tuple[sg.Point, sg.Polygon] | None:
    """Point le plus « au large » juste sous le sommet, et l'îlot de matière qui le contient."""
    islands = mo.polygons(mo.section(solid, peak.height - depth))
    if not islands:
        return None
    anchor = sg.Point(peak.position[:2])
    island = min(islands, key=lambda p: p.distance(anchor))
    if island.distance(anchor) > 5:
        return None
    centre = island.centroid
    # Le centre exact est préféré ; sur un anneau il tombe dans le vide, on prend alors le plein.
    widest = polylabel(island.simplify(0.05), tolerance=0.1)
    if not island.contains(centre) or island.boundary.distance(centre) < 0.7 * island.boundary.distance(widest):
        centre = widest
    return centre, island


def opening(solid: mo.M, x: float, y: float, radius: float, z: float) -> float:
    """Aire (mm²) par laquelle un conduit arrêté à la hauteur z communique vraiment avec l'empreinte."""
    return mo.section(solid, z).intersection(sg.Point(x, y).buffer(radius)).area


def _deepen(solid: mo.M, x: float, y: float, radius: float, z: float, target: float, limit: float) -> float:
    """Descend un conduit posé sur une pointe jusqu'à une ouverture suffisante, tant que cela l'élargit."""
    best = opening(solid, x, y, radius, z)
    floor = z - limit
    while best < target and z - 0.3 >= floor:
        wider = opening(solid, x, y, radius, z - 0.3)
        if wider < best + 0.02 * target:
            break
        best, z = wider, z - 0.3
    return z


def top_area(mesh: trimesh.Trimesh, direction) -> float:
    """Aire offerte à la cheminée juste sous le point le plus haut."""
    rotation = mo.rotation_to_z(np.asarray(direction, float))
    solid = mo.to_manifold(mesh).transform(np.hstack([rotation, np.zeros((3, 1))]))
    return mo.section(solid, mo.bounds(solid)[1][2] - 0.3).area


def plan_venting(mesh: trimesh.Trimesh, solid: mo.M, top: float) -> Venting:
    """Une cheminée par corps (sinon son empreinte resterait vide), un évent par autre sommet (axe = +Z)."""
    bodies = [b for b in solid.decompose() if b.volume() > 1.0]
    if len(bodies) > MAX_BODIES:
        raise MoldError(Text("err.volumes", n=len(bodies), max=MAX_BODIES))
    plan = Venting([], [], 0)
    for body in bodies:
        _plan_body(mesh if len(bodies) == 1 else mo.to_trimesh(body), body, solid, top, plan)
    for s in plan.sprues:
        _fit_funnel(s, plan, solid)
    return plan


def _fit_funnel(s: Sprue, plan: Venting, solid: mo.M) -> None:
    """Plus grand entonnoir qui ne touche ni un évent, ni un autre entonnoir, ni l'empreinte d'à côté."""
    near = min((np.hypot(v.x - s.x, v.y - s.y) - VENT_RADIUS - 1.6 for v in plan.vents), default=99.0)
    near = min([near, *(np.hypot(o.x - s.x, o.y - s.y) / 2 - 0.8 for o in plan.sprues if o is not s)])
    for height in s.funnel_height * np.array([1.0, 0.7, 0.45, 0.25]):
        wide = float(np.clip(min(s.radius + height, near), s.radius + 0.5, s.radius + 8))
        for radius in np.arange(wide, s.radius + 0.49, -0.5):
            guard = mo.cylinder(s.x, s.y, s.z1 - height, s.z1, s.radius + WEB, radius + WEB)
            if (guard ^ solid).volume() < 1e-3:
                s.funnel_height, s.funnel_radius = float(height), float(radius)
                return
    s.funnel_height, s.funnel_radius = min(s.funnel_height, 1.0), s.radius + 0.5


def _plan_body(mesh: trimesh.Trimesh, body: mo.M, solid: mo.M, top: float, plan: Venting) -> None:
    peaks = [p for p in find_peaks(mesh, [0, 0, 1]) if p.kind == "peak"]
    footprint = float(np.sqrt(mesh.extents[0] * mesh.extents[1]))
    radius = float(np.clip(0.07 * footprint, 2.5, 6.0))
    summit = max(p.height for p in peaks)

    spots = []
    for peak in peaks:
        found = _spot(body, peak, min(0.3, 0.2 * peak.prominence))
        if found:
            spots.append((peak, *found))
    # Cheminée : parmi les sommets à moins de 1,5 mm du plus haut, celui offrant le plus d'aire.
    peak, centre, island = max((s for s in spots if s[0].height > summit - 1.5), key=lambda s: s[2].area)
    room = island.boundary.distance(centre)
    # Sur un dôme, on enfonce la cheminée jusqu'à ce que son bord atteigne la matière. Sur un
    # bord fin (bol), descendre n'élargit rien et entaillerait le moule : on s'arrête aussitôt.
    depth = 0.05
    while room < 0.95 * radius and depth < 3.0:
        found = _spot(body, peak, depth + 0.3)
        wider = found[1].boundary.distance(centre) if found and found[1].contains(centre) else 0.0
        if wider < room + 0.12:
            break
        room, depth = wider, depth + 0.3
    if room < 0.5 * radius:
        radius = float(np.clip(1.4 * room, 2.2, radius))
    start = _deepen(body, centre.x, centre.y, radius, peak.height - depth, 0.55 * np.pi * radius**2, 6.0)
    shaft = mo.cylinder(centre.x, centre.y, summit + 0.4, top + 1, radius)
    if (shaft ^ solid).volume() > 1e-3:
        raise MoldError(Text("err.stacked_rigid"))
    sprue = Sprue(centre.x, centre.y, start, top, radius, funnel_height=float(np.clip(top - summit - 1.2, 1.0, 14.0)))
    plan.sprues.append(sprue)

    def add(x: float, y: float, z: float, bite: float = 0.6) -> None:
        if any(np.hypot(x - v.x, y - v.y) < 4 * VENT_RADIUS for v in plan.vents) or len(plan.vents) >= MAX_VENTS:
            return
        if np.hypot(x - sprue.x, y - sprue.y) < sprue.radius + VENT_RADIUS + 1.0:
            return  # la cheminée évacue déjà cet endroit
        if (mo.cylinder(x, y, z + 0.4, top + 1, VENT_RADIUS) ^ solid).volume() > 1e-3:
            plan.trapped += 1  # une autre partie de la pièce surplombe : l'évent la percerait
            return
        plan.vents.append(Vent(x, y, _deepen(body, x, y, VENT_RADIUS, z - bite, 1.2, 2.4), top, VENT_RADIUS))

    for other, spot, _ in spots:
        if other is not peak:
            add(spot.x, spot.y, other.height)
    # Chaque volume voisin garde une paroi avec la cheminée, sinon les deux empreintes communiquent.
    if (mo.cylinder(centre.x, centre.y, start, top, radius + 0.8) ^ (solid - body)).volume() > 1e-3:
        raise MoldError(Text("err.close"))
    # Sommet étendu (plateau, bord de bol) : l'air file loin de la cheminée, on perce les coins
    # l'un après l'autre, en prenant à chaque fois le point le plus éloigné de toute sortie.
    plateau = island.buffer(-min(VENT_RADIUS + 1.0, 0.7 * island.boundary.distance(centre)))
    if not plateau.is_empty:
        rims = np.vstack([np.asarray(shapely.segmentize(p, 1.0).exterior.coords) for p in mo.polygons(plateau)])
        taken = [(sprue.x, sprue.y)]
        for i in range(10):
            gaps = np.array([np.hypot(*(rims - t).T) for t in taken])
            away = gaps.min(axis=0)
            if away.max() < (max(3.2 * radius, 8.0) if i < 4 else FAR_FROM_VENT):
                break
            taken.append(tuple(rims[np.argmax(away + 0.01 * gaps.sum(axis=0))]))
            add(*map(float, taken[-1]), peak.height, bite=0.05)

    # Épaulements : grands plafonds plats plus bas que le sommet, où une bulle peut rester plaquée.
    outlets = [(sprue.x, sprue.y)] + [(v.x, v.y) for v in plan.vents]
    level = (mesh.face_normals[:, 2] > 0.999) & (mesh.triangles_center[:, 2] < summit - 1.0)
    heights = np.round(mesh.triangles_center[level][:, 2], 1)
    for z in np.unique(heights):
        triangles = mesh.triangles[level][heights == z][:, :, :2]
        if len(triangles) > 20_000 or trimesh.triangles.area(np.pad(triangles, ((0, 0), (0, 0), (0, 1)))).sum() < 300:
            continue
        shelf = shapely.union_all(shapely.polygons(triangles)).buffer(-VENT_RADIUS - 1.0)
        for polygon in mo.polygons(shelf):
            rim = np.vstack([np.asarray(shapely.segmentize(r, 1.0).coords) for r in (polygon.exterior, *polygon.interiors)])
            for _ in range(10):
                away = np.min([np.hypot(*(rim - o).T) for o in outlets], axis=0)
                if away.max() < FAR_FROM_VENT:
                    break
                outlets.append(tuple(rim[np.argmax(away)]))
                add(*map(float, outlets[-1]), float(z), bite=0.05)
