"""Moule rigide en deux parties : empreinte exacte, clés anti-inversion, cheminée et évents."""
from __future__ import annotations

import numpy as np
import shapely
import shapely.geometry as sg
import trimesh

from . import meshops as mo
from .analyzer import Analysis
from .kit import Kit, KitPart, placement, spin_to_long_axis
from .i18n import Text
from .params import MoldError, MoldParams
from .vents import Venting, plan_venting

SKIN = 1.6          # matière minimale autour d'une clé (4 cordons de 0,4 mm)
BED_CHAMFER = 0.8   # évite le « pied d'éléphant » qui empêcherait la fermeture


def build_rigid(mesh: trimesh.Trimesh, analysis: Analysis, params: MoldParams) -> Kit:
    rotation = mo.rotation_to_z(analysis.direction)
    rotation = spin_to_long_axis(mesh.vertices @ rotation.T) @ rotation
    matrix = placement(rotation, params.scale)
    piece = mesh.copy()
    piece.apply_transform(matrix)
    joint = analysis.parting * params.scale
    # Une face plane située « sur » le joint doit l'être exactement, sinon il reste une peau de quelques nm.
    vertices = piece.vertices.copy()
    vertices[np.abs(vertices[:, 2] - joint) < 2e-3, 2] = joint
    piece.vertices = vertices
    solid = mo.to_manifold(piece)

    low, high = piece.bounds
    wall = params.wall_mm
    bottom, top = low[2] - wall, high[2] + wall
    joint = float(np.clip(joint, bottom + wall, top - wall))
    venting = plan_venting(piece, solid, top)
    cavity = mo.union([solid, *venting.solids()])

    size = float(np.clip(0.055 * np.sqrt(np.prod(high[:2] - low[:2])) + 1.2, 2.4, 5.0))
    rect, spots, shadow = _place_keys(solid, venting, joint, low, high, wall, size, params.clearance_mm)

    block = _block(rect, bottom, top)
    lower, upper = _split(block - cavity, joint)
    warnings = []
    lower, upper, cores = _assign_cores(lower, upper, joint, warnings)

    # Toit d'au moins 1,8 mm au-dessus des clés femelles.
    height = min(size, top - joint - params.clearance_mm - 0.15 - 1.8)
    male, female = _keys(spots, joint, size, height, params.clearance_mm)
    pockets, pry, land = _pry_pockets(rect, joint, wall, shadow, spots, size)
    lower = (lower + male) - pockets
    upper = upper - female
    notches = _band_notches(rect, bottom, top)
    lower, upper = lower - notches, upper - notches

    cast = mo.union([solid, *venting.solids()]).trim_by_plane([0, 0, -1], -top)
    enclosed = block.volume() - (lower.volume() + upper.volume())
    spread = float(max(high - low))
    kit = Kit(
        mode="rigid",
        parts=[
            KitPart("moule_haut", upper, (0, 0, 0.75 * spread), flip=True),
            KitPart("moule_bas", lower, (0, 0, -0.35 * spread)),
        ],
        piece=piece,
        to_assembly=matrix,
        warnings=warnings,
        voids=cast,
        stats={
            "part_volume_cm3": solid.volume() / 1000,
            "cast_volume_cm3": cast.volume() / 1000,
            "cast_mass_g": cast.volume() / 1000 * params.cast_density,
            "mold_volume_cm3": (lower.volume() + upper.volume()) / 1000,
            "outer_mm": [float(v) for v in (*(np.array(rect.bounds[2:]) - rect.bounds[:2]), top - bottom)],
            "vents": len(venting.vents),
            "sprues": len(venting.sprues),
            "min_wall_mm": min(wall, land),
            "trapped_air": venting.trapped,
            "cores": cores,
            "closure_error": abs(enclosed - _displaced(block, cavity, male, female, joint, pockets, notches))
            / solid.volume(),
        },
        guides={
            "joint": joint,
            "keys": [list(map(float, s)) for s in spots],
            "key_size": size,
            "key_height": height,
            "sprues": [[s.x, s.y, s.z0, s.radius] for s in venting.sprues],
            "vents": [[v.x, v.y, v.z0] for v in venting.vents],
            "pry": pry,
        },
    )
    if venting.trapped:
        warnings.append(Text("warn.trapped", n=venting.trapped))
    if analysis.verdict == "silicone":
        warnings.append(Text("warn.undercut", pct=100 * analysis.blocked_fraction))
    if analysis.slender:
        warnings.append(Text("warn.slender"))
    if analysis.no_draft_fraction > 0.25:
        warnings.append(Text("warn.straight", pct=100 * analysis.no_draft_fraction))
    return kit.finalize()


def _displaced(block, cavity, male, female, joint, pockets, notches) -> float:
    """Volume attendu hors matière, calculé indépendamment du découpage (contrôle de fermeture)."""
    inside = (cavity ^ block).volume()
    above = lambda s: s.trim_by_plane([0, 0, 1], joint).volume()  # noqa: E731  (les racines sont noyées dans la masse)
    extra = above(female) - above(male) + ((mo.union([pockets, notches]) ^ block) - cavity).volume()
    return inside + extra


def _place_keys(solid, venting: Venting, joint, low, high, wall, size, clearance):
    """Élargit la marge jusqu'à loger quatre clés pleines autour de l'empreinte."""
    reach = size + 1.5
    slab = solid.trim_by_plane([0, 0, 1], joint - reach).trim_by_plane([0, 0, -1], -(joint + reach))
    shadow = mo.cross_to_shapely(slab.project()) if not slab.is_empty() else sg.Polygon()
    # Contours pleins : l'intérieur d'un bol appartient au noyau, une clé y flotterait.
    shadow = shapely.union_all([sg.Polygon(p.exterior) for p in mo.polygons(shadow)])
    channels = [sg.Point(v.x, v.y).buffer(v.radius + 0.7) for v in venting.vents]
    channels += [sg.Point(s.x, s.y).buffer(s.funnel_radius) for s in venting.sprues]
    obstacles = shapely.union_all([shadow, *channels])
    needed = 1.3 * size + clearance + SKIN
    for extra in np.arange(0, 40, 0.5):
        margin = wall + extra
        rect = mo.rounded_rect(low[0] - margin, low[1] - margin, high[0] + margin, high[1] + margin, min(4.0, wall / 2 + 1))
        free = rect.buffer(-needed).difference(obstacles.buffer(needed))
        if free.is_empty:
            continue
        x0, y0, x1, y1 = rect.bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        spots = []
        for corner in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            quadrant = free.intersection(_quadrant(cx, cy, corner))
            if quadrant.is_empty:
                break
            point = shapely.ops.nearest_points(quadrant, sg.Point(corner))[0]
            spots.append((point.x, point.y))
        separated = all(np.hypot(a[0] - b[0], a[1] - b[1]) > 2 * needed for i, a in enumerate(spots) for b in spots[:i])
        if len(spots) == 4 and separated:
            return rect, spots, shadow
    raise MoldError(Text("err.keys"))


def _quadrant(cx, cy, corner) -> sg.Polygon:
    return sg.box(min(cx, corner[0]), min(cy, corner[1]), max(cx, corner[0]), max(cy, corner[1]))


def _block(rect: sg.Polygon, bottom: float, top: float) -> mo.M:
    inner = rect.buffer(-BED_CHAMFER)
    return mo.M.batch_hull([mo.extrude(inner, bottom, top), mo.extrude(rect, bottom + BED_CHAMFER, top - BED_CHAMFER)])


def _split(solid: mo.M, z: float) -> tuple[mo.M, mo.M]:
    upper, lower = solid.split_by_plane([0, 0, 1], z)
    return lower, upper


def _assign_cores(lower: mo.M, upper: mo.M, joint: float, warnings: list[str]):
    """Un îlot détaché d'une moitié mais posé sur le joint devient un noyau de l'autre moitié."""
    halves, cores = [lower, upper], 0
    for this, other in ((0, 1), (1, 0)):
        pieces = sorted(halves[this].decompose(), key=lambda p: -p.volume())
        kept, moved = pieces[0], []
        for island in pieces[1:]:
            low, high = mo.bounds(island)
            touches = abs((high if this == 0 else low)[2] - joint) < 1e-3
            if island.volume() < 1.0:
                continue  # copeau entre deux facettes
            if touches:
                moved.append(island)
            else:
                warnings.append(Text("warn.enclosed"))
        halves[this] = kept
        if moved:
            halves[other] = mo.union([halves[other], *moved])
            cores += len(moved)
    if any(len([p for p in h.decompose() if p.volume() > 1.0]) != 1 for h in halves):
        warnings.append(Text("warn.loose"))
    return halves[0], halves[1], cores


def _keys(spots, joint: float, size: float, height: float, clearance: float) -> tuple[mo.M, mo.M]:
    """Trois cônes tronqués et une clé rectangulaire chanfreinée : une seule position possible."""
    male, female = [], []
    for i, (x, y) in enumerate(spots):
        shape = _cone_key if i else _rect_key
        male.append(shape(x, y, joint, size, height, 0.0, True))
        female.append(shape(x, y, joint, size, height + clearance + 0.15, clearance, False))
    return mo.union(male), mo.union(female)


def _cone_key(x, y, joint, size, height, grow, male) -> mo.M:
    slope = 0.36  # ~20° : autocentrant et imprimable sans support
    tip = size + grow - slope * height
    body = mo.cylinder(x, y, joint, joint + height, size + grow, tip)
    if male:
        lead = mo.cylinder(x, y, joint + height - 0.5, joint + height, tip + 0.5 * slope, tip - 0.4)
        body = body.trim_by_plane([0, 0, -1], -(joint + height - 0.5)) + lead
        return body + mo.cylinder(x, y, joint - 1.0, joint + 0.01, size + grow)
    return body + mo.cylinder(x, y, joint - 0.5, joint + 0.01, size + grow)


def _rect_key(x, y, joint, size, height, grow, male) -> mo.M:
    half_x, half_y, slope = 1.12 * size + grow, 0.72 * size + grow, 0.22

    def plate(z, inset):
        return mo.extrude(mo.rounded_rect(x - half_x + inset, y - half_y + inset, x + half_x - inset, y + half_y - inset, 0.4), z, z + 0.01)

    body = mo.M.batch_hull([plate(joint, 0), plate(joint + height - 0.01, slope * height)])
    root = 1.0 if male else 0.5
    return body + mo.extrude(mo.rounded_rect(x - half_x, y - half_y, x + half_x, y + half_y, 0.4), joint - root, joint + 0.01)


def _pry_pockets(rect, joint: float, wall: float, shadow, spots, size: float) -> tuple[mo.M, list, float]:
    """Deux encoches opposées pour un tournevis plat, là où la paroi est la plus large.

    Renvoie (volume, centres, largeur de joint restante entre encoche et empreinte).
    """
    x0, y0, x1, y1 = rect.bounds
    half = 4.0
    keys = [sg.Point(s) for s in spots]

    def best(side: str):
        along = (y0, y1) if side in "WE" else (x0, x1)
        found = None
        for t in np.linspace(along[0] + half + 2, along[1] - half - 2, 41):
            ends = {"W": [(x0, t - half), (x0, t + half)], "E": [(x1, t - half), (x1, t + half)],
                    "S": [(t - half, y0), (t + half, y0)], "N": [(t - half, y1), (t + half, y1)]}[side]
            edge = sg.LineString(ends)
            clear = edge.distance(shadow) if not shadow.is_empty else 99.0
            room = min(clear - 0.7 * wall, min(edge.distance(k) for k in keys) - 1.3 * size - 1.0)
            centred = abs(t - sum(along) / 2) / (along[1] - along[0])
            if found is None or room - centred > found[0]:
                found = (room - centred, room, clear, edge.centroid.coords[0])
        return found

    pairs = [(("W", 0), ("E", 180)), (("S", 90), ("N", -90))]
    chosen = max(([(best(side), angle) for side, angle in pair] for pair in pairs), key=lambda p: min(min(f[1], 6.0) for f, _ in p))
    pockets, centres, land = [], [], 99.0
    for (_, room, clear, (x, y)), angle in chosen:
        depth = float(np.clip(room, 1.8, 6.0))
        profile = sg.Polygon([(-1, joint + 1), (-1, joint - 2.8), (0, joint - 2.8), (depth, joint - 1.2), (depth, joint + 1)])
        wedge = mo.extrude_xz(profile, -half, half).trim_by_plane([0, 0, -1], -joint)
        pockets.append(wedge.rotate([0, 0, angle]).translate([x, y, 0]))
        centres.append([float(x), float(y)])
        land = min(land, clear - depth)
    return mo.union(pockets), centres, float(land)


def _band_notches(rect, bottom: float, top: float) -> mo.M:
    """Encoches d'arête qui empêchent les élastiques de serrage de glisser."""
    x0, y0, x1, y1 = rect.bounds
    offset, leg = 0.25 * (x1 - x0), 2.4
    cuts = []
    for x in ((x0 + x1) / 2 - offset, (x0 + x1) / 2 + offset):
        for y in (y0, y1):
            for z in (bottom, top):
                cuts.append(mo.M.cube([5, leg * np.sqrt(2), leg * np.sqrt(2)], True).rotate([45, 0, 0]).translate([x, y, z]))
    return mo.union(cuts)
