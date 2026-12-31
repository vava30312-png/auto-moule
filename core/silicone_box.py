"""Coffrage silicone économe : deux coques vissées qui épousent la pièce, serrées sur un socle.

Assemblage : la pièce maîtresse est collée sur le socle ; les deux coques se referment autour
(nervure en V du socle prise dans leur gorge) et se vissent en M3 sur la bride, étanchée par
une languette. Le silicone est versé par le col jusqu'au ressaut de niveau.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
import shapely.affinity
import shapely.geometry as sg
import shapely.ops
import trimesh
from scipy.spatial import cKDTree
from skimage.morphology import reconstruction

from . import meshops as mo
from .analyzer import Analysis, _dominant_normals
from .envelope import cavity_field, make_grid, mesh_field, outer_field
from .i18n import Text
from .kit import Kit, KitPart, placement, silicone_stats, smallest_rectangle, spin_to_split_plane
from .params import MoldError, MoldParams
from .plug import hollow_core
from .rays import first_hit
from .vents import MAX_BODIES, PEAK_FACES, _spot, find_peaks
from .wick import wick_pins

WALL = 4.0            # 10 cordons de 0,4 mm
PLUG = 8.0            # épaisseur du socle
RIDGE = 1.2           # nervure en V du socle
RIM = 6.0             # garde au-dessus du niveau de silicone
FLANGE = 11.5         # débord de bride
FLANGE_HALF = 5.0     # épaisseur de bride par coque
SCREW_LINE = 5.6      # axe des vis, mesuré depuis la paroi
SCREW_R = 1.7
NUT_R = (5.5 + 0.35) / np.sqrt(3)
NUT_DEPTH = 2.6
LIP_OFFSET, LIP_HALF, LIP_HEIGHT = 2.7, 0.7, 1.0
MIN_CONTACT = 25.0    # mm² : appui et orifice de coulée utiles pour chaque volume
STUD_WALL = 3.0       # paroi gardée derrière chaque alvéole
RAIL, RAIL_HALF, RAIL_WIDTH = 1.0, 0.9, 1.4  # ligne de découpe : relief, demi-couloir de la lame, largeur d'un filet
ZIGZAG, ZIGZAG_STEP = 4.0, 9.0                # amplitude et demi-période


@dataclass
class Former:
    """Tige du socle : crée le trou de coulée ou un évent dans le futur moule silicone."""
    x: float
    y: float
    z_top: float      # point de contact avec la pièce
    r_top: float
    r_low: float
    bite: float       # pénétration avant soustraction de la pièce
    main: bool = False  # porte un corps et forme son trou de coulée


def build_silicone(mesh: trimesh.Trimesh, analysis: Analysis, params: MoldParams) -> Kit:
    poses = _poses(mesh, analysis)
    usual = _choose(poses)
    if not params.hollow_core or params.candle:
        return _build(mesh, params, *usual)
    kit, tried = _build(mesh, params, *usual), [usual[0]]
    # Creux vers le haut, un noyau peut remplacer beaucoup de silicone : on compare les poses.
    # Un creux percé (visière, bouche) n'est cherché que si aucun creux étanche n'a donné de noyau.
    for hollow in (_basin, _recess):
        pose = _choose(poses, hollow)
        if any(np.allclose(pose[0], done) for done in tried):
            continue
        tried.append(pose[0])
        try:
            other = _build(mesh, params, *pose)
        except MoldError:
            continue
        if other.stats["core_saved_g"] and other.stats["silicone_mass_g"] < 0.9 * kit.stats["silicone_mass_g"]:
            return other
    return kit


def _build(mesh: trimesh.Trimesh, params: MoldParams, rotation: np.ndarray, seated: bool) -> Kit:
    thickness, clearance = params.silicone_thickness_mm, params.clearance_mm
    rotation = spin_to_split_plane(mesh.vertices @ rotation.T * params.scale, thickness) @ rotation
    turned = mesh.vertices @ (rotation.T * params.scale)
    low, high = turned.min(axis=0), turned.max(axis=0)
    shift = -np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    matrix = placement(rotation, params.scale, shift)
    piece = mesh.copy()
    piece.apply_transform(matrix)
    solid = mo.to_manifold(piece)
    low, high = piece.bounds

    bodies = _bodies(solid)
    if seated and len(bodies) > 1:  # un volume posé sur un point ne tient pas et n'a pas d'orifice : tout le monde sur tiges
        seated = all(mo.bounds(b)[0][2] > 0.1 or mo.section(b, 0.05).area > MIN_CONTACT for b in bodies)
    z_base = 0.0 if seated else -thickness
    z_fill, z_low = high[2] + thickness, z_base - PLUG
    z_rim = z_fill + RIM
    coarse = mo.reduce(piece, PEAK_FACES)
    formers = _formers(piece, coarse, solid, seated, z_base)
    columns = [(f.x, f.y, f.z_top, f.r_low + max(3.0, 0.6 * thickness)) for f in formers]
    footprint = float(np.sqrt(np.prod(high[:2] - low[:2])))
    neck = float(np.clip(0.4 * footprint, 7.0, 13.0))

    grid = make_grid(low, high, thickness + WALL + 1.0, z_base, z_low, z_rim)
    field = cavity_field(piece, grid, thickness, columns, z_base, z_fill, neck)
    tolerance = 0.03 * grid.pitch
    cavity = mesh_field(field, grid, tolerance)
    outer = mesh_field(outer_field(field, grid, WALL), grid, tolerance)

    base = _base(cavity, solid, formers, z_base, z_low, clearance, seated)
    plug = hollow_core(piece, cavity, field, grid, thickness, z_base, z_fill, z_rim, clearance) if params.hollow_core and not params.candle else None
    cuts, studs = _cut_lines(cavity, bodies, z_base, z_fill) if params.cut_guide else [], []
    if params.centering_studs:
        # La ligne se décale si cela libère de la place pour des plots plus gros ; sur un flanc trop étroit, elle disparaît.
        options = [_cut_lines(cavity, bodies, z_base, z_fill, shift) for shift in (0.0, -0.25, 0.25)] if cuts else []
        for lines in [*options, []]:
            found = _studs(cavity, z_base, z_fill, params.stud_diameter_mm / 2, params.stud_depth_mm, lines)
            if not studs or (_sides(found), bool(lines), _smallest(found)) > (_sides(studs), bool(cuts), _smallest(studs)):
                studs, cuts = found, lines
    cavity = mo.union([cavity, *(_rails(cavity, *cut) for cut in cuts), *(_cone(*s) for s in studs)])
    outer = mo.union([outer, *(_cone(*s, STUD_WALL) for s in studs)])
    shells, holes = _shells(cavity, outer, z_base, z_low, z_fill, z_rim, clearance)

    basin = cavity.trim_by_plane([0, 0, 1], z_base).trim_by_plane([0, 0, -1], -z_fill)
    pins, missing = [], 0
    if params.candle:
        mouths = None if seated else shapely.union_all([sg.Point(f.x, f.y).buffer(f.r_top) for f in formers if f.main])
        pins, missing = wick_pins(bodies, z_fill, params.wick_mm, mouths)
    master = mo.union([solid, *pins])
    silicone = basin - mo.union([master, base])
    core = basin.volume() - silicone.volume()          # pièce + tiges, identiques dans les deux cas
    sunk = 0.0
    if plug:
        before, silicone = silicone.volume(), silicone - plug[1]
        sunk = before - silicone.volume()
    # Référence honnête : le plus petit coffrage rectangulaire offrant la même épaisseur mini.
    box = smallest_rectangle(piece.vertices, thickness) * (z_fill - z_base)
    naive = box - core
    volume = silicone.volume()
    spread = float(max(high - low)) + 2 * thickness
    achieved = _thinnest([cavity, *(plug or ())[1:]], piece, z_base, z_fill)

    warnings = []
    ceilings = [p for p in find_peaks(coarse, [0, 0, 1]) if p.kind == "ceiling"]
    if ceilings:
        warnings.append(Text("warn.ceilings", n=len(ceilings)))
    mouths = [mo.section(b, 0.05).area for b in bodies if seated and mo.bounds(b)[0][2] < 0.1]
    mouths += [np.pi * f.r_top**2 for f in formers if f.main]
    if min(mouths) < 25:
        warnings.append(Text("warn.mouth", area=min(mouths)))
    holes_through = sum(b.genus() for b in bodies)
    if holes_through:
        warnings.append(Text("warn.holes", n=holes_through))
    if achieved < 0.95 * thickness:
        warnings.append(Text("warn.thin", got=achieved, want=thickness))
    if params.centering_studs and _sides(studs) < 2:
        warnings.append(Text("warn.studs"))
    if missing:
        warnings.append(Text("warn.wick"))
    if volume > 0.85 * naive:
        warnings.append(Text("warn.compact"))
    kit = Kit(
        mode="silicone",
        parts=[
            KitPart("coque_A", shells[0], (0, 0.62 * spread, 0)),
            KitPart("coque_B", shells[1], (0, -0.62 * spread, 0)),
            KitPart("socle", base, (0, 0, -0.45 * spread)),
            KitPart("piece_maitresse", master, (0, 0, 0)),
            *([KitPart("noyau", plug[0], (0, 0, 0.75 * spread), flip=True)] if plug else []),
        ],
        piece=piece,
        to_assembly=matrix,
        warnings=warnings,
        voids=silicone,
        extras=[("silicone", silicone, (0, 0, 0))],
        stats={
            "part_volume_cm3": solid.volume() / 1000,
            **silicone_stats(volume, params),
            "naive_volume_cm3": naive / 1000,
            "naive_mass_g": naive / 1000 * params.silicone_density,
            "saved_pct": 100 * (1 - volume / naive),
            "saved_g": (naive - volume) / 1000 * params.silicone_density,
            "min_silicone_mm": achieved,
            "printed_volume_cm3": sum(s.volume() for s in (*shells, base, *(plug or ())[:1])) / 1000,
            "outer_mm": [float(v) for v in np.subtract(*reversed(mo.bounds(mo.union([*shells, base, *(plug or ())[:1]]))))],
            "screws": len(holes),
            "vents": sum(not f.main for f in formers),
            "studs": len(studs),
            "cuts": len(cuts),
            "stud_mm": [2 * min((s[3] for s in studs), default=0), min((s[4] for s in studs), default=0)],
            "wicks": len(pins),
            "core_saved_g": sunk / 1000 * params.silicone_density,  # silicone remplacé par le noyau, donc aussi sa poussée
            "through_holes": holes_through,
            "seated": seated,
        },
        guides={"z_base": z_base, "z_fill": z_fill, "z_low": z_low, "z_rim": z_rim, "holes": holes, "studs": studs, "cuts": [(list(line.coords), side) for line, side in cuts],
                "formers": [[f.x, f.y, f.z_top, f.r_top] for f in formers],
                "neck": _neck_centre(silicone, z_fill), "pitch": grid.pitch},
    )
    return kit.finalize()


def _neck_centre(silicone: mo.M, z_fill: float) -> list[float]:
    """Centre du plus grand orifice de versement : la coupe de la fiche doit le montrer."""
    openings = mo.polygons(mo.section(silicone, z_fill - 0.05))
    centre = max(openings, key=lambda p: p.area).centroid
    return [centre.x, centre.y]


# --- Pose de la pièce ---------------------------------------------------------------------

@dataclass
class Pose:
    rotation: np.ndarray
    seated: bool            # posée à plat ; sinon, portée par une tige
    turned: trimesh.Trimesh
    stacked: bool           # un volume en surplombe un autre
    cost: float


def _poses(mesh: trimesh.Trimesh, analysis: Analysis) -> list[Pose]:
    """Poses possibles sur le socle, notées : stable, peu d'air piégé, peu d'évents."""
    light = mo.reduce(mesh, 12_000)
    options = [np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), *np.vstack([np.eye(3)[:2], -np.eye(3)[:2]])]
    options += [s * analysis.direction for s in (1, -1)]
    options += [-n for n in _dominant_normals(mesh, 5)]
    extent = mesh.extents.max()
    bodies = [mo.to_trimesh(b).vertices for b in _bodies(mo.to_manifold(mesh))]
    poses = []
    for i, up in enumerate(options):
        rotation = mo.rotation_to_z(up)
        points = mesh.vertices @ rotation.T
        flat = _flat_contact(mesh, points, extent, len(bodies) > 1)
        turned = trimesh.Trimesh(light.vertices @ rotation.T, light.faces, process=False)
        air = sum(p.kind == "ceiling" for p in find_peaks(turned, [0, 0, 1], 1.0))
        drips = sum(p.kind == "peak" for p in find_peaks(turned, [0, 0, -1], 1.0))
        height = np.ptp(points[:, 2]) / extent
        stacked = 1 < len(bodies) <= MAX_BODIES and _stacked([b @ rotation.T for b in bodies])
        cost = 3.0 * air + 1.0 * max(drips - max(len(bodies), 1), 0) + 50.0 * stacked + 0.8 * height - (2.5 if flat else 0) - (0.4 if i == 0 else 0)
        poses.append(Pose(rotation, flat, turned, stacked, cost))
    return poses


def _choose(poses: list[Pose], hollow=None) -> tuple[np.ndarray, bool]:
    """Meilleure pose ; `hollow` mesure la place qu'un creux tourné vers le haut offre à un noyau."""
    def cost(pose: Pose) -> float:
        if not hollow:
            return pose.cost
        share = hollow(pose.turned)
        if hollow is _recess:  # dernière chance : seule compte la place offerte au noyau
            return 50.0 * pose.stacked - 100.0 * share
        return pose.cost - (12.0 * share if share > 0.08 else 0.0)

    costs = [cost(pose) for pose in poses]
    best = next(pose for pose, value in zip(poses, costs) if value <= min(costs) + 1e-6)  # à égalité, la première
    return best.rotation, best.seated


def _drop(mesh: trimesh.Trimesh, body: trimesh.Trimesh) -> np.ndarray:
    """Hauteur de `body` vue de dessus sur une grille 48 × 48, en part de la hauteur de la pièce."""
    low, high = mesh.bounds
    x, y = (np.linspace(low[i], high[i], 48) for i in (0, 1))
    grid = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    distance = first_hit(body, np.column_stack([grid, np.full(len(grid), high[2] + 1)]), [0, 0, -1.0])[1]
    return np.clip(1 - (distance - 1) / (high[2] - low[2]), 0, 1).reshape(48, 48)


def _basin(mesh: trimesh.Trimesh) -> float:
    """Part de la boîte englobante qu'occuperait de l'eau versée par le dessus."""
    height = np.pad(_drop(mesh, mesh), 1)
    level = np.pad(np.ones((48, 48)), 1)
    return float((reconstruction(level, height, method="erosion") - height).mean())


def _recess(mesh: trimesh.Trimesh) -> float:
    """Même mesure, mais une visière ou une bouche ne vide pas le creux : écart avec l'enveloppe convexe."""
    return float((_drop(mesh, mesh.convex_hull) - _drop(mesh, mesh)).mean())


def _stacked(bodies: list[np.ndarray]) -> bool:
    """Vrai si un volume en surplombe un autre (enveloppes convexes vues de dessus)."""
    shadows = [shapely.multipoints(b[:, :2]).convex_hull for b in bodies]
    return any(a.intersection(b).area > 1.0 for i, a in enumerate(shadows) for b in shadows[:i])


def _flat_contact(mesh, points, extent, several: bool = False) -> bool:
    """Vrai si la pièce repose sur une face plane, pleine et assez large pour servir d'orifice."""
    floor = points[:, 2].min()
    touching = (points[mesh.faces][:, :, 2] < floor + 2e-4 * extent).all(axis=1)
    if not touching.any():
        return False
    triangles = shapely.polygons(points[mesh.faces[touching]][:, :, :2])
    contact = shapely.union_all(shapely.set_precision(triangles, 1e-4 * extent))
    hull = shapely.multipoints(points[:, :2]).convex_hull
    pieces = mo.polygons(contact.buffer(1e-3 * extent).buffer(-1e-3 * extent))
    solid = [p for p in pieces if not any(sg.Polygon(r).area > 0.002 * hull.area for r in p.interiors)]
    if len(solid) != len(pieces) or not solid:
        return False
    area = [p.area for p in solid]
    return (sum(area) if several else max(area)) > 0.15 * hull.area


def _bodies(solid: mo.M) -> list[mo.M]:
    return [b for b in solid.decompose() if b.volume() > 1.0]


def _formers(piece, coarse, solid, seated: bool, z_base: float) -> list[Former]:
    """Tige de coulée (si la pièce n'est pas posée) et tiges d'évent sous les autres points bas."""
    flipped = trimesh.Trimesh(coarse.vertices * [1, -1, -1], coarse.faces, process=False)
    upside = solid.rotate([180, 0, 0])
    lows = [p for p in find_peaks(flipped, [0, 0, 1], 1.0) if p.kind == "peak"]
    footprint = float(np.sqrt(np.prod(piece.extents[:2])))
    formers: list[Former] = []
    bodies = _bodies(solid)
    if len(bodies) > MAX_BODIES:
        raise MoldError(Text("err.volumes", n=len(bodies), max=MAX_BODIES))
    for body in bodies:  # chaque corps doit être porté, sinon il flotte et n'a pas de trou de coulée
        if mo.bounds(body)[0][2] < z_base + 0.1:
            continue
        below = body.rotate([180, 0, 0])
        hanging = [p for p in find_peaks(mo.to_trimesh(below), [0, 0, 1], 1.0) if p.kind == "peak"] if len(bodies) > 1 else lows
        lowest = [p for p in hanging if p.height > hanging[0].height - 1.0]
        spots = [s for s in ((p, _spot(below, p, 0.6)) for p in lowest) if s[1]]
        peak, (centre, _) = max(spots, key=lambda s: s[1][1].area)
        size = footprint if len(bodies) == 1 else float(np.sqrt(np.prod(np.subtract(*reversed(mo.bounds(body)))[:2])))
        radius = float(np.clip(0.12 * size, 2.0, 8.0))
        former = Former(centre.x, -centre.y, -peak.height, radius, radius + 1.5, min(0.6 * radius, 3.0), main=True)
        shaft = mo.cylinder(former.x, former.y, z_base - 1, former.z_top - 0.6, former.r_low)
        if len(bodies) > 1 and (shaft ^ (solid - body)).volume() > 1e-3:
            raise MoldError(Text("err.stacked_silicone"))
        formers.append(former)
    for peak in lows:
        z_top = -peak.height
        if z_top - z_base < 1.0 or len(formers) >= 8:
            continue  # repose déjà sur le socle
        spot = _spot(upside, peak, 0.4)
        if not spot:
            continue
        x, y = spot[0].x, -spot[0].y
        radius = float(np.clip(1.2 + 0.02 * (z_top - z_base), 1.2, 2.2))
        if any(np.hypot(x - f.x, y - f.y) < f.r_low + radius + 2 for f in formers):
            continue
        shaft = mo.cylinder(x, y, z_base - 1, z_top - 0.6, radius + 0.8)
        if (shaft ^ solid).volume() > 1e-3:
            continue  # la pièce elle-même barre le passage
        formers.append(Former(x, y, z_top, radius, radius + 0.03 * (z_top - z_base) + 0.3, 0.8))
    return formers


# --- Socle --------------------------------------------------------------------------------

def _loft(outline, z0: float, z1: float, d0: float, d1: float) -> mo.M:
    """Extrusion dont le contour passe du décalage d0 au décalage d1 (chanfrein sur contour libre)."""
    start = shapely.segmentize(outline.buffer(d0, quad_segs=16), 1.0)
    body = mo.extrude(start, z0, z1)
    rings = [r for p in mo.polygons(sg.polygon.orient(start) if start.geom_type == "Polygon" else start) for r in (p.exterior,)]
    points, normals = [], []
    for ring in rings:
        c = np.asarray(ring.coords)[:-1]
        tangent = np.roll(c, -1, 0) - np.roll(c, 1, 0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        sign = 1 if ring.is_ccw else -1
        points.append(c)
        normals.append(sign * np.column_stack([tangent[:, 1], -tangent[:, 0]]))
    tree, normals = cKDTree(np.vstack(points)), np.vstack(normals)

    def flare(v: np.ndarray) -> np.ndarray:
        v = np.array(v)
        top = v[:, 2] > (z0 + z1) / 2
        v[top, :2] += (d1 - d0) * normals[tree.query(v[top, :2])[1]]
        return v

    return body.warp_batch(flare)


def _ridge(outline, z_low: float, offset: float) -> mo.M:
    """Nervure en V à mi-épaisseur du socle (45°, sans support)."""
    middle = z_low + PLUG / 2
    return _loft(outline, middle - RIDGE - 0.4, middle - 0.4, offset, offset + RIDGE) + mo.extrude(
        outline.buffer(offset + RIDGE), middle - 0.4, middle + 0.4
    ) + _loft(outline, middle + 0.4, middle + 0.4 + RIDGE, offset + RIDGE, offset)


def _base(cavity, solid, formers, z_base, z_low, clearance, seated) -> mo.M:
    outline = mo.section(cavity, z_base - 0.5 * PLUG)
    chamfer = 2.0  # gorge ouverte vers le bas : reçoit le cordon de pâte qui étanche le jeu du socle
    body = _loft(outline, z_low, z_low + chamfer, -clearance - chamfer, -clearance)
    body += mo.extrude(outline.buffer(-clearance), z_low + chamfer, z_base)
    body += _ridge(outline, z_low, -clearance)
    if seated:  # repère de collage gravé sous le contour de la pièce
        contact = mo.section(solid, 0.05)
        body -= mo.extrude(contact.boundary.buffer(0.3), z_base - 0.4, z_base + 1)
    for f in formers:
        rod = mo.cylinder(f.x, f.y, z_base - 1, f.z_top, f.r_low, f.r_top)
        rod += mo.cylinder(f.x, f.y, f.z_top - 0.01, f.z_top + f.bite, f.r_top)
        # Une paroi plus fine que la pénétration laisserait un disque de l'autre côté : on ne garde que le bas.
        body += min((rod - solid).decompose(), key=lambda part: mo.bounds(part)[0][2])
    return _whole(body, "socle")


def _whole(solid: mo.M, name: str) -> mo.M:
    """Garde le corps principal ; refuse de livrer une pièce dont un vrai morceau serait détaché."""
    pieces = sorted(solid.decompose(), key=lambda p: -p.volume())
    if sum(p.volume() for p in pieces[1:]) > 20.0:
        raise MoldError(Text("err.split", part=Text(f"part.{name}")))
    return pieces[0]


# --- Coques -------------------------------------------------------------------------------

def _cut_lines(cavity: mo.M, bodies: list[mo.M], z_base: float, z_fill: float, shift: float = 0.0) -> list[tuple[sg.LineString, int]]:
    """Une ligne en zigzag par volume, du socle au niveau de coulée : (tracé en x-z, côté ±Y)."""
    silhouette = mo.section_xz(cavity, 0.0).intersection(sg.box(-1e4, z_base + 1, 1e4, z_fill - 1))
    lines: list[tuple[sg.LineString, int]] = []
    for body in bodies:
        low, high = mo.bounds(body)
        side = 1 if low[1] + high[1] >= -2.0 else -1
        z = np.arange(z_base, z_fill + ZIGZAG_STEP, ZIGZAG_STEP)
        turn = ZIGZAG * np.where(np.arange(len(z)) % 2, 0.5, -0.5)
        middle = (low[0] + high[0]) / 2 + shift * (high[0] - low[0])
        spread = (0.1 if shift else 0.3) * (high[0] - low[0])
        # Verticale qui reste le plus loin possible des bords de la coque, au plus près du milieu de la pièce.
        choices = np.linspace(middle - spread, middle + spread, 25)
        edge = silhouette.boundary.intersection(sg.box(-1e4, z_base + 2, 1e4, z_fill - 2))
        room = [min(sg.LineString([(x, z_base), (x, z_fill)]).distance(edge), 12.0) - 0.05 * abs(x - middle) for x in choices]
        line = sg.LineString(np.column_stack([choices[int(np.argmax(room))] + turn, z])).intersection(sg.box(-1e4, z_base, 1e4, z_fill))
        if all(s != side or line.distance(other) > 8 for other, s in lines):
            lines.append((line, side))
    return lines


def _rails(cavity: mo.M, line: sg.LineString, side: int) -> mo.M:
    """Deux filets en relief sur le silicone, de part et d'autre de la lame.

    Relief obtenu en décalant la cavité selon Y : la coque s'écarte donc toujours sans accrocher.
    """
    inner, outer = RAIL_HALF, RAIL_HALF + RAIL_WIDTH
    ribbon = line.buffer(outer, cap_style="flat", join_style="mitre").difference(line.buffer(inner, cap_style="square", join_style="mitre"))
    low, high = mo.bounds(cavity)
    reach = sorted((0.0, side * (max(high[1], -low[1]) + 5)))
    return mo.extrude_xz(ribbon, *reach) ^ cavity.translate([0, side * RAIL, 0])


def _studs(cavity: mo.M, z_base: float, z_fill: float, radius: float, depth: float, cuts=()) -> list[tuple]:
    """Plots (x, y, z, rayon, profondeur) répartis sur les flancs qui font face à ±Y.

    Taille demandée si deux plots par côté y tiennent, sinon la plus grande qui en loge deux (ou un).
    """
    mesh = mo.to_trimesh(cavity)
    spots, normals = mesh.triangles_center, mesh.face_normals
    silhouette = mo.section_xz(cavity, 0.0)
    shapely.prepare(silhouette)
    depth = min(depth, radius - 1.0)
    lines = {side: shapely.union_all([line for line, s in cuts if s == side]) for side in (1, -1)}
    studs = []
    for side in (1, -1):
        facing = np.flatnonzero(spots[:, 1] * side > 1.0)
        tree = cKDTree(spots[facing][:, [0, 2]])
        best: list[tuple] = []
        for size in (1.0, 0.85, 0.7, 0.55, 0.45, 0.35):
            reach = radius * size
            if reach < 3.0:
                break
            good = facing[(normals[facing, 1] * side > 0.9) & (spots[facing, 1] * side > 6.0)
                          & (spots[facing, 2] > z_base + reach + 3.0) & (spots[facing, 2] < z_fill - reach - 3.0)]
            flat = shapely.points(spots[good][:, [0, 2]])
            good = good[shapely.contains(silhouette, flat) & (shapely.distance(silhouette.boundary, flat) > reach + 1.0)
                        & ~(shapely.distance(lines[side], flat) < reach + 3.5)]  # laisse passer la lame (distance NaN sans ligne)
            around = tree.query_ball_point(spots[good][:, [0, 2]], reach)
            good = good[[(normals[facing[near], 1] * side).min() > 0.85 for near in around]]
            chosen = _spread(spots[good][:, [0, 2]], normals[good, 1] * side, 3 * reach)
            if min(len(chosen), 2) > len(best):
                best = [(*map(float, spots[good[i]]), reach, depth * size) for i in chosen]
            if len(best) >= 2:
                break
        studs += best
    return studs


def _smallest(studs: list[tuple]) -> float:
    return min((s[3] for s in studs), default=0.0)


def _sides(studs: list[tuple]) -> int:
    return len({s[1] > 0 for s in studs})


def _spread(points: np.ndarray, quality: np.ndarray, spacing: float, most: int = 5) -> list[int]:
    """Points éloignés les uns des autres d'au moins `spacing` ; part du plus excentré, préfère le plus plat."""
    if not len(points):
        return []
    chosen = [int(np.argmax(np.hypot(*(points - points.mean(axis=0)).T) + 10 * quality))]
    while len(chosen) < most:
        gap = np.min([np.hypot(*(points - points[i]).T) for i in chosen], axis=0)
        best = int(np.argmax(np.where(gap > spacing, gap + 10 * quality, -1)))
        if gap[best] <= spacing:
            break
        chosen.append(best)
    return chosen


def _cone(x: float, y: float, z: float, radius: float, depth: float, wall: float = 0.0) -> mo.M:
    """Plot tourné vers l'extérieur : cône à 45°, puis fût droit vers l'intérieur pour que la coque glisse selon Y."""
    radius, depth, flare = radius + wall * np.sqrt(2), depth + wall, 2.0
    cone = mo.cylinder(0, 0, -flare, depth, radius + flare, radius - depth)
    if not wall:
        cone += mo.cylinder(0, 0, -min(12.0, abs(y) - 1.0), -flare, radius + flare)
    return cone.rotate([-90 if y > 0 else 90, 0, 0]).translate([x, y, z])


def _snap_to_joint(solid: mo.M) -> mo.M:
    """Cale sur y = 0 les sommets qui en sont à moins de 5 µm.

    Sinon la découpe des coques laisse des lèvres d'un nanomètre, que l'arrondi du STL soude entre elles.
    """
    def snap(v: np.ndarray) -> np.ndarray:
        v = np.array(v)
        v[np.abs(v[:, 1]) < 5e-3, 1] = 0.0
        return v

    return solid.warp_batch(snap)


def _shells(cavity, outer, z_base, z_low, z_fill, z_rim, clearance):
    cavity, outer = _snap_to_joint(cavity), _snap_to_joint(outer)
    slab = lambda s: s.trim_by_plane([0, 0, 1], z_low).trim_by_plane([0, 0, -1], -z_rim)  # noqa: E731
    skin = slab(outer)
    profile = mo.section_xz(skin, 0.0).buffer(0.01)
    flange = _flange_profile(profile, z_low, z_rim)
    body = skin + mo.extrude_xz(flange, -FLANGE_HALF, FLANGE_HALF) + _foot(skin, flange, z_low)

    neck = mo.section(cavity, z_fill - 0.01)
    void = mo.union([
        cavity,
        mo.extrude(neck.buffer(0.8), z_fill, z_rim + 1),   # ressaut : niveau de remplissage visible
        _ridge(mo.section(cavity, z_base - 0.5 * PLUG), z_low, 0.0),
    ])
    body -= void

    holes = _screw_holes(profile, flange, z_low, z_rim)
    drill = mo.union([mo.cylinder(x, z, -40, 40, SCREW_R).rotate([90, 0, 0]) for x, z in holes])
    hexagon = [[NUT_R * np.cos(a), NUT_R * np.sin(a)] for a in np.radians(np.arange(6) * 60 + 30)]
    nuts = mo.union([mo.extrude_xz(sg.Polygon(hexagon + np.array([x, z])), -40, -FLANGE_HALF + NUT_DEPTH) for x, z in holes])
    heads = mo.union([mo.extrude_xz(sg.Point(x, z).buffer(3.3), FLANGE_HALF, 40) for x, z in holes])
    body = body - drill - nuts - heads

    front, back = body.split_by_plane([0, 1, 0], 0.0)
    path = mo.section_xz(slab(cavity), 0.0)
    clip = sg.box(-1e4, z_low + 1.2, 1e4, z_rim - 1.5)
    band = lambda half: path.buffer(LIP_OFFSET + half).difference(path.buffer(LIP_OFFSET - half)).intersection(clip)  # noqa: E731
    # Languette sur A, rainure sur B, deux gradins pour guider l'emboîtement.
    tongue = mo.extrude_xz(band(LIP_HALF), -0.5 * LIP_HEIGHT, 0.5) + mo.extrude_xz(band(LIP_HALF - 0.25), -LIP_HEIGHT, 0.5)
    slack = min(clearance, 0.3)
    groove = mo.extrude_xz(band(LIP_HALF + slack), -0.5 * LIP_HEIGHT - slack, 0.5) + mo.extrude_xz(
        band(LIP_HALF - 0.25 + slack), -LIP_HEIGHT - slack, 0.5)
    front, back = front + (tongue - void), back - groove
    return (_whole(front, "coque_A"), _whole(back, "coque_B")), [list(map(float, h)) for h in holes]


def _flange_profile(profile, z_low: float, z_rim: float):
    """Bride suivant la silhouette, dessous à 45° pour s'imprimer debout sans support."""
    wide = profile.buffer(FLANGE, quad_segs=24)
    x0, _, x1, _ = wide.bounds
    middle = (x0 + x1) / 2
    drop = z_rim - z_low
    steps = np.linspace(0, drop, int(np.clip(drop / 0.25, 60, 200)))
    parts = [wide]
    for sign, half in ((1, sg.box(middle, z_low - 99, x1 + 99, z_rim + 99)), (-1, sg.box(x0 - 99, z_low - 99, middle, z_rim + 99))):
        side = wide.intersection(half)
        swept = shapely.union_all([shapely.affinity.translate(side, -sign * t, -t) for t in steps])
        parts.append(swept.intersection(half))
    shape = shapely.union_all(parts).buffer(1.5).buffer(-3).buffer(1.5)  # lisse les crans du balayage
    shape = shapely.union_all([shape, profile])
    return shape.intersection(sg.box(-1e4, z_low, 1e4, z_rim)).simplify(0.02)


def _foot(skin, flange, z_low: float) -> mo.M:
    """Semelle : appui stable et bonne accroche au plateau."""
    ring = mo.section(skin, z_low + 0.2)
    x0, _, x1, _ = flange.intersection(sg.box(-1e4, z_low, 1e4, z_low + 1)).bounds
    fins = sg.box(x0, -FLANGE_HALF, x1, FLANGE_HALF)
    low, high = mo.bounds(skin)
    reach = 0.30 * (high - low)
    cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
    pad = shapely.affinity.scale(sg.Point(cx, cy).buffer(1, quad_segs=32), reach[0], reach[1])
    outline = shapely.union_all([ring.buffer(4), fins, pad]).buffer(5).buffer(-5)
    return _loft(outline, z_low, z_low + 0.5, -0.5, 0.0) + mo.extrude(outline, z_low + 0.5, z_low + 3.0)


def _screw_holes(profile, flange, z_low: float, z_rim: float) -> list[tuple[float, float]]:
    """Vis M3 réparties le long de chaque bord, tous les 38 mm au plus."""
    line = profile.buffer(SCREW_LINE).boundary.intersection(sg.box(-1e4, z_low + 8.5, 1e4, z_rim - 5.5))
    middle = (profile.bounds[0] + profile.bounds[2]) / 2
    solid_zone = flange.buffer(-4.6)
    holes = []
    for half in (sg.box(-1e4, -1e4, middle, 1e4), sg.box(middle, -1e4, 1e4, 1e4)):
        side = shapely.line_merge(line.intersection(half))
        paths = [g for g in getattr(side, "geoms", [side]) if g.length > 1]
        if not paths:
            continue
        for path in sorted(paths, key=lambda g: -g.length):
            count = int(np.ceil(path.length / 38)) + 1
            for s in np.linspace(0, path.length, count):
                point = path.interpolate(s)
                if solid_zone.distance(point) < 0.6 and all(np.hypot(point.x - x, point.y - z) > 13 for x, z in holes):
                    holes.append((point.x, point.y))
    # Creux entre deux lobes : la grande bride centrale ne doit pas bâiller, on y ajoute des vis.
    room = solid_zone.difference(profile.buffer(SCREW_LINE - 0.2)).intersection(sg.box(-1e4, z_low + 8.5, 1e4, z_rim - 5.5))
    seam = shapely.segmentize(profile.boundary.intersection(sg.box(-1e4, z_low + 8.5, 1e4, z_rim - 5.5)), 2.0)
    seam = np.asarray(shapely.get_coordinates(seam))
    for _ in range(8):
        if room.is_empty or not len(seam) or not holes:
            break
        gap = np.min([np.hypot(*(seam - h).T) for h in holes], axis=0)
        worst = sg.Point(seam[np.argmax(gap)])
        spot = shapely.ops.nearest_points(room, worst)[0]
        if gap.max() < 27 or spot.distance(worst) > 14 or min(np.hypot(spot.x - x, spot.y - z) for x, z in holes) < 13:
            seam = seam[gap < gap.max() - 4]
            if gap.max() < 27:
                break
            continue
        holes.append((spot.x, spot.y))
    return holes


def _thinnest(walls, piece, z_base: float, z_fill: float) -> float:
    """Épaisseur de silicone réellement obtenue (paroi latérale, dessus et noyau), pour contrôle."""
    vertices = np.vstack([mo.to_trimesh(w).vertices for w in walls])
    side = vertices[(vertices[:, 2] > z_base + 0.5) & (vertices[:, 2] < z_fill - 0.5)]
    samples = surface = np.vstack([piece.vertices, piece.triangles_center])
    if len(samples) < 60_000:
        from .loader import surface_samples
        samples = np.vstack([surface, surface_samples(piece, 60_000)[0]])
    return float(cKDTree(samples).query(side, workers=-1)[0].min())
