"""Moules ouverts : un bac imprimé d'un bloc, avec la pièce répétée en relief sur le fond.

On verse le silicone dans le bac ; retourné, il donne un moule ouvert à plusieurs empreintes (savons,
bougies, médaillons). Aucun collage, aucune vis, aucun joint.
"""
from __future__ import annotations

import numpy as np
import shapely.geometry as sg
import trimesh

from . import meshops as mo
from .analyzer import Analysis, _dominant_normals
from .i18n import Text
from .kit import Kit, KitPart, placement, silicone_stats, spin_to_long_axis
from .params import MoldError, MoldParams
from .silicone_box import _bodies, _flat_contact
from .vents import find_peaks
from .wick import wick_pins

FLOOR = 3.0     # fond : 15 couches de 0,2 mm
WALL = 3.0
RIM = 4.0       # garde au-dessus du niveau de silicone
LEDGE = 0.8     # ressaut qui marque ce niveau
DRAFT = 0.035   # 2° : le bloc de silicone sort sans forcer


def basin(outline: sg.Polygon, z0: float, z_fill: float, floor: float = FLOOR) -> tuple[mo.M, mo.M]:
    """Bac imprimé (fond sous z0) et volume utile jusqu'au ressaut de niveau."""
    grow = lambda z: DRAFT * (z - z0)  # noqa: E731
    top = z_fill + RIM

    def prism(margin: float, low: float, high: float) -> mo.M:
        ends = [mo.extrude(outline.buffer(margin + grow(z)), z, z + 0.01) for z in (low, high - 0.01)]
        return mo.M.batch_hull(ends)

    room = prism(0.0, z0, z_fill)
    shell = prism(WALL, z0, top) + mo.extrude(outline.buffer(WALL), z0 - floor, z0 + 0.01)
    return shell - room - prism(LEDGE, z_fill, top + 0.02), room


def build_tray(mesh: trimesh.Trimesh, analysis: Analysis, params: MoldParams) -> Kit:
    thickness = params.silicone_thickness_mm
    rotation = _pose(mesh)
    rotation = spin_to_long_axis(mesh.vertices @ rotation.T) @ rotation
    turned = mesh.vertices @ (rotation.T * params.scale)
    low, high = turned.min(axis=0), turned.max(axis=0)
    size = high - low
    centre = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    spots, capacity = _layout(size[:2], thickness, params.copies, params.bed_mm)
    matrix = placement(rotation, params.scale, [*spots[0], 0.0] - centre)
    piece = mesh.copy()
    piece.apply_transform(matrix)
    solid = mo.to_manifold(piece)
    bodies = _bodies(solid)
    if any(mo.bounds(b)[0][2] > 0.1 for b in bodies):
        raise MoldError(Text("err.tray_flat"))  # un volume flotterait au-dessus du fond

    z_fill = float(size[2]) + thickness
    pins, missing = wick_pins(bodies, z_fill, params.wick_mm) if params.candle else ([], 0)
    single = mo.union([solid, *pins])
    # Racine noyée dans le fond : pièce et bac ne font qu'un seul volume.
    root = mo.extrude(mo.section(solid, 0.05).buffer(-0.05), -1.0, 0.06)
    masters = mo.union([(single + root).translate([x - spots[0][0], y - spots[0][1], 0]) for x, y in spots])
    reach = np.array(spots)
    x0, y0 = reach.min(axis=0) - size[:2] / 2 - thickness
    x1, y1 = reach.max(axis=0) + size[:2] / 2 + thickness
    outline = mo.rounded_rect(x0, y0, x1, y1, min(6.0, thickness))
    box, room = basin(outline, 0.0, z_fill)
    tray = box + masters
    silicone = room - masters

    warnings = []
    if len(spots) > capacity > 0:
        warnings.append(Text("warn.copies", n=len(spots), bed=params.bed_mm, max=capacity))
    ceilings = sum(p.kind == "ceiling" for p in find_peaks(piece, [0, 0, 1]))
    if ceilings:
        warnings.append(Text("warn.ceilings", n=ceilings))
    back, shadow = mo.section(solid, 0.05), mo.cross_to_shapely(solid.project())
    if shadow.area > 1.15 * back.area:
        warnings.append(Text("warn.stretch"))
    if missing:
        warnings.append(Text("warn.wick"))
    count, volume = len(spots), solid.volume() / 1000
    return Kit(
        mode="tray",
        parts=[KitPart("bac", tray, (0, 0, 0))],
        piece=piece,
        to_assembly=matrix,
        warnings=warnings,
        voids=silicone,
        extras=[("silicone", silicone.rotate([180, 0, 0]).translate([x1 - x0 + 30.0, 0, z_fill - FLOOR]), (0, 0, 0))],  # retourné, prêt à couler
        stats={
            **silicone_stats(silicone.volume(), params),
            "part_volume_cm3": volume,
            "cast_volume_cm3": count * volume,
            "copies": count,
            "min_silicone_mm": thickness,
            "outer_mm": [float(v) for v in np.subtract(*reversed(mo.bounds(tray)))],
            "wicks": count * len(pins),
        },
        guides={"spots": spots, "z_fill": z_fill, "cut_y": float(spots[0][1])},
    ).finalize()


def _pose(mesh: trimesh.Trimesh) -> np.ndarray:
    """Pose la pièce sur sa face plane la plus large : ce sera le dos, ouvert, du moule."""
    options = [np.array([0, 0, 1.0]), *(-n for n in _dominant_normals(mesh, 8)), *np.vstack([np.eye(3), -np.eye(3)])]
    solid, extent, several = mo.to_manifold(mesh), mesh.extents.max(), mesh.body_count > 1
    best = None
    for up in options:
        rotation = mo.rotation_to_z(up)
        points = mesh.vertices @ rotation.T
        if not _flat_contact(mesh, points, extent, several):
            continue
        turned = solid.transform(np.hstack([rotation, np.zeros((3, 1))]))
        back = mo.section(turned, mo.bounds(turned)[0][2] + 1e-3 * extent).area
        # Un dos aussi large que l'ombre de la pièce : rien ne retient le démoulage. À égalité, la pose la plus basse.
        cost = -back / mo.cross_to_shapely(turned.project()).area + 0.3 * np.ptp(points[:, 2]) / extent
        if best is None or cost < best[0] - 1e-6:
            best = (cost, rotation)
    if best is None:
        raise MoldError(Text("err.tray_flat"))
    return best[1]


def _layout(size, gap: float, count: int, bed: float) -> tuple[list[tuple[float, float]], int]:
    """Grille la plus compacte qui tient sur le plateau : (centres, nombre maximal d'empreintes)."""
    edge = gap + WALL + DRAFT * 60
    fits = [int(max(0, (bed - 2 * edge + gap) // (s + gap))) for s in size]
    choices = []
    for columns in range(1, count + 1):
        rows = -(-count // columns)
        sides = (columns * (size[0] + gap), rows * (size[1] + gap))
        choices.append((columns > fits[0] or rows > fits[1], columns * rows - count, max(sides), columns))
    columns = min(choices)[3]
    spots = [((i % columns) * float(size[0] + gap), -(i // columns) * float(size[1] + gap)) for i in range(count)]
    middle = (np.min(spots, axis=0) + np.max(spots, axis=0)) / 2
    return [(float(x - middle[0]), float(y - middle[1])) for x, y in spots], fits[0] * fits[1]
