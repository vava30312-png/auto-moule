"""Moule silicone en deux parties, sans découpe : deux bacs imprimés, une demi-pièce en relief dans chacun.

Chaque bac donne une moitié de moule, clés de centrage, cheminée et évents compris. Deux plaques imprimées
serrent ensuite les moitiés l'une sur l'autre pour la coulée finale.
"""
from __future__ import annotations

import numpy as np
import shapely
import shapely.affinity
import trimesh

from . import meshops as mo
from .analyzer import Analysis
from .i18n import Text
from .kit import Kit, KitPart, placement, silicone_stats, spin_to_long_axis
from .params import MoldError, MoldParams
from .rigid_mold import _keys, _place_keys
from .tray import DRAFT, FLOOR, RIM, basin
from .vents import plan_venting

KEY_SLACK = 0.15
PLATE = 4.0


def build_duo(mesh: trimesh.Trimesh, analysis: Analysis, params: MoldParams) -> Kit:
    thickness = params.silicone_thickness_mm
    rotation = mo.rotation_to_z(analysis.direction)
    rotation = spin_to_long_axis(mesh.vertices @ rotation.T) @ rotation
    matrix = placement(rotation, params.scale)
    piece = mesh.copy()
    piece.apply_transform(matrix)
    joint = analysis.parting * params.scale
    vertices = piece.vertices.copy()
    vertices[np.abs(vertices[:, 2] - joint) < 2e-3, 2] = joint  # face plane sur le joint : exactement dessus
    piece.vertices = vertices
    solid = mo.to_manifold(piece)
    low, high = piece.bounds
    joint = float(np.clip(joint, low[2], high[2]))
    bottom, top = low[2] - thickness, high[2] + thickness

    venting = plan_venting(piece, solid, top)
    size = float(np.clip(0.055 * np.sqrt(np.prod(high[:2] - low[:2])) + 1.2, 3.0, 6.0))
    rect, spots, _ = _place_keys(solid, venting, joint, low, high, thickness, size, KEY_SLACK)
    height = min(0.8 * size, 0.55 * thickness)
    male, female = _keys(spots, joint, size, height, KEY_SLACK)

    # Colonnes dans le bac du haut : elles réservent la cheminée et les évents, un peu plus fines en haut.
    end = top + RIM
    columns = [mo.cylinder(s.x, s.y, s.z0, end, s.radius + 0.01 * (end - s.z0), s.radius) for s in venting.sprues]
    columns += [mo.cylinder(v.x, v.y, v.z0, end, 1.2 + 0.015 * (end - v.z0), 1.2) for v in venting.vents]
    relief = mo.union([solid, *columns])

    mirror = lambda s: s.rotate([180, 0, 0])  # noqa: E731
    flipped = mo.polygons(shapely.affinity.scale(rect, 1, -1, origin=(0, 0)))[0]
    keys = male.trim_by_plane([0, 0, 1], joint) - solid
    half_top, cores_top = _cores(basin(rect, joint, top)[1] - relief - female, joint)
    half_low, cores_low = _cores(mirror(basin(flipped, -joint, -bottom)[1]) - solid, joint)
    # L'intérieur d'une tasse posée sur le joint serait enfermé contre le fond de son bac : il se coule avec l'autre moitié.
    half_top, half_low = mo.union([half_top, cores_low]), mo.union([half_low, cores_top, keys])

    deep_top = max(FLOOR, _reach(cores_low) + 2.4)
    deep_low = max(height, _reach(cores_top)) + 2.4
    above = mo.union([relief, female, cores_top]).trim_by_plane([0, 0, 1], joint - 0.8)
    below = mo.union([solid, cores_low]).trim_by_plane([0, 0, -1], -joint - 0.8)
    tool_top = _attached((basin(rect, joint, top, deep_top)[0] + above) - cores_low)
    tool_low = _attached((basin(flipped, -joint, -bottom, deep_low)[0] + mirror(below)) - mirror(mo.union([keys, cores_top])))

    cover = rect.buffer(DRAFT * max(top - joint, joint - bottom) + 1.0)
    holes = [mo.cylinder(s.x, s.y, top - 1, top + PLATE + 1, s.radius + 0.6, s.radius + 4.0) for s in venting.sprues]
    holes += [mo.cylinder(v.x, v.y, top - 1, top + PLATE + 1, 2.2) for v in venting.vents]
    plates = mo.extrude(cover, top, top + PLATE) - mo.union(holes), mo.extrude(cover, bottom - PLATE, bottom)

    silicone = half_top + half_low
    cast = mo.union([solid, *columns]).trim_by_plane([0, 0, -1], -top)
    width, spread = float(np.ptp(cover.bounds[::2])) + 24.0, float(max(high - low)) + thickness
    ground = bottom - PLATE - 0.35 * spread  # les bacs sont montrés posés à côté du moule
    warnings = []
    if venting.trapped:
        warnings.append(Text("warn.trapped", n=venting.trapped))
    if analysis.blocked_fraction > 0.05:
        warnings.append(Text("warn.stretch"))
    place = {"top": [width, 0, ground - joint + deep_top], "low": [-width, 0, ground + joint + deep_low]}
    return Kit(
        mode="duo",
        parts=[
            KitPart("outil_haut", tool_top.translate(place["top"]), (0, 0, 0)),
            KitPart("outil_bas", tool_low.translate(place["low"]), (0, 0, 0)),
            KitPart("plaque_haut", plates[0], (0, 0, 0.8 * spread)),
            KitPart("plaque_bas", plates[1], (0, 0, -0.55 * spread)),
        ],
        piece=piece,
        to_assembly=matrix,
        warnings=warnings,
        voids=silicone,
        extras=[("silicone_haut", half_top, (0, 0, 0.55 * spread)), ("silicone_bas", half_low, (0, 0, -0.35 * spread))],
        stats={
            **silicone_stats(half_top.volume() + half_low.volume(), params),
            "part_volume_cm3": solid.volume() / 1000,
            "cast_volume_cm3": cast.volume() / 1000,
            "vents": len(venting.vents),
            "sprues": len(venting.sprues),
            "min_silicone_mm": thickness,
            "outer_mm": [*(float(v) for v in np.subtract(cover.bounds[2:], cover.bounds[:2])), float(top - bottom + 2 * PLATE)],
        },
        guides={"joint": joint, "keys": [list(map(float, s)) for s in spots], "place": place, "cut_y": float(venting.sprues[0].y),
                "halves": (half_top, half_low), "cast": cast},
    ).finalize()


def _cores(half: mo.M, joint: float) -> tuple[mo.M, mo.M]:
    """Sépare le corps principal d'une moitié des îlots de silicone qui ne la touchent pas mais posent sur le joint."""
    pieces = sorted(half.decompose(), key=lambda p: -p.volume())
    islands = [p for p in pieces[1:] if p.volume() > 1.0 and min(abs(b[2] - joint) for b in mo.bounds(p)) < 1e-2]
    return pieces[0], mo.union(islands)


def _reach(cores: mo.M) -> float:
    return 0.0 if cores.is_empty() else float(np.subtract(*reversed(mo.bounds(cores)))[2])


def _attached(solid: mo.M) -> mo.M:
    """Tout doit tenir au fond du bac : un volume entier d'un seul côté du joint flotterait."""
    pieces = sorted(solid.decompose(), key=lambda p: -p.volume())
    if sum(p.volume() for p in pieces[1:]) > 1.0:
        raise MoldError(Text("err.duo_joint"))
    return pieces[0]
