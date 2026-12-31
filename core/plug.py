"""Noyau suspendu : occupe le creux d'un masque ou d'un casque à la place du silicone.

Le noyau est un relief vu de dessus, il ressort donc toujours par le haut. Il pend à deux traverses posées sur
le bord des coques, et s'imprime retourné, traverses sur le plateau, sans support : son creux monte à 45°.
"""
from __future__ import annotations

import numpy as np
import shapely
import shapely.geometry as sg
import trimesh
from scipy import ndimage

from . import meshops as mo
from .envelope import Grid, distance_to, iso_points, mesh_field, signed_2d
from .loader import surface_samples

WALL = 3.0
BAR, BAR_WIDTH = 6.0, 16.0
MIN_CM3, MIN_SHARE = 30.0, 0.10  # en dessous, une pièce de plus à imprimer ne vaut pas le silicone gagné


def hollow_core(piece: trimesh.Trimesh, cavity: mo.M, field: np.ndarray, grid: Grid, thickness: float, z_base: float, z_fill: float,
                z_rim: float, clearance: float) -> tuple[mo.M, mo.M] | None:
    """Renvoie (noyau imprimable, volume qu'il occupe), ou None si le creux est trop petit."""
    count = int(np.clip(6 * piece.area / grid.pitch**2, 30_000, 500_000))
    samples = np.vstack([surface_samples(piece, count)[0], piece.vertices])
    gap = thickness + 0.25 * grid.pitch
    blocked = np.maximum(gap - distance_to(samples, grid, thickness + 4 * grid.pitch), field + thickness)
    blocked = np.maximum(blocked, (z_base + thickness - grid.axes[2])[None, None, :])
    block = np.maximum.accumulate(blocked[:, :, ::-1], axis=2)[:, :, ::-1]  # rien au-dessus : le noyau sort vers le haut
    # Un creux du dessous du noyau ferait cloche : l'arrondir limite les bulles sans jamais amincir le silicone.
    block = np.maximum(block, ndimage.gaussian_filter(block, 1.0))
    top = grid.row(z_fill)
    labels, found = ndimage.label(block[:, :, top] < 0)
    if not found:
        return None
    depth = np.clip(-block, 0, None).sum(axis=2)
    keep = 1 + int(np.argmax(ndimage.sum_labels(depth, labels, np.arange(1, found + 1))))
    others = (labels != keep) & (labels > 0)
    block = np.where(others[:, :, None], np.maximum(block, grid.pitch), block)
    if not (block < 0).any():
        return None
    solid = mesh_field(block, grid, 0.03 * grid.pitch).trim_by_plane([0, 0, -1], -z_rim)
    sunk = solid.trim_by_plane([0, 0, -1], -z_fill).volume()
    if sunk < 1000 * MIN_CM3 or sunk < MIN_SHARE * cavity.trim_by_plane([0, 0, -1], -z_fill).volume():
        return None

    void = _lighten(block, grid, z_rim)
    bucket = solid - void if void else solid
    bucket += mo.extrude(mo.section(bucket, z_rim - 0.1), z_rim - 0.1, z_rim + BAR)

    mouth = mo.section(cavity, z_fill - 0.01)
    hole = mo.section(solid, z_fill)
    centre = hole.representative_point() if not hole.contains(hole.centroid) else hole.centroid
    reach = 1e3
    cross = shapely.union_all([sg.box(-reach, centre.y - BAR_WIDTH / 2, reach, centre.y + BAR_WIDTH / 2),
                               sg.box(centre.x - BAR_WIDTH / 2, -reach, centre.x + BAR_WIDTH / 2, reach)])
    rest = mouth.buffer(12.0)
    bars = cross.intersection(rest)
    seat = cross.intersection(mouth.buffer(0.8 - clearance).difference(mouth.buffer(-3.0)))  # talons calés dans le col
    core = mo.union([bucket, mo.extrude(bars, z_rim, z_rim + BAR), mo.extrude(seat, z_fill + 0.6, z_rim + 0.1)])
    # Les traverses restent ouvertes au-dessus du creux : on y verse le sable qui l'empêche de flotter.
    pieces = sorted(core.decompose(), key=lambda p: -p.volume())
    if sum(p.volume() for p in pieces[1:]) > 20.0:
        return None
    return pieces[0], solid


def _lighten(block: np.ndarray, grid: Grid, z_rim: float) -> mo.M | None:
    """Creux du noyau, ouvert en haut. Retourné sur le plateau, son plafond monte en pointe : aucun support."""
    surface = iso_points(block, grid)
    surface = surface[surface[:, 2] < grid.axes[2][-1] - grid.pitch]
    distance = distance_to(surface, grid, WALL + 4 * grid.pitch)
    wall = WALL - np.where(block < 0, distance, -distance)
    wall = np.maximum.accumulate(wall[:, :, ::-1], axis=2)[:, :, ::-1]
    mouth = wall[:, :, grid.row(z_rim)]
    if not (mouth < 0).any():
        return None
    inward = -signed_2d(mouth, grid.pitch)
    height = np.where(mouth < 0, grid.axes[2][np.argmax(wall < 0, axis=2)], np.nan)
    tent = (inward.max() - inward) / 0.85      # 40° : marge sous les 45° imprimables
    flat = np.hypot(*np.gradient(height, grid.pitch)) < 1.2
    if not flat.any():
        return None
    apex = float((height - tent)[flat].max())  # la pointe couvre toutes les zones trop plates du fond
    void = np.maximum(wall, 0.7 * ((apex + tent)[:, :, None] - grid.axes[2][None, None, :]))
    if not (void < 0).any():
        return None
    hollow = mesh_field(void, grid, 0.03 * grid.pitch)
    return hollow if hollow.volume() > 20_000 else None
