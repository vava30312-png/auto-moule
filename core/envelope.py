"""Enveloppes lisses et auto-portantes du coffrage, calculées sur champs de distance.

La cavité n'est pas un simple décalage de la pièce, elle garantit par construction :
  * au moins `thickness` de silicone partout ;
  * des coques qui s'écartent selon ±Y sans accrocher (profil monotone en |y|) ;
  * aucun plafond à plus de 45° : impression sans support ET aucune poche d'air à la coulée ;
  * un col ouvert en haut, assez large pour verser.
Les isosurfaces sont interpolées (marching cubes) : pas d'effet d'escalier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
from skimage.morphology import convex_hull_image

from . import meshops as mo
from .loader import surface_samples


@dataclass
class Grid:
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    pitch: float

    @property
    def shape(self):
        return tuple(len(a) for a in self.axes)

    def points(self) -> np.ndarray:
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def row(self, z: float) -> int:
        return int(np.argmin(np.abs(self.axes[2] - z)))


def make_grid(low, high, margin: float, z_base: float, z_low: float, z_high: float) -> Grid:
    half_y = max(abs(low[1]), abs(high[1])) + margin
    extent = max(high[0] - low[0], high[1] - low[1], z_high - z_low) + 2 * margin
    pitch = float(np.clip(extent / 105, 0.45, 3.2))
    n = int(np.ceil(half_y / pitch)) + 2
    x = np.arange(low[0] - margin - 2 * pitch, high[0] + margin + 3 * pitch, pitch)
    y = pitch * np.arange(-n, n + 1)  # y = 0 (plan de joint des coques) tombe sur un nœud
    below = int(np.ceil((z_base - z_low) / pitch)) + 2
    above = int(np.ceil((z_high - z_base) / pitch)) + 2
    return Grid((x, y, z_base + pitch * np.arange(-below, above + 1)), pitch)


def distance_to(points: np.ndarray, grid: Grid, limit: float) -> np.ndarray:
    # Arbre à coupes régulières : même résultat, cinq fois plus vite que l'arbre équilibré sur ces surfaces.
    tree = cKDTree(points, balanced_tree=False, compact_nodes=False, leafsize=32)
    d = tree.query(grid.points(), distance_upper_bound=limit, workers=-1)[0]
    return np.minimum(d, limit).reshape(grid.shape)


def cavity_field(piece: trimesh.Trimesh, grid: Grid, thickness: float, columns, z_base: float, z_fill: float,
                 neck: float) -> np.ndarray:
    """Champ signé (négatif = silicone). `columns` : (x, y, z sommet, rayon) à entourer de silicone."""
    p = grid.pitch
    count = int(np.clip(6 * piece.area / p**2, 30_000, 500_000))
    samples = np.vstack([surface_samples(piece, count)[0], piece.vertices])
    # Fermeture morphologique : bouche les petits jours (anses) et arrondit les creux de l'enveloppe.
    closing = float(np.clip(0.75 * thickness, 3.0, 8.0))
    direct = distance_to(samples, grid, thickness + closing + 4 * p)
    wide = _release(direct - (thickness + closing))
    shell = iso_points(wide, grid)
    inside = distance_to(shell, grid, closing + thickness)
    field = np.where(wide < 0, closing - inside, closing + inside)
    x, y, z = np.meshgrid(*grid.axes, indexing="ij", sparse=True)
    for cx, cy, z_top, radius in columns:
        column = np.maximum(np.hypot(x - cx, y - cy) - radius, z - z_top)
        field = _smooth_min(field, np.broadcast_to(column, field.shape), 0.5 * thickness)
    field = _release(field)

    base, fill = grid.row(z_base), int(np.floor((z_fill - grid.axes[2][0]) / p + 1e-6))
    field = _close_ceilings(field, base, fill, p, neck, minor=min(4.0, neck))
    field = ndimage.gaussian_filter(_release(field), 0.7) - 0.12 * p  # biais : le lissage ne doit jamais amincir
    field[:, :, base + 1:fill] = np.minimum(field, direct - thickness)[:, :, base + 1:fill]  # épaisseur garantie
    return _release(field)


def outer_field(cavity: np.ndarray, grid: Grid, wall: float) -> np.ndarray:
    """Peau extérieure : paroi constante, puis jupe à 45° pour s'imprimer debout sans support."""
    distance = distance_to(iso_points(cavity, grid), grid, wall + 6 * grid.pitch)
    field = np.where(cavity < 0, -distance, distance) - wall
    slices = [None] * grid.shape[2]
    previous = None
    for k in reversed(range(grid.shape[2])):
        flat = signed_2d(field[:, :, k], grid.pitch)
        previous = flat if previous is None else np.minimum(flat, previous + grid.pitch)
        slices[k] = previous
    return ndimage.gaussian_filter(np.stack(slices, axis=2), 0.7)


def mesh_field(field: np.ndarray, grid: Grid, tolerance: float) -> mo.M:
    """Isosurface zéro → solide Manifold."""
    tiny = 1e-3 * grid.pitch
    padded = np.pad(np.where(np.abs(field) < tiny, tiny, field), 1, constant_values=grid.pitch)
    vertices, faces, _, _ = measure.marching_cubes(padded, 0.0, spacing=(grid.pitch,) * 3)
    vertices += [a[0] - grid.pitch for a in grid.axes]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    pieces = mo.to_manifold(mesh).decompose()
    return max(pieces, key=lambda s: s.volume()).simplify(tolerance)


# --- Opérateurs ---------------------------------------------------------------------------

def _release(field: np.ndarray) -> np.ndarray:
    """Chaque demi-cavité devient un relief vu depuis y = 0 : la coque s'écarte sans accrocher."""
    middle = field.shape[1] // 2
    front = np.minimum.accumulate(field[:, middle:][:, ::-1], axis=1)[:, ::-1]
    back = np.minimum.accumulate(field[:, :middle + 1], axis=1)
    joint = np.minimum(front[:, :1], back[:, -1:])
    return np.concatenate([back[:, :-1], joint, front[:, 1:]], axis=1)


def _smooth_min(a, b, k: float):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def iso_points(field: np.ndarray, grid: Grid) -> np.ndarray:
    vertices, faces, _, _ = measure.marching_cubes(np.pad(field, 1, constant_values=grid.pitch), 0.0, spacing=(grid.pitch,) * 3)
    vertices = vertices + [a[0] - grid.pitch for a in grid.axes]
    return np.vstack([vertices, vertices[faces].mean(axis=1)])


def signed_2d(layer: np.ndarray, pitch: float) -> np.ndarray:
    """Distance signée 2D exacte (sous-pixel) au contour zéro d'une coupe."""
    contours = measure.find_contours(np.pad(layer, 1, constant_values=pitch), 0.0)
    if not contours:
        return np.full(layer.shape, 1e3)
    points = []
    for c in contours:
        for t in (0.0, 0.25, 0.5, 0.75):
            points.append(c[:-1] * (1 - t) + c[1:] * t)
    tree = cKDTree(np.vstack(points) - 1)
    nodes = np.stack(np.meshgrid(*map(np.arange, layer.shape), indexing="ij"), axis=-1).reshape(-1, 2)
    distance = tree.query(nodes, workers=-1)[0].reshape(layer.shape) * pitch
    return np.where(layer < 0, -distance, distance)


def _one_footprint(layer: np.ndarray, pitch: float) -> np.ndarray:
    """Réunit les lobes d'une empreinte au sol : le socle doit être d'un seul tenant, donc étanche."""
    if ndimage.label(layer < 0)[1] <= 1:
        return layer
    return np.minimum(layer, signed_2d(np.where(convex_hull_image(layer < 0), -1.0, 1.0), pitch))


def _close_ceilings(field, base: int, fill: int, pitch: float, neck: float, minor: float) -> np.ndarray:
    """De bas en haut, une section ne peut rétrécir que de 1 mm par mm (45°).

    Un dôme secondaire qui se refermerait sous le niveau de coulée piégerait de l'air : on
    prolonge alors sa section en cheminée jusqu'en haut.
    """
    out = field.copy()
    previous = _one_footprint(signed_2d(field[:, :, base], pitch), pitch)
    out[:, :, base] = previous
    for k in range(base + 1, fill + 1):
        envelope = signed_2d(field[:, :, k], pitch)
        current = np.minimum(envelope, previous + pitch)
        labels, count = ndimage.label(previous < 0)
        if count:
            index = np.arange(1, count + 1)
            sizes = ndimage.sum_labels(previous < 0, labels, index)
            depth = -ndimage.minimum(current, labels, index)
            natural = -ndimage.minimum(envelope, labels, index)
            for i in range(count):
                limit = neck if sizes[i] == sizes.max() else minor
                if depth[i] < limit and natural[i] < limit:
                    near = ndimage.binary_dilation(labels == i + 1, iterations=2)
                    current = np.where(near, np.minimum(current, previous), current)
        previous = current
        out[:, :, k] = current
    out[:, :, :base] = out[:, :, base:base + 1]      # logement du socle
    out[:, :, fill + 1:] = previous[:, :, None]      # col vertical
    return out
