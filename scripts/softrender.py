"""Rendu logiciel par lancer de rayons (Embree) : aucun GPU requis, images reproductibles."""
from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image, ImageFilter
from trimesh.ray.ray_pyembree import RayMeshIntersector

BACKGROUND = (246, 247, 248)


def look(azimuth: float, elevation: float) -> np.ndarray:
    """Base caméra (droite, haut, vers l'observateur)."""
    a, e = np.radians([azimuth, elevation])
    back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.stack([right, np.cross(back, right), back])


def render(items, azimuth=-55.0, elevation=28.0, size=(900, 700), center=None, span=None, occlusion=8) -> Image.Image:
    """`items` : liste de (maillage, couleur RVB 0-255). `span` : hauteur visible en mm (zoom)."""
    scale = 2 if occlusion else 1
    width, height = size[0] * scale, size[1] * scale
    mesh = trimesh.util.concatenate([trimesh.Trimesh(m.vertices, m.faces, process=False) for m, _ in items])
    colors = np.concatenate([np.tile(np.asarray(c, float), (len(m.faces), 1)) for m, c in items])
    basis = look(azimuth, elevation)
    local = mesh.vertices @ basis.T
    middle = (local.min(0) + local.max(0)) / 2 if center is None else np.asarray(center, float) @ basis.T
    if span is None:
        extent = np.ptp(local, axis=0)
        span = 1.08 * max(extent[1], extent[0] * height / width)
    pixel = span / height
    u = middle[0] + (np.arange(width) - width / 2 + 0.5) * pixel
    v = middle[1] - (np.arange(height) - height / 2 + 0.5) * pixel
    far = local[:, 2].max() + 10
    uu, vv = np.meshgrid(u, v)
    origins = np.column_stack([uu.ravel(), vv.ravel(), np.full(uu.size, far)]) @ basis
    direction = -basis[2]
    ray = RayMeshIntersector(mesh)
    hit = ray.intersects_first(origins, np.tile(direction, (len(origins), 1)))
    seen = hit >= 0
    normals = np.zeros((len(hit), 3))
    normals[seen] = mesh.face_normals[hit[seen]]
    normals[(normals @ basis[2]) < 0] *= -1
    depth = np.full(len(hit), 1e6)
    face = mesh.triangles[hit[seen], 0]
    n = mesh.face_normals[hit[seen]]
    denominator = n @ direction
    denominator[np.abs(denominator) < 1e-9] = 1e-9
    depth[seen] = ((face - origins[seen]) * n).sum(1) / denominator

    key = np.array([0.35, 0.5, 0.8]) @ basis
    fill = np.array([-0.8, 0.2, 0.4]) @ basis
    key, fill = key / np.linalg.norm(key), fill / np.linalg.norm(fill)
    shade = 0.42 + 0.50 * np.clip(normals @ key, 0, 1) + 0.16 * np.clip(normals @ fill, 0, 1)
    if occlusion:
        grid = np.arange(len(hit)).reshape(height, width)[::2, ::2].ravel()
        spots = grid[seen[grid]]
        points = origins[spots] + depth[spots, None] * direction + normals[spots] * 1e-3 * span
        rng = np.random.default_rng(0)
        lit = np.zeros(len(spots))
        for _ in range(occlusion):
            d = normals[spots] + _unit(rng, len(spots))
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            lit += ray.intersects_first(points, d) < 0
        small = np.ones(height * width // 4)
        small[seen[grid]] = lit / occlusion
        image = Image.fromarray((small.reshape(height // 2, width // 2) * 255).astype(np.uint8))
        ao = np.asarray(image.filter(ImageFilter.GaussianBlur(3)).resize((width, height), Image.BILINEAR), float) / 255
        shade *= 0.45 + 0.55 * ao.ravel()
    rgb = np.tile(np.asarray(BACKGROUND, float), (len(hit), 1))
    rgb[seen] = np.clip(colors[hit[seen]] * shade[seen, None], 0, 255)
    d2, n2 = depth.reshape(height, width), normals.reshape(height, width, 3)
    edge = np.zeros((height, width), bool)
    for axis in (0, 1):
        jump = np.abs(np.diff(d2, axis=axis)) > 6 * pixel + 0.004 * span
        crease = (np.take(n2, range(1, n2.shape[axis]), axis) * np.take(n2, range(n2.shape[axis] - 1), axis)).sum(-1) < 0.86
        solid = seen.reshape(height, width)
        crease &= np.take(solid, range(1, n2.shape[axis]), axis) & np.take(solid, range(n2.shape[axis] - 1), axis)
        where = jump | crease
        edge[:-1, :] |= where if axis == 0 else False
        if axis == 1:
            edge[:, :-1] |= where
    rgb = rgb.reshape(height, width, 3)
    rgb[edge] *= 0.42
    return Image.fromarray(rgb.astype(np.uint8)).resize(size, Image.LANCZOS)


def _unit(rng, count: int) -> np.ndarray:
    v = rng.normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)
