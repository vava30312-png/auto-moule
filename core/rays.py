"""Rayons parallèles : premier triangle rencontré depuis chaque point, sans moteur de rendu.

Tous les rayons d'un appel ont la même direction : le problème se ramène à un point dans des triangles projetés,
qu'un index 2D résout. Le même code tourne sur un ordinateur et dans un navigateur.
"""
from __future__ import annotations

import numpy as np
import shapely
import trimesh

from . import meshops as mo


def first_hit(mesh: trimesh.Trimesh, origins: np.ndarray, direction) -> tuple[np.ndarray, np.ndarray]:
    """Pour chaque origine : (indice du premier triangle touché ou -1, distance le long de la direction)."""
    turn = mo.rotation_to_z(np.asarray(direction, float)).T
    points, corners = origins @ turn, (mesh.vertices @ turn)[mesh.faces]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    # Un triangle vu par la tranche, ou plus bas que tous les points, n'arrête aucun rayon.
    useful = np.flatnonzero((np.abs(area) > 1e-12) & (corners[:, :, 2].max(axis=1) > points[:, 2].min()))
    index, distance = np.full(len(points), -1), np.full(len(points), np.inf)
    if not len(useful):
        return index, distance
    low, high = corners[useful, :, :2].min(axis=1), corners[useful, :, :2].max(axis=1)
    tree = shapely.STRtree(shapely.points(points[:, :2]))
    triangle, ray = tree.query(shapely.box(low[:, 0], low[:, 1], high[:, 0], high[:, 1]))
    triangle = useful[triangle]
    p, a, b, c, area = points[ray], a[triangle], b[triangle], c[triangle], area[triangle]
    v = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (p[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / area
    w = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])) / area
    gap = a[:, 2] + v * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2]) - p[:, 2]
    good = np.flatnonzero((v >= 0) & (w >= 0) & (v + w <= 1) & (gap > 0))
    good = good[np.lexsort((triangle[good], gap[good], ray[good]))]
    rays, first = np.unique(ray[good], return_index=True)
    index[rays], distance[rays] = triangle[good[first]], gap[good[first]]
    return index, distance
