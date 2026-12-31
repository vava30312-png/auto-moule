"""Bougies : tige qui réserve le passage de la mèche à travers le silicone."""
from __future__ import annotations

import numpy as np
import shapely
import shapely.ops

from . import meshops as mo


def wick_pins(bodies: list[mo.M], z_exit: float, diameter: float, mouths=None) -> tuple[list[mo.M], int]:
    """Une tige verticale par volume, du sommet de la pièce jusqu'au-dessus du silicone.

    La mèche doit traverser toute la bougie en ligne droite : on cherche une verticale entièrement dans la
    matière, au plus près du centre de l'orifice de coulée. Renvoie (tiges, volumes sans verticale possible).
    """
    pins, missing, radius = [], 0, diameter / 2
    for body in bodies:
        low, high = mo.bounds(body)
        height = high[2] - low[2]
        levels = np.linspace(low[2] + min(0.3, 0.02 * height), high[2] - max(0.08 * height, 1.0), 24)
        inside = [mo.section(body, z).buffer(-radius - 0.8) for z in levels]
        region = shapely.intersection_all(inside if mouths is None else [*inside, mouths])
        if region.is_empty:
            missing += 1
            continue
        x, y = shapely.ops.nearest_points(region, inside[0].centroid)[0].coords[0]
        core = mo.cylinder(x, y, low[2] - 1, high[2] + 1, 0.2) ^ body
        top = mo.bounds(core)[1][2]
        pins.append(mo.cylinder(x, y, top - 1.0, z_exit + 2.0, radius + 0.15, radius))
    return pins, missing
