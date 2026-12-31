"""Génère les pièces d'exemple et les pièces de torture (déterministe).

    python samples/generate_samples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from core import meshops as mo  # noqa: E402

M = mo.M
CORE = ("figurine", "sphere", "puck_relief", "cone_offset", "cup_with_handle", "internal_pocket")
TORTURE = ("thin_wall", "noisy_soup", "organic_blob", "tiny_twist", "torus_knot")
COSPLAY = ("cosplay_mask", "demon_horn")


def figurine() -> trimesh.Trimesh:
    """Ourson assis, modelé par fusion lisse de volumes simples ; assise plane."""
    from skimage import measure

    pitch, lo, hi = 0.7, np.array([-30, -27, -4.0]), np.array([30, 34, 74.0])
    grid = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i], pitch) for i in range(3)], indexing="ij"), axis=-1)

    def ball(centre, radii):
        r = np.asarray(radii, float)
        q = np.linalg.norm((grid - centre) / r, axis=-1)
        return (q - 1) * r.min()

    def limb(a, b, ra, rb):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.clip(((grid - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(grid - a - t[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * t)

    def blend(a, b, k):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b + (a - b) * h - k * h * (1 - h)

    body = blend(ball((0, 0, 19), (18, 16, 20)), ball((0, 1, 49), (15.5, 14.5, 14)), 5)
    for s in (1, -1):
        body = blend(body, limb((s * 11, 2, 7), (s * 15, 20, 7), 8, 7), 4)          # jambe
        body = blend(body, limb((s * 15, 21, 8), (s * 15.5, 23, 13), 6.5, 5.5), 2.5)  # pied
        body = blend(body, limb((s * 13, 3, 31), (s * 13, 14, 18), 6, 5), 3)        # bras
        ear = np.maximum(ball((s * 11.5, 0, 61), (6, 4.5, 6)), -ball((s * 11.8, 5.2, 61.3), (3.4, 2.6, 3.4)))
        body = blend(body, ear, 1.5)
    body = blend(body, ball((0, 14, 45.5), (6.8, 5.5, 5.2)), 2.5)                    # museau
    body = blend(body, ball((0, 19.2, 47.6), (2.4, 1.7, 1.7)), 0.8)                  # truffe
    for s in (1, -1):
        body = np.maximum(body, -ball((s * 6, 15.2, 52.5), (1.7, 1.7, 1.9)))         # yeux creusés
    body = blend(body, ball((0, -16, 9), (5, 4.5, 5)), 2)                            # queue
    v, f, _, _ = measure.marching_cubes(body, 0.0, spacing=(pitch,) * 3)
    mesh = trimesh.Trimesh(v + lo, f, process=False)
    mesh.invert() if mesh.volume < 0 else None
    solid = mo.to_manifold(mesh).trim_by_plane([0, 0, 1], 0.0).simplify(0.015)
    return mo.to_trimesh(max(solid.decompose(), key=lambda s: s.volume()).rotate([0, 0, 180]))


def sphere() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=5, radius=30)


def puck_relief() -> trimesh.Trimesh:
    """Savon / médaillon : palet dépouillé à fleur en relief."""
    n_r, n_t = 90, 360
    r = np.linspace(0, 1, n_r)[1:]
    t = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    rr, tt = np.meshgrid(r, t, indexing="ij")

    def smooth(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    petal = 0.62 + 0.16 * np.cos(8 * tt)
    flower = smooth((petal - rr) / 0.20) * smooth((rr - 0.14) / 0.22) * (0.8 + 0.2 * np.cos(8 * tt))
    border = smooth((rr - 0.84) / 0.05) * smooth((0.965 - rr) / 0.04)
    heart = 1.1 * np.exp(-((rr / 0.10) ** 2))
    height = 14 + 3.4 * flower + 2.2 * border + 2.6 * heart
    edge = smooth((1.0 - rr) / 0.03)
    height = 12.2 + (height - 12.2) * edge
    top = np.column_stack([(35 * rr * np.cos(tt)).ravel(), (35 * rr * np.sin(tt)).ravel(), height.ravel()])
    ring = np.column_stack([37 * np.cos(t), 37 * np.sin(t), np.zeros(n_t)])
    vertices = np.vstack([top, ring, [[0, 0, 14 + 2.6 * 1.1], [0, 0, 0]]])
    faces = []
    base, apex, bottom = len(top), len(vertices) - 2, len(vertices) - 1
    idx = np.arange(n_t)
    nxt = (idx + 1) % n_t
    for k in range(n_r - 2):
        a, b = k * n_t, (k + 1) * n_t
        faces += [np.column_stack([a + idx, b + idx, b + nxt]), np.column_stack([a + idx, b + nxt, a + nxt])]
    last = (n_r - 2) * n_t
    faces += [np.column_stack([last + idx, base + idx, base + nxt]), np.column_stack([last + idx, base + nxt, last + nxt])]
    faces += [np.column_stack([np.full(n_t, apex), idx, nxt]), np.column_stack([np.full(n_t, bottom), base + nxt, base + idx])]
    return trimesh.Trimesh(vertices, np.vstack(faces), process=False)


def cone_offset() -> trimesh.Trimesh:
    """Cône oblique : sommet décalé, dépouille asymétrique."""
    base = trimesh.creation.cone(radius=26, height=48, sections=160)
    offset = np.clip(base.vertices[:, 2] / 48, 0, 1)
    base.vertices[:, 0] += 14 * offset
    return base


def cup_with_handle() -> trimesh.Trimesh:
    body = M.revolve(mo.to_cross(_cup_profile()), 160)
    angles = np.linspace(-0.62 * np.pi, 0.62 * np.pi, 48)
    path = np.column_stack([29 + 17 * np.cos(angles), np.zeros(48), 33 + 17 * np.sin(angles)])
    handle = _tube(path, 4.2, 5.4)
    hollow = M.revolve(mo.to_cross(_cup_hollow()), 160)
    return mo.to_trimesh((body + handle) - hollow)


def _cup_profile():
    import shapely.geometry as sg

    return sg.Polygon([(0, 0), (22, 0), (24, 1.6), (29.5, 60), (29, 62), (27, 62), (0, 62)])


def _cup_hollow():
    import shapely.geometry as sg

    curve = [(20.6 + 1.5 * np.sin(a), 6.5 - 1.5 * np.cos(a)) for a in np.linspace(0, np.pi / 2, 8)]
    return sg.Polygon([(0, 5)] + curve + [(26, 63), (0, 63)])


def _tube(path: np.ndarray, rx: float, ry: float, sections: int = 40) -> M:
    """Tube elliptique le long d'un chemin plan (y = 0)."""
    t = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.column_stack([-tangent[:, 2], np.zeros(len(path)), tangent[:, 0]])
    rings = path[:, None] + rx * np.cos(t)[None, :, None] * normal[:, None] + ry * np.sin(t)[None, :, None] * np.array([0, 1, 0])
    return M.hull_points(rings[:2].reshape(-1, 3)) + mo.union(
        [M.hull_points(rings[i:i + 2].reshape(-1, 3)) for i in range(1, len(path) - 1)]
    )


def internal_pocket() -> trimesh.Trimesh:
    """Boîtier à poche borgne et trois bossages de hauteurs différentes : pièges à air."""
    body = mo.extrude(mo.rounded_rect(-32, -22, 32, 22, 6), 0, 22)
    pocket = mo.extrude(mo.rounded_rect(-26, -16, 6, 16, 4), 8, 30)
    boss = mo.cylinder(19, 9, 21, 32, 7, 5.5)
    dome = M.sphere(8, 96).translate([19, -10, 21])
    pin = mo.cylinder(-10, 0, 7, 19, 5, 4)
    return mo.to_trimesh((body - pocket) + boss + dome + pin)


def thin_wall() -> trimesh.Trimesh:
    """Coupelle ondulée à parois de 1,2 mm."""
    n, k = 240, 40
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s = np.linspace(0, 1, k)

    def skin(offset, floor):
        radius = 14 + 24 * s**0.8 + offset
        wave = 1 + 0.09 * np.cos(7 * t)[None] * s[:, None] ** 1.5
        rad = radius[:, None] * wave
        z = np.repeat((floor + (34 - floor) * s)[:, None], n, axis=1)
        return np.stack([rad * np.cos(t), rad * np.sin(t), z], axis=-1).reshape(-1, 3)

    outer, inner = skin(0.6, 0.0), skin(-0.6, 1.4)
    vertices = np.vstack([outer, inner, [[0, 0, 0], [0, 0, 1.4]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces, m = [], n * k
    for a in range(k - 1):
        lo, hi = a * n, (a + 1) * n
        faces += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
        faces += [np.column_stack([m + lo + i, m + hi + j, m + lo + j]), np.column_stack([m + lo + i, m + hi + i, m + hi + j])]
    rim = (k - 1) * n
    faces += [np.column_stack([rim + i, rim + j, m + rim + j]), np.column_stack([rim + i, m + rim + j, m + rim + i])]
    faces += [np.column_stack([np.full(n, 2 * m), j, i]), np.column_stack([np.full(n, 2 * m + 1), m + i, m + j])]
    return trimesh.Trimesh(vertices, np.vstack(faces), process=False)


def noisy_soup() -> trimesh.Trimesh:
    """Scan abîmé : bruit, triangles retournés, trous, éclats flottants, sommets non soudés."""
    rng = np.random.default_rng(3)
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    x, y, z = mesh.vertices.T
    mesh.vertices *= (22 * (1 + 0.18 * np.sin(2.3 * x + 1) * np.cos(1.9 * y) + 0.12 * np.sin(3 * z)))[:, None]
    mesh.vertices *= [1.25, 0.9, 1.05]
    mesh.vertices += rng.normal(0, 0.06, mesh.vertices.shape)
    keep = np.ones(len(mesh.faces), bool)
    for centre in ([1, 0.2, 0.3], [-0.5, 0.8, -0.3], [0.1, -0.2, 1]):
        axis = np.array(centre) / np.linalg.norm(centre)
        directions = mesh.triangles_center / np.linalg.norm(mesh.triangles_center, axis=1, keepdims=True)
        keep &= directions @ axis < 0.996
    mesh.update_faces(keep)
    flip = rng.random(len(mesh.faces)) < 0.3
    faces = mesh.faces.copy()
    faces[flip] = faces[flip][:, ::-1]
    mesh = trimesh.Trimesh(mesh.vertices, faces, process=False)
    crumbs = [trimesh.creation.icosphere(subdivisions=1, radius=0.25).apply_translation(p) for p in ([40, 0, 0], [0, 33, 9])]
    soup = trimesh.util.concatenate([mesh, *crumbs])
    return trimesh.Trimesh(soup.triangles.reshape(-1, 3), np.arange(3 * len(soup.faces)).reshape(-1, 3), process=False)


def organic_blob() -> trimesh.Trimesh:
    """Forme organique très asymétrique (métaballes : corps, cou, tête, queue)."""
    from skimage import measure

    balls = [((0, 0, 14), 17), ((9, 3, 32), 11), ((17, 5, 47), 10.5), ((-17, -5, 10), 10), ((-29, -11, 17), 6.5),
             ((-35, -13, 29), 5), ((25, 7, 48), 6), ((3, 14, 8), 8), ((8, -14, 9), 8.5)]
    pitch, lo, hi = 0.9, np.array([-52, -34, -12.0]), np.array([46, 36, 70.0])
    axes = [np.arange(lo[i], hi[i], pitch) for i in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    value = sum(np.exp(-1.9 * (((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / r**2 - 1)) for c, r in balls)
    v, f, _, _ = measure.marching_cubes(-np.log(value + 1e-9), 0.0, spacing=(pitch,) * 3)
    mesh = trimesh.Trimesh(v + lo, f, process=False)
    mesh.invert() if mesh.volume < 0 else None
    solid = mo.to_manifold(mesh).trim_by_plane([0, 0, 1], 0.0).simplify(0.01)
    return mo.to_trimesh(max(solid.decompose(), key=lambda s: s.volume()))


def tiny_twist() -> trimesh.Trimesh:
    """Pendentif torsadé de 12 mm : à la limite basse des clés et des buses."""
    import shapely.geometry as sg

    return mo.to_trimesh(M.extrude(mo.to_cross(sg.box(-3, -3, 3, 3).buffer(0.8)), 12, 40, 120, (0.6, 0.6)))


def torus_knot() -> trimesh.Trimesh:
    """Nœud de trèfle : occlusions dans toutes les directions, silhouette percée."""
    t = np.linspace(0, 2 * np.pi, 220, endpoint=False)
    path = np.column_stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)]) * 13
    tangent = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent, [0, 0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, tangent)
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    vertices = (path[:, None] + 5.5 * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None])).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(220), np.arange(32), indexing="ij")
    p = lambda i, j: ((i % 220) * 32 + j % 32).ravel()  # noqa: E731
    faces = np.vstack([np.column_stack([p(i, j), p(i + 1, j), p(i + 1, j + 1)]), np.column_stack([p(i, j), p(i + 1, j + 1), p(i, j + 1)])])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _swept(path: np.ndarray, radius: np.ndarray, sides: int = 48) -> trimesh.Trimesh:
    """Tube fermé le long d'une courbe ; `radius` : (points, côtés)."""
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side, rings = np.cross(tangent[0], [0.3, 1, 0.2]), []
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for point, t, r in zip(path, tangent, radius):
        side = side - t * (side @ t)
        side /= np.linalg.norm(side)
        rings.append(point + np.outer(r * np.cos(a), side) + np.outer(r * np.sin(a), np.cross(t, side)))
    count = len(path)
    i, j = (g.ravel() for g in np.meshgrid(np.arange(count - 1), np.arange(sides), indexing="ij"))
    p, q = i * sides + j, i * sides + (j + 1) % sides
    k, n = np.arange(sides), (np.arange(sides) + 1) % sides
    last = (count - 1) * sides
    faces = np.vstack([np.column_stack([p, q, q + sides]), np.column_stack([p, q + sides, p + sides]),
                       np.column_stack([np.full(sides, count * sides), n, k]), np.column_stack([np.full(sides, count * sides + 1), last + k, last + n])])
    mesh = trimesh.Trimesh(np.vstack([*rings, path[:1], path[-1:]]), faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def demon_horn() -> trimesh.Trimesh:
    """Corne de costume torsadée, base plate."""
    s = np.linspace(0, 1, 150)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    path = np.column_stack([60 * np.sin(2.2 * s), 18 * np.sin(5 * s), 130 * s])
    radius = (17 * (1 - s) ** 0.7 + 1)[:, None] * (1 + 0.12 * np.cos(3 * a + 14 * s[:, None]))
    return mo.to_trimesh(mo.to_manifold(_swept(path, radius)).trim_by_plane([0, 0, 1], 2.0))


def cosplay_mask() -> trimesh.Trimesh:
    """Masque de 3 mm d'épaisseur : creux profond, yeux percés, nez saillant."""
    dome = lambda x, y, z: M.sphere(1.0, 96).scale([x, y, z])  # noqa: E731
    inside = dome(82, 57, 52)
    s = np.linspace(0, 1, 30)[:, None]
    nose = _swept(np.array([0, -5, 48]) * (1 - s) + np.array([0, -20, 82]) * s, np.tile(np.linspace(13, 4, 30)[:, None], 32), 32)
    mask = (dome(85, 60, 55) - inside).trim_by_plane([0, 0, 1], 6.0) + (mo.to_manifold(nose) - inside)
    for side in (1, -1):
        mask -= dome(20, 10, 80).rotate([0, 0, 12 * side]).translate([34 * side, 12, 0])
    return mo.to_trimesh(max(mask.decompose(), key=lambda p: p.volume()))


def main() -> None:
    for name in CORE + TORTURE + COSPLAY:
        mesh = globals()[name]()
        path = HERE / f"{name}.stl"
        path.write_bytes(mo.stl_bytes(mesh))
        print(f"{path.name:22s} {len(mesh.faces):7d} triangles  {np.round(mesh.extents, 1)} mm")


if __name__ == "__main__":
    main()
