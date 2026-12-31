import numpy as np
import pytest

from conftest import analyzed, kit
from core.analyzer import fibonacci_hemisphere
from core.vents import find_peaks


def test_fibonacci_directions_are_unit_and_spread():
    d = fibonacci_hemisphere(128)
    assert np.allclose(np.linalg.norm(d, axis=1), 1)
    closest = np.sort(np.abs(d @ d.T), axis=1)[:, -2]
    assert np.degrees(np.arccos(closest)).min() > 5


def test_sphere_is_cut_at_equator():
    _, a = analyzed("sphere")
    assert a.verdict == "rigid" and a.score > 90
    assert abs(a.parting) < 0.5


def test_puck_is_poured_from_its_flat_back():
    _, a = analyzed("puck_relief")
    assert a.verdict == "rigid" and a.direction[2] < -0.999


def test_cup_handle_occlusion_is_detected():
    part, a = analyzed("cup_with_handle")
    assert a.occluded_fraction > 0.003
    assert a.verdict == "silicone"
    handle = part.mesh.triangles_center[a.undercut]
    assert (handle[:, 0] > 10).mean() > 0.9  # le rouge est sur l'anse, pas sur le corps


def test_bowl_uses_a_core_instead_of_failing():
    _, a = analyzed("thin_wall")
    assert a.verdict == "rigid"
    assert kit("thin_wall", "rigid").stats["cores"] == 1


@pytest.mark.parametrize("name", ["torus_knot", "organic_blob"])
def test_impossible_parts_are_not_declared_rigid(name):
    assert analyzed(name)[1].verdict != "rigid"


def test_analysis_is_deterministic():
    from core.analyzer import analyze

    part, a = analyzed("organic_blob")
    b = analyze(part.mesh)
    assert np.array_equal(a.direction, b.direction) and a.parting == b.parting and np.array_equal(a.undercut, b.undercut)


def test_peaks_ignore_noise_but_find_bosses():
    part, _ = analyzed("internal_pocket")
    up = [p for p in find_peaks(part.mesh, [0, 0, 1]) if p.kind == "peak"]
    assert len(up) == 3  # bossage, dôme, tige dans la poche (le dessus plat communique avec le bossage)
    sphere, _ = analyzed("sphere")
    assert len(find_peaks(sphere.mesh, [0, 0, 1])) == 1


def test_pocket_has_vents():
    assert kit("internal_pocket", "rigid").stats["vents"] >= 1
