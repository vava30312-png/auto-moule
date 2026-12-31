"""Chaque pièce, chaque mode : étanchéité, volumes, dépouille, assemblage."""
import io
import zipfile

import numpy as np
import pytest
import trimesh

from conftest import CORE, TORTURE, analyzed, kit
from core import meshops as mo
from core.exporter import SHEET_NAME, build_zip
from core.params import MoldError, MoldParams

ALL = CORE + TORTURE


def reread(mesh):
    return trimesh.load(io.BytesIO(mesh.export(file_type="stl")), file_type="stl")


@pytest.mark.parametrize("mode", ["rigid", "silicone"])
@pytest.mark.parametrize("name", ALL)
def test_every_part_is_printable(name, mode):
    for part in kit(name, mode).parts:
        mesh = reread(part.mesh)
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0, part.name
        assert len(mo.to_manifold(mesh).decompose()) == 1, f"{part.name} en plusieurs morceaux"
        assert abs(mesh.bounds[0][2]) < 1e-3
        assert abs(mesh.volume / part.solid.volume() - 1) < 0.002


@pytest.mark.parametrize("name", ALL)
def test_rigid_cavity_matches_part(name):
    k = kit(name, "rigid")
    assert k.stats["closure_error"] < 0.02
    upper, lower = (p.solid for p in k.parts)
    piece = mo.to_manifold(k.piece)
    assert (upper ^ lower).volume() < 1e-3 * piece.volume() + 0.5, "les deux moitiés se chevauchent"
    assert (piece ^ upper).volume() + (piece ^ lower).volume() < 0.002 * piece.volume() + 0.5


@pytest.mark.parametrize("name", ALL)
def test_rigid_keys_only_fit_one_way(name):
    k = kit(name, "rigid")
    upper, lower = (p.solid for p in k.parts)
    keys = k.guides["keys"]
    joint, size = k.guides["joint"], k.guides["key_size"]
    assert len(keys) == 4 and k.guides["key_height"] >= 1.5
    floor = mo.section(lower, joint - 0.3)
    for x, y in keys:  # chaque clé est ancrée dans la moitié basse
        assert floor.buffer(1e-3).contains(mo.sg.Point(x, y).buffer(size))
    centre = np.mean(keys, axis=0)
    turned = lower.translate([-centre[0], -centre[1], 0]).rotate([0, 0, 180]).translate([centre[0], centre[1], 0])
    clash = (turned.trim_by_plane([0, 0, 1], joint + 0.01) ^ upper).volume()
    assert clash > 5, "le moule se referme aussi à l'envers"


@pytest.mark.parametrize("name", ALL)
def test_rigid_wall_thickness(name):
    k = kit(name, "rigid")
    piece = mo.to_manifold(k.piece)
    low, high = mo.bounds(k.parts[0].solid + k.parts[1].solid)
    assert (k.piece.bounds[0] - low >= 5.99).all() and (high - k.piece.bounds[1] >= 5.99).all()
    assert piece.volume() > 0


@pytest.mark.parametrize("name", ALL)
def test_rigid_mold_can_really_be_filled(name):
    """La cheminée et les évents débouchent dans l'empreinte par une vraie ouverture, pas par une pointe."""
    from core.vents import opening

    k = kit(name, "rigid")
    solid, g = mo.to_manifold(k.piece), k.guides
    for x, y, z, radius in g["sprues"]:
        assert opening(solid, x, y, radius, z) > 5
    for x, y, z in g["vents"]:
        assert opening(solid, x, y, 1.0, z) > 0.6


@pytest.mark.parametrize("name", ALL)
def test_silicone_savings_and_thickness(name):
    s = kit(name, "silicone").stats
    assert s["saved_pct"] > 20
    assert s["min_silicone_mm"] > 0.94 * 8
    assert abs(s["mix_a_g"] + s["mix_b_g"] - s["mix_total_g"]) < 1e-6


@pytest.mark.parametrize("name", ALL)
def test_silicone_volume_is_exactly_the_void(name):
    """Volume recalculé autrement : boîte englobante moins tout le solide, sous le niveau de coulée."""
    k = kit(name, "silicone")
    g = k.guides
    everything = mo.union([p.solid for p in k.parts])
    low, high = mo.bounds(everything)
    box = mo.M.cube([*(high[:2] - low[:2] + 4), g["z_fill"] - g["z_base"]]).translate([low[0] - 2, low[1] - 2, g["z_base"]])
    void = max((p for p in (box - everything).decompose() if _touches(p, k.voids)), key=lambda p: (p ^ k.voids).volume())
    assert abs((void ^ k.voids).volume() / 1000 - k.stats["silicone_volume_cm3"]) / k.stats["silicone_volume_cm3"] < 0.02


def _touches(a, b):
    return (a ^ b).volume() > 1


@pytest.mark.parametrize("name", ALL)
def test_shells_pull_apart(name):
    """Chaque coque s'écarte selon ±Y sans traverser ni silicone, ni socle, ni l'autre coque. Un noyau éventuel sort d'abord, par le haut."""
    k = kit(name, "silicone")
    a, b, base, _, *core = (p.solid for p in k.parts)
    for lifted in core:
        assert all((lifted.translate([0, 0, step]) ^ k.voids).volume() < 0.002 * k.voids.volume() for step in (1.0, 4.0, 15.0))
    assert (a ^ b).volume() < 0.5 and (a ^ base).volume() < 0.5 and (b ^ base).volume() < 0.5
    block = k.voids.volume()
    for step in (1.0, 4.0, 15.0):
        for shell, sign in ((a, 1), (b, -1)):
            moved = shell.translate([0, sign * step, 0])
            assert (moved ^ k.voids).volume() < 0.002 * block, f"accroche à {step} mm"
            assert (moved ^ base).volume() < 1.0


@pytest.mark.parametrize("name", ALL)
def test_shells_print_without_support(name):
    """Pas de plafond de plus de 55° hors détails de moins de 4 mm (trous, écrous, languette)."""
    k = kit(name, "silicone")
    for part in k.parts[:2]:
        m = part.mesh
        steep = (m.face_normals[:, 2] < -np.sin(np.radians(55))) & (m.triangles[:, :, 2].max(axis=1) > 0.6)
        labels = trimesh.graph.connected_component_labels(m.face_adjacency[steep[m.face_adjacency].all(axis=1)], node_count=len(m.faces))
        for group in np.unique(labels[steep]):
            faces = (labels == group) & steep
            spread = np.sort(np.ptp(m.triangles[faces].reshape(-1, 3), axis=0))[1]
            if m.area_faces[faces].sum() > 40:
                assert spread < 6.5, f"plafond de {m.area_faces[faces].sum():.0f} mm² à z={m.triangles_center[faces][:, 2].mean():.1f}"


@pytest.mark.parametrize("name", ["sphere", "cup_with_handle", "torus_knot"])
def test_fill_neck_is_open_and_screws_present(name):
    k = kit(name, "silicone")
    opening = mo.section(k.voids, k.guides["z_fill"] - 0.05)
    assert opening.area > np.pi * 7**2
    assert k.stats["screws"] >= 4


def test_shrinkage_scales_part_exactly():
    k = kit("cone_offset", "rigid", shrinkage_pct=5.0)
    part, _ = analyzed("cone_offset")
    assert abs(k.piece.volume / part.mesh.volume - (1 / 0.95) ** 3) < 1e-6
    assert abs(kit("cone_offset", "silicone", shrinkage_pct=5.0).stats["part_volume_cm3"] - k.stats["part_volume_cm3"]) < 1e-4


EXTREMES = [
    dict(silicone_thickness_mm=4.0, clearance_mm=0.1), dict(silicone_thickness_mm=20.0, clearance_mm=0.6), dict(shrinkage_pct=10.0),
]


@pytest.mark.parametrize("params", EXTREMES, ids=["mince", "épais", "retrait"])
@pytest.mark.parametrize("name", ["cup_with_handle", "organic_blob", "tiny_twist", "torus_knot"])
def test_silicone_extreme_settings(name, params):
    k = kit(name, "silicone", **params)
    assert all(p.mesh.is_watertight for p in k.parts)
    assert k.stats["saved_pct"] > 10
    assert k.stats["min_silicone_mm"] > 0.9 * params.get("silicone_thickness_mm", 8.0)


@pytest.mark.parametrize("params", [dict(wall_mm=4.0, clearance_mm=0.6), dict(wall_mm=20.0, clearance_mm=0.1)], ids=["mince", "épais"])
@pytest.mark.parametrize("name", ["sphere", "cone_offset", "tiny_twist", "cup_with_handle"])
def test_rigid_extreme_settings(name, params):
    k = kit(name, "rigid", **params)
    assert all(p.mesh.is_watertight for p in k.parts) and k.stats["closure_error"] < 0.02


@pytest.mark.parametrize("bad", [dict(mode="x"), dict(mix_ratio="2:1"), dict(clearance_mm=float("nan")), dict(shrinkage_pct=-1), dict(wall_mm=1e9)])
def test_params_are_bounded(bad):
    with pytest.raises(MoldError):
        MoldParams(**bad)


@pytest.mark.parametrize("mode", ["rigid", "silicone"])
@pytest.mark.parametrize("name", CORE)
def test_zip_content(name, mode):
    import pymupdf

    k = kit(name, mode)
    _, analysis = analyzed(name)
    with zipfile.ZipFile(io.BytesIO(build_zip(k, MoldParams(mode=mode), analysis, "Pièce <test> & Cie " + "x" * 80))) as archive:
        names = set(archive.namelist())
        assert {f"STL/{p.filename}" for p in k.parts} | {"complete_kit.3mf", SHEET_NAME, "README.txt"} == names
        scene = trimesh.load(io.BytesIO(archive.read("complete_kit.3mf")), file_type="3mf")
        assert len(scene.geometry) == len(k.parts) and all(g.is_watertight for g in scene.geometry.values())
        pdf = archive.read(SHEET_NAME)
    assert len(pdf) > 10_000
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        assert len(document) == 1
        page = document[0]
        blocks = [b for b in page.get_text("blocks") if b[4].strip()]
        assert all(b[0] >= 30 and b[2] <= page.rect.width - 30 and b[3] <= page.rect.height - 25 for b in blocks)
        for i, a in enumerate(blocks):  # aucun texte ne se superpose
            for b in blocks[:i]:
                w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                assert not (w > 3 and h > 4), (a[4], b[4])
        assert "\ufffd" not in page.get_text()
