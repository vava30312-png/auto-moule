"""Noyau suspendu des pièces creuses : masques, casques, couronnes."""
import io
import zipfile

import numpy as np
import pymupdf
import pytest
import trimesh
from scipy.spatial import cKDTree

from conftest import analyzed, kit
from core import meshops as mo
from core.exporter import build_zip
from core.params import MoldParams


def plug(k):
    return next(p for p in k.parts if p.name == "noyau")


def test_core_replaces_silicone_in_a_mask():
    k, plain = kit("cosplay_mask", "silicone"), kit("cosplay_mask", "silicone", hollow_core=False)
    assert k.stats["silicone_mass_g"] < 0.7 * plain.stats["silicone_mass_g"]
    assert k.stats["core_saved_g"] > 200 and not plain.stats["core_saved_g"]
    assert k.stats["min_silicone_mm"] > 0.94 * 8  # le noyau n'amincit pas le silicone


def test_core_hangs_slides_out_and_prints_without_support():
    k = kit("cosplay_mask", "silicone")
    core, others = plug(k), mo.union([p.solid for p in k.parts if p.name != "noyau"])
    assert core.mesh.is_watertight and core.overhang_mm2 == 0
    for step in (0.0, 0.2, 2.0, 10.0, 40.0):  # il ressort droit vers le haut, sans rien accrocher
        up = core.solid.translate([0, 0, step])
        assert (up ^ others).volume() < 1.0 and (step == 0 or (up ^ k.voids).volume() < 1.0)
    assert (core.solid.translate([0, 0, -0.5]) ^ others).volume() > 5.0  # ses traverses reposent sur les coques
    gap = cKDTree(k.piece.vertices).query(mo.to_trimesh(core.solid).vertices)[0].min()
    assert gap > 7.5
    # Il reste de la place pour verser entre le noyau et le col, malgré les traverses.
    neck = mo.section(k.voids, k.guides["z_fill"] - 0.05).difference(mo.section(core.solid, k.guides["z_rim"] + 3))
    assert max(p.buffer(-3).area for p in mo.polygons(neck)) > 100


def test_core_is_explained_in_the_kit():
    params, (_, analysis) = MoldParams(), analyzed("cosplay_mask")
    with zipfile.ZipFile(io.BytesIO(build_zip(kit("cosplay_mask", "silicone"), params, analysis, "Mask"))) as archive:
        assert "STL/core.stl" in archive.namelist() or any(n.endswith("core.stl") for n in archive.namelist())
        with pymupdf.open(stream=archive.read("casting_sheet.pdf"), filetype="pdf") as sheet:
            text = " ".join(sheet[0].get_text().split())
            assert len(sheet) == 1 and "Hang the core" in text and "Slide the core back" in text


@pytest.mark.parametrize("name", ["sphere", "figurine", "demon_horn"])
def test_full_parts_get_no_core(name):
    assert not any(p.name == "noyau" for p in kit(name, "silicone").parts)


def test_candle_keeps_room_for_its_wick():
    assert not kit("cosplay_mask", "silicone", candle=True).stats["core_saved_g"]


def test_helmet_uses_half_the_silicone():
    from core.pipeline import build_kit, load_and_analyze

    dome = lambda r: mo.M.sphere(1.0, 64).scale(r)  # noqa: E731
    helmet = (dome([75, 90, 85]) - dome([71, 86, 81])).trim_by_plane([0, 0, 1], -45.0) - mo.M.cube([110, 60, 22]).translate([-55, 45, 0])
    mesh = mo.to_trimesh(max(helmet.decompose(), key=lambda p: p.volume()))
    part, analysis = load_and_analyze(mo.stl_bytes(trimesh.Trimesh(mesh.vertices, mesh.faces)), "stl")
    k = build_kit(part.mesh, analysis, MoldParams(bed_mm=300))
    assert k.stats["core_saved_g"] > 0.7 * k.stats["silicone_mass_g"] and all(p.mesh.is_watertight for p in k.parts)
    assert np.all(plug(k).mesh.extents < 260)
