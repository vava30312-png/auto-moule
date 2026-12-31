"""Moule silicone en 2 parties, moule ouvert à plusieurs empreintes, bougies et préréglages de matières."""
from dataclasses import replace

import numpy as np
import pymupdf
import pytest
import trimesh

from conftest import CORE, TORTURE, analyzed, kit
from core import meshops as mo
from core.analyzer import analyze
from core.i18n import LANGUAGES
from core.materials import CASTS, SILICONES
from core.params import BOUNDS, RATIOS, MoldError, MoldParams
from core.pdf_sheet import build_sheet
from core.pipeline import build_kit

FLAT = ("figurine", "puck_relief", "cone_offset", "cup_with_handle", "internal_pocket", "tiny_twist")
box = trimesh.creation.box


def make(mesh, mode, **params):
    return build_kit(mesh, analyze(mesh), MoldParams(mode=mode, **params))


def back(solid, move):
    return solid.translate([-v for v in move])


# --- Deux parties -------------------------------------------------------------------------

@pytest.mark.parametrize("name", CORE + TORTURE)
def test_duo_halves_close_on_the_exact_part(name):
    k = kit(name, "duo")
    top, low = k.guides["halves"]
    assert all(p.mesh.is_watertight for p in k.parts) and len(k.parts) == 4
    assert all(len([d for d in s.decompose() if d.volume() > 1]) == 1 for s in (top, low))  # rien de détaché, noyaux compris
    assert (top ^ low).volume() < 0.01
    assert ((top + low) ^ k.guides["cast"]).volume() < 2.0
    # Le vide entre les deux moitiés est la pièce, ses conduits, et le seul jeu des clés.
    low_corner, high_corner = mo.bounds(mo.to_manifold(k.piece))
    around = mo.M.cube(list(high_corner - low_corner + 0.2)).translate(list(low_corner - 0.1))
    empty = around - top - low - k.guides["cast"]
    assert empty.volume() < 0.002 * around.volume() + 40


@pytest.mark.parametrize("name", CORE + TORTURE)
def test_duo_boxes_shape_the_silicone(name):
    k = kit(name, "duo")
    boxes = back(k.parts[0].solid, k.guides["place"]["top"]), back(k.parts[1].solid, k.guides["place"]["low"]).rotate([180, 0, 0])
    for printed, half, up in zip(boxes, k.guides["halves"], (1, -1)):
        assert (printed ^ half).volume() < 0.05
        # Le silicone versé par l'ouverture atteint tout le volume : au-dessus de chaque point, pas de paroi avant l'air libre.
        low, high = mo.bounds(printed)
        room = mo.M.cube(list(high - low)).translate(list(low)) - printed - half
        inside = [d for d in room.decompose() if d.volume() > 5 and (mo.bounds(d)[0][:2] > low[:2] + 0.1).all() and (mo.bounds(d)[1][:2] < high[:2] - 0.1).all()]
        assert all(mo.bounds(d)[1][2] > high[2] - 0.1 if up > 0 else mo.bounds(d)[0][2] < low[2] + 0.1 for d in inside)


def test_duo_refuses_a_floating_volume():
    apart = trimesh.util.concatenate([box((30, 30, 10)), box((8, 8, 8)).apply_translation((40, 0, 30))])
    analysis = replace(analyze(apart), direction=np.array([0, 0, 1.0]), parting=0.0)
    with pytest.raises(MoldError) as error:
        build_kit(apart, analysis, MoldParams(mode="duo"))
    assert error.value.args[0].key == "err.duo_joint"


# --- Moule ouvert -------------------------------------------------------------------------

@pytest.mark.parametrize("name", FLAT)
@pytest.mark.parametrize("copies", [1, 5])
def test_tray_repeats_the_part(name, copies):
    k = kit(name, "tray", copies=copies)
    (tray,) = k.parts
    assert tray.mesh.is_watertight and len(tray.solid.decompose()) == 1
    assert k.stats["copies"] == copies == len(k.guides["spots"])
    assert (tray.solid ^ k.voids).volume() < 0.01
    part = k.stats["part_volume_cm3"]
    assert k.stats["cast_volume_cm3"] == pytest.approx(copies * part)
    # Chaque empreinte du silicone a exactement le volume de la pièce : bloc plein moins silicone.
    solid = mo.to_manifold(k.piece)
    for x, y in k.guides["spots"]:
        here = solid.translate([x - k.guides["spots"][0][0], y - k.guides["spots"][0][1], 0])
        assert (here ^ k.voids).volume() < 0.02 * solid.volume() / 100 + 0.05 and (here - tray.solid).volume() < 0.05


def test_tray_arranges_and_warns_about_the_bed():
    fits, big = kit("puck_relief", "tray", copies=4), kit("puck_relief", "tray", copies=24)
    assert not fits.warnings and max(fits.stats["outer_mm"]) <= 220
    assert [w.key for w in big.warnings] == ["warn.copies"] and big.warnings[0].values["max"] == 4
    assert max(kit("tiny_twist", "tray", copies=24).stats["outer_mm"]) <= 220


@pytest.mark.parametrize("name", ["sphere", "torus_knot"])
def test_tray_needs_a_flat_back(name):
    with pytest.raises(MoldError) as error:
        kit(name, "tray")
    assert error.value.args[0].key == "err.tray_flat"


def test_tray_lays_the_part_on_its_widest_face():
    k = make(trimesh.creation.cone(radius=20, height=30), "tray", copies=1)
    assert mo.section(mo.to_manifold(k.piece), 0.1).area > 1200


# --- Bougies ------------------------------------------------------------------------------

@pytest.mark.parametrize("name,mode", [("figurine", "silicone"), ("sphere", "silicone"), ("internal_pocket", "silicone"), ("figurine", "tray"), ("puck_relief", "tray")])
def test_wick_hole_crosses_the_silicone(name, mode):
    k, plain = kit(name, mode, candle=True, wick_mm=3.0), kit(name, mode)
    assert k.stats["wicks"] == k.stats.get("copies", 1) and not plain.stats["wicks"]
    drilled = plain.voids - k.voids
    channels = [d for d in drilled.decompose() if d.volume() > 5]
    assert len(channels) == k.stats["wicks"]
    for channel in channels:
        low, high = mo.bounds(channel)
        assert high[2] == pytest.approx(k.guides["z_fill"], abs=0.05)  # débouche à l'air libre
        x, y = (low + high)[:2] / 2
        needle = mo.cylinder(x, y, -30, k.guides["z_fill"], 1.0)
        assert (needle ^ k.voids).volume() < 0.05 + 1.05 * (needle.trim_by_plane([0, 0, -1], -mo.bounds(mo.to_manifold(k.piece))[0][2] - 0.05) ^ k.voids).volume()


def test_wick_without_straight_path_is_announced():
    k = kit("cup_with_handle", "silicone", candle=True)
    assert k.stats["wicks"] == 0 and any(w.key == "warn.wick" for w in k.warnings)


# --- Matières et fiches -------------------------------------------------------------------

def test_presets_are_accepted_settings():
    for name, density, ratio, pot, cure in SILICONES.values():
        assert name and ratio in RATIOS and BOUNDS["silicone_density"][0] <= density <= BOUNDS["silicone_density"][1] and pot > 0 < cure
    for density, shrink in CASTS.values():
        assert BOUNDS["cast_density"][0] <= density <= BOUNDS["cast_density"][1] and 0 <= shrink <= BOUNDS["shrinkage_pct"][1]
    with pytest.raises(MoldError):
        MoldParams(silicone="inconnu")


def test_uneven_ratio_splits_the_weight():
    s = kit("sphere", "duo", mix_ratio="100:130").stats
    assert s["mix_b_g"] / s["mix_a_g"] == pytest.approx(1.3) and s["mix_a_g"] + s["mix_b_g"] == pytest.approx(s["mix_total_g"])


def read(name, lang="en", **params):
    settings = MoldParams(**params)
    with pymupdf.open(stream=build_sheet(kit(name, **params), settings, analyzed(name)[1], "Essai", lang), filetype="pdf") as sheet:
        assert len(sheet) == 1
        page = sheet[0]
        blocks = [b for b in page.get_text("blocks") if b[4].strip()]
        assert all(b[0] >= 30 and b[2] <= page.rect.width - 30 and b[3] <= page.rect.height - 25 for b in blocks)
        for i, a in enumerate(blocks):
            for b in blocks[:i]:
                overlap = pymupdf.Rect(a[:4]) & pymupdf.Rect(b[:4])
                assert overlap.is_empty or overlap.height < 3 or overlap.width < 3, (a[4][:40], b[4][:40])
        return " ".join(page.get_text().split())


@pytest.mark.parametrize("lang", LANGUAGES)
@pytest.mark.parametrize("params", [dict(mode="tray", candle=True), dict(mode="duo"), dict(mode="silicone", candle=True, centering_studs=True)], ids=["ouvert", "duo", "bougie"])
def test_sheet_in_every_language(lang, params):
    assert "\ufffd" not in read("figurine", lang, silicone="dragon_skin_10", silicone_density=1.07, **params)


def test_sheet_names_the_product_only_when_it_applies():
    settings = dict(mode="duo", silicone="oomoo_30", mix_ratio="100:130")
    assert "OOMOO 30" in read("sphere", silicone_density=1.34, **settings) and "30 min / 6 h" in read("sphere", silicone_density=1.34, **settings)
    assert "OOMOO" not in read("sphere", silicone_density=1.2, **settings)


def test_sheet_uses_the_cast_material():
    k = kit("sphere", "silicone", cast_density=2.0)
    assert f"{2 * k.stats['part_volume_cm3']:.1f}".split(".")[0] in read("sphere", mode="silicone", cast_density=2.0)
    assert np.isclose(k.stats["part_volume_cm3"], kit("sphere", "silicone").stats["part_volume_cm3"])
