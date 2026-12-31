"""Plots de centrage et ligne de découpe : ce que les coques impriment dans la chaussette de silicone."""
import io
import zipfile

import pytest

from conftest import CORE, TORTURE, analyzed, kit
from core import meshops as mo
from core.exporter import build_zip
from core.params import MoldParams
from core.silicone_box import _cone


@pytest.mark.parametrize("name", CORE + TORTURE)
def test_studs_hold_and_release(name):
    k = kit(name, "silicone", centering_studs=True)
    studs, shells, silicone = k.guides["studs"], [p.solid for p in k.parts[:2]], k.voids
    assert {s[1] > 0 for s in studs} == {True, False} and k.stats["studs"] == len(studs)
    assert not any(w.key == "warn.studs" for w in k.warnings)
    assert all(p.mesh.is_watertight for p in k.parts)
    assert [p.overhang_mm2 > 0 for p in k.parts[:2]] == [p.overhang_mm2 > 0 for p in kit(name, "silicone").parts[:2]]  # aucun support en plus
    assert k.stats["min_silicone_mm"] > 0.94 * 8  # les plots s'ajoutent au silicone, ils n'en retirent pas
    for shell, sign in zip(shells, (1, -1)):  # ils ne retiennent pas la coque qui s'ouvre
        for step in (0.05, 0.5, 1.5, 3.0):
            assert (shell.translate([0, sign * step, 0]) ^ silicone).volume() < 1.0
    both = mo.union(shells)
    for stud in studs:
        around = _cone(*stud) ^ silicone
        assert (around.translate([0, 0, -1.0]) ^ both).volume() > 5.0  # la chaussette ne glisse plus
        behind = (_cone(*stud, 2.4) - mo.union([silicone, both, *(p.solid for p in k.parts[2:])]))
        behind = behind.trim_by_plane([0, 0, 1], k.guides["z_base"]).trim_by_plane([0, 0, -1], -k.guides["z_fill"])
        assert behind.volume() < 0.5  # 2,4 mm de paroi derrière


def test_studs_are_optional_and_explained():
    import pymupdf

    assert not kit("sphere", "silicone").stats["studs"]
    params, (_, analysis) = MoldParams(centering_studs=True), analyzed("sphere")
    with zipfile.ZipFile(io.BytesIO(build_zip(kit("sphere", "silicone", centering_studs=True), params, analysis, "Ball"))) as archive:
        with pymupdf.open(stream=archive.read("casting_sheet.pdf"), filetype="pdf") as sheet:
            assert len(sheet) == 1 and "line up its 4 studs" in " ".join(sheet[0].get_text().split())


def test_studs_follow_the_requested_size():
    small, large = (kit("cup_with_handle", "silicone", centering_studs=True, cut_guide=False, stud_diameter_mm=d, stud_depth_mm=h) for d, h in ((8.0, 2.0), (24.0, 8.0)))
    assert small.stats["stud_mm"] == [8.0, 2.0] and large.stats["stud_mm"] == [24.0, 8.0]
    assert large.stats["silicone_volume_cm3"] > small.stats["silicone_volume_cm3"] + 3


@pytest.mark.parametrize("name", CORE + TORTURE)
def test_cut_line_guides_without_harm(name):
    k, plain = kit(name, "silicone"), kit(name, "silicone", cut_guide=False)
    assert k.stats["cuts"] == 1 and not plain.stats["cuts"]
    ((line, side),) = k.guides["cuts"]
    assert line[0][1] == pytest.approx(k.guides["z_base"]) and line[-1][1] == pytest.approx(k.guides["z_fill"])  # du socle au col
    assert max(x for x, _ in line) - min(x for x, _ in line) > 3.5  # en zigzag
    assert 0.02 < k.stats["silicone_volume_cm3"] - plain.stats["silicone_volume_cm3"] < 2
    assert (plain.voids - k.voids).volume() < 1.0  # uniquement du relief en plus, rien de creusé
    assert [p.overhang_mm2 > 0 for p in k.parts[:2]] == [p.overhang_mm2 > 0 for p in plain.parts[:2]]
    for shell, sign in zip([p.solid for p in k.parts[:2]], (1, -1)):
        assert all((shell.translate([0, sign * step, 0]) ^ k.voids).volume() < 1.0 for step in (0.05, 0.5, 1.5, 3.0))


def test_narrow_part_keeps_its_studs():
    k = kit("tiny_twist", "silicone", centering_studs=True)
    assert k.stats["cuts"] == 0 and {s[1] > 0 for s in k.guides["studs"]} == {True, False}
