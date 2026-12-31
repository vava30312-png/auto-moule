"""Non-régression des défauts relevés par le jury (CRITIQUE_V1.md)."""
import io
import time

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from conftest import analyzed, kit
from core import meshops as mo
from core.analyzer import analyze
from core.exporter import build_3mf
from core.loader import load_part
from core.params import MoldError, MoldParams
from core.pdf_sheet import build_sheet
from core.pipeline import build_kit, load_and_analyze
from core.silicone_box import _snap_to_joint
from core.vents import opening

box = trimesh.creation.box


def ball(r, *at):
    return trimesh.creation.icosphere(subdivisions=3, radius=r).apply_translation(at)


def make(mesh, mode, **params):
    part = load_part(mesh.export(file_type="stl"), "stl")
    analysis = analyze(part.mesh)
    settings = MoldParams(mode=mode, **params)
    return build_kit(part.mesh, analysis, settings), analysis, settings


def text(k, settings, analysis):
    import pymupdf

    with pymupdf.open(stream=build_sheet(k, settings, analysis, "Essai"), filetype="pdf") as doc:
        assert len(doc) == 1
        return " ".join(doc[0].get_text().split())


def test_every_cavity_has_its_own_sprue():  # 1
    blocks = trimesh.util.concatenate([box((25, 25, 25)), box((20, 20, 35)).apply_translation((40, 0, 5))])
    k, _, _ = make(blocks, "rigid")
    cavities = [c for c in k.voids.decompose() if c.volume() > 1]
    assert len(cavities) == 2 == k.stats["sprues"]
    for cavity in cavities:
        assert max(opening(cavity, x, y, r, z) for x, y, z, r in k.guides["sprues"]) > 5


def test_no_body_floats():  # 2
    under = trimesh.util.concatenate([box((30, 30, 10)), ball(7, 0, 0, 30)])
    three = trimesh.util.concatenate([ball(9, 0, 0, 0), ball(9, 24, 0, 0), ball(9, 12, 20, 0)])
    for mesh in (under, three):  # le premier est couché pour que rien ne soit suspendu
        k, _, _ = make(mesh, "silicone")
        base = k.parts[2].solid
        for body in k.parts[3].solid.decompose():
            assert (body.translate([0, 0, -0.05]) ^ base).volume() > 0.05



def test_fragments_are_refused_quickly():  # 5
    tetra = trimesh.creation.icosahedron()
    offsets = np.stack(np.meshgrid(*[np.arange(20) * 4.0] * 3), -1).reshape(-1, 3)
    dust = trimesh.Trimesh((tetra.vertices + offsets[:, None]).reshape(-1, 3), (tetra.faces + 12 * np.arange(8000)[:, None, None]).reshape(-1, 3), process=False)
    start = time.time()
    with pytest.raises(MoldError, match="fragments"):
        load_part(dust.export(file_type="stl"), "stl")
    assert time.time() - start < 20


def test_sheet_goes_to_the_final_pour():  # 6, 7, 8, 14, 20
    k, analysis, settings = make(trimesh.creation.torus(20, 6), "silicone", shrinkage_pct=5)
    page = text(k, settings, analysis)
    assert k.stats["through_holes"] == 1 and "silicone plug" in page
    assert "modeling clay" in page and "Cast your part" in page and "with water" not in page
    assert "Already have the part? Don't print it." not in page
    assert "Already have the part? Don't print it." in text(k, MoldParams(mode="silicone"), analysis)


def test_compact_shapes_are_not_oversold():  # 9, 12
    k, analysis, _ = make(box((40, 40, 40)), "silicone")
    assert any(w.key == "warn.compact" for w in k.warnings)
    assert analysis.verdict == "limit" and analysis.score < 80


@pytest.mark.parametrize("name", ["sphere", "puck_relief", "cone_offset", "figurine"])
def test_pry_pockets_keep_a_seal(name):  # 10
    assert kit(name, "rigid").stats["min_wall_mm"] >= 4.0


def test_flat_ceilings_are_vented_at_corners():  # 11
    k, _, _ = make(box((120, 80, 6)), "rigid")
    exits = np.array([v[:2] for v in k.guides["vents"]] + [s[:2] for s in k.guides["sprues"]])
    corners = np.array([[x, y] for x in (-60, 60) for y in (-40, 40)])
    centre = k.piece.bounds.mean(axis=0)[:2]
    assert cKDTree(exits - centre).query(corners)[0].max() < 12


def test_overhangs_are_announced():  # 15
    assert any(w.key == "warn.overhang" for w in kit("torus_knot", "rigid").warnings)
    assert not any(w.key == "warn.overhang" for w in kit("sphere", "rigid").warnings)


def test_screws_leave_no_long_gap():  # 16
    k = kit("organic_blob", "silicone")
    holes = np.array(k.guides["holes"])
    cavity = mo.section_xz(k.voids + k.parts[3].solid, 0.0)
    seam = np.array(cavity.boundary.segmentize(1.0).coords if cavity.geom_type == "Polygon" else max(cavity.geoms, key=lambda g: g.area).exterior.segmentize(1.0).coords)
    seam = seam[(seam[:, 1] > k.guides["z_base"] + 1) & (seam[:, 1] < k.guides["z_fill"] - 1)]
    assert cKDTree(holes).query(seam)[0].max() < 38


def test_bed_size():  # 19
    k, _, settings = make(box((250, 60, 60)), "rigid")
    assert k.warnings[0].key == "warn.bed"
    small = kit("torus_knot", "silicone")
    files = build_3mf(small, 130)
    assert len(files) > 1
    for data in files.values():
        assert max(trimesh.load(io.BytesIO(data), file_type="3mf").extents[:2]) <= 130.1


def test_touching_body_is_held():  # contre-critique B
    k, _, _ = make(trimesh.util.concatenate([box((30, 30, 10)), ball(9, 40, 0, 4)]), "silicone")
    base = k.parts[2].solid
    for body in k.parts[3].solid.decompose():
        contact = (body.translate([0, 0, -0.05]) ^ base).volume() / 0.05
        assert contact > 8


def test_funnel_spares_the_neighbour():  # contre-critique D
    pin = trimesh.creation.cylinder(radius=4, height=15).apply_translation((36, 0, 0))
    k, _, _ = make(trimesh.util.concatenate([box((60, 60, 50)), pin]), "rigid")
    assert len([c for c in k.voids.decompose() if c.volume() > 1]) == 2


def test_shoulders_are_vented():  # contre-critique E
    step = trimesh.util.concatenate([box((120, 80, 6)), box((20, 20, 20)).apply_translation((0, 0, 9))])
    k, _, _ = make(step, "rigid")
    exits = np.array([v[:2] for v in k.guides["vents"]] + [s[:2] for s in k.guides["sprues"]]) - k.piece.bounds.mean(axis=0)[:2]
    assert cKDTree(exits).query(np.array([[x, y] for x in (-60, 60) for y in (-40, 40)]))[0].max() < 45


def test_side_by_side_cubes_are_accepted():  # contre-critique H
    cubes = [box((20, 20, 20)).apply_translation((x, y, 0)) for x, y in ((0, 0), (42, 0), (0, 42))]
    k, _, _ = make(trimesh.util.concatenate(cubes), "silicone")
    assert k.stats["seated"]


def test_long_pin_is_flagged():  # contre-critique 12
    pin = trimesh.creation.cylinder(radius=3, height=45).apply_translation((0, 0, 20))
    _, analysis, _ = make(trimesh.util.concatenate([box((100, 100, 4)), pin]), "rigid")
    assert analysis.slender and analysis.verdict != "rigid"
    assert not any(analyzed(name)[1].slender for name in ("figurine", "organic_blob", "torus_knot", "sphere"))


def test_joint_plane_leaves_no_nanometre_lips():  # canard réel refusé à 11,5 mm de silicone
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=20)
    flat = np.abs(mesh.vertices[:, 1]) < 1e-9
    assert flat.any()
    mesh.vertices[flat, 1] = np.where(np.arange(flat.sum()) % 2, 1e-6, -1e-6)
    snapped = np.abs(mo.to_trimesh(_snap_to_joint(mo.to_manifold(mesh))).vertices[:, 1])
    assert not ((snapped > 0) & (snapped < 5e-3)).any()


def test_lattice_is_refused_with_the_real_reason():  # crâne en treillis de Thingiverse : 6 511 trous
    plate = mo.to_manifold(box((120, 120, 3)))
    drills = mo.union([mo.cylinder(x, y, -5, 5, 2) for x in range(-55, 56, 10) for y in range(-55, 56, 10)])
    with pytest.raises(MoldError, match="lattice with 144 through-holes"):
        load_and_analyze(mo.stl_bytes(mo.to_trimesh(plate - drills)), "stl")
