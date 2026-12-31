import io
import zipfile

import numpy as np
import pytest
import trimesh

from conftest import analyzed
from core.exporter import display_name, slug
from core.loader import load_part
from core.params import MoldError


def stl(mesh) -> bytes:
    return mesh.export(file_type="stl")


@pytest.mark.parametrize("extension", ["stl", "obj", "3mf"])
def test_formats_agree(extension):
    box = trimesh.creation.box((30, 20, 10))
    data = trimesh.Scene(box).export(file_type="3mf") if extension == "3mf" else box.export(file_type=extension)
    part = load_part(data.encode() if isinstance(data, str) else data, extension)
    assert np.allclose(part.mesh.extents, (30, 20, 10), atol=1e-3)
    assert np.allclose(part.mesh.bounds.mean(axis=0), 0, atol=1e-4)
    assert part.mesh.is_watertight


def test_units():
    data = stl(trimesh.creation.box((3, 2, 1)))
    assert np.allclose(load_part(data, "stl", "cm").mesh.extents, (30, 20, 10), atol=1e-3)
    assert np.allclose(load_part(data, "stl", "inch").mesh.extents, (76.2, 50.8, 25.4), atol=1e-3)


@pytest.mark.parametrize("size,word", [(4.0, "small"), (350.0, "large")])
def test_scale_warning(size, word):
    assert any(word in w for w in load_part(stl(trimesh.creation.box((size, size, size))), "stl").warnings)


def test_repairs_damaged_scan():
    part, _ = analyzed("noisy_soup")
    assert part.mesh.is_watertight and part.mesh.volume > 0
    assert any(r.key == "repair.holes" and r.values["n"] == 3 for r in part.repairs)
    assert any("fragment" in r for r in part.repairs)
    assert abs(part.mesh.volume - 56_035) / 56_035 < 0.02


def test_open_box_is_closed():
    box = trimesh.creation.box((20, 20, 20))
    box.update_faces(np.arange(len(box.faces)) > 1)
    part = load_part(stl(box), "stl")
    assert part.mesh.is_watertight and abs(part.mesh.volume - 8000) < 1


def test_inverted_normals():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=10)
    ball.invert()
    assert load_part(stl(ball), "stl").mesh.volume > 0


def test_non_manifold_falls_back_to_wrap():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=15)
    fin = trimesh.Trimesh([[0, 0, 15], *ball.vertices[ball.faces[0]][:2] * 1.0], [[0, 1, 2]], process=False)
    broken = trimesh.util.concatenate([ball, fin, trimesh.Trimesh(ball.vertices[ball.faces[0]] * [1, 1, 1.0001], [[0, 1, 2]], process=False)])
    part = load_part(stl(broken), "stl")
    assert part.mesh.is_watertight
    assert abs(part.mesh.volume / ball.volume - 1) < 0.05


def test_overlapping_solids_are_merged():
    a = trimesh.creation.box((20, 20, 20))
    b = a.copy().apply_translation((10, 0, 0))
    assert abs(load_part(stl(trimesh.util.concatenate([a, b])), "stl").mesh.volume - 12_000) < 5


def test_closed_cavity_is_filled_with_warning():
    inner = trimesh.creation.box((10, 10, 10))
    inner.invert()
    part = load_part(stl(trimesh.util.concatenate([trimesh.creation.box((30, 30, 30)), inner])), "stl")
    assert abs(part.mesh.volume - 27_000) < 5
    assert any(w.key == "warn.cavity" for w in part.warnings)


@pytest.mark.parametrize("data,extension", [
    (b"", "stl"), (b"solid nothing here at all, really", "stl"), (b"\x00" * 200, "stl"), (b"\x89PNG" + b"\0" * 300, "obj"),
    (b"PK\x03\x04 pas une archive", "3mf"), (b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "obj"), (b"x" * 50, "exe"),
])
def test_rejects_garbage(data, extension):
    with pytest.raises(MoldError):
        load_part(data, extension)


def test_rejects_flat_mesh():
    plane = trimesh.Trimesh([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]], [[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]], process=False)
    with pytest.raises(MoldError):
        load_part(stl(plane), "stl")


def make_3mf(model: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("3D/3dmodel.model", model)
    return buffer.getvalue()


def test_rejects_xml_entities_and_zip_bomb(monkeypatch):
    with pytest.raises(MoldError, match="XML"):
        load_part(make_3mf(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><model/>'), "3mf")
    monkeypatch.setattr("core.loader.MAX_3MF_UNCOMPRESSED", 1_000_000)
    with pytest.raises(MoldError, match="too large once unpacked"):
        load_part(make_3mf(b" " * 2_000_000), "3mf")


def test_names_are_sanitized():
    assert display_name("../../etc/passwd.stl") == "Passwd"
    assert "<" not in display_name("<script>alert(1)</script>.stl")
    assert display_name("....stl") and slug("../é à/..") == "e-a"
