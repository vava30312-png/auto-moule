"""Ce que le navigateur demande au moteur : ouvrir une pièce, calculer un moule, recevoir aperçus et archive."""
import io
import json
import struct
import zipfile

import numpy as np
import pytest
import trimesh

from conftest import SAMPLES
from core import meshops as mo
from core import session
from core.vents import PEAK_FACES, find_peaks

SITE = "https://moule.example/"


def ask(action, *args):
    text, files = session.answer(action, *args)
    return json.loads(text), files


def opened(name="cone_offset"):
    return ask("open", (SAMPLES / f"{name}.stl").read_bytes(), "Ma pièce.stl", "mm")


@pytest.mark.parametrize("mode,parts", [("silicone", {"coque_A", "coque_B", "socle", "silicone"}), ("rigid", {"moule_haut", "moule_bas"})])
def test_open_then_build(mode, parts):
    job, files = opened()
    assert job["name"] == "Ma pièce" and 0 <= job["score"] <= 100 and files["piece"][:4] == b"AMP1"
    kit, files = ask("build", json.dumps({"mode": mode}), "fr", SITE)
    assert parts <= set(files) and kit["filename"] == f"auto-moule_ma-piece_{mode}.zip"
    for name in parts:
        magic, vertices, faces, masked = struct.unpack("<4sIII", files[name][:16])
        assert magic == b"AMP1" and len(files[name]) == 16 + 12 * vertices + 12 * faces and not masked
    with zipfile.ZipFile(io.BytesIO(files["zip"])) as archive:
        stl = [n for n in archive.namelist() if n.endswith(".stl")]
        assert len(stl) == len(kit["parts"]) and "casting_sheet.pdf" in archive.namelist()
        assert all(trimesh.load(io.BytesIO(archive.read(n)), file_type="stl").is_watertight for n in stl)
        assert SITE in archive.read("README.txt").decode("utf-8-sig")


def test_refusals_travel_as_keys():
    assert ask("open", b"pas un stl" * 50, "x.stl", "mm")[0]["error"]["key"] == "err.bad_stl"
    opened()
    for wrong in ({"mode": "x"}, {"wall_mm": 99}, {"shrinkage_pct": float("nan")}):
        assert ask("build", json.dumps(wrong), "en", SITE)[0]["error"]["key"] == "err.setting"


def visor(faces: int) -> trimesh.Trimesh:
    """Demi-casque percé d'une visière, bruité et très détaillé : la forme qui faisait échouer la version précédente."""
    ball = mo.M.sphere(100, 4 * round((faces / 2) ** 0.5 / 2 + 1))
    shell = (ball - mo.M.sphere(94, 128)).trim_by_plane([0, 1, 0], 0)
    slot = mo.M.cube([110, 200, 30], True).translate([0, 60, 20])
    return mo.to_trimesh(shell - slot)


def test_dense_open_helmet():
    mesh = visor(250_000)
    assert len(mesh.faces) > 100_000
    light = mo.reduce(mesh, PEAK_FACES)
    assert len(light.faces) <= PEAK_FACES and np.abs(light.bounds - mesh.bounds).max() < 0.01 * mesh.extents.max()
    assert find_peaks(mesh, [0, 0, 1])
    job, _ = ask("open", mesh.export(file_type="stl"), "casque.stl", "mm")
    assert job["triangles"] == len(mesh.faces)
    kit, files = ask("build", json.dumps({"mode": "rigid"}), "en", SITE)
    assert "error" not in kit and files["zip"]
