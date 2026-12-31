from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.params import MoldParams  # noqa: E402
from core.pipeline import build_kit, load_and_analyze  # noqa: E402

SAMPLES = ROOT / "samples"
CORE = ("figurine", "sphere", "puck_relief", "cone_offset", "cup_with_handle", "internal_pocket")
TORTURE = ("thin_wall", "noisy_soup", "organic_blob", "tiny_twist", "torus_knot")


@pytest.fixture(scope="session", autouse=True)
def samples_exist():
    if not all((SAMPLES / f"{n}.stl").is_file() for n in CORE + TORTURE):
        from samples.generate_samples import main

        main()


@lru_cache(maxsize=None)
def analyzed(name: str):
    return load_and_analyze((SAMPLES / f"{name}.stl").read_bytes(), "stl")


@lru_cache(maxsize=None)
def kit(name: str, mode: str, **params):
    part, analysis = analyzed(name)
    return build_kit(part.mesh, analysis, MoldParams(mode=mode, **params))
