"""Vignettes détourées des pièces d'exemple pour la page d'accueil (web/thumbs/)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

import core  # noqa: E402,F401  (filtre les faux avertissements Accelerate)
import softrender  # noqa: E402

NAMES = ("cosplay_mask", "demon_horn", "figurine", "cup_with_handle", "puck_relief", "internal_pocket")

if __name__ == "__main__":
    out = ROOT / "web" / "thumbs"
    out.mkdir(exist_ok=True)
    softrender.BACKGROUND = (255, 0, 255)
    for name in NAMES:
        mesh = trimesh.load(ROOT / "samples" / f"{name}.stl")
        image = np.asarray(softrender.render([(mesh, (214, 224, 232))], -115 if name == "figurine" else -60, 22 if name == "figurine" else 32, (720, 720))).astype(float)
        # Le fond magenta donne l'opacité : pièce et ombrage sont presque neutres (R ≈ V).
        alpha = np.clip(1 - (np.minimum(image[..., 0], image[..., 2]) - image[..., 1]) / 235, 0, 1)
        color = np.where(alpha[..., None] > 0.02, (image - (1 - alpha[..., None]) * softrender.BACKGROUND) / np.maximum(alpha[..., None], 0.02), 0)
        rgba = np.dstack([np.clip(color, 0, 255), 255 * alpha]).astype(np.uint8)
        Image.fromarray(rgba).resize((240, 240), Image.LANCZOS).save(out / f"{name}.png", optimize=True)
        print(name)
