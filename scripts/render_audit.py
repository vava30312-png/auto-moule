"""Audit visuel : planches 3D, coupes exactes, zooms et fiche PDF dans audit/renders/.

    python scripts/render_audit.py                 # toutes les pièces, en parallèle
    python scripts/render_audit.py sphere cup_with_handle
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
import shapely.geometry as sg  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from core import meshops as mo  # noqa: E402
from core.exporter import display_name  # noqa: E402
from core.params import MoldParams  # noqa: E402
from core.pdf_sheet import build_sheet  # noqa: E402
from core.pipeline import build_kit, load_and_analyze  # noqa: E402
from softrender import render  # noqa: E402

OUT = ROOT / "audit" / "renders"
FONT = str(ROOT / "core" / "fonts" / "Archivo-600.ttf")
COLORS = {"moule_haut": (120, 160, 205), "moule_bas": (205, 170, 110), "coque_A": (120, 160, 205),
          "coque_B": (205, 170, 110), "socle": (125, 180, 140), "noyau": (183, 154, 214), "piece_maitresse": (215, 215, 220)}
SILICONE = (236, 150, 170)


def color(part) -> tuple:
    return COLORS[part.name]


def items(kit, spread=0.0, skip=()):
    out = []
    for part in kit.parts:
        if part.name in skip:
            continue
        shift = np.array(part.explode) * spread
        out.append((mo.to_trimesh(part.solid.translate(shift.tolist())), color(part)))
    return out


def section_image(kit, plane: str, value: float, size=(900, 700), window=None) -> Image.Image:
    """Coupe 2D exacte. plane = 'x', 'y' (verticales) ou 'z' (horizontale). window = (cx, cy, largeur)."""
    layers = []
    for part in kit.parts:
        layers.append((_cut(part.solid, plane, value), color(part)))
    if kit.mode == "rigid":
        layers.append((_cut(kit.voids, plane, value), (225, 90, 80)))
        layers.append((_cut(mo.to_manifold(kit.piece), plane, value), COLORS["piece_maitresse"]))
    else:
        layers.insert(0, (_cut(kit.voids, plane, value), SILICONE))
    shapes = [p for g, _ in layers for p in mo.polygons(g)]
    if window is None:
        b = np.array([p.bounds for p in shapes])
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        width = 1.08 * max(x1 - x0, (y1 - y0) * size[0] / size[1])
    else:
        cx, cy, width = window
    k = 2 * size[0] / width
    image = Image.new("RGB", (2 * size[0], 2 * size[1]), (246, 247, 248))
    draw = ImageDraw.Draw(image)
    px = lambda ring: [(size[0] + (x - cx) * k, size[1] - (y - cy) * k) for x, y in ring.coords]  # noqa: E731
    for geometry, rgb in layers:
        for poly in sorted(mo.polygons(geometry), key=lambda p: -p.area):
            mask = Image.new("L", image.size, 0)
            pen = ImageDraw.Draw(mask)
            pen.polygon(px(poly.exterior), fill=255)
            for hole in poly.interiors:
                pen.polygon(px(hole), fill=0)
            image.paste(rgb, mask=mask)
            for ring in (poly.exterior, *poly.interiors):
                draw.line(px(ring), fill=(40, 44, 52), width=2)
    step = 10 if width > 30 else 1
    draw.line([(40, 2 * size[1] - 40), (40 + step * k, 2 * size[1] - 40)], fill=(0, 0, 0), width=6)
    draw.text((40, 2 * size[1] - 90), f"{step} mm", fill=(0, 0, 0), font=ImageFont.truetype(FONT, 34))
    return image.resize(size, Image.LANCZOS)


def _cut(solid, plane, value):
    if plane == "z":
        return mo.section(solid, value)
    if plane == "y":
        return mo.section_xz(solid, value)
    return mo.section_xz(solid.rotate([0, 0, -90]), -value)  # x = cste, vue (y, z)


def sheet(path: Path, title: str, panels, columns=3) -> None:
    w, h = panels[0][1].size
    rows = -(-len(panels) // columns)
    page = Image.new("RGB", (columns * w, rows * (h + 34) + 50), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    draw.text((16, 10), title, fill=(20, 24, 30), font=ImageFont.truetype(FONT, 26))
    for i, (caption, image) in enumerate(panels):
        x, y = (i % columns) * w, 50 + (i // columns) * (h + 34)
        page.paste(image, (x, y + 30))
        draw.text((x + 12, y + 4), caption, fill=(60, 66, 76), font=ImageFont.truetype(FONT, 19))
    page.save(path)


def silicone_sheets(name, kit) -> None:
    g, S = kit.guides, (700, 560)
    z_mid = float(kit.piece.bounds.mean(axis=0)[2])
    s = kit.stats
    sheet(OUT / f"{name}_silicone.png",
          f"{name} · coffrage silicone · {s['saved_pct']:.0f} % économisés · {s['silicone_mass_g']:.0f} g · paroi mini {s['min_silicone_mm']:.2f} mm",
          [("Assemblé", render(items(kit), size=S)),
           ("Éclaté", render(items(kit, 1.0), size=S)),
           ("Coque A, côté cavité", render([items(kit)[0]], -80, 22, S)),
           ("Coupe x = 0 (traverse le joint)", section_image(kit, "x", 0.0, S)),
           ("Coupe y = 6 (dans la coque A)", section_image(kit, "y", 6.0, S)),
           ("Coupe horizontale", section_image(kit, "z", z_mid, S))])
    hx, hz = max(g["holes"], key=lambda h: h[0])
    zc = hz
    sheet(OUT / f"{name}_silicone_zooms.png", f"{name} · zooms coffrage", [
        ("Bride, vis et languette (coupe z)", section_image(kit, "z", zc, S, (hx - 4, 0, 34))),
        ("Socle et nervure (coupe x = 0)", section_image(kit, "x", 0.0, S, (_edge(kit, g["z_low"] + 4), g["z_low"] + 6, 34))),
        ("Col et ressaut de niveau", section_image(kit, "x", 0.0, S, (0, g["z_fill"], 80))),
        ("Bride 3D, coque A", render([items(kit)[0]], -80, 18, S, center=[hx, 0, hz], span=42)),
        ("Bride 3D, écrous coque B", render([items(kit)[1]], -80, 18, S, center=[hx, -5, hz], span=42)),
        ("Socle", render([items(kit)[2]], -60, 30, S)),
    ])


def _edge(kit, z) -> float:
    base = next(p for p in kit.parts if p.name == "socle")
    return mo.section(base.solid, z).bounds[3]


def rigid_sheets(name, kit) -> None:
    g, S = kit.guides, (700, 560)
    upper, lower = kit.parts
    turned = mo.to_trimesh(upper.solid.rotate([180, 0, 0]))
    sy = g["sprues"][0][1]
    vents = g["vents"]
    s = kit.stats
    sheet(OUT / f"{name}_rigid.png",
          f"{name} · moule rigide · {s['vents']} évent(s) · {s['cores']} noyau(x) · fermeture {100 * s['closure_error']:.3f} %",
          [("Assemblé", render(items(kit), size=S)),
           ("Éclaté", render(items(kit, 1.0) + [(kit.piece, (215, 215, 220))], size=S)),
           ("Moitié haute, posée pour l'impression", render([(turned, color(upper))], -55, 40, S)),
           ("Moitié basse", render([(mo.to_trimesh(lower.solid), color(lower))], -55, 40, S)),
           ("Coupe par la cheminée", section_image(kit, "y", sy, S)),
           ("Coupe au plan de joint (+1 mm)", section_image(kit, "z", g["joint"] + 1.0, S))])
    (kx, ky), (cx, cy) = g["keys"][0], g["keys"][1]
    px, py = g["pry"][0]
    vent = vents[0] if vents else g["sprues"][0]
    zoom = [
        ("Clé rectangulaire (coupe y)", section_image(kit, "y", ky, S, (kx, g["joint"] + 1, 22))),
        ("Clé conique (coupe y)", section_image(kit, "y", cy, S, (cx, g["joint"] + 1, 22))),
        ("Évent / pièce (coupe y)" if vents else "Cheminée / pièce (coupe y)", section_image(kit, "y", vent[1], S, (vent[0], vent[2], 26))),
        ("Clé rectangulaire 3D", render([(mo.to_trimesh(lower.solid), color(lower))], -130, 35, S, center=[kx, ky, g["joint"]], span=26)),
        ("Encoche levier 3D", render([(mo.to_trimesh(lower.solid), color(lower))], 200, 30, S, center=[px, py, g["joint"]], span=34)),
        ("Encoche levier assemblée (coupe)", section_image(kit, "y", py, S, (px + 6, g["joint"], 30)) if abs(px) > abs(py)
         else section_image(kit, "x", px, S, (py + (6 if py < 0 else -6), g["joint"], 30))),
    ]
    sheet(OUT / f"{name}_rigid_zooms.png", f"{name} · zooms moule rigide", zoom)


def pdf_png(name, kit, params, analysis) -> None:
    data = build_sheet(kit, params, analysis, display_name(name))
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        doc[0].get_pixmap(dpi=130).save(OUT / f"{name}_{kit.mode}_fiche.png")


def audit(job) -> str:
    name, mode = job
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    part, analysis = load_and_analyze((ROOT / "samples" / f"{name}.stl").read_bytes(), "stl")
    params = MoldParams(mode=mode)
    kit = build_kit(part.mesh, analysis, params)
    (rigid_sheets if mode == "rigid" else silicone_sheets)(name, kit)
    pdf_png(name, kit, params, analysis)
    return f"{name} {mode}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--mode", choices=("rigid", "silicone"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = args.names or sorted(p.stem for p in (ROOT / "samples").glob("*.stl"))
    jobs = [(n, m) for n in names for m in ("rigid", "silicone") if args.mode in (None, m)]
    with ProcessPoolExecutor(min(5, len(jobs))) as pool:
        for done in pool.map(audit, jobs):
            print("rendu", done, flush=True)


if __name__ == "__main__":
    main()
