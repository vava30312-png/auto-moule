"""Archive livrée au client : STL, 3MF, fiche PDF et notice."""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from functools import partial

import trimesh

from . import meshops as mo
from .analyzer import Analysis
from .i18n import render, tr
from .kit import FILES, Kit
from .params import MoldParams
from .pdf_sheet import build_sheet, grams

SHEET_NAME = "casting_sheet.pdf"


def display_name(filename: str) -> str:
    """Nom lisible tiré du fichier envoyé, sans chemin ni caractère de contrôle."""
    stem = re.split(r"[\\/]", filename)[-1].rsplit(".", 1)[0]
    stem = "".join(ch if unicodedata.category(ch)[0] in "LNP" or ch == " " else " " for ch in stem)
    stem = re.sub(r"[<>&\"'`|:*?]+", " ", stem.replace("_", " "))
    stem = re.sub(r"\s+", " ", stem).strip(" .")[:48]
    return (stem[:1].upper() + stem[1:]) or "Part"


def slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-") or "part"


def build_zip(kit: Kit, params: MoldParams, analysis: Analysis, title: str, lang: str = "en", site: str = "") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for part in kit.parts:
            archive.writestr(f"STL/{part.filename}", mo.stl_bytes(part.mesh))
        for name, content in build_3mf(kit, params.bed_mm).items():
            archive.writestr(name, content)
        archive.writestr(SHEET_NAME, build_sheet(kit, params, analysis, title, lang, site=site))
        archive.writestr("README.txt", ("\ufeff" + _readme(kit, params, title, lang, site)).encode("utf-8"))  # BOM : Bloc-notes lit alors tous les alphabets
    return buffer.getvalue()


def build_3mf(kit: Kit, bed: float, gap: float = 6.0) -> dict[str, bytes]:
    """Un fichier 3MF par plateau (rangement en étagères), en millimètres, pièces posées sur z = 0."""
    plates: list[list] = []
    x = y = depth = 0.0
    for part in sorted(kit.parts, key=lambda p: -p.mesh.extents[1]):
        w, d, _ = part.mesh.extents
        if plates and x + w > bed:                      # étagère suivante
            x, y, depth = 0.0, y + depth + gap, 0.0
        if not plates or y + d > bed:                   # plateau suivant
            plates.append([])
            x = y = depth = 0.0
        plates[-1].append((part, x + w / 2, y + d / 2))
        x, depth = x + w + gap, max(depth, d)
    files = {}
    for i, plate in enumerate(plates, 1):
        scene = trimesh.Scene()
        for part, cx, cy in plate:
            mesh = trimesh.Trimesh(part.mesh.vertices, part.mesh.faces, process=False)
            scene.add_geometry(mesh, node_name=FILES[part.name], geom_name=FILES[part.name], transform=trimesh.transformations.translation_matrix([cx, cy, 0]))
        scene.units = "millimeter"
        files["complete_kit.3mf" if len(plates) == 1 else f"plate_{i}.3mf"] = scene.export(file_type="3mf")
    return files


def _readme(kit: Kit, params: MoldParams, title: str, lang: str, site: str) -> str:
    s, t = kit.stats, partial(tr, lang)
    g = partial(grams, lang=lang)
    steep = [p.label for p in kit.parts if p.overhang_mm2 and p.name != "piece_maitresse"]
    lines = [f"AUTO-MOULE: {title}", *([site] if site else []), "", t("readme.contents")]
    lines += [f"  STL/{p.filename}: {render(p.label, lang)}" for p in kit.parts]
    lines += [f"  *.3mf: {t('readme.3mf', bed=params.bed_mm)}", f"  {SHEET_NAME}: {t('readme.sheet')}", ""]
    if kit.mode != "rigid":
        lines.append(t("readme.silicone", a=g(s["mix_a_g"]), b=g(s["mix_b_g"])))
        if kit.mode == "silicone":
            lines.append(t("readme.hardware", n=s["screws"]))
        lines.append(t("readme.next", v=s["cast_volume_cm3" if kit.mode == "duo" else "part_volume_cm3"]))
        if kit.mode == "duo":
            lines.append(t("readme.clamp"))
    else:
        lines += [t("readme.cast", v=s["cast_volume_cm3"], g=g(s["cast_mass_g"])), t("readme.clamp")]
    lines += ["", t("readme.print"), t("readme.oriented_supports", parts=steep) if steep else t("readme.oriented"),
              *([t("readme.clearance", c=params.clearance_mm)] if kit.mode in ("silicone", "rigid") else []), "", t("readme.untested")]
    if kit.mode == "silicone":
        lines.append(t("readme.base"))
    if kit.warnings:
        lines += ["", t("readme.notes")] + [f"  - {render(w, lang)}" for w in kit.warnings]
    return "\r\n".join(lines) + "\r\n"
