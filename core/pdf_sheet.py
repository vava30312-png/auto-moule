"""Fiche de coulée A4, une page : coupe exacte, pesées, étapes, réglages d'impression."""
from __future__ import annotations

import io
import re
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from . import meshops as mo
from .analyzer import Analysis
from .i18n import number, render, tr
from .kit import Kit
from .materials import SILICONES
from .params import MoldParams

FONTS = Path(__file__).parent / "fonts"
WIDE_FONT = "Fallback"  # Droid Sans Fallback (licence Apache 2.0) : cyrillique, polonais, chinois, japonais, coréen
WIDE_LANGUAGES = {"pl", "ru", "zh", "ja", "ko"}
INK, SOFT, RULE = HexColor("#16202b"), HexColor("#5b6875"), HexColor("#cfd6dd")
PANEL, PINK, PINK_INK = HexColor("#eef2f5"), HexColor("#f2a3b8"), HexColor("#a8274f")
STEEL, SAND, SAGE, PALE = HexColor("#86a8cc"), HexColor("#dcb87a"), HexColor("#8fbf9f"), HexColor("#e6e8ec")
PLUM = HexColor("#b79ad6")
MARGIN = 15 * mm
WIDTH, HEIGHT = A4


def _fonts() -> None:
    if "Archivo" not in pdfmetrics.getRegisteredFontNames():
        for name, weight in (("Archivo", 400), ("Archivo-Semi", 600), ("Archivo-Bold", 700)):
            pdfmetrics.registerFont(TTFont(name, FONTS / f"Archivo-{weight}.ttf"))
        pdfmetrics.registerFont(TTFont(WIDE_FONT, FONTS / "DroidSansFallback.ttf"))


class Sheet(Canvas):
    """Page dans une langue donnée : traduit, choisit la police, réduit ce qui déborderait."""

    def __init__(self, buffer, lang: str, scale: float):
        super().__init__(buffer, pagesize=A4, pageCompression=1)
        self.lang, self.scale = lang, scale
        self.t, self.n, self.g = partial(tr, lang), partial(number, lang=lang), partial(grams, lang=lang)

    def font(self, text: str, font: str) -> str:
        known = pdfmetrics.getFont("Archivo").face.charToGlyph
        wide = self.lang in WIDE_LANGUAGES or any(ord(ch) not in known for ch in text if ch > " ")
        return WIDE_FONT if wide else font


def grams(value: float, lang: str = "en") -> str:
    return number(value, 1 if value < 100 else 0, lang) + "\u00a0g"


def filament_grams(kit: Kit) -> float:
    """Moule seul, sans la pièce maîtresse."""
    return sum(_part_grams(p) for p in kit.parts if p.name != "piece_maitresse")


def master_grams(kit: Kit) -> float:
    return sum(_part_grams(p) for p in kit.parts if p.name == "piece_maitresse")


def _part_grams(part) -> float:
    """Estimation : 4 périmètres de 0,4 mm, 15 % de remplissage, PLA/PETG à 1,25 g/cm³."""
    volume = part.mesh.volume
    skin = min(part.mesh.area * 1.6 * 0.92, volume)
    return (skin + 0.15 * (volume - skin)) / 1000 * 1.25


def build_sheet(kit: Kit, params: MoldParams, analysis: Analysis, title: str, lang: str = "en", today: date | None = None, site: str = "") -> bytes:
    """Une seule page, quelle que soit la longueur des textes : on réduit le corps jusqu'à ce que tout tienne."""
    _fonts()
    for scale in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        data, fits = _draw_sheet(kit, params, analysis, title, lang, today or date.today(), scale, site)
        if fits:
            break
    return data


def _draw_sheet(kit, params, analysis, title, lang, today, scale, site) -> tuple[bytes, bool]:
    buffer = io.BytesIO()
    c = Sheet(buffer, lang, scale)
    c.setTitle(f"{c.t('pdf.title')}: {title}")
    c.setAuthor("Auto-Moule")
    _header(c, kit, title, today, site)
    top = HEIGHT - 42 * mm
    left, right = MARGIN, MARGIN + 98 * mm
    drawing_bottom = _drawing(c, kit, left, top, 92 * mm, 82 * mm)
    side_bottom = _numbers(c, kit, params, right, top, WIDTH - MARGIN - right)
    y = min(drawing_bottom, side_bottom) - 9 * mm
    steps_bottom = _steps(c, kit, params, left, y, 92 * mm)
    settings_bottom = _settings(c, kit, params, analysis, right, y, WIDTH - MARGIN - right)
    files_bottom = _files(c, kit, right, settings_bottom - 6 * mm, WIDTH - MARGIN - right)
    fits = _footer(c, kit, min(steps_bottom, files_bottom) - 4 * mm)
    c.showPage()
    c.save()
    return buffer.getvalue(), fits


def _text(c, x, y, text, size=9.0, font="Archivo", color=INK, right=False) -> None:
    name = c.font(text, font)
    pen = c.beginText()
    pen.setFont(name, size)
    pen.setFillColor(color)
    if name == WIDE_FONT and font != "Archivo":  # police sans graisse : on épaissit le trait
        c.setStrokeColor(color)
        c.setLineWidth(0.028 * size)
        pen.setTextRenderMode(2)
    pen.setTextOrigin(x - (pdfmetrics.stringWidth(text, name, size) if right else 0), y)
    pen.textOut(text)
    pen.setTextRenderMode(0)
    c.drawText(pen)


def _width(c, text: str, font: str, size: float) -> float:
    return pdfmetrics.stringWidth(text, c.font(text, font), size)


def _shrink(c, text: str, font: str, size: float, width: float) -> float:
    """Corps qui fait tenir le texte dans la largeur."""
    return min(size, size * width / max(_width(c, text, font, size), 1e-6))


def _fit(c, text: str, font: str, size: float, width: float) -> str:
    if _width(c, text, font, size) <= width:
        return text
    while text and _width(c, text + "…", font, size) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def _flow(c, text: str, size: float, color=INK) -> Paragraph:
    plain = re.sub(r"</?b>", "", text)
    font = c.font(plain, "Archivo")
    if font == WIDE_FONT:
        text = text.replace("<b>", f'<font color="{PINK_INK.hexval()}">').replace("</b>", "</font>")
    else:
        text = text.replace("<b>", '<font name="Archivo-Bold">').replace("</b>", "</font>")
    wrap = "CJK" if c.lang in ("zh", "ja") else None
    return Paragraph(text, ParagraphStyle("p", fontName=font, fontSize=size, leading=size * 1.36, textColor=color, alignment=TA_LEFT, wordWrap=wrap))


def _paragraph(c, x, top, width, text, size=8.6, color=INK) -> float:
    p = _flow(c, text, size, color)
    _, height = p.wrap(width, 1000)
    p.drawOn(c, x, top - height)
    return top - height


def _header(c, kit: Kit, title: str, today: date, site: str) -> None:
    _text(c, MARGIN, HEIGHT - 23 * mm, _fit(c, title, "Archivo-Bold", 22, 125 * mm), 22, "Archivo-Bold")
    subtitle = f"{c.t('pdf.title')}: {c.t('pdf.mode_' + kit.mode)}" if c.lang != "fr" else f"{c.t('pdf.title')} : {c.t('pdf.mode_' + kit.mode)}"
    _text(c, MARGIN, HEIGHT - 30 * mm, subtitle, 10.5, color=SOFT)
    _text(c, WIDTH - MARGIN, HEIGHT - 23 * mm, "Auto-Moule", 10.5, "Archivo-Semi", right=True)
    if site:  # la fiche circule d'atelier en atelier : elle dit où trouver l'outil
        shown = _fit(c, re.sub(r"^https?://|/$", "", site), "Archivo", 8.5, 80 * mm)
        _text(c, WIDTH - MARGIN, HEIGHT - 17 * mm, shown, 8.5, color=SOFT, right=True)
        c.linkURL(site, (WIDTH - MARGIN - 80 * mm, HEIGHT - 24 * mm, WIDTH - MARGIN, HEIGHT - 14 * mm))
    _text(c, WIDTH - MARGIN, HEIGHT - 30 * mm, today.strftime(c.t("date.format")), 10.5, color=SOFT, right=True)
    c.setStrokeColor(INK)
    c.setLineWidth(1.2)
    c.line(MARGIN, HEIGHT - 34 * mm, WIDTH - MARGIN, HEIGHT - 34 * mm)


# --- Coupe --------------------------------------------------------------------------------

def _cut(solid, kit: Kit):
    if kit.mode == "silicone":  # plan perpendiculaire au joint des coques
        return mo.section_xz(solid.rotate([0, 0, -90]), -_cut_position(kit))
    return mo.section_xz(solid, _cut_position(kit))


def _cut_position(kit: Kit) -> float:
    if kit.mode == "rigid":
        return kit.guides["sprues"][0][1]
    if kit.mode in ("duo", "tray"):
        return kit.guides["cut_y"]
    return kit.guides["neck"][0] if kit.stats["seated"] else kit.guides["formers"][0][0]


def _drawing(c, kit: Kit, x, top, width, height) -> float:
    c.setFillColor(PANEL)
    c.roundRect(x, top - height, width, height, 2.5 * mm, stroke=0, fill=1)
    piece = mo.to_manifold(kit.piece)
    fills = {"coque_A": STEEL, "coque_B": SAND, "socle": SAGE, "noyau": PLUM, "moule_haut": STEEL, "moule_bas": SAND, "bac": STEEL, "plaque_haut": STEEL, "plaque_bas": SAND}
    layers = [(_cut(kit.voids, kit), PINK)]
    layers += [(_cut(p.solid, kit), fills[p.name]) for p in kit.parts if p.name in fills]
    if kit.mode != "tray":  # dans un bac, la pièce fait corps avec le fond
        layers.append((_cut(piece, kit), PALE))
    box = np.array([p.bounds for g, _ in layers for p in mo.polygons(g)])
    x0, y0, x1, y1 = box[:, 0].min(), box[:, 1].min(), box[:, 2].max(), box[:, 3].max()
    pad, legend = 6 * mm, 13 * mm
    k = min((width - 2 * pad) / (x1 - x0), (height - legend - 1.6 * pad) / (y1 - y0))
    ox = x + width / 2 - k * (x0 + x1) / 2
    oy = top - 0.8 * pad - k * y1 - ((height - legend - 1.6 * pad) - k * (y1 - y0)) / 2
    c.setLineWidth(0.5)
    c.setLineJoin(1)
    for geometry, color in layers:
        for polygon in mo.polygons(geometry):
            path = c.beginPath()
            for ring in (polygon.exterior, *polygon.interiors):
                points = list(ring.simplify(0.02).coords)
                path.moveTo(ox + k * points[0][0], oy + k * points[0][1])
                for px, py in points[1:-1]:
                    path.lineTo(ox + k * px, oy + k * py)
                path.close()
            c.setFillColor(color)
            c.setStrokeColor(INK)
            c.drawPath(path, stroke=1, fill=1, fillMode=0)
    names = {
        "silicone": [("piece", PALE), ("silicone", PINK), ("coque_A", STEEL), ("coque_B", SAND), ("socle", SAGE), *([("noyau", PLUM)] if kit.stats.get("core_saved_g") else [])],
        "duo": [("piece", PALE), ("silicone", PINK), ("plaque_haut", STEEL), ("plaque_bas", SAND)],
        "tray": [("silicone", PINK), ("bac", STEEL)],
        "rigid": [("piece", PALE), ("cast", PINK), ("moule_haut", STEEL), ("moule_bas", SAND)],
    }[kit.mode]
    names = [(c.t(f"part.{name}"), color) for name, color in names]
    room = width - 8 * mm - len(names) * 7.4 * mm + 3.6 * mm
    size = min(7.8, 7.8 * room / sum(_width(c, name, "Archivo", 7.8) for name, _ in names))
    cursor, base = x + 5 * mm, top - height + 4.6 * mm
    for name, color in names:
        c.setFillColor(color)
        c.setStrokeColor(INK)
        c.setLineWidth(0.5)
        c.rect(cursor, base - 0.4, 2.6 * mm, 2.6 * mm, stroke=1, fill=1)
        _text(c, cursor + 3.8 * mm, base, name, size)
        cursor += 7.4 * mm + _width(c, name, "Archivo", size)
    ratio = k / mm
    scale = f"1:{c.n(1 / ratio, 1)}" if ratio < 1 else f"{c.n(ratio, 1)}:1"
    _text(c, x + 5 * mm, base + 5 * mm, c.t("pdf.scale", scale=scale), 7.8, color=SOFT)
    return top - height


# --- Chiffres -----------------------------------------------------------------------------

def _rows(c, x, top, width, rows, size=9.0, step=5.35 * mm) -> float:
    for label, value in rows:
        both = _width(c, label, "Archivo", size) + _width(c, value, "Archivo-Semi", size)
        fitted = min(size, size * (width - 3 * mm) / both)
        _text(c, x, top - 3.6 * mm, label, fitted, color=SOFT)
        _text(c, x + width, top - 3.6 * mm, value, fitted, "Archivo-Semi", right=True)
        top -= step
        c.setStrokeColor(RULE)
        c.setLineWidth(0.4)
        c.line(x, top, x + width, top)
    return top


def _heading(c, x, top, text) -> float:
    _text(c, x, top - 3.6 * mm, text, 11.5, "Archivo-Bold")
    return top - 6.6 * mm


def _box(c, x, top, width, height) -> None:
    c.setFillColor(HexColor("#fbe4ea"))
    c.roundRect(x, top - height, width, height, 2.5 * mm, stroke=0, fill=1)


def _numbers(c, kit: Kit, params: MoldParams, x, top, width) -> float:
    s, t, n, g = kit.stats, c.t, c.n, c.g
    inner = width - 8 * mm
    if kit.mode != "rigid":
        top = _heading(c, x, top, t("pdf.weigh"))
        box = 27 * mm
        _box(c, x, top, width, box)
        for i, key in enumerate(("a", "b")):
            at, value = x + 4 * mm + i * width / 2, g(s[f"mix_{key}_g"])
            _text(c, at, top - 6.5 * mm, t(f"mix.{key}"), 9, color=SOFT)
            _text(c, at, top - 15 * mm, value, _shrink(c, value, "Archivo-Bold", 20, width / 2 - 6 * mm), "Archivo-Bold", PINK_INK)
        total = t("pdf.total", g=g(s["mix_total_g"]), ratio=params.mix_ratio)
        _text(c, x + 4 * mm, top - 22.4 * mm, total, _shrink(c, total, "Archivo", 8.2, inner))
        rows = [
            (t("pdf.in_mold"), f"{n(s['silicone_volume_cm3'], 1)} cm³, {g(s['silicone_mass_g'])}"),
            *_product(c, params),
            *([(t("pdf.same_box"), g(s["naive_mass_g"])),
               (t("pdf.saving"), t("pdf.saving_value", pct=s["saved_pct"], g=g(s["saved_g"])) if s["saved_pct"] >= 5 else t("pdf.saving_none"))]
              if kit.mode == "silicone" else []),
            (t("field.thickness"), t("pdf.thickness_value", t=params.silicone_thickness_mm, min=s["min_silicone_mm"])),
            (t("pdf.next_volume"), f"{n(s['part_volume_cm3'], 1)} cm³"),
            *([(t("field.copies"), str(s["copies"]))] if kit.mode == "tray" else []),
            *([(t("fact.cast"), f"{n(s['cast_volume_cm3'], 1)} cm³"), (t("fact.vents"), f"{s['sprues']} / {s['vents']}")] if kit.mode == "duo" else []),
            *([(t("field.studs"), f"{s['studs']} × Ø{n(s['stud_mm'][0])} × {n(s['stud_mm'][1], 1)} mm")] if s.get("studs") else []),
        ]
    else:
        top = _heading(c, x, top, t("fact.cast"))
        box = 22 * mm
        _box(c, x, top, width, box)
        _text(c, x + 4 * mm, top - 10 * mm, f"{n(s['cast_volume_cm3'], 1)} cm³", 20, "Archivo-Bold", PINK_INK)
        detail = t("pdf.cast_value", g=g(s["cast_mass_g"]), d=params.cast_density)
        _text(c, x + 4 * mm, top - 17 * mm, detail, _shrink(c, detail, "Archivo", 8.2, inner))
        notched = s["min_wall_mm"] < params.wall_mm - 0.05
        rows = [
            (t("pdf.part_volume"), f"{n(s['part_volume_cm3'], 1)} cm³"),
            (t("pdf.wall"), t("pdf.wall_notch", t=params.wall_mm, min=s["min_wall_mm"]) if notched else f"{n(params.wall_mm, 1)} mm"),
            (t("fact.vents"), f"{s['sprues']} / {s['vents']}"),
            (t("pdf.keys"), t("pdf.keys_value")),
        ]
    rows += [
        (t("pdf.size"), " × ".join(n(v, 1) for v in kit.piece.extents) + " mm"),
        (t("fact.outer"), " × ".join(n(v) for v in s["outer_mm"]) + " mm"),
        (t("field.shrink"), t("fmt.pct", n=n(params.shrinkage_pct, 1))),
        *([(t("field.clearance"), f"{n(params.clearance_mm, 2)} mm")] if kit.mode in ("silicone", "rigid") else []),
    ]
    return _rows(c, x, top - box - 3 * mm, width, rows)


def _product(c, params: MoldParams) -> list[tuple[str, str]]:
    """Produit choisi et ses temps, tant que densité et rapport sont restés ceux de sa notice."""
    if not params.silicone:
        return []
    name, density, ratio, pot, cure = SILICONES[params.silicone]
    if (density, ratio) != (params.silicone_density, params.mix_ratio):
        return []
    return [(c.t("field.silicone"), name), (c.t("pdf.times"), f"{pot} min / {c.n(cure, 0 if cure >= 1 else 1)} h")]


# --- Étapes et réglages -------------------------------------------------------------------

def _steps(c, kit: Kit, params: MoldParams, x, top, width) -> float:
    s, t, g = kit.stats, c.t, c.g
    mix = {"a": g(s["mix_a_g"]), "b": g(s["mix_b_g"])} if kit.mode != "rigid" else {}
    each = {"v": s["part_volume_cm3"], "d": params.cast_density}
    wick = [t("step.wick")] if s.get("wicks") else []
    if kit.mode != "tray" and "cast_volume_cm3" in s:
        pour = t("step.pour_many" if s["sprues"] > 1 else "step.pour_vents" if s["vents"] else "step.pour_sprue", v=s["cast_volume_cm3"], n=s["sprues"])
    if kit.mode == "tray":
        steps = [t("step.box_prepare"), t("step.mix", **mix), t("step.box_pour"), t("step.box_demold"), *wick,
                 t("step.tray_cast", n=s["copies"], g=g(params.cast_density * s["cast_volume_cm3"]), **each), t("step.tray_release")]
    elif kit.mode == "duo":
        steps = [t("step.box_prepare"), t("step.mix", **mix), t("step.box_pour"), t("step.box_demold"), t("step.duo_close"), pour,
                 t("step.duo_open"), t("step.trim")]
    elif kit.mode == "silicone":
        steps = [
            t("step.glue_flat" if s["seated"] else "step.glue_rod"),
            t("step.prepare"),
            t("step.close", n=s["screws"]),
            t("step.seal"),
            *([t("step.core", g=g(s["core_saved_g"]))] if s["core_saved_g"] else []),
            t("step.mix", **mix),
            t("step.pour"),
            t("step.cure"),
            t(("step.cut_line_plug" if s["through_holes"] else "step.cut_line") if s["cuts"] else "step.cut_plug" if s["through_holes"] else "step.cut"),
            *([t("step.studs", n=s["studs"])] if s["studs"] else []),
            *wick,
            *([t("step.core_cast")] if s["core_saved_g"] else []),
            t("step.cast", g=g(params.cast_density * s["part_volume_cm3"]), **each),
        ]
    else:
        steps = [t("step.sand"), t("step.assemble"), t("step.clamp"), pour, t("step.open"), t("step.trim")]
    top = _heading(c, x, top, t("pdf.steps"))
    for i, step in enumerate(steps, 1):
        _text(c, x, top - 3.3 * mm, str(i), 9, "Archivo-Bold")
        top = _paragraph(c, x + 5.5 * mm, top - 0.4 * mm, width - 5.5 * mm, step, 8.4 * c.scale) - 1.1 * mm
    return top


def _settings(c, kit: Kit, params: MoldParams, analysis: Analysis, x, top, width) -> float:
    t, n = c.t, c.n
    top = _heading(c, x, top, t("pdf.print"))
    steep = [p.label for p in kit.parts if p.overhang_mm2 and p.name != "piece_maitresse"]
    mold = filament_grams(kit)
    top = _rows(c, x, top, width, [
        (t("pdf.material"), "PLA / PETG"),
        (t("pdf.nozzle"), f"{n(0.4, 1)} mm / {n(0.16, 2)}–{n(0.2, 2)} mm"),
        (t("pdf.walls"), f"4 / {t('fmt.pct', n=15)}"),
        (t("pdf.supports"), t("pdf.supports_yes", parts=steep) if steep else t("pdf.supports_no")),
        (t("pdf.filament"), t("pdf.filament_value", a=mold, b=master_grams(kit)) if kit.mode == "silicone" else f"{n(mold)} g"),
        (t("pdf.score"), f"{analysis.score}/100"),
    ])
    note = "pdf.note_rigid" if kit.mode == "rigid" else "pdf.note_box" if kit.mode in ("duo", "tray") else "pdf.note_own" if params.shrinkage_pct == 0 else "pdf.note_scaled"
    return _paragraph(c, x, top - 2 * mm, width, t(note), 8.2 * c.scale, SOFT)


def _files(c, kit: Kit, x, top, width) -> float:
    """Encombrement de chaque fichier : permet de vérifier d'un coup d'œil qu'il tient sur le plateau."""
    top = _heading(c, x, top, c.t("pdf.files"))
    return _rows(c, x, top, width, [(p.filename, " × ".join(c.n(v) for v in p.mesh.extents) + " mm") for p in kit.parts])


def _footer(c, kit: Kit, top: float) -> bool:
    """Encadré d'alerte en bas de page. Renvoie faux s'il recouvrirait le reste de la fiche."""
    text = c.t("pdf.before_rigid" if kit.mode == "rigid" else "pdf.before_silicone") + "".join(f"<br/>• {render(w, c.lang)}" for w in kit.warnings)
    bottom, fits = 10 * mm, False
    for size in np.arange(8.2, 6.3 if c.scale > 0.76 else 5.0, -0.2):  # beaucoup d'avertissements : on réduit
        flow = _flow(c, text, size)
        _, height = flow.wrap(WIDTH - 2 * MARGIN - 10 * mm, 1000)
        if bottom + height + 7 * mm <= top:
            fits = True
            break
    c.setFillColor(HexColor("#fff3d6"))
    c.roundRect(MARGIN, bottom, WIDTH - 2 * MARGIN, height + 7 * mm, 2.5 * mm, stroke=0, fill=1)
    flow.drawOn(c, MARGIN + 5 * mm, bottom + 3.5 * mm)
    return fits
