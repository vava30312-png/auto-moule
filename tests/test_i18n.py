"""Langues : catalogues complets, mêmes valeurs partout, fiche lisible d'une page dans chacune."""
import json
import re

import pymupdf
import pytest

from conftest import ROOT, analyzed, kit
from core.i18n import LANGUAGES, SLOT, Text, catalog, load, number, pack, render
from core.params import MoldParams
from core.pdf_sheet import build_sheet

SOURCES = [*(ROOT / "core").glob("*.py"), *(ROOT / "web").glob("*.js"), ROOT / "web" / "index.html", ROOT / "scripts" / "build.py"]


@pytest.mark.parametrize("lang", LANGUAGES)
def test_catalog_matches_english(lang):
    english, words = catalog("en"), catalog(lang)
    assert list(words) == list(english)
    for key, text in english.items():
        assert words[key] or key == "num.group", key
        for pattern in (SLOT, re.compile(r"</?b>")):
            assert sorted(m[0] for m in pattern.finditer(words[key])) == sorted(m[0] for m in pattern.finditer(text)), key


def test_every_key_exists_and_serves():
    source = "\n".join(p.read_text(encoding="utf-8") for p in SOURCES)
    keys = set(catalog("en"))
    families = {k.split(".")[0] for k in keys}
    used = {k for k in re.findall(r"""["'`]([a-z]+\.[a-z0-9_]+)["'`]""", source) if k.split(".")[0] in families and not k.endswith(("_", ".json", ".npz"))}
    dynamic = tuple(re.findall(r"""["'`]([a-z]+\.[a-z_]*)(?:\$?\{)""", source))
    assert used <= keys, used - keys
    unused = {k for k in keys - used if not k.startswith((*dynamic, "pdf.mode_", "lang."))}
    assert not unused, unused


def test_same_languages_in_browser():
    script = (ROOT / "web" / "i18n.js").read_text(encoding="utf-8")
    listed = dict(re.findall(r'(\w\w): "([^"]+)"', script))
    assert listed == {lang: catalog(lang)["lang.name"] for lang in LANGUAGES}


def test_text_travels_and_translates():
    message = Text("warn.bed", bed=180, parts=[Text("part.coque_A"), Text("part.socle")])
    assert message == "Too big for a 180 mm bed: Shell A, Base. You need a larger printer or a smaller part."
    back = load(json.loads(json.dumps(pack(message))))
    assert back == message and "Coque A" in render(back, "fr") and "180" in render(back, "fr")
    assert (number(1234.5, 1, "en"), number(1234.5, 1, "de"), number(1234.5, 1, "fr")) == ("1,234.5", "1.234,5", "1\u00a0234,5")


@pytest.mark.parametrize("mode", ["silicone", "rigid"])
@pytest.mark.parametrize("lang", LANGUAGES)
def test_sheet_in_every_language(lang, mode):
    part, analysis = analyzed("torus_knot")
    with pymupdf.open(stream=build_sheet(kit("torus_knot", mode), MoldParams(mode=mode), analysis, "Piece", lang), filetype="pdf") as document:
        assert len(document) == 1
        page = document[0]
        read = "".join(page.get_text().split()).replace("\u00a0", "")
        blocks = [b for b in page.get_text("blocks") if b[4].strip()]
        assert "".join(catalog(lang)["pdf.title"].split()) in read and "\ufffd" not in read
        assert all(b[0] >= 30 and b[2] <= page.rect.width - 30 and b[3] <= page.rect.height - 25 for b in blocks)
        for i, a in enumerate(blocks):  # aucun texte ne se superpose
            for b in blocks[:i]:
                overlap = pymupdf.Rect(a[:4]) & pymupdf.Rect(b[:4])
                assert overlap.is_empty or overlap.height < 3 or overlap.width < 3, (a[4][:40], b[4][:40])
