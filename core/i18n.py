"""Textes du produit : une clé et ses valeurs, traduites au dernier moment.

Le moteur ne produit que des `Text`. Le navigateur, la fiche PDF et la notice puisent dans les
mêmes catalogues `web/locales/<langue>.json`. Dans un texte, `{x}` insère un nombre entier (ou un
mot) et `{x:2}` un nombre à deux décimales, avec les séparateurs de la langue.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

LOCALES = Path(__file__).resolve().parent.parent / "web" / "locales"
LANGUAGES = ("en", "fr", "es", "de", "it", "pt", "nl", "pl", "ru", "zh", "ja", "ko")
SLOT = re.compile(r"\{(\w+)(?::(\d))?\}")


@lru_cache(maxsize=None)
def catalog(lang: str) -> dict[str, str]:
    return json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8"))


def number(value: float, digits: int = 0, lang: str = "en") -> str:
    words = catalog(lang)
    text = f"{value:,.{digits}f}"
    return text.replace(",", "\0").replace(".", words["num.decimal"]).replace("\0", words["num.group"])


def tr(lang: str, key: str, **values) -> str:
    def fill(slot: re.Match) -> str:
        value = values[slot[1]]
        if isinstance(value, (list, tuple)):
            return catalog(lang)["list.comma"].join(str(render(v, lang)) for v in value)
        if isinstance(value, (str, dict)):
            return render(value, lang)
        return number(value, int(slot[2] or 0), lang)

    return SLOT.sub(fill, catalog(lang)[key])


class Text(str):
    """Message destiné à l'utilisateur : se lit en anglais, se traduit par sa clé."""

    key: str
    values: dict

    def __new__(cls, key: str, **values):
        self = super().__new__(cls, tr("en", key, **values))
        self.key, self.values = key, values
        return self

    def __reduce__(self):
        return _restore, (self.key, self.values)

    @property
    def data(self) -> dict:
        """Forme JSON, comprise par le navigateur et par `render`."""
        return {"key": self.key, "values": {k: pack(v) for k, v in self.values.items()}}


def _restore(key: str, values: dict) -> Text:
    return Text(key, **values)


def pack(value):
    if isinstance(value, Text):
        return value.data
    if isinstance(value, (list, tuple)):
        return [pack(v) for v in value]
    return value if isinstance(value, (str, int)) else float(value)


def load(value) -> str:
    """Inverse de `Text.data`."""
    return Text(value["key"], **value["values"]) if isinstance(value, dict) else value


def render(value, lang: str) -> str:
    if isinstance(value, dict):
        value = load(value)
    return tr(lang, value.key, **value.values) if isinstance(value, Text) else value
