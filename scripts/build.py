"""Construit le site : des fichiers fixes dans `site/`, à poser chez n'importe quel hébergeur, sans serveur ni base.

    python3 scripts/build.py                 # adresse et dons lus dans site.json
    python3 scripts/build.py --url https://exemple.github.io/moule/

N'utilise que la bibliothèque standard de Python. Au premier passage, télécharge le moteur de calcul (Pyodide et ses
paquets, versions et empreintes fixées dans scripts/engine.json) et le garde dans .cache/.

`content/<langue>/<clé>.html` : première ligne = titre, deuxième = description, le reste = corps de la page.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from functools import lru_cache
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.i18n import LANGUAGES, tr  # noqa: E402
from core.materials import CASTS, SILICONES  # noqa: E402

# Clé : adresse par langue. Les autres langues renvoient à la version anglaise.
PAGES = {
    "terms": {"en": "terms", "fr": "conditions-utilisation"},
    "privacy": {"en": "privacy", "fr": "confidentialite"},
    "legal": {"en": "legal", "fr": "mentions-legales"},
    "guide_stl": {"en": "guides/silicone-mold-from-stl", "fr": "guides/moule-silicone-depuis-stl"},
    "guide_cosplay": {"en": "guides/cosplay-mold-3d-printing", "fr": "guides/moule-cosplay-impression-3d"},
    "guide_quantity": {"en": "guides/how-much-silicone-for-a-mold", "fr": "guides/quantite-silicone-moule"},
}
GUIDES = ("guide_stl", "guide_cosplay", "guide_quantity")
SAMPLES = ("cosplay_mask", "demon_horn", "figurine", "puck_relief", "cup_with_handle", "internal_pocket")
ASSETS = ("app.js", "engine.js", "i18n.js", "viewer.js", "style.css", "favicon.svg", "globe.svg", "og.png", "fonts", "locales", "thumbs", "vendor")
# GitHub Pages ne permet pas d'en-têtes : la même protection passe par une balise.
CSP = ("default-src 'none'; script-src 'self'; worker-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self'; form-action 'none'; base-uri 'none'")


# Preuve de propriété demandée par les moteurs de recherche, sur la page d'accueil.
VERIFY = {"google": "google-site-verification", "bing": "msvalidate.01"}


class Site:
    def __init__(self, url: str, repository: str = "", donate: dict | None = None, engine_mb: int = 0, verify: dict | None = None):
        for link in (url, repository, *(donate or {}).values()):
            if link and not re.fullmatch(r"https?://[^\s\"'<>]+", link):
                raise SystemExit(f"Adresse invalide dans site.json : {link}")
        self.url = url.rstrip("/") + "/"
        self.base = urlsplit(self.url).path          # « / » ou « /nom-du-depot/ »
        self.repository = repository.rstrip("/")
        self.donate = [{"name": name, "url": link} for name, link in (donate or {}).items() if link]
        self.engine_mb = engine_mb
        self.verify = {VERIFY[name]: _token(value) for name, value in (verify or {}).items() if value}

    # --- Adresses -------------------------------------------------------------------------
    def path(self, key: str, lang: str) -> str:
        if key == "home":
            return self.base + ("" if lang == "en" else f"{lang}/")
        return self.base + (f"fr/{PAGES[key]['fr']}/" if lang == "fr" else f"{PAGES[key]['en']}/")

    def address(self, key: str, lang: str) -> str:
        return self.url + self.path(key, lang)[len(self.base):]

    # --- Morceaux communs -----------------------------------------------------------------
    def head(self, key: str, lang: str, languages: tuple, data: dict | None) -> str:
        links = [f'<meta http-equiv="Content-Security-Policy" content="{CSP}">', f'<link rel="canonical" href="{escape(self.address(key, lang))}">']
        links += [f'<link rel="alternate" hreflang="{_code(other)}" href="{escape(self.address(key, other))}">' for other in languages]
        links += [f'<link rel="alternate" hreflang="x-default" href="{escape(self.address(key, "en"))}">',
                  f'<meta property="og:url" content="{escape(self.address(key, lang))}">', f'<meta property="og:image" content="{escape(self.url)}og.png">',
                  '<meta name="twitter:card" content="summary_large_image">']
        if key == "home":
            links += [f'<meta name="{name}" content="{token}">' for name, token in self.verify.items()]
        if data:  # `<` neutralisé pour ne jamais pouvoir fermer la balise
            links.append('<script type="application/ld+json">' + json.dumps(data, ensure_ascii=False).replace("<", "\\u003c") + "</script>")
        return "\n".join(links)

    def home(self, lang: str) -> str:
        """L'accueil avec tous ses textes déjà dans la langue : lisible sans JavaScript, donc par les moteurs de recherche."""
        def text(m):
            count = re.search(r'data-n="(\d+)"', m[1])
            return m[1] + escape(tr(lang, m[2], **({"n": int(count[1])} if count else {})), quote=False)

        page = (ROOT / "web" / "index.html").read_text(encoding="utf-8").replace("$engine_mb", str(self.engine_mb))
        if not self.repository:
            page = re.sub(r"<!-- repository -->.*?<!-- /repository -->\n?", "", page, flags=re.S)
        if not self.donate:
            page = re.sub(r"<!-- donate -->.*?<!-- /donate -->\n?", "", page, flags=re.S)
        page = page.replace("$repository", escape(self.repository)).replace("<!-- donate links -->", self.donate_links())
        page = re.sub(r'(data-t="([\w.]+)"[^>]*>)[^<]*', text, page)
        page = re.sub(r'aria-label="[^"]*" data-t-label="([\w.]+)"', lambda m: f'aria-label="{escape(tr(lang, m[1]))}" data-t-label="{m[1]}"', page)
        page = re.sub(r'data-page="(\w+)" href="#"', lambda m: f'data-en="{self.path(m[1], "en")}" data-fr="{self.path(m[1], "fr")}" href="{self.path(m[1], lang)}"', page)
        page = page.replace('data-home href="#"', f'data-home href="{self.path("home", lang)}"').replace('<html lang="en">', f'<html lang="{_code(lang)}">')
        page = page.replace("$title", escape(tr(lang, "meta.title"))).replace("$description", escape(tr(lang, "meta.description")))
        tool = {"@context": "https://schema.org", "@type": "WebApplication", "name": "Auto-Moule", "url": self.address("home", lang), "inLanguage": _code(lang),
                "applicationCategory": "DesignApplication", "operatingSystem": "Any", "browserRequirements": "Requires JavaScript and WebAssembly",
                "description": tr(lang, "meta.description"), "isAccessibleForFree": True, "offers": {"@type": "Offer", "price": 0, "priceCurrency": "EUR"}}
        return self.rooted(page.replace("<!-- head -->", self.head("home", lang, LANGUAGES, tool)))

    def donate_links(self) -> str:
        return "".join(f'<a class="button primary" href="{escape(d["url"])}" target="_blank" rel="noopener">{escape(d["name"])}</a>' for d in self.donate)

    def article(self, key: str, lang: str) -> str:
        title, description, body = _source(key, lang)
        links = {f"link_{name}": self.path(name, lang) for name in (*PAGES, "home")}
        contact = f'<a href="{escape(self.repository)}/issues">{escape(self.repository)}/issues</a>' if self.repository else "[site.json : repository]"
        body = Template(body).substitute(links, contact=contact, licenses=f"{self.base}licenses.txt")
        other, data = ("fr" if lang == "en" else "en"), None
        if key in GUIDES:
            data = {"@context": "https://schema.org", "@type": "Article", "headline": title, "description": description, "inLanguage": lang,
                    "mainEntityOfPage": self.address(key, lang), "author": {"@type": "Organization", "name": "Auto-Moule"}}
            others = "".join(f'<li><a href="{self.path(k, lang)}">{escape(_source(k, lang)[0])}</a></li>' for k in GUIDES if k != key)
            body += f'\n<p><a class="button primary" href="{self.path("home", lang)}">{escape(tr(lang, "ui.choose"))}</a></p>\n<h2>{escape(tr(lang, "foot.guides"))}</h2>\n<ul>{others}</ul>'
        head = f'<meta property="og:title" content="{escape(title)}">\n<meta property="og:description" content="{escape(description)}">\n' + self.head(key, lang, ("en", "fr"), data)
        switch = f'<a class="other" href="{self.path(key, other)}" hreflang="{other}" lang="{other}">{tr(other, "lang.name")}</a>'
        return self.page(lang, f"{title} | Auto-Moule", description, head, switch, f"<h1>{escape(title)}</h1>\n{body}")

    def page(self, lang: str, title: str, description: str, head: str, switch: str, body: str) -> str:
        foot = "".join(f'<a href="{self.path(k, lang)}">{escape(tr(lang, f"foot.{k}"))}</a>' for k in ("terms", "privacy", "legal"))
        return self.rooted(f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<meta name="description" content="{escape(description)}">
<meta name="theme-color" content="#10232f">
<link rel="icon" href="~/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="~/style.css">
{head}
</head>
<body class="article">
<header class="bar"><a class="brand" href="{self.path('home', lang)}">Auto-Moule</a>{switch}</header>
<main><article>
{body}
</article></main>
<footer class="foot">{foot}</footer>
</body>
</html>
""")

    def rooted(self, page: str) -> str:
        """`~/` désigne la racine du site, qui peut être un sous-dossier de l'hébergeur."""
        return re.sub(r'((?:href|src)=")~/', lambda m: m[1] + self.base, page)

    # --- Écriture -------------------------------------------------------------------------
    def write(self, out: Path, engine: dict) -> None:
        def save(where: str, content: str) -> None:
            target = out / where
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        for name in ASSETS:
            source = ROOT / "web" / name
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, out / name)
        (out / "samples").mkdir()
        for name in SAMPLES:
            shutil.copyfile(ROOT / "samples" / f"{name}.stl", out / "samples" / f"{name}.stl")
        shutil.copyfile(ROOT / "THIRD_PARTY.md", out / "licenses.txt")
        every = [("home", lang) for lang in LANGUAGES] + [(key, lang) for key, slugs in PAGES.items() for lang in slugs]
        for key, lang in every:
            save(self.path(key, lang)[len(self.base):] + "index.html", self.home(lang) if key == "home" else self.article(key, lang))
        save("404.html", self.page("en", "Page not found | Auto-Moule", "Page not found", '<meta name="robots" content="noindex">', "",
                                   f'<h1>Page not found</h1>\n<p><a class="button primary" href="{self.base}">Auto-Moule</a></p>'))
        save("robots.txt", f"User-agent: *\nAllow: /\nSitemap: {self.url}sitemap.xml\n")
        urls = "".join(f"<url><loc>{escape(self.address(*page))}</loc></url>" for page in every)
        save("sitemap.xml", f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>')
        save("config.json", json.dumps({"url": self.url, "repository": self.repository, "donate": self.donate, "silicones": SILICONES, "casts": CASTS, "engine": engine}, ensure_ascii=False))
        save(".nojekyll", "")


def _token(value: str) -> str:
    """Le code seul, ou la balise entière collée telle quelle."""
    found = re.search(r"""content=["']([^"']*)""", value)
    token = (found[1] if found else value).strip()
    if not re.fullmatch(r"[\w=+/.-]+", token):
        raise SystemExit(f"Code de vérification invalide dans site.json : {value}")
    return token


def _code(lang: str) -> str:
    return "zh-Hans" if lang == "zh" else lang


@lru_cache(maxsize=None)
def _source(key: str, lang: str) -> list[str]:
    return (ROOT / "content" / lang / f"{key}.html").read_text(encoding="utf-8").split("\n", 2)


# --- Moteur -------------------------------------------------------------------------------

def _fetch(where: str, digest: str) -> bytes:
    """Fichier du dépôt ou du réseau, toujours comparé à son empreinte."""
    if not where.startswith("https://"):
        data = (ROOT / where).read_bytes()
    else:
        cached = ROOT / ".cache" / digest
        if not cached.is_file():
            print("  télécharge", where.rsplit("/", 1)[-1], flush=True)
            with urllib.request.urlopen(where, timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() == digest:
                cached.parent.mkdir(exist_ok=True)
                cached.write_bytes(data)
        else:
            data = cached.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"Empreinte inattendue : {where}")
    return data


def _zip(target: Path, files: dict[str, bytes]) -> None:
    """Archive identique à chaque construction : même contenu, même empreinte."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, files[name])


def build_engine(out: Path) -> dict:
    """Pyodide, ses paquets sans les parties inutiles, et notre moteur ; décrit au navigateur ce qu'il doit charger."""
    plan = json.loads((ROOT / "scripts" / "engine.json").read_text(encoding="utf-8"))
    origin, files = plan["runtime"]["from"], plan["runtime"]["files"]
    runtime = {name: _fetch(origin + name, digest) for name, digest in files.items()}
    lock = json.loads(runtime.pop("pyodide-lock.json"))
    entries = {name: (origin + lock["packages"][name]["file_name"], lock["packages"][name]["sha256"], lock["packages"][name]) for name in plan["packages"]}
    for name, (where, digest) in plan["wheels"].items():
        entries[name] = (where, digest, {"name": name, "version": where.rsplit("/", 1)[-1].split("-")[1], "file_name": where.rsplit("/", 1)[-1], "install_dir": "site",
                                         "package_type": "package", "imports": [name], "unvendored_tests": False})
    folder = out / "engine" / hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:10]
    folder.mkdir(parents=True)
    for name, data in runtime.items():
        (folder / name).write_bytes(data)
    packages, unused = {}, tuple(plan["unused"])
    for name, (where, digest, entry) in entries.items():
        archive = ROOT / where if not where.startswith("https://") else ROOT / ".cache" / digest
        _fetch(where, digest)
        with zipfile.ZipFile(archive) as wheel:
            kept = {n: wheel.read(n) for n in wheel.namelist() if not n.endswith("/") and not n.startswith(unused)}
        target = folder / entry["file_name"]
        _zip(target, kept)
        packages[name] = {**entry, "depends": [], "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    (folder / "pyodide-lock.json").write_text(json.dumps({"info": lock["info"], "packages": packages}), encoding="utf-8")

    ours = {str(p.relative_to(ROOT)): p.read_bytes() for d, kind in (("core", "*.py"), ("core/fonts", "*"), ("web/locales", "*.json")) for p in (ROOT / d).glob(kind) if p.name != ".DS_Store"}
    draft = out / "engine" / "automoule.zip"
    _zip(draft, ours)
    app = draft.rename(draft.with_name(f"automoule-{hashlib.sha256(draft.read_bytes()).hexdigest()[:10]}.zip"))
    size = app.stat().st_size + sum(p.stat().st_size for p in folder.iterdir())
    return {"folder": f"engine/{folder.name}/", "app": f"engine/{app.name}", "packages": list(packages), "bytes": size}


def build(out: Path, url: str, repository: str = "", donate: dict | None = None, engine: bool = True, verify: dict | None = None) -> Site:
    if out.exists():
        if not (out / "config.json").is_file() and any(out.iterdir()):
            raise SystemExit(f"{out} n'est pas un site construit ici : rien n'est effacé.")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    described = build_engine(out) if engine else {"bytes": 0}
    site = Site(url, repository, donate, round(described["bytes"] / 1e6), verify)
    site.write(out, described)
    return site


if __name__ == "__main__":
    settings = json.loads((ROOT / "site.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Construit le site dans un dossier.")
    parser.add_argument("--url", default=settings["url"] or os.environ.get("SITE_URL") or "http://127.0.0.1:8000/")
    parser.add_argument("--repository", default=settings["repository"] or os.environ.get("SITE_REPOSITORY", ""))
    parser.add_argument("--out", type=Path, default=ROOT / "site")
    args = parser.parse_args()
    built = build(args.out, args.url, args.repository, settings["donate"], verify=settings["verify"])
    total = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    print(f"Site prêt dans {args.out} pour {built.url} : {total / 1e6:.0f} Mo, dont moteur {built.engine_mb} Mo")
