"""Site construit : pages complètes, liens valides, même sous un sous-dossier, et rien de personnel ni d'extérieur."""
import json
import re
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from build import PAGES, build  # noqa: E402

URL, REPO, GIFT = "https://exemple.github.io/moule/", "https://github.com/exemple/moule", "https://ko-fi.com/exemple"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site") / "moule"
    build(out, URL, REPO, {"Ko-fi": GIFT, "Liberapay": ""}, engine=False)
    return out


def test_pages_and_links(site):
    listed = re.findall(r"<loc>(.*?)</loc>", (site / "sitemap.xml").read_text())
    assert len(listed) == 12 + 2 * len(PAGES) and f"Sitemap: {URL}sitemap.xml" in (site / "robots.txt").read_text()
    pages = {url: (site / url[len(URL):] / "index.html").read_text(encoding="utf-8") for url in listed}
    titles = set()
    for url, page in pages.items():
        titles.add(re.search("<title>(.+?)</title>", page)[1])
        assert len(re.search('name="description" content="(.+?)"', page)[1]) > 25
        assert f'rel="canonical" href="{url}"' in page and page.count("<h1") == 1 and "Content-Security-Policy" in page
        assert not re.search(r'\$\w|"~/|href="#"|data-t="[\w.]+"[^>]*></|\[site\.json', page), url
        for other in re.findall(r'hreflang="[\w-]+" href="(https[^"]*)"', page):  # traductions réciproques
            assert f'href="{url}"' in pages[other]
        for link in re.findall(r'(?:href|src)="(/[^"#]*)', page):
            assert link.startswith("/moule/"), link
            target = site / link[len("/moule/"):]
            assert target.is_file() or (target / "index.html").is_file(), link
    assert len(titles) == len(pages)


def test_donations_are_optional(site, tmp_path):
    home = (site / "index.html").read_text(encoding="utf-8")
    assert home.count(GIFT) == 1 and "Liberapay" not in home and f"{REPO}/issues" in home
    assert json.loads((site / "config.json").read_text())["donate"] == [{"name": "Ko-fi", "url": GIFT}]
    build(tmp_path / "nu", "http://127.0.0.1:8000/", engine=False)
    bare = (tmp_path / "nu" / "index.html").read_text(encoding="utf-8")
    assert "support.donate" not in bare and "support.share" in bare and "github.com" not in bare
    with pytest.raises(SystemExit):
        build(tmp_path / "faux", URL, donate={"Ko-fi": "javascript:alert(1)"}, engine=False)


def test_search_engine_codes(site, tmp_path):
    assert "site-verification" not in (site / "index.html").read_text(encoding="utf-8")
    build(tmp_path / "a", URL, engine=False, verify={"google": '<meta name="google-site-verification" content="aB-c_9=" />', "bing": "0F1E"})
    home = (tmp_path / "a" / "index.html").read_text(encoding="utf-8")
    assert '<meta name="google-site-verification" content="aB-c_9=">' in home and '<meta name="msvalidate.01" content="0F1E">' in home
    with pytest.raises(SystemExit):
        build(tmp_path / "b", URL, engine=False, verify={"google": '"><script>'})


def test_never_erases_another_folder(tmp_path):
    (tmp_path / "photo.txt").write_text("à garder")
    with pytest.raises(SystemExit):
        build(tmp_path, URL, engine=False)
    assert (tmp_path / "photo.txt").is_file()


def test_nothing_is_sent_anywhere():
    """Aucune requête d'envoi, aucun script ni police d'un autre site : la promesse faite au visiteur."""
    for name in ("app.js", "engine.js", "i18n.js", "viewer.js", "index.html", "style.css"):
        source = (ROOT / "web" / name).read_text(encoding="utf-8")
        assert not re.search(r"XMLHttpRequest|sendBeacon|WebSocket|EventSource|method:|FormData|document\.cookie", source), name
        assert not re.search(r"(?:fetch|import|src=|url)\(?\s*[\"'(]https?:", source), name
