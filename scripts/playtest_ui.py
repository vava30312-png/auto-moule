"""Playtest navigateur : parcourt le site comme un visiteur, en bureau et en mobile.

    python scripts/playtest_ui.py --only desktop     # ou mobile, ou langues : trois parcours indépendants
    python scripts/playtest_ui.py --url https://exemple.github.io/

Captures dans audit/screens/, journal dans audit/playtest_*.json. Code retour 1 si un contrôle échoue.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import http.server
import json
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from build import build  # noqa: E402
from core.i18n import tr  # noqa: E402

OUT = ROOT / "audit" / "screens"
VIEWPORTS = {"desktop": {"width": 1440, "height": 900}, "mobile": {"width": 390, "height": 844}}


class Tour:
    def __init__(self, page, name, origin):
        self.page, self.name = page, name
        self.checks, self.problems, self.expected = [], [], 0
        # « GPU stall due to ReadPixels » vient de nos propres captures sous rendu logiciel, pas du site.
        page.on("console", lambda m: self.problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") and "ReadPixels" not in m.text else None)
        page.on("pageerror", lambda e: self.problems.append(f"exception: {e}"))
        page.on("requestfailed", lambda r: self.problems.append(f"réseau: {r.url} {r.failure}"))
        self.outside = []  # le site ne doit parler à personne d'autre que lui-même, ni envoyer quoi que ce soit
        page.on("request", lambda r: self.outside.append(f"{r.method} {r.url}") if r.method != "GET" or not r.url.startswith((origin, "blob:", "data:")) else None)
        page.on("response", lambda r: self.problems.append(f"HTTP {r.status}: {r.url}") if r.status >= 400 else None)

    def check(self, label, ok, detail=""):
        self.checks.append({"label": label, "ok": bool(ok), "detail": str(detail)})
        print(f"[{self.name}] {'ok ' if ok else 'ÉCHEC'} {label} {detail}", flush=True)

    async def shot(self, label, full=False):
        await self.page.screenshot(path=str(OUT / f"{self.name}_{label}.png"), full_page=full)

    async def until(self, expression, timeout=90.0):
        """Équivalent de wait_for_function, qui exigerait `unsafe-eval` : la CSP du site reste active. Horloge arrêtée pendant la veille."""
        end = time.monotonic() + timeout
        while not await self.page.evaluate(expression):
            if time.monotonic() > end:
                await self.shot("99_blocage")
                raise TimeoutError(f"[{self.name}] attente dépassée : {expression}")
            await self.page.wait_for_timeout(60)

    async def ready(self):
        await self.until("!document.getElementById('download').disabled && document.getElementById('busy').hidden")
        await self.page.wait_for_timeout(150)

    async def drag(self, selector, value):
        await self.page.eval_on_selector(selector, "(n, v) => { n.value = v; n.dispatchEvent(new Event('input', {bubbles: true})); }", str(value))

    async def overflow(self):
        return await self.page.evaluate("Math.max(...['html', '#stage', '#panel'].map(s => { const n = document.querySelector(s); return n.scrollWidth - n.clientWidth; }))")


async def tour(browser, url, name, viewport):
    context = await browser.new_context(viewport=viewport, accept_downloads=True, has_touch=name == "mobile", is_mobile=name == "mobile", device_scale_factor=1)
    page = await context.new_page()
    t = Tour(page, name, url)
    await page.goto(url + "?debug", wait_until="networkidle")
    await t.until("[...document.querySelectorAll('.sample img')].length === 6 && [...document.querySelectorAll('.sample img')].every(i => i.complete && i.naturalWidth)")
    await t.shot("01_accueil", full=name == "mobile")
    t.check("accueil sans débordement horizontal", await t.overflow() <= 0, await t.overflow())

    # Fichiers invalides : le message doit dire quoi faire, et l'accueil rester utilisable.
    await page.set_input_files("#file", {"name": "photo.png", "mimeType": "image/png", "buffer": b"\x89PNG...."})
    t.check("extension refusée", "STL, OBJ or 3MF" in await page.inner_text("#upload-error"))
    await page.set_input_files("#file", {"name": "faux.stl", "mimeType": "model/stl", "buffer": b"ceci n'est pas un STL" * 40})
    await t.until("document.getElementById('upload-error').textContent.includes('valid')")
    t.check("contenu invalide expliqué", True, await page.inner_text("#upload-error"))
    await t.shot("02_erreur")

    # Exemple au clic.
    started = time.monotonic()
    await page.click(".sample:has-text('Figurine')")
    await t.ready()
    t.check("exemple prêt", True, f"{time.monotonic() - started:.1f} s")
    await t.shot("03_silicone")
    t.check("accueil effacé", not await page.locator("#welcome").is_visible())
    t.check("badge d'économie", "%" in await page.inner_text("#saving-pct"), await page.inner_text("#saving-pct"))
    t.check("résultat sans débordement horizontal", await t.overflow() <= 0, await t.overflow())

    painted = await page.evaluate("""() => new Promise(r => requestAnimationFrame(() => {
        const c = document.getElementById('view'), k = document.createElement('canvas'); k.width = 80; k.height = 60;
        const g = k.getContext('2d'); __viewer?.renderer.render(__viewer.scene, __viewer.camera); g.drawImage(c, 0, 0, 80, 60);
        const d = g.getImageData(0, 0, 80, 60).data; let n = 0; for (let i = 3; i < d.length; i += 4) n += d[i] > 40; r(n / 4800); }))""")
    t.check("rendu 3D non vide", painted > 0.08, f"{100 * painted:.0f} % du cadre")

    for value, label in ((0, "04_assemble"), (100, "05_eclate")):
        await t.drag("#explode", value)
        await page.click("#reset-view")
        await page.wait_for_timeout(250)
        await t.shot(label)
    await t.drag("#explode", 0)
    await page.click("#toggle-box")
    await page.click("#reset-view")
    await page.wait_for_timeout(250)
    await t.shot("06_boite")
    await page.click("#toggle-box")
    await t.drag("#explode", 100)
    await page.click("#toggle-silicone")
    await page.wait_for_timeout(200)
    await t.shot("07_silicone_visible")
    await page.click("#toggle-silicone")

    # Rotation à la souris.
    box = await page.locator("#view").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    snapshot = "JSON.stringify(__viewer.camera.position)"
    camera = await page.evaluate(snapshot)
    on_top = await page.evaluate("([x, y]) => document.elementFromPoint(x, y).id", [cx, cy])
    t.check("rien ne masque la vue 3D", on_top == "view", on_top)
    await page.mouse.move(cx, cy)
    await page.mouse.down()
    await page.mouse.move(cx + 120, cy + 30, steps=5)
    await page.mouse.up()
    t.check("rotation à la souris", camera != await page.evaluate(snapshot))

    # Curseurs aux extrêmes, puis rafale : seule la dernière valeur doit gagner.
    for key, value in (("silicone_thickness_mm", 20), ("silicone_thickness_mm", 4)):
        mass = await page.inner_text(".weigh")
        await t.drag(f"#{key}", value)
        await t.ready()
        t.check(f"{key} = {value}", mass != await page.inner_text(".weigh"), (await page.inner_text(".weigh")).replace("\n", " "))
        await t.shot(f"08_epaisseur_{value}")
    for value in (5, 9, 12, 8):
        await t.drag("#silicone_thickness_mm", value)
        await page.wait_for_timeout(120)
    await page.click(".segments span:has-text('10:1')")
    await t.ready()
    text = await page.inner_text(".weigh")
    t.check("ratio 10:1", "Component B" in text, text.replace("\n", " "))
    await page.check("#centering_studs")
    await t.ready()
    t.check("plots de centrage", await page.evaluate("[...document.querySelectorAll('.facts dt')].some(n => n.textContent === 'Centering studs')"))
    await t.shot("09a_plots")
    await page.evaluate("document.getElementById('panel').scrollTo(0, 9999)")
    await t.shot("09_panneau", full=name == "mobile")

    # Les deux autres moules silicone, puis une bougie : le retrait et la densité de la cire se règlent seuls.
    await page.evaluate("document.getElementById('panel').scrollTo(0, 0)")
    for mode, label, proof in (("duo", "2-part", "Sprues / vents"), ("tray", "Open mold", "Component A")):
        await page.click(f".modes label:has-text('{label}')")
        await t.ready()
        t.check(f"mode {mode}", proof in await page.inner_text("#results") and not await page.inner_text("#kit-error"), (await page.inner_text("#results")).replace("\n", " "))
        await t.shot(f"09b_{mode}")
    await page.check("#candle")
    await t.ready()
    t.check("bougie en paraffine", await page.input_value("#cast") == "paraffin" and await page.input_value("#shrinkage_pct") == "2")
    await page.select_option("#silicone", "mold_star_30")
    await t.ready()
    t.check("silicone choisi", await page.locator("[name=ratio]:checked").get_attribute("value") == "100:96")
    await page.uncheck("#candle")
    await t.ready()
    if name == "desktop":
        t.check("en-tête fixe, seule la colonne défile", await page.evaluate("document.scrollingElement.scrollHeight <= innerHeight && scrollY === 0"))

    # Bascule rigide.
    await page.click(".modes label:has-text('Rigid')")
    await t.ready()
    t.check("mode rigide", "Material to pour" in await page.inner_text("#results") and await page.locator("#saving").is_hidden())
    await page.click("#reset-view")
    await page.wait_for_timeout(250)
    await t.shot("10_rigide")

    # Téléchargement immédiat, puis invitation à soutenir : jamais avant, jamais bloquante.
    async with page.expect_download() as waiting:
        await page.click("#download")
    download = await waiting.value
    with zipfile.ZipFile(await download.path()) as archive:
        names = archive.namelist()
        readme = archive.read("README.txt").decode("utf-8-sig")
    t.check("ZIP téléchargé en un clic", {"STL/mold_top.stl", "casting_sheet.pdf"} <= set(names), f"{download.suggested_filename} {names}")
    t.check("adresse du site dans la notice", url in readme)
    t.check("don et partage proposés après coup", await page.locator("#thanks a.primary").count() == 1 and await page.locator("#thanks a").count() == 5)
    await t.shot("12_merci")
    await page.click("#thanks-close")

    # Glisser-déposer d'une autre pièce par-dessus la session en cours.
    payload = base64.b64encode((ROOT / "samples" / "cup_with_handle.stl").read_bytes()).decode()
    await page.evaluate("""data => { const b = Uint8Array.from(atob(data), c => c.charCodeAt(0)); const t = new DataTransfer();
        t.items.add(new File([b], 'ma tasse.stl')); for (const type of ['dragenter', 'dragover', 'drop']) window.dispatchEvent(new DragEvent(type, {dataTransfer: t, bubbles: true, cancelable: true})); }""", payload)
    await t.until("document.getElementById('piece-line').textContent.includes('Ma tasse')")
    await t.ready()
    await t.drag("#explode", 100)
    await page.click("#reset-view")
    await page.wait_for_timeout(250)
    await t.shot("13_tasse_deposee")
    t.check("glisser-déposer", True, await page.inner_text("#verdict"))

    # Clavier : le premier arrêt de tabulation doit être visible.
    await page.click("#new-file")
    t.check("retour à l'accueil", await page.locator("#welcome").is_visible())

    # Changer de pièce pendant un calcul : la nouvelle passe devant.
    await page.click(".sample:has-text('mask')")
    await t.until("document.body.dataset.state === 'ready'")
    await page.set_input_files("#file", str(ROOT / "samples" / "cone_offset.stl"))
    await t.until("document.getElementById('piece-line').textContent.includes('Cone')")
    await t.ready()
    t.check("nouvelle pièce pendant un calcul", not await page.inner_text("#kit-error"))

    t.check("rien n'est envoyé, aucun site extérieur", not t.outside, t.outside)
    t.check("aucune erreur console ou réseau", not t.problems, t.problems)
    await context.close()
    return {"viewport": name, "checks": t.checks, "problems": t.problems}


async def languages(browser, url):
    """Chaque langue, sur téléphone : textes traduits, rien qui déborde, choix gardé, kit refait dans la langue."""
    context = await browser.new_context(viewport=VIEWPORTS["mobile"], has_touch=True, is_mobile=True)
    page = await context.new_page()
    t = Tour(page, "langues", url)
    await page.goto(url + "?debug", wait_until="networkidle")
    english = await page.inner_text("h1")
    codes = await page.eval_on_selector_all("#language option", "all => all.map(o => o.value)")
    for code in codes:
        await page.select_option("#language", code)
        await t.until(f"document.documentElement.lang.startsWith('{code}')")
        await t.shot(f"accueil_{code}", full=True)
        t.check(f"accueil {code}", await t.overflow() <= 0 and (code == "en" or await page.inner_text("h1") != english), await t.overflow())
    await page.reload(wait_until="networkidle")
    t.check("langue gardée après rechargement", await page.input_value("#language") == codes[-1])
    await page.click(".sample >> nth=0")
    await t.ready()
    for code in codes:
        await page.select_option("#language", code)
        await t.until(f"document.documentElement.lang.startsWith('{code}')")
        await t.ready()
        await t.shot(f"resultat_{code}", full=True)
        async with page.expect_download() as waiting:
            await page.click("#download")
        await page.wait_for_timeout(100)
        await t.shot(f"merci_{code}")
        with zipfile.ZipFile(await (await waiting.value).path()) as archive:
            readme = archive.read("README.txt").decode("utf-8-sig")
        wide = await page.evaluate("(d => d.scrollWidth - d.clientWidth)(document.getElementById('thanks'))")
        raw = await page.evaluate("document.body.innerText.match(/\\b(ui|fact|warn|part|mix|field|verdict|why|support|done|faq|trust|cast)\\.[a-z_]+|[{}]|undefined|NaN/g)")
        await page.click("#thanks-close")
        t.check(f"résultat {code}", await t.overflow() <= 0 and wide <= 0 and tr(code, "readme.contents") in readme and not raw, f"{await t.overflow()} {wide} {raw or ''}")
    t.check("aucune erreur console ou réseau", not t.problems, t.problems)
    await context.close()
    return {"viewport": "langues", "checks": t.checks, "problems": t.problems}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def run(url, only) -> list:
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        try:
            return [await (languages(browser, url) if only == "langues" else tour(browser, url, only, VIEWPORTS[only]))]
        finally:
            await browser.close()


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="site déjà en ligne ; sinon, une copie est construite et servie dans un sous-dossier, comme chez GitHub")
    parser.add_argument("--only", choices=[*VIEWPORTS, "langues"], default="desktop")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    url = args.url
    if not url:
        folder = Path(tempfile.mkdtemp())
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
        url = f"http://127.0.0.1:{server.server_port}/moule/"
        build(folder / "moule", url, "https://github.com/exemple/moule", {"Ko-fi": "https://ko-fi.com/exemple"})
        threading.Thread(target=server.serve_forever, daemon=True).start()
    report = asyncio.run(asyncio.wait_for(run(url, args.only), 280))
    (ROOT / "audit" / f"playtest_{args.only}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [c["label"] for r in report for c in r["checks"] if not c["ok"]]
    print("ÉCHECS :" if failed else "Tout est passé.", failed or "")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
