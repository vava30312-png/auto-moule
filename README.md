# Auto-Moule

Free, open-source mold maker for 3D printing. Drop an STL, OBJ or 3MF file, get a printable mold and a one-page casting sheet with every weight and step.

- **Silicone-saving mold box** that hugs the part, with an optional printed core for hollow parts such as masks and helmets
- **2-part silicone mold**, **open mold with several cavities**, or **rigid 2-part mold**
- Undercut check, sprues, vents, alignment keys, silicone and resin weights, 12 languages
- Runs entirely in the browser: files never leave your device, no account, no tracking

The molds are computed and their files are checked, but they are not test-printed. Try a small pour first.

## How it works

The geometry engine is written in Python (`core/`). [Pyodide](https://pyodide.org) runs it in the browser, with [Manifold](https://github.com/elalish/manifold) compiled to WebAssembly. The website is a folder of static files: there is no server and no database.

## Run it on your computer

Requires Python 3.9 or later. The first run downloads about 45 MB.

```bash
./run.sh
```

Then open http://127.0.0.1:8000.

## Publish your own copy

Fork this repository, then choose **Settings > Pages > Source: GitHub Actions**. Each change on `main` rebuilds and publishes the site. Donation links are set in `site.json`; a link left empty is not shown.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
scripts/run_tests.sh
```

`scripts/playtest_ui.py` walks through the site in a real browser (`.venv/bin/playwright install chromium` first).

## License

MIT, see [LICENSE](LICENSE). Third-party software and fonts are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
