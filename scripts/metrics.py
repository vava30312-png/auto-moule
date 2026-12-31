"""Tableau Markdown des mesures par pièce : temps, triangles, économie, étanchéité, score, évents.

    python scripts/metrics.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.params import MoldParams  # noqa: E402
from core.pipeline import build_kit, load_and_analyze  # noqa: E402

if __name__ == "__main__":
    print("| Pièce | Triangles | Score | Analyse | Silicone | Économie | Épaisseur mini | Vis | Rigide | Cheminées + évents | Étanche |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for path in sorted((ROOT / "samples").glob("*.stl")):
        start = time.perf_counter()
        part, analysis = load_and_analyze(path.read_bytes(), "stl")
        times, kits = [time.perf_counter() - start], []
        for mode in ("silicone", "rigid"):
            start = time.perf_counter()
            kits.append(build_kit(part.mesh, analysis, MoldParams(mode=mode)))
            times.append(time.perf_counter() - start)
        s, r = (k.stats for k in kits)
        tight = sum(p.mesh.is_watertight for k in kits for p in k.parts)
        print(f"| {path.stem} | {part.source_triangles} | {analysis.score} | {times[0]:.1f} s | {times[1]:.1f} s | {s['saved_pct']:.0f} % | "
              f"{s['min_silicone_mm']:.2f} mm | {s['screws']} | {times[2]:.1f} s | {r['sprues']} + {r['vents']} | {tight}/{sum(len(k.parts) for k in kits)} |", flush=True)
