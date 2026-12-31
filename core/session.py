"""Une pièce ouverte : analyse, moules successifs, aperçus et archive. Tout reste en mémoire, rien n'est écrit ni envoyé."""
from __future__ import annotations

import json
import struct

import numpy as np
import trimesh

from . import meshops as mo
from .analyzer import undercut_mask
from .exporter import build_zip, display_name, slug
from .i18n import Text, pack
from .params import MoldError, MoldParams
from .pdf_sheet import filament_grams, master_grams
from .pipeline import build_kit, load_and_analyze

PREVIEW_FACES, PIECE_FACES = 24_000, 60_000


def packed(mesh: trimesh.Trimesh, mask: np.ndarray | None = None) -> bytes:
    """Format d'aperçu : 'AMP1', nb sommets, nb triangles, a_masque, float32 xyz, uint32 abc, uint8 masque."""
    head = struct.pack("<4sIII", b"AMP1", len(mesh.vertices), len(mesh.faces), int(mask is not None))
    body = mesh.vertices.astype("<f4").tobytes() + mesh.faces.astype("<u4").tobytes()
    return head + body + (mask.astype(np.uint8).tobytes() if mask is not None else b"")


def _display(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Pièce affichée : assez fine pour que la zone rouge ait un contour net."""
    if len(mesh.faces) < 12_000:
        solid = mo.to_manifold(mesh).refine_to_length(float(mesh.extents.max()) / 45)
        if solid.num_tri() < 120_000:
            return mo.to_trimesh(solid)
    return _light(mesh, PIECE_FACES)


def _light(mesh: trimesh.Trimesh, faces: int = PREVIEW_FACES) -> trimesh.Trimesh:
    """À l'écran, un écart de 0,02 % de la taille ne se voit pas : inutile de commencer plus finement."""
    return mo.reduce(mesh, faces, start=2e-4 * float(mesh.extents.max()))


class Session:
    def __init__(self, data: bytes, filename: str, unit: str = "mm"):
        self.name = display_name(filename)
        self.part, self.analysis = load_and_analyze(data, filename.rsplit(".", 1)[-1], unit)

    def describe(self) -> tuple[dict, dict[str, bytes]]:
        mesh, found = self.part.mesh, self.analysis
        display = _display(mesh)
        piece = packed(display, undercut_mask(display, mesh, found.direction, found.parting))
        return {
            "name": self.name,
            "triangles": self.part.source_triangles,
            "size_mm": [round(float(v), 2) for v in mesh.extents],
            "score": found.score,
            "verdict": found.verdict,
            "undercut_pct": round(100 * found.blocked_fraction, 1),
            "no_draft_pct": round(100 * found.no_draft_fraction, 1),
            "recommended_mode": "rigid" if found.verdict == "rigid" else "silicone",
            "warnings": pack(self.part.warnings),
            "repairs": pack(self.part.repairs),
        }, {"piece": piece}

    def build(self, params: dict, lang: str = "en", site: str = "") -> tuple[dict, dict[str, bytes]]:
        settings = MoldParams(**params)
        kit = build_kit(self.part.mesh, self.analysis, settings)
        shown = [(p.name, p.solid) for p in kit.parts if p.name != "piece_maitresse"]  # elle s'affiche à partir de la pièce
        shown += [(name, solid) for name, solid, _ in kit.extras]
        files = {name: packed(_light(mo.to_trimesh(solid))) for name, solid in shown}
        files["zip"] = build_zip(kit, settings, self.analysis, self.name, lang, site)
        return {
            "mode": kit.mode,
            "filename": f"auto-moule_{slug(self.name)}_{kit.mode}.zip",
            "parts": [{"name": p.name, "explode": [float(v) for v in p.explode], "size_mm": [round(float(v), 1) for v in p.mesh.extents]} for p in kit.parts],
            "extras": [{"name": name, "explode": [float(v) for v in move]} for name, _, move in kit.extras],
            "stats": {**kit.stats, "filament_g": filament_grams(kit), "master_g": master_grams(kit)},
            "box": _reference_box(kit, settings),
            "warnings": pack(kit.warnings),
            "to_assembly": np.round(kit.to_assembly, 7).tolist(),
        }, files


def _reference_box(kit, settings: MoldParams) -> list | None:
    """Coffrage rectangulaire de même épaisseur, pour la comparaison à l'écran."""
    if kit.mode != "silicone":
        return None
    (x0, y0, _), (x1, y1, _) = kit.piece.bounds.tolist()
    t = settings.silicone_thickness_mm
    return [[x0 - t, y0 - t, kit.guides["z_base"]], [x1 + t, y1 + t, kit.guides["z_fill"]]]


current: Session | None = None


def answer(action: str, *args) -> tuple[str, dict[str, bytes]]:
    """Appelé par le navigateur : (JSON, fichiers binaires). Les refus voyagent sous forme de clé à traduire."""
    global current
    try:
        if action == "open":
            data, filename, unit = args
            current = None  # libère l'ancienne pièce avant de charger la nouvelle
            current = Session(bytes(data), filename, unit)
            result, files = current.describe()
        else:
            params, lang, site = args
            result, files = current.build(json.loads(params), lang, site)
    except MoldError as error:
        return json.dumps({"error": pack(error.args[0])}), {}
    except MemoryError:
        return json.dumps({"error": pack(Text("err.memory"))}), {}
    return json.dumps(result), files
