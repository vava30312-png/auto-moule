"""Point d'entrée du moteur : fichier -> analyse -> kit."""
from __future__ import annotations

import trimesh

from .analyzer import Analysis, analyze
from .i18n import Text
from .duo_mold import build_duo
from .kit import Kit
from .loader import LoadedPart, load_part
from .meshops import to_manifold
from .params import MoldError, MoldParams
from .rigid_mold import build_rigid
from .silicone_box import build_silicone
from .tray import build_tray

MAX_HOLES = 100  # au-delà (treillis, grillage), le moule et la pièce s'enchevêtrent : rien ne se démoule
BUILDERS = {"silicone": build_silicone, "duo": build_duo, "tray": build_tray, "rigid": build_rigid}


def load_and_analyze(data: bytes, extension: str, unit: str = "mm") -> tuple[LoadedPart, Analysis]:
    part = load_part(data, extension, unit)
    holes = sum(max(body.genus(), 0) for body in to_manifold(part.mesh).decompose())
    if holes > MAX_HOLES:
        raise MoldError(Text("err.lattice", n=holes))
    return part, analyze(part.mesh)


def build_kit(mesh: trimesh.Trimesh, analysis: Analysis, params: MoldParams) -> Kit:
    kit = BUILDERS[params.mode](mesh, analysis, params)
    too_big = [p.label for p in kit.parts if p.mesh.extents.max() > params.bed_mm]
    if too_big and not any(w.key == "warn.copies" for w in kit.warnings):
        kit.warnings.insert(0, Text("warn.bed", bed=params.bed_mm, parts=too_big))
    return kit
