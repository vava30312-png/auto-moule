"""Paramètres de génération et bornes acceptées (source unique, reprise par l'API)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .i18n import Text
from .materials import SILICONES

BOUNDS = {
    "shrinkage_pct": (0.0, 10.0),
    "clearance_mm": (0.1, 0.6),
    "wall_mm": (4.0, 20.0),
    "silicone_thickness_mm": (4.0, 20.0),
    "silicone_density": (0.9, 1.6),
    "bed_mm": (100.0, 600.0),
    "stud_diameter_mm": (8.0, 24.0),
    "stud_depth_mm": (2.0, 8.0),
    "copies": (1, 24),
    "wick_mm": (1.5, 5.0),
    "cast_density": (0.7, 2.6),
}
RATIOS = {"1:1": (1.0, 1.0), "10:1": (10.0, 1.0), "100:96": (100.0, 96.0), "100:130": (100.0, 130.0)}  # en masse
MODES = ("silicone", "duo", "tray", "rigid")


class MoldError(ValueError):
    """Erreur métier : le message est destiné à l'utilisateur final."""


@dataclass(frozen=True)
class MoldParams:
    mode: str = "silicone"
    shrinkage_pct: float = 0.0
    clearance_mm: float = 0.25
    wall_mm: float = 6.0
    silicone_thickness_mm: float = 8.0
    silicone_density: float = 1.15
    mix_ratio: str = "1:1"
    silicone: str = ""         # préréglage choisi (nom et temps repris dans la fiche)
    centering_studs: bool = False  # silicone : plots qui recalent la chaussette dans ses coques
    stud_diameter_mm: float = 14.0
    stud_depth_mm: float = 5.0  # au plus rayon - 1 : le flanc est à 45°
    cut_guide: bool = True  # silicone : filets en relief qui guident la lame
    hollow_core: bool = True  # silicone : noyau imprimé dans les grands creux (masque, casque)
    copies: int = 4            # moule ouvert : nombre d'empreintes
    candle: bool = False       # réserve le passage de la mèche
    wick_mm: float = 2.5
    cast_density: float = 1.1  # matière de la pièce finale
    bed_mm: float = 220.0  # côté du plateau de l'imprimante

    def __post_init__(self):
        if self.mode not in MODES:
            raise MoldError(Text("err.setting", name="mode"))
        if self.mix_ratio not in RATIOS:
            raise MoldError(Text("err.setting", name="mix_ratio"))
        if self.silicone and self.silicone not in SILICONES:
            raise MoldError(Text("err.setting", name="silicone"))
        for name, (lo, hi) in BOUNDS.items():
            value = getattr(self, name)
            if not lo <= value <= hi:  # rejette aussi NaN
                raise MoldError(Text("err.setting", name=name))

    @property
    def scale(self) -> float:
        """Agrandissement qui compense exactement le retrait du matériau coulé."""
        return 1.0 / (1.0 - self.shrinkage_pct / 100.0)

    def as_dict(self) -> dict:
        return asdict(self)
