"""Préréglages de matières : ce que l'utilisateur recopierait de la notice.

Silicones : fiches du fabricant (smooth-on.com/charts et page OOMOO 30, relevées en décembre 2026). Le rapport
est en MASSE : plusieurs produits vendus « 1:1 en volume » ne se pèsent pas moitié-moitié.
"""
from __future__ import annotations

SILICONES = {  # nom, densité, rapport A:B en masse, temps de travail (min), prise (h)
    "mold_star_15": ("Mold Star 15 SLOW", 1.18, "1:1", 50, 4),
    "mold_star_16": ("Mold Star 16 FAST", 1.18, "1:1", 6, 0.5),
    "mold_star_30": ("Mold Star 30", 1.12, "100:96", 45, 6),
    "dragon_skin_10": ("Dragon Skin 10 MEDIUM", 1.07, "1:1", 20, 5),
    "dragon_skin_20": ("Dragon Skin 20", 1.08, "1:1", 25, 4),
    "dragon_skin_30": ("Dragon Skin 30", 1.08, "1:1", 45, 16),
    "ecoflex_30": ("Ecoflex 00-30", 1.07, "1:1", 45, 4),
    "ecoflex_50": ("Ecoflex 00-50", 1.07, "1:1", 18, 3),
    "oomoo_30": ("OOMOO 30", 1.34, "100:130", 30, 6),
}
CASTS = {  # densité, retrait en % : ordres de grandeur, la notice prime
    "pu": (1.05, 1.0),
    "epoxy": (1.10, 0.2),
    "plaster": (1.70, 0.0),
    "concrete": (2.20, 0.0),
    "soy": (0.90, 2.0),
    "paraffin": (0.90, 2.0),
    "beeswax": (0.96, 2.0),
    "soap": (1.05, 0.0),
}
