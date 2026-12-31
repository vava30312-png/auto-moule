"""Structures communes à tous les types de moule."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from . import meshops as mo
from .i18n import Text
from .params import RATIOS, MoldParams


FILES = {"coque_A": "shell_A", "coque_B": "shell_B", "socle": "base", "noyau": "core", "piece_maitresse": "master_part",
         "moule_haut": "mold_top", "moule_bas": "mold_bottom", "bac": "tray", "outil_haut": "pour_box_top",
         "outil_bas": "pour_box_bottom", "plaque_haut": "plate_top", "plaque_bas": "plate_bottom"}  # ASCII et communs à toutes les langues

OVERPOUR = 1.05  # marge conseillée pour les pertes de gobelet


@dataclass
class KitPart:
    name: str                 # identifiant ; FILES donne le nom du fichier livré
    solid: mo.M               # position assemblée
    explode: tuple            # direction de la vue éclatée (mm à éclatement 100 %)
    flip: bool = False        # imprimer retourné (face extérieure plate sur le plateau)
    quantity: int = 1
    mesh: trimesh.Trimesh | None = None  # prêt à imprimer : étanche, posé sur z = 0
    overhang_mm2: float = 0.0            # plus grand plafond à plus de 50°, dans l'orientation livrée

    @property
    def filename(self) -> str:
        return f"{FILES[self.name]}.stl"

    @property
    def label(self) -> Text:
        return Text(f"part.{self.name}")

    def finalize(self) -> None:
        solid = self.solid.rotate([180, 0, 0]) if self.flip else self.solid
        low, high = mo.bounds(solid)
        self.mesh = mo.printable(solid.translate([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]]), self.label)
        self.overhang_mm2 = largest_overhang(self.mesh)


def largest_overhang(mesh: trimesh.Trimesh) -> float:
    """Aire du plus grand plafond à supporter ; les détails de moins de 6,5 mm se pontent seuls."""
    steep = (mesh.face_normals[:, 2] < -np.sin(np.radians(50))) & (mesh.triangles[:, :, 2].max(axis=1) > 0.6)
    if not steep.any():
        return 0.0
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency[steep[mesh.face_adjacency].all(axis=1)], node_count=len(steep))
    area = np.bincount(labels, weights=mesh.area_faces * steep)
    worst = 0.0
    for group in np.flatnonzero(area > 40):
        if np.sort(np.ptp(mesh.triangles[(labels == group) & steep].reshape(-1, 3), axis=0))[1] > 6.5:
            worst = max(worst, float(area[group]))
    return worst


@dataclass
class Kit:
    mode: str
    parts: list[KitPart]
    piece: trimesh.Trimesh          # pièce mise à l'échelle, position assemblée
    to_assembly: np.ndarray         # matrice 4x4 repère de la pièce chargée -> assemblage
    stats: dict
    warnings: list[str] = field(default_factory=list)
    voids: mo.M | None = None       # volume réellement rempli (coupes, PDF)
    extras: list = field(default_factory=list)  # (nom, volume, éclatement) : montrés à l'écran, jamais livrés
    guides: dict = field(default_factory=dict)  # points remarquables pour l'audit visuel

    def finalize(self) -> "Kit":
        for part in self.parts:
            part.finalize()
        steep = [p.label for p in self.parts if p.overhang_mm2 and p.name != "piece_maitresse"]
        if steep:
            self.warnings.append(Text("warn.overhang", parts=steep))
        return self


def silicone_stats(volume: float, params: MoldParams) -> dict:
    """Pesées, pour un volume de silicone en mm³."""
    grams = volume / 1000 * params.silicone_density
    a, b = RATIOS[params.mix_ratio]
    to_mix = grams * OVERPOUR
    return {"silicone_volume_cm3": volume / 1000, "silicone_mass_g": grams, "mix_total_g": to_mix,
            "mix_a_g": to_mix * a / (a + b), "mix_b_g": to_mix * b / (a + b)}


def placement(rotation: np.ndarray, scale: float, translation=(0, 0, 0)) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * scale
    matrix[:3, 3] = translation
    return matrix


def spin_to_long_axis(points: np.ndarray) -> np.ndarray:
    """Rotation autour de Z alignant le rectangle englobant minimal, grand côté sur X."""
    import shapely

    box = shapely.multipoints(points[:, :2]).minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return np.eye(3)
    corners = np.asarray(box.exterior.coords)
    sides = np.diff(corners, axis=0)[:2]
    lengths = np.hypot(*sides.T)
    current = np.ptp(points[:, :2], axis=0)
    if lengths.prod() > 0.985 * current.prod():  # gain négligeable : ne pas tourner la pièce
        angle = 0.0 if current[0] >= current[1] * 0.999 else -np.pi / 2
    else:
        long = sides[int(np.argmax(lengths))]
        angle = -np.arctan2(long[1], long[0])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def spin_to_split_plane(points: np.ndarray, reach: float) -> np.ndarray:
    """Rotation autour de Z minimisant l'enveloppe dépouillée selon Y (coques qui s'écartent en ±Y).

    Le plan de joint y = 0 passe ainsi naturellement par les anses et les plans de symétrie.
    """
    flat = np.unique(np.round(points[:, :2], 1), axis=0)
    best = None
    for degrees in range(0, 180, 5):
        a = np.radians(degrees)
        x, y = flat @ [np.cos(a), -np.sin(a)], flat @ [np.sin(a), np.cos(a)]
        y = np.abs(y - (y.min() + y.max()) / 2)
        bins = ((x - x.min()) / 1.5).astype(int)
        # Un point (x, y) impose du silicone de 0 à |y| sur une largeur de ± reach.
        height = np.zeros(bins.max() + 1)
        np.maximum.at(height, bins, y)
        k = int(reach / 1.5)
        padded = np.pad(height, 2 * k)
        spread = np.max([np.roll(padded, i) + np.sqrt(max(reach**2 - (1.5 * i) ** 2, 0)) * (np.roll(padded, i) > 0) for i in range(-k, k + 1)], axis=0)
        cost = spread.sum() * (1.0 if degrees % 90 == 0 else 1.02)  # à égalité, on garde les axes du fichier
        cost -= 1e-3 * np.ptp(x)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, a)
    c, s = np.cos(best[1]), np.sin(best[1])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def smallest_rectangle(points: np.ndarray, margin: float) -> float:
    """Aire du plus petit rectangle (toutes orientations) contenant les points, marge comprise."""
    import shapely

    box = shapely.multipoints(points[:, :2]).minimum_rotated_rectangle
    sides = np.hypot(*np.diff(np.asarray(box.exterior.coords), axis=0)[:2].T)
    aligned = np.ptp(points[:, :2], axis=0)
    return float(min(np.prod(sides + 2 * margin), np.prod(aligned + 2 * margin)))
