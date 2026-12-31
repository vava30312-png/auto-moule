"""Moteur géométrique d'Auto-Moule : déterministe, sans dépendance web."""
import warnings

# NumPy 2.0 + Accelerate (puces Apple récentes) lève de faux avertissements sur `@`,
# les résultats sont corrects (vérifié contre einsum).
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
