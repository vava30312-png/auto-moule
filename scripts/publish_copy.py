"""Prépare `publication/auto-moule/` : la copie à envoyer sur GitHub, sans notes internes ni trace personnelle.

    python3 scripts/publish_copy.py

La copie a son propre historique Git, neuf et signé d'un nom neutre ; l'historique de travail reste sur cet ordinateur.
Relancer la commande après un changement ajoute une version à cette copie. Rien n'est envoyé : c'est à vous de publier.
S'arrête si le nom d'utilisateur, le nom, l'e-mail ou un dossier de cet ordinateur se trouve dans un fichier.
"""
from __future__ import annotations

import getpass
import io
import re
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COPY = ROOT / "publication" / "auto-moule"
PRIVATE = {"DECISIONS.md", "MORNING_REPORT.md", "MARKETING.md", "CRITIQUE_V1.md", "PUBLIER.md"}
SECRETS = re.compile(rb"sk_live_\w+|sk_test_\w{10,}|whsec_\w{10,}|ghp_\w{20,}|github_pat_\w+|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY")


def git(*args: str, where: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=where, capture_output=True, text=True, check=True).stdout


def personal() -> list[bytes]:
    """Ce qui désigne cette personne ou cet ordinateur, lu sur place et jamais écrit dans un fichier."""
    found = {getpass.getuser(), str(Path.home()), socket.gethostname().split(".")[0]}
    for key in ("user.name", "user.email"):
        found.add(subprocess.run(["git", "config", key], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    found |= {line for line in git("log", "--format=%an%n%ae").splitlines()}
    found |= {word.split("@")[0] for word in found if "@" in word}
    return [word.lower().encode() for word in found if len(word) > 3]


def inspect(name: str, data: bytes, words: list[bytes]) -> list[str]:
    low = data.lower()
    problems = [f"{name} : contient « {word.decode()} »" for word in words if re.search(rb"(?<![a-z0-9])" + re.escape(word) + rb"(?![a-z0-9])", low)]
    problems += [f"{name} : ressemble à une clé secrète"] if SECRETS.search(data) else []
    if name.endswith((".whl", ".zip")):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for inner in archive.namelist():
                problems += inspect(f"{name}/{inner}", archive.read(inner), words)
    return problems


def main() -> int:
    names = [n for n in git("ls-files", "--cached", "--others", "--exclude-standard").splitlines() if n not in PRIVATE and (ROOT / n).is_file()]
    words, problems = personal(), []
    for name in names:
        problems += inspect(name, name.encode() + b"\n" + (ROOT / name).read_bytes(), words)
    if problems:
        print("Copie non faite. À corriger :", *problems, sep="\n  ")
        return 1
    if not (COPY / ".git").is_dir():
        COPY.mkdir(parents=True, exist_ok=True)
        git("init", "-q", "-b", "main", where=COPY)
    for key, value in (("user.name", "Auto-Moule"), ("user.email", "noreply@auto-moule.invalid"), ("commit.gpgsign", "false")):
        git("config", key, value, where=COPY)
    for old in git("ls-files", where=COPY).splitlines():
        (COPY / old).unlink(missing_ok=True)
    for name in names:
        (COPY / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, COPY / name)
    git("add", "-A", where=COPY)
    if git("status", "--porcelain", where=COPY):
        git("commit", "-q", "-m", "Update Auto-Moule" if git("branch", "--list", where=COPY) else "Auto-Moule", where=COPY)
    print(f"{len(names)} fichiers contrôlés, rien de personnel. Copie prête : {COPY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
