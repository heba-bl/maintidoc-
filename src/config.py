"""Configuration : chemins du dépôt, paramètres (config/parametres.yaml) et variables d'environnement (.env).

Les secrets (mots de passe PostgreSQL et MinIO) ne sont lus que dans l'environnement : ils ne figurent ni dans
le dépôt ni dans les journaux.
"""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_CONFIG = RACINE / "config"
DOSSIER_DONNEES = RACINE / "data"          # sorties locales de l'ingestion (ignorées par Git)
CORPUS_DEFAUT = RACINE / "corpus"


def _charger_env() -> None:
    """Charge le fichier .env s'il existe, sans écraser les variables déjà définies."""
    fichier = RACINE / ".env"
    if not fichier.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv absent : lecture minimale
        for ligne in fichier.read_text(encoding="utf-8").splitlines():
            ligne = ligne.strip()
            if ligne and not ligne.startswith("#") and "=" in ligne:
                cle, _, valeur = ligne.partition("=")
                os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))
        return
    load_dotenv(fichier, override=False)


_charger_env()


@lru_cache(maxsize=1)
def _parametres_fichier() -> dict[str, Any]:
    with open(DOSSIER_CONFIG / "parametres.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parametres() -> dict[str, Any]:
    """Copie modifiable des paramètres (les scripts d'évaluation changent certains réglages en mémoire)."""
    return copy.deepcopy(_parametres_fichier())


def env(nom: str, defaut: str = "") -> str:
    return os.environ.get(nom, defaut).strip()


def qdrant_url() -> str:
    """URL du serveur Qdrant. Vide : mode local embarqué (tests, développement sans Docker)."""
    return env("QDRANT_URL")


def qdrant_chemin_local() -> Path:
    return Path(env("QDRANT_CHEMIN_LOCAL") or DOSSIER_DONNEES / "qdrant_local")


def base_url() -> str:
    """URL SQLAlchemy de la base de métadonnées. PostgreSQL si les variables sont définies, sinon SQLite local."""
    directe = env("DATABASE_URL")
    if directe:
        return directe
    hote = env("POSTGRES_HOST")
    if hote:
        utilisateur = env("POSTGRES_USER", "maintidoc")
        mot_de_passe = env("POSTGRES_PASSWORD")
        port = env("POSTGRES_PORT", "5432")
        base = env("POSTGRES_DB", "maintidoc")
        return f"postgresql+pg8000://{utilisateur}:{mot_de_passe}@{hote}:{port}/{base}"
    DOSSIER_DONNEES.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(DOSSIER_DONNEES / 'maintidoc.db').as_posix()}"


def minio_actif() -> bool:
    return bool(env("MINIO_ENDPOINT"))


def appareil(preference: str | None = None) -> str:
    """« cuda » si un GPU est disponible, sinon « cpu ». MAINTIDOC_APPAREIL force le choix."""
    choix = preference or env("MAINTIDOC_APPAREIL")
    if choix:
        return choix
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
