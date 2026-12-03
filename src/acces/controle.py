"""Contrôle d'accès de MaintiDoc.

Règle : un élément est visible par un utilisateur si au moins un des groupes de l'utilisateur figure dans
`groupes_acces` de l'élément (repris de la colonne `groupe_acces` de corpus/inventaire.csv).

Trois points de contrôle, du plus important au filet de sécurité :
1. AVANT la recherche : `filtre_acces()` construit un filtre Qdrant sur la charge utile `groupes_acces`, passé à
   chaque requête. Qdrant n'examine que les points autorisés : un document interdit ne peut ni apparaître dans
   les résultats ni influencer le classement.
2. À l'ouverture d'une page, d'une figure ou d'une photo : `peut_consulter()` relit les groupes du document
   dans l'inventaire (et non dans la requête du client) avant de servir le fichier.
3. À l'affichage : `verifier_resultats()` recontrôle chaque résultat. Il ne doit jamais rien retirer ; s'il le
   fait, c'est une anomalie, signalée comme telle.

Les groupes d'un utilisateur sont toujours lus dans config/utilisateurs.yaml, côté serveur.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from qdrant_client import models

from src import config

journal = logging.getLogger(__name__)


class AccesRefuse(PermissionError):
    """Utilisateur inconnu, ou document hors de ses groupes. Le message ne révèle pas si le document existe."""


@dataclass(frozen=True)
class Utilisateur:
    id: str
    nom: str
    groupes: tuple[str, ...]


@lru_cache(maxsize=4)
def charger_utilisateurs(chemin: str | None = None) -> dict[str, Utilisateur]:
    fichier = Path(chemin) if chemin else config.DOSSIER_CONFIG / "utilisateurs.yaml"
    with open(fichier, encoding="utf-8") as f:
        donnees = yaml.safe_load(f)
    groupes_connus = set(donnees.get("groupes", {}))
    utilisateurs = {}
    for u in donnees["utilisateurs"]:
        groupes = tuple(u["groupes"])
        inconnus = set(groupes) - groupes_connus
        if inconnus:
            raise ValueError(f"utilisateur {u['id']} : groupes non déclarés {sorted(inconnus)}")
        if not groupes:
            raise ValueError(f"utilisateur {u['id']} sans groupe")
        utilisateurs[u["id"]] = Utilisateur(u["id"], u.get("nom", u["id"]), groupes)
    return utilisateurs


def obtenir_utilisateur(identifiant: str | None) -> Utilisateur:
    utilisateurs = charger_utilisateurs()
    if not identifiant or identifiant not in utilisateurs:
        raise AccesRefuse("utilisateur inconnu")
    return utilisateurs[identifiant]


def filtre_acces(utilisateur: Utilisateur, autres: list[models.Condition] | None = None) -> models.Filter:
    """Filtre Qdrant : groupes_acces ∩ groupes de l'utilisateur ≠ ∅ (et conditions supplémentaires éventuelles)."""
    condition = models.FieldCondition(key="groupes_acces", match=models.MatchAny(any=list(utilisateur.groupes)))
    return models.Filter(must=[condition, *(autres or [])])


def peut_consulter(utilisateur: Utilisateur, groupes_document: list[str] | tuple[str, ...]) -> bool:
    return bool(set(utilisateur.groupes) & set(groupes_document))


def verifier_ouverture(utilisateur: Utilisateur, groupes_document: list[str] | None) -> None:
    """Ouverture d'une page, d'une figure ou d'une photo. `groupes_document` vient de l'inventaire (None : inconnu).
    Même refus pour un document inexistant et un document interdit : on ne révèle pas ce qui existe."""
    if not groupes_document or not peut_consulter(utilisateur, groupes_document):
        raise AccesRefuse("document inexistant ou non autorisé pour cet utilisateur")


def verifier_resultats(utilisateur: Utilisateur, resultats: list) -> list:
    """Contrôle à l'affichage : ne garde que les résultats autorisés et signale toute anomalie."""
    sains = [r for r in resultats if peut_consulter(utilisateur, r.groupes_acces)]
    if len(sains) != len(resultats):
        journal.error("ANOMALIE : %d résultat(s) hors des groupes de %s retiré(s) à l'affichage",
                      len(resultats) - len(sains), utilisateur.id)
    return sains
