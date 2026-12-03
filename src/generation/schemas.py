"""Sorties structurées, validées avec Pydantic (cahier des charges, section 7), et prompts versionnés."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

from src import config


class AnalyseVisuelle(BaseModel):
    lisible: bool
    vehicule: str                  # modèle écrit sur la photo, chaîne vide sinon
    voyants_allumes: list[str]     # codes V01…V11 identifiés avec certitude
    description: str
    texte_lu: str
    besoin_clarification: bool
    question_clarification: str


class Citation(BaseModel):
    document_id: str
    page: int
    element_id: str


class ReponseSourcee(BaseModel):
    status: Literal["answered", "needs_clarification", "insufficient_sources", "contradiction"]
    answer: str
    citations: list[Citation]
    uncertainties: list[str]
    clarification_question: str


def schema_json(modele: type[BaseModel]) -> dict:
    """Schéma JSON strict (tous les champs requis, aucun champ en plus) accepté par les sorties structurées."""
    def nettoyer(s):
        if isinstance(s, dict):
            s = {k: nettoyer(v) for k, v in s.items() if k not in ("title", "default")}
            if s.get("type") == "object":
                s["additionalProperties"] = False
                s["required"] = list(s.get("properties", {}))
            return s
        if isinstance(s, list):
            return [nettoyer(x) for x in s]
        return s

    brut = modele.model_json_schema()
    defs = brut.pop("$defs", {})
    texte = json.dumps(brut)
    for nom, d in defs.items():          # schémas imbriqués remis en ligne (pas de $ref)
        texte = texte.replace(json.dumps({"$ref": f"#/$defs/{nom}"}), json.dumps(d))
    return nettoyer(json.loads(texte))


def lire_json(texte: str, modele: type[BaseModel]) -> tuple[BaseModel | None, str]:
    """Extrait et valide l'objet JSON d'une réponse. Renvoie (objet ou None, message d'erreur)."""
    texte = texte.strip()
    m = re.search(r"\{.*\}", texte, re.S)
    if not m:
        return None, "aucun objet JSON"
    try:
        return modele.model_validate(json.loads(m.group(0))), ""
    except (json.JSONDecodeError, ValidationError) as e:
        return None, f"JSON invalide : {str(e)[:200]}"


@lru_cache(maxsize=8)
def prompt(nom: str) -> dict:
    """prompts/<nom>.yaml : identifiant, version, texte système et gabarit du message utilisateur."""
    with open(config.RACINE / "prompts" / f"{nom}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
