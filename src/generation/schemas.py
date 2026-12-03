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


@lru_cache(maxsize=16)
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


_DECODEUR = json.JSONDecoder(strict=False)        # accepte un retour à la ligne brut dans une chaîne


def _exemple(schema: dict) -> tuple[object, list[str]]:
    """Objet d'exemple « à remplir » (champs vides) et liste des valeurs permises des champs à choix."""
    choix = []

    def ex(s, nom=""):
        if "enum" in s:                      # aucune valeur pré-remplie : ne pas orienter le choix du modèle
            choix.append(f"{nom} : " + " | ".join(map(str, s["enum"])))
            return ""
        t = s.get("type")
        if t == "object":
            return {k: ex(v, k) for k, v in s.get("properties", {}).items()}
        if t == "array":
            return [ex(s["items"], nom)] if s.get("items", {}).get("type") == "object" else []
        return {"boolean": False, "integer": 0, "number": 0}.get(t, "")

    return ex(schema), list(dict.fromkeys(choix))


def _assouplir(v, s: dict):
    """Corrige les petits écarts de FORME sans toucher au contenu : null → "" ou [], texte seul → liste d'un élément,
    valeur à choix en minuscules, champ manquant → vide (puis la validation décide)."""
    t = s.get("type")
    if "enum" in s:
        return v.strip().lower() if isinstance(v, str) else v
    if t == "object":
        if not isinstance(v, dict):
            return v
        return {k: _assouplir(v.get(k), ps) for k, ps in s.get("properties", {}).items()}
    if t == "array":
        if v is None:
            return []
        if isinstance(v, (str, dict)):
            v = [v] if v else []
        return [_assouplir(x, s.get("items", {})) for x in v if x is not None] if isinstance(v, list) else v
    if t == "string" and v is None:
        return ""
    return v


def lire_json(texte: str, modele: type[BaseModel], tolerant: bool = False) -> tuple[BaseModel | None, str]:
    """Extrait et valide l'objet JSON d'une réponse. Renvoie (objet ou None, message d'erreur).

    Tolérant sur l'EXTRACTION (bloc ```json, texte avant ou après l'objet, accolade dans le texte qui précède, objet
    recopié deux fois, gabarit vide recopié avant la vraie réponse, objet emballé dans « properties » comme le schéma),
    strict sur la VALIDATION : tous les champs du schéma, avec les bons types. Le gabarit d'exemple recopié seul, sans
    être rempli, n'est pas une réponse (None). tolerant=True corrige en plus les petits écarts de forme (_assouplir) ;
    le benchmark ne l'utilise que pour noter le contenu, jamais pour « JSON valide »."""
    schema = schema_json(modele)
    gabarit, _ = _exemple(schema)
    erreur, premiere_erreur, secours = "aucun objet JSON", "", None
    for m in re.finditer(r"\{", texte or ""):             # chaque accolade ouvrante, dans l'ordre
        try:
            brut, _ = _DECODEUR.raw_decode(texte, m.start())   # ignore le texte qui suit l'objet
        except json.JSONDecodeError as e:
            erreur = f"JSON invalide : {str(e)[:200]}"
            continue
        if not isinstance(brut, dict):
            continue
        candidats = [brut]
        if isinstance(brut.get("properties"), dict) and set(brut) <= {"properties", "type", "required", "additionalProperties"}:
            candidats.append(brut["properties"])
        for c in candidats:
            if tolerant:
                c = _assouplir(c, schema)
            try:
                obj = modele.model_validate(c)
            except ValidationError as e:
                premiere_erreur = premiere_erreur or f"JSON invalide : {str(e)[:200]}"
                continue
            if c == gabarit:                 # gabarit d'exemple recopié tel quel : chercher la vraie réponse après
                secours = secours or obj
                continue
            return obj, ""
    if secours is not None:              # seul le gabarit vide a été recopié : ce n'est pas une réponse
        return None, "gabarit d'exemple recopié sans être rempli"
    return None, premiere_erreur or erreur


def exemple_json(schema: dict) -> str:
    """Consigne de format pour un modèle SANS décodage contraint : un objet d'exemple à remplir (plutôt que le schéma
    brut, qu'un petit modèle a tendance à recopier) et la liste des valeurs permises pour les champs à choix."""
    objet, choix = _exemple(schema)
    texte = ("Réponds uniquement par un objet JSON valide, sans texte autour, avec exactement ces champs "
             "(exemple de forme à remplir) :\n" + json.dumps(objet, ensure_ascii=False, indent=1))
    if choix:
        texte += "\nValeurs permises : " + " ; ".join(choix)
    return texte


@lru_cache(maxsize=8)
def prompt(nom: str) -> dict:
    """prompts/<nom>.yaml : identifiant, version, texte système et gabarit du message utilisateur."""
    with open(config.RACINE / "prompts" / f"{nom}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
