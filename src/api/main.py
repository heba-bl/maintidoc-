"""API de recherche de MaintiDoc (FastAPI).

    uvicorn src.api.main:app --port 8000

Identité : en-tête HTTP « X-Utilisateur » (utilisateurs fictifs de config/utilisateurs.yaml). Les groupes sont lus
côté serveur ; le client ne peut pas les choisir. Toute requête d'un utilisateur inconnu est refusée (401).

Points d'entrée :
  POST /search                                  question (+ photo) -> 5 meilleurs éléments autorisés
  GET  /pages/{document_id}/{page}              image de la page d'origine (403 si hors des groupes)
  GET  /elements/{document_id}/{element_id}/image  figure ou photo conservée (403 si hors des groupes)
  GET  /elements/{document_id}/{element_id}/miniature
  GET  /utilisateurs, GET /sante
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from src import config
from src.acces import AccesRefuse, Utilisateur, charger_utilisateurs, obtenir_utilisateur, verifier_ouverture

journal = logging.getLogger("maintidoc.api")
ETAT: dict = {}
TAILLE_MAX_PHOTO = 8 * 1024 * 1024          # limite sur la taille des images (cahier des charges, budgets)


@asynccontextmanager
async def cycle_de_vie(_app: FastAPI):
    from src.indexation.encodeur_image import charger_encodeur_image
    from src.indexation.encodeur_texte import EncodeurTexteBGEM3
    from src.indexation.qdrant_index import ouvrir_client
    from src.recherche.moteur import MoteurRecherche
    from src.stockage.fichiers import ouvrir_depot
    from src.stockage.metadonnees import BaseMetadonnees

    params = config.parametres()
    pt, pi = params["indexation"]["texte"], params["indexation"]["image"]
    client = ouvrir_client()
    enc_img = charger_encodeur_image(pi["modele"]) if client.collection_exists(params["indexation"]["qdrant"]["collection_image"]) else None
    ETAT.update(client=client, base=BaseMetadonnees(), depot=ouvrir_depot(),
                moteur=MoteurRecherche(client, EncodeurTexteBGEM3(pt["modele"], lexical=pt["lexical"], longueur_max=pt["longueur_max"]),
                                       enc_img, params))
    yield
    client.close()


app = FastAPI(title="MaintiDoc", version="0.2-L2", lifespan=cycle_de_vie,
              description="Recherche multimodale sourcée avec contrôle d'accès (livrable 2).")


def utilisateur_courant(x_utilisateur: str | None = Header(default=None)) -> Utilisateur:
    try:
        return obtenir_utilisateur(x_utilisateur)
    except AccesRefuse:
        raise HTTPException(status_code=401, detail="utilisateur inconnu (en-tête X-Utilisateur)")


class ResultatAPI(BaseModel):
    rang: int
    score: float
    document_id: str
    version: str
    page: int
    element_id: str
    element_type: str
    titre_document: str
    section: str
    extrait: str
    source_ocr: bool
    listes: dict[str, int]
    url_page: str
    url_miniature: str | None


class ReponseRecherche(BaseModel):
    utilisateur: str
    groupes: list[str]
    configuration: str
    resultats: list[ResultatAPI]


@app.get("/sante")
def sante():
    return {"statut": "ok", "qdrant": config.qdrant_url() or "local", "fichiers": ETAT["depot"].description(),
            "metadonnees": ETAT["base"].description}


@app.get("/utilisateurs")
def utilisateurs():
    return [{"id": u.id, "nom": u.nom, "groupes": list(u.groupes)} for u in charger_utilisateurs().values()]


@app.post("/search", response_model=ReponseRecherche)
async def rechercher(question: str = Form(""), configuration: Literal["texte", "texte_image"] = Form("texte_image"),
                     top_k: int = Form(5), photo: UploadFile | None = File(None),
                     utilisateur: Utilisateur = Depends(utilisateur_courant)):
    donnees = await photo.read() if photo is not None else None
    if donnees is not None and len(donnees) > TAILLE_MAX_PHOTO:
        raise HTTPException(status_code=413, detail="photo trop volumineuse (8 Mo maximum)")
    if not question.strip() and not donnees:
        raise HTTPException(status_code=422, detail="question ou photo requise")
    top_k = max(1, min(top_k, 20))
    res = ETAT["moteur"].rechercher(question, utilisateur, donnees or None, configuration, top_k)
    ETAT["base"].tracer(utilisateur.id, "recherche", f"{len(res)} résultats", True, configuration)
    return ReponseRecherche(utilisateur=utilisateur.id, groupes=list(utilisateur.groupes), configuration=configuration, resultats=[
        ResultatAPI(rang=r.rang, score=r.score, document_id=r.document_id, version=r.version, page=r.page,
                    element_id=r.element_id, element_type=r.element_type, titre_document=r.titre_document,
                    section=r.section, extrait=r.extrait or r.legende, source_ocr=r.source_ocr, listes=r.listes,
                    url_page=f"/pages/{r.document_id}/{r.page}",
                    url_miniature=f"/elements/{r.document_id}/{r.element_id}/miniature" if r.cle_miniature else None)
        for r in res])


def _servir(utilisateur: Utilisateur, document_id: str, cle: str, action: str, type_mime: str) -> Response:
    """Contrôle d'accès à l'ouverture : groupes relus dans la base de métadonnées (inventaire), jamais dans la requête."""
    doc = ETAT["base"].document(document_id)
    try:
        verifier_ouverture(utilisateur, doc["groupes_acces"] if doc else None)
    except AccesRefuse as e:
        ETAT["base"].tracer(utilisateur.id, action, cle, False)
        raise HTTPException(status_code=403, detail=str(e))
    if not cle or not ETAT["depot"].existe(cle):
        ETAT["base"].tracer(utilisateur.id, action, cle, True, "introuvable")
        raise HTTPException(status_code=404, detail="fichier introuvable")
    ETAT["base"].tracer(utilisateur.id, action, cle, True)
    return Response(ETAT["depot"].lire(cle), media_type=type_mime)


@app.get("/pages/{document_id}/{page}")
def ouvrir_page(document_id: str, page: int, utilisateur: Utilisateur = Depends(utilisateur_courant)):
    return _servir(utilisateur, document_id, f"pages/{document_id}/p{page}.png", "ouverture_page", "image/png")


@app.get("/elements/{document_id}/{element_id}/{variante}")
def ouvrir_element(document_id: str, element_id: str, variante: Literal["image", "miniature"],
                   utilisateur: Utilisateur = Depends(utilisateur_courant)):
    el = ETAT["base"].element(f"{document_id}#{element_id}")
    doc = ETAT["base"].document(document_id)
    try:
        verifier_ouverture(utilisateur, doc["groupes_acces"] if doc else None)
    except AccesRefuse as e:
        ETAT["base"].tracer(utilisateur.id, "ouverture_image", f"{document_id}#{element_id}", False)
        raise HTTPException(status_code=403, detail=str(e))
    if el is None:
        raise HTTPException(status_code=404, detail="élément introuvable")
    cle = el["cle_image"] if variante == "image" else el["cle_miniature"]
    mime = "image/jpeg" if cle.endswith((".jpg", ".jpeg")) else "image/png"
    return _servir(utilisateur, document_id, cle, "ouverture_image", mime)
