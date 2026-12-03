"""Moteur de recherche multimodale de MaintiDoc.

Pour une question (texte, avec ou sans photo) et un utilisateur :
1. le filtre d'accès de l'utilisateur est construit (src/acces) ;
2. jusqu'à quatre listes de candidats sont demandées à Qdrant, TOUTES avec ce filtre :
   - texte_dense   : vecteur dense BGE-M3 de la question / index texte ;
   - texte_lexical : poids lexicaux BGE-M3 de la question / index texte (codes P0420, V06, F14…) ;
   - visuel        : vecteur CLIP de la question / index des figures et photos ;
   - photo         : vecteur CLIP de la photo fournie / index des figures et photos ;
3. les listes sont fusionnées par RRF ;
4. les 5 meilleurs éléments sont renvoyés avec document, page, type, extrait ou miniature, et score.

Configurations comparées à l'évaluation : « texte » (listes texte seules) et « texte_image » (toutes les listes).
Pas de reclassement (reranking) : il est prévu en semaine 5.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models

from src import config
from src.acces import Utilisateur, filtre_acces, verifier_resultats
from src.recherche.fusion import rrf

journal = logging.getLogger(__name__)

CONFIGURATIONS = {
    "texte": ("texte_dense", "texte_lexical"),
    "texte_image": ("texte_dense", "texte_lexical", "visuel", "photo"),
}


@dataclass
class Resultat:
    rang: int
    uid: str
    score: float                      # score RRF
    document_id: str
    version: str
    page: int
    element_id: str
    element_type: str
    titre_document: str
    section: str
    legende: str
    extrait: str
    groupes_acces: list[str]
    equipement_id: list[str]
    cle_miniature: str
    cle_image: str
    cle_page: str
    source_ocr: bool
    listes: dict[str, int] = field(default_factory=dict)      # rang de l'élément dans chaque liste

    @property
    def citation(self) -> str:
        return f"{self.document_id} p.{self.page} · {self.element_id}"


class MoteurRecherche:
    def __init__(self, client: QdrantClient, encodeur_texte, encodeur_image=None, params: dict | None = None):
        self.client = client
        self.encodeur_texte = encodeur_texte
        self.encodeur_image = encodeur_image
        self.params = params or config.parametres()
        q = self.params["indexation"]["qdrant"]
        self.col_texte, self.col_image = q["collection_texte"], q["collection_image"]
        self._image_disponible = encodeur_image is not None and client.collection_exists(self.col_image)

    def _liste(self, collection: str, vecteur, using: str, filtre: models.Filter, limite: int) -> list[tuple[str, dict]]:
        reponse = self.client.query_points(collection, query=vecteur, using=using, query_filter=filtre, limit=limite,
                                           with_payload=True)
        # Départage déterministe des ex aequo (au millionième près) par identifiant : plusieurs manuels contiennent des
        # figures identiques, et le moteur local et le serveur Qdrant ne rangent pas les égalités dans le même ordre.
        points = sorted(reponse.points, key=lambda p: (-round(p.score, 6), p.payload["uid"]))
        return [(p.payload["uid"], p.payload) for p in points]

    def listes(self, question: str, utilisateur: Utilisateur, photo: bytes | None = None,
               configuration: str = "texte_image", limite: int | None = None) -> tuple[dict[str, list[str]], dict[str, dict]]:
        """Listes de candidats (uid classés) et charges utiles, toutes filtrées par les groupes de l'utilisateur."""
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"configuration inconnue : {configuration}")
        actives = CONFIGURATIONS[configuration]
        limite = limite or self.params["recherche"]["candidats_par_liste"]
        filtre = filtre_acces(utilisateur)
        listes: dict[str, list[str]] = {}
        charges: dict[str, dict] = {}

        def ajouter(nom, resultats):
            listes[nom] = [u for u, _ in resultats]
            for u, p in resultats:
                charges.setdefault(u, p)

        question = (question or "").strip()
        if question:
            v = self.encodeur_texte.encoder_requete(question)
            if "texte_dense" in actives:
                ajouter("texte_dense", self._liste(self.col_texte, v["dense"].tolist(), "dense", filtre, limite))
            if "texte_lexical" in actives and v["lexical"]:
                creux = models.SparseVector(indices=sorted(v["lexical"]), values=[v["lexical"][i] for i in sorted(v["lexical"])])
                ajouter("texte_lexical", self._liste(self.col_texte, creux, "lexical", filtre, limite))
            if "visuel" in actives and self._image_disponible:
                vq = self.encodeur_image.encoder_textes([question])[0].tolist()
                ajouter("visuel", self._liste(self.col_image, vq, "clip", filtre, limite))
        if photo is not None and "photo" in actives and self._image_disponible:
            vp = self.encodeur_image.encoder_images([photo])[0].tolist()
            ajouter("photo", self._liste(self.col_image, vp, "clip", filtre, limite))
        return listes, charges

    def rechercher(self, question: str, utilisateur: Utilisateur, photo: bytes | None = None,
                   configuration: str = "texte_image", top_k: int | None = None) -> list[Resultat]:
        t0 = time.perf_counter()
        r = self.params["recherche"]
        top_k = top_k or r["top_k"]
        listes, charges = self.listes(question, utilisateur, photo, configuration)
        fusion = rrf(listes, k=r["rrf_k"], poids=r.get("poids"))
        resultats = []
        for rang, (uid, score, rangs) in enumerate(fusion[:top_k], start=1):
            p = charges[uid]
            resultats.append(Resultat(
                rang=rang, uid=uid, score=round(score, 5), document_id=p["document_id"], version=p["version"],
                page=p["page"], element_id=p["element_id"], element_type=p["element_type"],
                titre_document=p["titre_document"], section=p.get("section", ""), legende=p.get("legende", ""),
                extrait=p.get("extrait", ""), groupes_acces=p["groupes_acces"], equipement_id=p.get("equipement_id", []),
                cle_miniature=p.get("cle_miniature", ""), cle_image=p.get("cle_image", ""), cle_page=p.get("cle_page", ""),
                source_ocr=p.get("source_ocr", False), listes=rangs))
        resultats = verifier_resultats(utilisateur, resultats)
        journal.info("recherche %s (%s) : %d listes, %d résultats en %.2f s", utilisateur.id, configuration,
                     len(listes), len(resultats), time.perf_counter() - t0)
        return resultats

    def classement(self, question: str, utilisateur: Utilisateur, photo: bytes | None = None,
                   configuration: str = "texte_image", profondeur: int = 10) -> list[tuple[str, int]]:
        """(document_id, page) des `profondeur` premiers résultats : sert au calcul de Recall@5 et MRR@10."""
        return [(x.document_id, x.page) for x in self.rechercher(question, utilisateur, photo, configuration, profondeur)]
