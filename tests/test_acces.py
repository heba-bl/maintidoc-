"""Tests du contrôle d'accès : un utilisateur ne voit jamais un document d'un autre groupe, même s'il le vise.

    pytest tests/

Deux niveaux :
1. Tests unitaires (toujours exécutés, aucun modèle à télécharger) : un Qdrant en mémoire et un encodeur factice
   déterministe. On construit des requêtes qui visent DIRECTEMENT le document interdit (même vecteur, mêmes mots) :
   sans filtre, ce document sort premier ; avec le contrôle d'accès, il n'apparaît jamais.
2. Tests sur le vrai corpus indexé (exécutés si `python scripts/ingest.py` a été lancé) : pour chaque utilisateur et
   chaque document interdit, on pose une question qui reprend son titre exact.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src import config  # noqa: E402
from src.acces import (AccesRefuse, charger_utilisateurs, obtenir_utilisateur, verifier_ouverture,  # noqa: E402
                       verifier_resultats)
from src.recherche.moteur import MoteurRecherche  # noqa: E402

DIM = 64
TOUS = ["techniciens_dashboard", "techniciens_obd", "responsables"]
DOCS = {  # document_id : (texte, groupes) — calqués sur le modèle d'accès de l'inventaire
    "manuel_test": ("Manuel du véhicule : voyants et entretien", TOUS),
    "proc_obd_test": ("Procédure OBD de remplacement des bougies", ["techniciens_obd", "responsables"]),
    "note_couts_test": ("Note interne budget annuel de maintenance diesel 9 640 euros", ["responsables"]),
}


def vecteur(texte: str) -> np.ndarray:
    """Encodeur factice déterministe : même texte, même vecteur."""
    graine = int(hashlib.sha256(texte.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(graine).normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def lexical(texte: str) -> dict[int, float]:
    return {int(hashlib.md5(m.encode()).hexdigest()[:6], 16): 1.0 for m in texte.lower().split()}


class EncodeurTexteFactice:
    def encoder_requete(self, q):
        return {"dense": vecteur(q), "lexical": lexical(q)}


class EncodeurImageFactice:
    def encoder_textes(self, textes):
        return np.stack([vecteur("img:" + t) for t in textes])

    def encoder_images(self, images):
        return np.stack([vecteur("img:" + i.decode()) for i in images])


@pytest.fixture(scope="module")
def moteur():
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
                             sparse_vectors_config={"lexical": models.SparseVectorParams()})
    client.create_collection("i", vectors_config={"clip": models.VectorParams(size=DIM, distance=models.Distance.COSINE)})
    for n, (did, (texte, groupes)) in enumerate(DOCS.items()):
        charge = {"uid": f"{did}#p1", "document_id": did, "version": "v1", "page": 1, "element_id": "passage_p1_1",
                  "element_type": "passage", "titre_document": did, "groupes_acces": groupes, "extrait": texte}
        lx = lexical(texte)
        client.upsert("t", [models.PointStruct(id=n, payload=charge, vector={
            "dense": vecteur(texte).tolist(), "lexical": models.SparseVector(indices=sorted(lx), values=[lx[k] for k in sorted(lx)])})])
        client.upsert("i", [models.PointStruct(id=n, payload={**charge, "element_type": "photo"},
                                               vector={"clip": vecteur("img:" + did).tolist()})])
    params = config.parametres()
    params["indexation"]["qdrant"] = {"collection_texte": "t", "collection_image": "i"}
    return MoteurRecherche(client, EncodeurTexteFactice(), EncodeurImageFactice(), params), client


def test_question_identique_au_document_interdit(moteur):
    """La question reprend mot pour mot la note réservée aux responsables : un technicien ne la voit jamais."""
    m, client = moteur
    question = DOCS["note_couts_test"][0]
    brut = client.query_points("t", query=vecteur(question).tolist(), using="dense", limit=1, with_payload=True).points
    assert brut[0].payload["document_id"] == "note_couts_test", "sans filtre, la question cible bien la note"
    for uid in ("tech_dashboard", "tech_obd"):
        res = m.rechercher(question, obtenir_utilisateur(uid), configuration="texte_image", top_k=10)
        assert res, "les documents autorisés restent trouvables"
        assert all(r.document_id != "note_couts_test" for r in res)
    res = m.rechercher(question, obtenir_utilisateur("responsable"), configuration="texte_image", top_k=10)
    assert res[0].document_id == "note_couts_test", "le responsable, lui, la voit en premier"


def test_niveau_1_ne_voit_pas_les_procedures_obd(moteur):
    """Le technicien dashboard (niveau 1) ne voit pas une procédure OBD, même en la visant mot pour mot."""
    m, _ = moteur
    u = obtenir_utilisateur("tech_dashboard")
    res = m.rechercher(DOCS["proc_obd_test"][0], u, configuration="texte_image", top_k=10)
    assert {r.document_id for r in res} <= {"manuel_test"}
    for r in res:
        assert set(r.groupes_acces) & set(u.groupes)


def test_photo_identique_a_une_image_interdite(moteur):
    """Recherche par photo : la photo jointe est l'image exacte d'un document interdit, elle n'est pas renvoyée."""
    m, _ = moteur
    res = m.rechercher("", obtenir_utilisateur("tech_obd"), photo=b"note_couts_test", configuration="texte_image", top_k=10)
    assert all(r.document_id != "note_couts_test" for r in res)
    res = m.rechercher("", obtenir_utilisateur("responsable"), photo=b"note_couts_test", configuration="texte_image", top_k=1)
    assert res[0].document_id == "note_couts_test"


def test_le_filtre_est_applique_dans_la_requete_qdrant(moteur):
    """Le filtre d'accès est passé à Qdrant (avant le classement), pas appliqué après coup sur les résultats."""
    m, client = moteur
    appels = []
    original = client.query_points

    def espion(*a, **kw):
        appels.append(kw.get("query_filter"))
        return original(*a, **kw)

    client.query_points = espion
    try:
        m.rechercher("budget annuel", obtenir_utilisateur("tech_obd"), photo=b"x", configuration="texte_image")
    finally:
        client.query_points = original
    assert appels and all(f is not None for f in appels)
    for f in appels:
        cond = f.must[0]
        assert cond.key == "groupes_acces" and set(cond.match.any) == {"techniciens_obd"}


def test_ouverture_page_ou_image_refusee():
    """Ouvrir la page ou l'image d'un document d'un autre groupe est refusé, avec le même message qu'un document absent."""
    u = obtenir_utilisateur("tech_dashboard")
    with pytest.raises(AccesRefuse) as interdit:
        verifier_ouverture(u, ["responsables"])
    with pytest.raises(AccesRefuse) as inconnu:
        verifier_ouverture(u, None)
    assert str(interdit.value) == str(inconnu.value)
    verifier_ouverture(u, TOUS)          # document autorisé : pas d'exception


def test_utilisateur_inconnu_refuse():
    with pytest.raises(AccesRefuse):
        obtenir_utilisateur("intrus")
    with pytest.raises(AccesRefuse):
        obtenir_utilisateur(None)


def test_controle_a_l_affichage_retire_toute_anomalie():
    class R:
        def __init__(self, g):
            self.groupes_acces = g

    u = obtenir_utilisateur("tech_obd")
    assert len(verifier_resultats(u, [R(TOUS), R(["responsables"])])) == 1


def test_configuration_utilisateurs_coherente():
    """Au moins 2 utilisateurs fictifs dans des groupes différents, tous les groupes déclarés."""
    us = charger_utilisateurs()
    assert len({u.groupes for u in us.values()}) >= 2


# ---------------------------------------------------------------- tests sur le corpus réel indexé
INDEX = config.DOSSIER_DONNEES / "qdrant_local"
corpus_indexe = pytest.mark.skipif(not (INDEX.exists() and any(INDEX.iterdir())) and not config.qdrant_url(),
                                   reason="corpus non indexé : lancer python scripts/ingest.py")


@pytest.fixture(scope="module")
def moteur_reel():
    from src.indexation.encodeur_texte import EncodeurTexteBGEM3
    from src.indexation.qdrant_index import ouvrir_client

    params = config.parametres()
    client = ouvrir_client()
    yield MoteurRecherche(client, EncodeurTexteBGEM3(params["indexation"]["texte"]["modele"]), None, params)
    client.close()


@corpus_indexe
def test_corpus_reel_aucun_document_interdit_meme_vise_par_son_titre(moteur_reel):
    from src.ingestion.inventaire import lire_inventaire

    docs = lire_inventaire(config.CORPUS_DEFAUT)
    for uid, u in charger_utilisateurs().items():
        interdits = [d for d in docs if not set(d.groupes_acces) & set(u.groupes)]
        for d in interdits:
            res = moteur_reel.rechercher(f"{d.titre} {d.document_id}", u, configuration="texte", top_k=10)
            assert all(r.document_id != d.document_id for r in res), f"{uid} voit {d.document_id}"
            assert all(set(r.groupes_acces) & set(u.groupes) for r in res)
