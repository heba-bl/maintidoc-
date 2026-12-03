"""Index Qdrant : deux collections (texte et image), métadonnées en charge utile pour le filtrage.

- maintidoc_texte : vecteur dense « dense » (BGE-M3, cosinus) et vecteur creux « lexical » (poids lexicaux BGE-M3).
- maintidoc_image : vecteur « clip » (encodeur texte-image compatible CLIP, cosinus).

Chaque point porte les métadonnées de l'inventaire, dont `groupes_acces`. Ce champ est indexé (mot-clé) : le
filtre d'accès est appliqué par Qdrant pendant la recherche elle-même, jamais après coup sur les résultats.
"""
from __future__ import annotations

import logging

from qdrant_client import QdrantClient, models

from src import config
from src.modeles import Element

journal = logging.getLogger(__name__)

CHAMPS_INDEXES = ("groupes_acces", "document_id", "element_type", "equipement_id", "famille_equipement",
                  "type_document", "langue")


def ouvrir_client() -> QdrantClient:
    """Serveur Qdrant (docker-compose) si QDRANT_URL est défini, sinon moteur local embarqué sur disque."""
    url = config.qdrant_url()
    if url:
        return QdrantClient(url=url, api_key=config.env("QDRANT_API_KEY") or None, timeout=60)
    chemin = config.qdrant_chemin_local()
    chemin.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(chemin))


def _indexer_champs(client: QdrantClient, collection: str) -> None:
    """Index « mot-clé » sur les champs filtrés, créés AVANT l'insertion (le serveur en tient compte dans le HNSW).

    Le moteur local embarqué n'en a pas besoin (recherche exacte) : on ne les crée qu'avec un serveur Qdrant."""
    if not config.qdrant_url():
        return
    for champ in CHAMPS_INDEXES:
        client.create_payload_index(collection, field_name=champ, field_schema=models.PayloadSchemaType.KEYWORD)


def creer_collection_texte(client: QdrantClient, nom: str, dimension: int, lexical: bool) -> None:
    if client.collection_exists(nom):
        client.delete_collection(nom)
    client.create_collection(
        nom,
        vectors_config={"dense": models.VectorParams(size=dimension, distance=models.Distance.COSINE)},
        sparse_vectors_config={"lexical": models.SparseVectorParams()} if lexical else None,
    )
    _indexer_champs(client, nom)


def creer_collection_image(client: QdrantClient, nom: str, dimension: int) -> None:
    if client.collection_exists(nom):
        client.delete_collection(nom)
    client.create_collection(nom, vectors_config={"clip": models.VectorParams(size=dimension, distance=models.Distance.COSINE)})
    _indexer_champs(client, nom)


def vecteur_creux(poids: dict[int, float]) -> models.SparseVector:
    indices = sorted(poids)
    return models.SparseVector(indices=indices, values=[poids[i] for i in indices])


def inserer_texte(client: QdrantClient, nom: str, elements: list[Element], vecteurs: list[dict], lot: int = 64) -> int:
    points = []
    for e, v in zip(elements, vecteurs):
        vecteur = {"dense": v["dense"].tolist()}
        if v.get("lexical"):
            vecteur["lexical"] = vecteur_creux(v["lexical"])
        points.append(models.PointStruct(id=e.point_id, vector=vecteur, payload=e.charge_utile()))
    for i in range(0, len(points), lot):
        client.upsert(nom, points=points[i:i + lot], wait=True)
    return len(points)


def retirer_perimes(client: QdrantClient, nom: str, elements: list[Element]) -> int:
    """Supprime de la collection tout point qui n'appartient pas à l'ingestion en cours, puis vérifie le compte.

    Constaté le 2026-12-02 : sous Windows, le moteur Qdrant embarqué (mode local) peut recharger d'anciens points
    après delete_collection/create_collection ; un élément d'une ingestion précédente restait alors trouvable.
    Le contrôle est fait dans les deux modes (local et serveur)."""
    gardes = {e.point_id for e in elements}
    perimes, decalage = [], None
    while True:
        points, decalage = client.scroll(nom, limit=256, offset=decalage, with_payload=False, with_vectors=False)
        perimes += [p.id for p in points if str(p.id) not in gardes]
        if decalage is None:
            break
    if perimes:
        client.delete(nom, points_selector=models.PointIdsList(points=perimes), wait=True)
        journal.warning("%s : %d point(s) d'une ingestion précédente supprimé(s)", nom, len(perimes))
    total = client.count(nom, exact=True).count
    if total != len(gardes):
        raise RuntimeError(f"{nom} : {total} points indexés pour {len(gardes)} éléments attendus")
    return len(perimes)


def inserer_images(client: QdrantClient, nom: str, elements: list[Element], vecteurs, lot: int = 64) -> int:
    points = [models.PointStruct(id=e.point_id, vector={"clip": [float(x) for x in v]}, payload=e.charge_utile())
              for e, v in zip(elements, vecteurs)]
    for i in range(0, len(points), lot):
        client.upsert(nom, points=points[i:i + lot], wait=True)
    return len(points)
