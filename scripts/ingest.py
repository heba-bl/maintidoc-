"""Relance toute l'ingestion et l'indexation depuis le dossier du corpus.

    python scripts/ingest.py --corpus corpus/

Étapes : lecture et contrôle de l'inventaire -> extraction PyMuPDF (texte, tableaux, figures) -> OCR des pages
scannées -> découpage en éléments -> conservation des originaux, pages et figures (MinIO ou dossier local) ->
métadonnées (PostgreSQL ou SQLite) -> embeddings BGE-M3 (index texte) et CLIP (index image) dans Qdrant.

Sorties de contrôle : data/elements.jsonl (un élément par ligne) et data/rapport_ingestion.json (temps, modèles,
nombre d'éléments, alertes par document).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src import config  # noqa: E402
from src.indexation import qdrant_index  # noqa: E402
from src.ingestion.pipeline import enregistrer_elements, ingerer_corpus  # noqa: E402
from src.stockage.fichiers import ouvrir_depot  # noqa: E402
from src.stockage.metadonnees import BaseMetadonnees  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=str(config.CORPUS_DEFAUT), help="dossier du corpus (contient inventaire.csv)")
    ap.add_argument("--documents", nargs="*", help="limiter à ces document_id (essai sur quelques documents)")
    ap.add_argument("--sans-ocr", action="store_true", help="ne pas lancer l'OCR (pages scannées laissées vides)")
    ap.add_argument("--sans-images", action="store_true", help="ne pas construire l'index visuel")
    ap.add_argument("--encodeur-image", help="clé de l'encodeur texte-image (défaut : config/parametres.yaml)")
    ap.add_argument("-v", "--verbeux", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbeux else logging.WARNING, format="%(levelname)s %(name)s : %(message)s")
    journal = logging.getLogger("ingest")
    journal.setLevel(logging.INFO)
    logging.getLogger("src.ingestion.pipeline").setLevel(logging.INFO)

    params = config.parametres()
    if a.encodeur_image:
        params["indexation"]["image"]["modele"] = a.encodeur_image
    rapport: dict = {"corpus": str(Path(a.corpus).resolve()), "etapes": {}}
    t_total = time.perf_counter()

    # 1. Ingestion
    t0 = time.perf_counter()
    depot = ouvrir_depot()
    elements, bilans, docs = ingerer_corpus(Path(a.corpus), depot, params, avec_ocr=not a.sans_ocr, seulement=a.documents)
    rapport["etapes"]["ingestion_s"] = round(time.perf_counter() - t0, 1)
    rapport["fichiers"] = depot.description()
    rapport["documents"] = len(docs)
    rapport["elements"] = dict(Counter(e.element_type for e in elements))
    rapport["alertes"] = {b["document_id"]: b["alertes"] for b in bilans if b["alertes"]}
    rapport["bilans"] = bilans
    enregistrer_elements(elements, config.DOSSIER_DONNEES / "elements.jsonl")
    print(f"Ingestion : {len(docs)} documents, {len(elements)} éléments {rapport['elements']} "
          f"en {rapport['etapes']['ingestion_s']} s ; fichiers dans {depot.description()}")
    for doc_id, alertes in rapport["alertes"].items():
        print(f"  ALERTE {doc_id} : {' ; '.join(alertes)}")

    # 2. Métadonnées
    base = BaseMetadonnees()
    base.remplacer(docs, elements)
    rapport["metadonnees"] = base.description
    print(f"Métadonnées : {base.description}")

    # 3. Index texte
    from src.indexation.encodeur_texte import EncodeurTexteBGEM3

    pt = params["indexation"]["texte"]
    qcfg = params["indexation"]["qdrant"]
    client = qdrant_index.ouvrir_client()
    t0 = time.perf_counter()
    encodeur = EncodeurTexteBGEM3(pt["modele"], lexical=pt["lexical"], longueur_max=pt["longueur_max"], taille_lot=pt["taille_lot"])
    t_charge = time.perf_counter() - t0
    textes = [e for e in elements if e.texte_index.strip()]
    t0 = time.perf_counter()
    vecteurs = encodeur.encoder([e.texte_index for e in textes])
    t_enc = time.perf_counter() - t0
    qdrant_index.creer_collection_texte(client, qcfg["collection_texte"], encodeur.dimension, encodeur.lexical)
    n = qdrant_index.inserer_texte(client, qcfg["collection_texte"], textes, vecteurs)
    perimes = qdrant_index.retirer_perimes(client, qcfg["collection_texte"], textes)
    rapport["index_texte"] = {"modele": encodeur.nom, "revision": encodeur.revision, "appareil": encodeur.appareil,
                              "lexical": encodeur.lexical, "points": n, "points_perimes_supprimes": perimes,
                              "chargement_s": round(t_charge, 1), "encodage_s": round(t_enc, 1)}
    print(f"Index texte : {n} points, {encodeur.nom} ({encodeur.appareil}), lexical={encodeur.lexical}, "
          f"encodage {t_enc:.1f} s")
    del encodeur

    # 4. Index image
    if not a.sans_images:
        from src.indexation.encodeur_image import charger_encodeur_image

        pi = params["indexation"]["image"]
        visuels = [e for e in elements if e.element_type in ("figure", "photo") and e.cle_image]
        t0 = time.perf_counter()
        enc_img = charger_encodeur_image(pi["modele"], taille_lot=pi["taille_lot"])
        t_charge = time.perf_counter() - t0
        t0 = time.perf_counter()
        vecteurs = enc_img.encoder_images([depot.lire(e.cle_image) for e in visuels])
        t_enc = time.perf_counter() - t0
        qdrant_index.creer_collection_image(client, qcfg["collection_image"], enc_img.dimension)
        n = qdrant_index.inserer_images(client, qcfg["collection_image"], visuels, vecteurs)
        perimes = qdrant_index.retirer_perimes(client, qcfg["collection_image"], visuels)
        rapport["index_image"] = {"cle": enc_img.cle, "modele": enc_img.nom, "licence": enc_img.licence,
                                  "appareil": enc_img.appareil, "points": n, "points_perimes_supprimes": perimes,
                                  "chargement_s": round(t_charge, 1), "encodage_s": round(t_enc, 1)}
        print(f"Index image : {n} points (figures et photos), {enc_img.nom} ({enc_img.appareil}), encodage {t_enc:.1f} s")

    client.close()
    rapport["etapes"]["total_s"] = round(time.perf_counter() - t_total, 1)
    rapport["qdrant"] = config.qdrant_url() or f"local : {config.qdrant_chemin_local()}"
    sortie = config.DOSSIER_DONNEES / "rapport_ingestion.json"
    sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"Terminé en {rapport['etapes']['total_s']} s. Rapport : {sortie.relative_to(RACINE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
