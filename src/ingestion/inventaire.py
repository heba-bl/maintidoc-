"""Lecture et contrôle de corpus/inventaire.csv, registre du corpus et source unique des métadonnées."""
from __future__ import annotations

import csv
from pathlib import Path

from src.modeles import DocumentInventaire

COLONNES_OBLIGATOIRES = (
    "document_id", "fichier", "titre", "famille_equipement", "equipement_id", "type_document", "version",
    "nb_pages", "langue", "format", "elements_visuels", "provenance", "licence", "groupe_acces", "usage_test",
)
FORMATS = ("pdf_texte", "pdf_scanne", "image")


class ErreurInventaire(ValueError):
    pass


def _liste(valeur: str) -> list[str]:
    return [x.strip() for x in valeur.split(";") if x.strip()]


def lire_inventaire(corpus: Path) -> list[DocumentInventaire]:
    """Charge l'inventaire et vérifie qu'il correspond aux fichiers du dossier (chaque fichier y figure, et inversement)."""
    corpus = Path(corpus)
    chemin = corpus / "inventaire.csv"
    if not chemin.exists():
        raise ErreurInventaire(f"inventaire introuvable : {chemin}")
    with open(chemin, encoding="utf-8", newline="") as f:
        lignes = list(csv.DictReader(f))
    if not lignes:
        raise ErreurInventaire("inventaire vide")
    manquantes = [c for c in COLONNES_OBLIGATOIRES if c not in lignes[0]]
    if manquantes:
        raise ErreurInventaire(f"colonnes manquantes dans l'inventaire : {manquantes}")

    documents, erreurs, vus = [], [], set()
    for n, r in enumerate(lignes, start=2):
        did = r["document_id"].strip()
        if did in vus:
            erreurs.append(f"ligne {n} : identifiant en double {did}")
        vus.add(did)
        if r["format"] not in FORMATS:
            erreurs.append(f"{did} : format inconnu {r['format']!r}")
        groupes = _liste(r["groupe_acces"])
        if not groupes:
            # Sans groupe, un élément ne serait visible de personne ou, pire, mal filtré : on refuse de l'indexer.
            erreurs.append(f"{did} : aucun groupe d'accès")
        if not (corpus / r["fichier"]).is_file():
            erreurs.append(f"{did} : fichier absent {r['fichier']}")
        documents.append(DocumentInventaire(
            document_id=did, fichier=r["fichier"].strip(), titre=r["titre"].strip(),
            famille_equipement=r["famille_equipement"].strip(), equipement_id=_liste(r["equipement_id"]),
            type_document=r["type_document"].strip(), version=r["version"].strip(), nb_pages=int(r["nb_pages"] or 1),
            langue=r["langue"].strip(), format=r["format"].strip(), elements_visuels=r["elements_visuels"].strip(),
            provenance=r["provenance"].strip(), licence=r["licence"].strip(), groupes_acces=groupes,
            usage_test=r["usage_test"].strip(), remarques=r.get("remarques", "").strip(),
        ))

    listes = {d.fichier for d in documents}
    sur_disque = {
        p.relative_to(corpus).as_posix()
        for sous in ("documents", "images") if (corpus / sous).exists()
        for p in (corpus / sous).rglob("*") if p.is_file()
    }
    erreurs += [f"fichier absent de l'inventaire : {x}" for x in sorted(sur_disque - listes)]
    if erreurs:
        raise ErreurInventaire("inventaire incohérent :\n  " + "\n  ".join(erreurs))
    return documents


def elements_visuels_declares(doc: DocumentInventaire) -> list[tuple[str, int]]:
    """« fig 4.1 p.5 ; tableau 5.1 p.6 » -> [('fig 4.1', 5), ('tableau 5.1', 6)]. Sert au contrôle de l'extraction."""
    import re

    sortie = []
    for item in doc.elements_visuels.split(";"):
        m = re.fullmatch(r"\s*(.+?)\s+p\.(\d+)\s*", item)
        if m:
            sortie.append((m.group(1).lower(), int(m.group(2))))
    return sortie
