"""Chaîne d'ingestion : inventaire -> extraction -> OCR -> découpage -> éléments avec métadonnées et images conservées."""
from __future__ import annotations

import io
import json
import logging
import re
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from src import config
from src.ingestion import decoupage
from src.ingestion.extraction_pdf import extraire_pdf
from src.ingestion.inventaire import elements_visuels_declares, lire_inventaire
from src.modeles import DocumentInventaire, Element

journal = logging.getLogger(__name__)


def _miniature(donnees: bytes, cote: int) -> bytes:
    im = Image.open(io.BytesIO(donnees)).convert("RGB")
    im.thumbnail((cote, cote))
    tampon = io.BytesIO()
    im.save(tampon, "JPEG", quality=82)
    return tampon.getvalue()


def _ocr_page(page, params_ocr: dict):
    """Complète une page scannée : paragraphes lus par OCR."""
    from src.ingestion import ocr

    lignes = ocr.lire_page(page.image_scan or page.png, params_ocr["moteur"], params_ocr["agrandissement"],
                           params_ocr["confiance_min"])
    hauteur = Image.open(io.BytesIO(page.image_scan or page.png)).height
    page.blocs = ocr.blocs_depuis_ocr(lignes, page.numero, hauteur)
    return len(lignes)


def ingerer_document(doc: DocumentInventaire, corpus: Path, depot, params: dict, avec_ocr: bool = True) -> tuple[list[Element], dict]:
    """Éléments d'un document du corpus. Écrit dans le dépôt l'original, les pages, les figures et les miniatures."""
    p = params["ingestion"]
    chemin = corpus / doc.fichier
    bilan = {"document_id": doc.document_id, "format": doc.format, "pages": 0, "passages": 0, "tableaux": 0,
             "figures": 0, "photos": 0, "pages_ocr": 0, "alertes": []}
    depot.ecrire(f"originaux/{doc.fichier}", chemin.read_bytes())

    if doc.format == "image":
        brut = chemin.read_bytes()
        cle = f"originaux/{doc.fichier}"
        mini = depot.ecrire(f"miniatures/{doc.document_id}/photo.jpg", _miniature(brut, p["rendu"]["miniature_px"]), "image/jpeg")
        e = Element(document_id=doc.document_id, version=doc.version, page=1, element_id="photo", element_type="photo",
                    texte="", texte_index="", cle_image=cle, cle_miniature=mini, cle_page=cle,
                    extraction="original").appliquer_inventaire(doc)
        if avec_ocr and p["ocr"].get("images"):
            try:
                from src.ingestion import ocr

                lignes = ocr.lire_page(brut, p["ocr"]["moteur"], 1.0, max(p["ocr"]["confiance_min"], 0.6))
                # Sur une photo, l'OCR lit parfois un pictogramme comme un caractère d'un autre alphabet : on ne garde
                # que l'alphabet latin, les chiffres et la ponctuation courante.
                texte = re.sub(r"[^ -ɏ°·’'\"]", "", " ".join(l.texte for l in lignes))
                texte = re.sub(r"\s+", " ", texte).strip()
                if len(texte) >= p["ocr"]["images_min_caracteres"]:
                    # Seul le texte réellement lu sur l'image est indexé. Le titre de l'inventaire ne l'est pas :
                    # il décrit déjà la réponse (« voyant V01 orange ») et fausserait l'évaluation de la recherche visuelle.
                    e.texte = f"Texte lu sur l'image : {texte}"
                    e.texte_index = e.texte
                    e.source_ocr, e.extraction = True, "ocr"
            except Exception as err:      # noqa: BLE001
                bilan["alertes"].append(f"OCR de l'image impossible : {err}")
        bilan["pages"], bilan["photos"] = 1, 1
        return [e], bilan

    extrait = extraire_pdf(chemin, p["rendu"]["page_dpi"], p["rendu"]["figure_dpi"])
    bilan["pages"] = len(extrait.pages)
    if len(extrait.pages) != doc.nb_pages:
        bilan["alertes"].append(f"{len(extrait.pages)} pages lues, {doc.nb_pages} dans l'inventaire")
    for page in extrait.pages:
        depot.ecrire(f"pages/{doc.document_id}/p{page.numero}.png", page.png, "image/png")
        if page.scannee:
            if doc.format != "pdf_scanne":
                bilan["alertes"].append(f"page {page.numero} sans texte alors que le format déclaré est {doc.format}")
            if avec_ocr:
                try:
                    _ocr_page(page, p["ocr"])
                    bilan["pages_ocr"] += 1
                except Exception as err:      # noqa: BLE001
                    bilan["alertes"].append(f"OCR de la page {page.numero} impossible : {err}")
        elif doc.format == "pdf_scanne":
            bilan["alertes"].append(f"page {page.numero} : texte présent alors que le format déclaré est pdf_scanne")

    elements = decoupage.construire_elements(doc, extrait, p)
    figures = {(pg.numero, i): f for pg in extrait.pages for i, f in enumerate(pg.figures)}
    compteur: dict[int, int] = {}
    for e in elements:
        e.cle_page = f"pages/{doc.document_id}/p{e.page}.png"
        if e.element_type == "figure":
            i = compteur.get(e.page, 0)
            compteur[e.page] = i + 1
            f = figures[(e.page, i)]
            e.cle_image = depot.ecrire(f"figures/{doc.document_id}/{e.element_id}.png", f.png, "image/png")
            e.cle_miniature = depot.ecrire(f"miniatures/{doc.document_id}/{e.element_id}.jpg",
                                           _miniature(f.png, p["rendu"]["miniature_px"]), "image/jpeg")
    for genre, cle in (("passage", "passages"), ("tableau", "tableaux"), ("figure", "figures")):
        bilan[cle] = sum(e.element_type == genre for e in elements)

    # Contrôle : chaque figure ou tableau déclaré dans l'inventaire a-t-il été retrouvé à la bonne page ?
    trouves = {(e.element_id.split("_l")[0], e.page) for e in elements if e.element_type in ("figure", "tableau")}
    for libelle, page in elements_visuels_declares(doc):
        attendu = libelle.replace("fig ", "fig_").replace("tableau ", "tableau_").replace(".", "_")
        if doc.format == "pdf_texte" and (attendu, page) not in trouves:
            bilan["alertes"].append(f"« {libelle} p.{page} » déclaré dans l'inventaire mais non retrouvé")
    return elements, bilan


def ingerer_corpus(corpus: Path, depot, params: dict | None = None, avec_ocr: bool = True,
                   seulement: list[str] | None = None) -> tuple[list[Element], list[dict], list[DocumentInventaire]]:
    """Ingestion complète d'un dossier de corpus. Renvoie (éléments, bilan par document, inventaire)."""
    params = params or config.parametres()
    corpus = Path(corpus)
    documents = lire_inventaire(corpus)
    if seulement:
        documents = [d for d in documents if d.document_id in seulement]
    elements, bilans = [], []
    for doc in documents:
        t0 = time.perf_counter()
        els, bilan = ingerer_document(doc, corpus, depot, params, avec_ocr)
        bilan["secondes"] = round(time.perf_counter() - t0, 2)
        elements += els
        bilans.append(bilan)
        journal.info("%-34s %2d p. | %2d passages | %2d tableaux | %d figures%s", doc.document_id, bilan["pages"],
                     bilan["passages"], bilan["tableaux"], bilan["figures"],
                     " | ALERTES : " + " ; ".join(bilan["alertes"]) if bilan["alertes"] else "")
    return elements, bilans, documents


def enregistrer_elements(elements: list[Element], chemin: Path) -> None:
    """Trace lisible de l'ingestion : un élément par ligne (JSON)."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        for e in elements:
            d = asdict(e)
            d["uid"] = e.uid
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
