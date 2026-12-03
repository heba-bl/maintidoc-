"""OCR local des pages scannées (format = pdf_scanne dans l'inventaire) et du texte visible sur les photos.

Le moteur est choisi dans config/parametres.yaml (ingestion.ocr.moteur) après benchmark sur les deux scans du
corpus (scripts/benchmark_ocr.py, résultats dans eval/benchmark_outils.csv). Chaque moteur est un adaptateur qui
rend la même chose : une liste de lignes (texte, boîte, confiance), dans l'ordre de lecture.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from src.ingestion.extraction_pdf import Bloc

journal = logging.getLogger(__name__)


@dataclass
class LigneOCR:
    texte: str
    bbox: tuple[float, float, float, float]      # x0, y0, x1, y1 en pixels de l'image lue
    confiance: float


def _image(donnees: bytes | Image.Image, agrandissement: float = 1.0) -> Image.Image:
    im = donnees if isinstance(donnees, Image.Image) else Image.open(io.BytesIO(donnees))
    im = im.convert("RGB")
    if agrandissement and agrandissement != 1.0:
        im = im.resize((int(im.width * agrandissement), int(im.height * agrandissement)), Image.LANCZOS)
    return im


class MoteurRapidOCR:
    """RapidOCR : modèles PP-OCR exécutés avec ONNX Runtime (licence Apache 2.0), sans dépendance à PyTorch."""

    nom = "rapidocr"

    def __init__(self, params: dict | None = None):
        """`params` remplace les réglages par défaut (utilisé par scripts/benchmark_ocr.py pour comparer les modèles)."""
        from rapidocr import RapidOCR

        self._moteur = RapidOCR(params=self._parametres() if params is None else params)

    @staticmethod
    def _parametres() -> dict:
        # Reconnaissance « fr » : le modèle par défaut (chinois et anglais) perd les accents français.
        # RapidOCR 3.10 (modèles PP-OCRv6) refuse l'ancien réglage « latin » mais accepte « fr ».
        return {"Rec.lang_type": "fr", "Global.log_level": "error"}

    def lire(self, image: Image.Image) -> list[LigneOCR]:
        sortie = self._moteur(np.asarray(image))
        boites, textes, scores = getattr(sortie, "boxes", None), getattr(sortie, "txts", None), getattr(sortie, "scores", None)
        if boites is None or textes is None:
            return []
        lignes = []
        for boite, texte, score in zip(boites, textes, scores):
            xs, ys = [p[0] for p in boite], [p[1] for p in boite]
            lignes.append(LigneOCR(str(texte).strip(), (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))),
                                   float(score)))
        return lignes


class MoteurDocTR:
    """docTR (Mindee, licence Apache 2.0), modèles PyTorch, vocabulaire français."""

    nom = "doctr"

    def __init__(self):
        import torch
        from doctr.models import ocr_predictor

        self._modele = ocr_predictor(pretrained=True)
        if torch.cuda.is_available():
            self._modele = self._modele.cuda()

    def lire(self, image: Image.Image) -> list[LigneOCR]:
        tableau = np.asarray(image)
        h, w = tableau.shape[:2]
        resultat = self._modele([tableau])
        lignes = []
        for bloc in resultat.pages[0].blocks:
            for l in bloc.lines:
                mots = [m for m in l.words if m.value.strip()]
                if not mots:
                    continue
                (x0, y0), (x1, y1) = l.geometry
                lignes.append(LigneOCR(" ".join(m.value for m in mots), (x0 * w, y0 * h, x1 * w, y1 * h),
                                       float(np.mean([m.confidence for m in mots]))))
        return lignes


class MoteurEasyOCR:
    """EasyOCR (licence Apache 2.0), modèles PyTorch, langues fr + en."""

    nom = "easyocr"

    def __init__(self):
        import easyocr
        import torch

        self._lecteur = easyocr.Reader(["fr", "en"], gpu=torch.cuda.is_available(), verbose=False)

    def lire(self, image: Image.Image) -> list[LigneOCR]:
        lignes = []
        for boite, texte, score in self._lecteur.readtext(np.asarray(image), paragraph=False):
            xs, ys = [p[0] for p in boite], [p[1] for p in boite]
            lignes.append(LigneOCR(texte.strip(), (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))),
                                   float(score)))
        return lignes


class MoteurTesseract:
    """Tesseract 5 (licence Apache 2.0) par pytesseract. Demande le programme tesseract et la langue « fra »."""

    nom = "tesseract"

    def __init__(self):
        import pytesseract

        self._tess = pytesseract
        pytesseract.get_tesseract_version()

    def lire(self, image: Image.Image) -> list[LigneOCR]:
        d = self._tess.image_to_data(image, lang="fra+eng", output_type=self._tess.Output.DICT)
        groupes: dict[tuple, list[int]] = {}
        for i, mot in enumerate(d["text"]):
            if mot.strip() and float(d["conf"][i]) >= 0:
                groupes.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
        lignes = []
        for indices in groupes.values():
            x0 = min(d["left"][i] for i in indices)
            y0 = min(d["top"][i] for i in indices)
            x1 = max(d["left"][i] + d["width"][i] for i in indices)
            y1 = max(d["top"][i] + d["height"][i] for i in indices)
            lignes.append(LigneOCR(" ".join(d["text"][i] for i in indices), (x0, y0, x1, y1),
                                   float(np.mean([float(d["conf"][i]) for i in indices])) / 100))
        return lignes


MOTEURS = {"rapidocr": MoteurRapidOCR, "doctr": MoteurDocTR, "easyocr": MoteurEasyOCR, "tesseract": MoteurTesseract}


@lru_cache(maxsize=4)
def charger_moteur(nom: str):
    if nom not in MOTEURS:
        raise ValueError(f"moteur OCR inconnu : {nom} (choix : {', '.join(MOTEURS)})")
    return MOTEURS[nom]()


def ordonner(lignes: list[LigneOCR]) -> list[LigneOCR]:
    """Ordre de lecture : de haut en bas, puis de gauche à droite sur une même rangée."""
    lignes = sorted(lignes, key=lambda l: l.bbox[1])
    rangees: list[list[LigneOCR]] = []
    for l in lignes:
        if rangees:
            haut = min(x.bbox[1] for x in rangees[-1])
            bas = max(x.bbox[3] for x in rangees[-1])
            commun = min(bas, l.bbox[3]) - max(haut, l.bbox[1])
            if commun >= 0.5 * min(bas - haut, l.bbox[3] - l.bbox[1]):
                rangees[-1].append(l)
                continue
        rangees.append([l])
    return [l for r in rangees for l in sorted(r, key=lambda l: l.bbox[0])]


def lire_page(donnees: bytes, moteur: str, agrandissement: float = 2.0, confiance_min: float = 0.5) -> list[LigneOCR]:
    """Lignes de texte d'une image de page, boîtes ramenées aux pixels de l'image d'origine."""
    image = _image(donnees, agrandissement)
    lignes = [l for l in charger_moteur(moteur).lire(image) if l.texte and l.confiance >= confiance_min]
    k = agrandissement or 1.0
    return ordonner([LigneOCR(l.texte, tuple(v / k for v in l.bbox), l.confiance) for l in lignes])


def blocs_depuis_ocr(lignes: list[LigneOCR], numero_page: int, hauteur_image: float) -> list[Bloc]:
    """Regroupe les lignes OCR en paragraphes. En-tête et pied de page (marges de 5,5 %) écartés.

    Sans information de police, la première ligne nettement plus haute que les autres est prise pour le titre.
    """
    corps = [l for l in lignes if not (l.bbox[3] < 0.055 * hauteur_image or l.bbox[1] > 0.945 * hauteur_image)]
    if not corps:
        return []
    hauteurs = sorted(l.bbox[3] - l.bbox[1] for l in corps)
    mediane = hauteurs[len(hauteurs) // 2]
    blocs: list[Bloc] = []
    precedent: LigneOCR | None = None
    for i, l in enumerate(corps):
        h = l.bbox[3] - l.bbox[1]
        if i == 0 and h >= 1.25 * mediane:
            blocs.append(Bloc("titre1", l.texte, numero_page, l.bbox))
            precedent = None
            continue
        meme_rangee = precedent is not None and l.bbox[1] < precedent.bbox[3] - 0.5 * h
        proche = precedent is not None and (l.bbox[1] - precedent.bbox[3]) < 0.6 * mediane
        if blocs and blocs[-1].type == "paragraphe" and precedent is not None and (meme_rangee or proche):
            b = blocs[-1]
            blocs[-1] = Bloc("paragraphe", f"{b.texte} {l.texte}", numero_page,
                             (min(b.bbox[0], l.bbox[0]), b.bbox[1], max(b.bbox[2], l.bbox[2]), l.bbox[3]))
        else:
            blocs.append(Bloc("paragraphe", l.texte, numero_page, l.bbox))
        precedent = l
    return blocs
