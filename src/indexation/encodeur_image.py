"""Encodeurs texte-image compatibles CLIP : une question en français et une image dans le même espace vectoriel.

Le cahier des charges ne fixe pas le modèle : au moins deux sont comparés dans les mêmes conditions
(scripts/benchmark_clip.py, résultats dans eval/benchmark_outils.csv). Tous les vecteurs sont normalisés (L2) :
Qdrant utilise la distance cosinus.

- clip-multilingue : sentence-transformers « clip-ViT-B-32-multilingual-v1 » (texte, 50+ langues, distillé depuis
  le CLIP anglais) + « clip-ViT-B-32 » (image). Deux modèles, un seul espace de 512 dimensions.
- openclip-xlmr : OpenCLIP « xlm-roberta-base-ViT-B-32 », poids « laion5b_s13b_b90k » : CLIP entraîné directement
  sur des paires image-texte multilingues de LAION-5B. 512 dimensions.
"""
from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image

from src import config

journal = logging.getLogger(__name__)


def _normaliser(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


REVISIONS = {  # révisions Hugging Face figées (reproductibilité)
    "sentence-transformers/clip-ViT-B-32": "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f",
    "sentence-transformers/clip-ViT-B-32-multilingual-v1": "58edf8cada9e398793dca955574a48cbb7f18be2",
}


def _local(depot: str) -> str:
    """Télécharge un dépôt Hugging Face en ne gardant que les poids safetensors et les petits fichiers utiles.

    Sans ce filtre, sentence-transformers récupère aussi les copies .bin, ONNX, OpenVINO et TensorFlow des mêmes
    poids (plus de 2 Go de trop pour ces deux modèles)."""
    from huggingface_hub import snapshot_download

    motifs = ["*.json", "*.txt", "*.model", "*.safetensors", "1_Pooling/*", "2_Dense/config.json", "2_Dense/model.safetensors"]
    try:
        return snapshot_download(depot, revision=REVISIONS.get(depot), allow_patterns=motifs)
    except OSError as e:
        if getattr(e, "winerror", None) != 1314:
            raise
    # Windows sans le droit de créer des liens symboliques (WinError 1314) : les fichiers sont bien téléchargés
    # dans le cache (« blobs »), seul le lien échoue. On les recopie à leur place dans l'instantané.
    return _copier_depuis_cache(depot, motifs)


def _copier_depuis_cache(depot: str, motifs: list[str]) -> str:
    import fnmatch
    import shutil
    from pathlib import Path

    from huggingface_hub import HfApi, constants, hf_hub_download

    info = HfApi().model_info(depot, revision=REVISIONS.get(depot), files_metadata=True)
    cache = Path(constants.HF_HUB_CACHE) / f"models--{depot.replace('/', '--')}"
    instantane = cache / "snapshots" / info.sha
    for s in info.siblings:
        if not any(fnmatch.fnmatch(s.rfilename, m) for m in motifs):
            continue
        cible = instantane / s.rfilename
        if cible.exists():
            continue
        blob = cache / "blobs" / (s.lfs.sha256 if s.lfs else s.blob_id)
        if not blob.exists():
            try:
                hf_hub_download(depot, s.rfilename, revision=info.sha)
            except OSError as e:
                if getattr(e, "winerror", None) != 1314:
                    raise
        cible.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(blob, cible)
    return str(instantane)


def _pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    return Image.open(image).convert("RGB")


class EncodeurCLIPMultilingue:
    cle = "clip-multilingue"
    nom = "sentence-transformers/clip-ViT-B-32-multilingual-v1 + sentence-transformers/clip-ViT-B-32"
    licence = "Apache 2.0 (poids texte) ; MIT (poids CLIP d'OpenAI)"
    dimension = 512

    def __init__(self, appareil: str | None = None, taille_lot: int = 16):
        from sentence_transformers import SentenceTransformer

        self.appareil = config.appareil(appareil)
        self.taille_lot = taille_lot
        self.modele_image = SentenceTransformer(_local("sentence-transformers/clip-ViT-B-32"), device=self.appareil)
        self.modele_texte = SentenceTransformer(_local("sentence-transformers/clip-ViT-B-32-multilingual-v1"), device=self.appareil)

    def encoder_images(self, images) -> np.ndarray:
        ims = [_pil(i) for i in images]
        return _normaliser(self.modele_image.encode(ims, batch_size=self.taille_lot, convert_to_numpy=True, show_progress_bar=False))

    def encoder_textes(self, textes: list[str]) -> np.ndarray:
        return _normaliser(self.modele_texte.encode(textes, batch_size=self.taille_lot, convert_to_numpy=True, show_progress_bar=False))


class EncodeurCLIPAnglais(EncodeurCLIPMultilingue):
    """CLIP ViT-B/32 d'origine (OpenAI) pour le texte ET l'image : encodeur de texte entraîné en anglais seulement.
    Sert de point de comparaison : que perd-on avec des questions en français sans encodeur multilingue ?"""

    cle = "clip-anglais"
    nom = "sentence-transformers/clip-ViT-B-32 (CLIP OpenAI, texte anglais seulement)"
    licence = "MIT (poids CLIP d'OpenAI)"

    def __init__(self, appareil: str | None = None, taille_lot: int = 16):
        from sentence_transformers import SentenceTransformer

        self.appareil = config.appareil(appareil)
        self.taille_lot = taille_lot
        self.modele_image = SentenceTransformer(_local("sentence-transformers/clip-ViT-B-32"), device=self.appareil)
        self.modele_texte = self.modele_image


class EncodeurOpenCLIPXLMR:
    cle = "openclip-xlmr"
    nom = "open_clip xlm-roberta-base-ViT-B-32 (laion5b_s13b_b90k)"
    licence = "MIT (open_clip, poids LAION)"
    dimension = 512

    def __init__(self, appareil: str | None = None, taille_lot: int = 16):
        import open_clip
        import torch

        self.torch = torch
        self.appareil = config.appareil(appareil)
        self.taille_lot = taille_lot
        self.modele, _, self.pretraitement = open_clip.create_model_and_transforms(
            "xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k", device=self.appareil)
        self.modele.eval()
        self.jetons = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")

    def encoder_images(self, images) -> np.ndarray:
        sortie = []
        for i in range(0, len(images), self.taille_lot):
            lot = self.torch.stack([self.pretraitement(_pil(x)) for x in images[i:i + self.taille_lot]]).to(self.appareil)
            with self.torch.inference_mode():
                sortie.append(self.modele.encode_image(lot).float().cpu().numpy())
        return _normaliser(np.concatenate(sortie))

    def encoder_textes(self, textes: list[str]) -> np.ndarray:
        sortie = []
        for i in range(0, len(textes), self.taille_lot):
            jetons = self.jetons(textes[i:i + self.taille_lot]).to(self.appareil)
            with self.torch.inference_mode():
                sortie.append(self.modele.encode_text(jetons).float().cpu().numpy())
        return _normaliser(np.concatenate(sortie))


ENCODEURS = {c.cle: c for c in (EncodeurCLIPMultilingue, EncodeurCLIPAnglais, EncodeurOpenCLIPXLMR)}


def charger_encodeur_image(cle: str, appareil: str | None = None, taille_lot: int = 16):
    if cle not in ENCODEURS:
        raise ValueError(f"encodeur image inconnu : {cle} (choix : {', '.join(ENCODEURS)})")
    return ENCODEURS[cle](appareil=appareil, taille_lot=taille_lot)
