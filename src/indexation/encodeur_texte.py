"""Embeddings de texte avec BGE-M3 (BAAI/bge-m3, licence MIT), modèle imposé par le cahier des charges.

Une seule passe du modèle produit deux représentations :
- le vecteur dense (1024 dimensions, normalisé) : sens général de la phrase, en français comme en anglais ;
- les poids lexicaux (vecteur creux) : importance de chaque mot. Ils retrouvent les identifiants exacts
  (P0420, V06, F14) que le vecteur dense confond facilement entre eux.

Le calcul suit l'implémentation de référence (FlagEmbedding) : dense = état caché du jeton [CLS] ; lexical =
ReLU(couche linéaire « sparse_linear ») par jeton, maximum par identifiant de jeton, jetons spéciaux exclus.
"""
from __future__ import annotations

import logging

import numpy as np

from src import config

journal = logging.getLogger(__name__)


class EncodeurTexteBGEM3:
    nom = "BAAI/bge-m3"
    dimension = 1024

    def __init__(self, modele: str = "BAAI/bge-m3", appareil: str | None = None, lexical: bool = True,
                 longueur_max: int = 1024, taille_lot: int = 16, revision: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.appareil = config.appareil(appareil)
        self.longueur_max, self.taille_lot = longueur_max, taille_lot
        revision = revision or config.parametres()["indexation"]["texte"].get("revision")
        self.jetons = AutoTokenizer.from_pretrained(modele, revision=revision)
        self.modele = AutoModel.from_pretrained(modele, revision=revision).to(self.appareil).eval()
        if self.appareil == "cuda":
            self.modele = self.modele.half()
        self.revision = getattr(self.modele.config, "_commit_hash", None) or ""
        self.tete_lexicale = None
        if lexical:
            try:
                from huggingface_hub import hf_hub_download

                poids = torch.load(hf_hub_download(modele, "sparse_linear.pt", revision=revision), map_location="cpu",
                                   weights_only=True)
                tete = torch.nn.Linear(self.modele.config.hidden_size, 1)
                tete.load_state_dict(poids)
                self.tete_lexicale = tete.to(self.appareil).eval()
                if self.appareil == "cuda":
                    self.tete_lexicale = self.tete_lexicale.half()
            except Exception as e:      # noqa: BLE001
                journal.warning("poids lexicaux de BGE-M3 indisponibles (%s) : recherche dense seule", e)
        self._speciaux = {t for t in (self.jetons.cls_token_id, self.jetons.eos_token_id, self.jetons.pad_token_id,
                                      self.jetons.unk_token_id) if t is not None}

    @property
    def lexical(self) -> bool:
        return self.tete_lexicale is not None

    def encoder(self, textes: list[str]) -> list[dict]:
        """[{'dense': np.ndarray(1024), 'lexical': {id_jeton: poids}}] dans l'ordre des textes."""
        torch = self.torch
        sorties: list[dict] = []
        for debut in range(0, len(textes), self.taille_lot):
            lot = [t if t.strip() else " " for t in textes[debut:debut + self.taille_lot]]
            entree = self.jetons(lot, padding=True, truncation=True, max_length=self.longueur_max, return_tensors="pt").to(self.appareil)
            with torch.inference_mode():
                cache = self.modele(**entree).last_hidden_state
                dense = torch.nn.functional.normalize(cache[:, 0].float(), dim=-1).cpu().numpy()
                poids = torch.relu(self.tete_lexicale(cache)).squeeze(-1).float().cpu().numpy() if self.lexical else None
            identifiants = entree["input_ids"].cpu().numpy()
            masque = entree["attention_mask"].cpu().numpy()
            for i in range(len(lot)):
                creux: dict[int, float] = {}
                if poids is not None:
                    for jeton, w, actif in zip(identifiants[i], poids[i], masque[i]):
                        if actif and w > 0 and int(jeton) not in self._speciaux:
                            creux[int(jeton)] = max(creux.get(int(jeton), 0.0), float(w))
                sorties.append({"dense": dense[i].astype(np.float32), "lexical": creux})
        return sorties

    def encoder_requete(self, question: str) -> dict:
        return self.encoder([question])[0]
