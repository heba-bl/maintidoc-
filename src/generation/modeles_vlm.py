"""Générateurs vision-langage à interface commune.

Un message est une liste de blocs neutres : {"type": "text", "text": ...} ou {"type": "image", "chemin": ...}.
`generer(systeme, blocs, schema)` renvoie un dict : texte brut, durée, jetons, et le cas échéant le coût.
"""
from __future__ import annotations

import base64
import time
from pathlib import Path

from src import config

PRIX_CLAUDE = {  # dollars par million de jetons (entrée, sortie), tarifs publics de l'API Anthropic
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
}
MEDIA = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class GenerateurClaude:
    """API Claude (SDK officiel anthropic). La clé est lue dans l'environnement (ANTHROPIC_API_KEY, fichier .env)."""

    famille = "claude"

    def __init__(self, modele: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.modele, self.effort = modele, effort
        self.nom = f"API Claude, {modele} (effort {effort})"

    def generer(self, systeme: str, blocs: list[dict], schema: dict, max_jetons: int = 16000) -> dict:
        contenu = []
        for b in blocs:
            if b["type"] == "image":
                chemin = Path(b["chemin"])
                donnees = base64.standard_b64encode(chemin.read_bytes()).decode("utf-8")
                contenu.append({"type": "image", "source": {"type": "base64", "media_type": MEDIA[chemin.suffix.lower()],
                                                            "data": donnees}})
            else:
                contenu.append({"type": "text", "text": b["text"]})
        t0 = time.perf_counter()
        try:
            # Repli côté serveur activé : si le modèle décline une requête (stop_reason « refusal »),
            # l'API la relance sur un modèle de repli choisi selon la catégorie du refus.
            r = self.client.beta.messages.create(
                model=self.modele, max_tokens=max_jetons, system=systeme,
                messages=[{"role": "user", "content": contenu}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except self.anthropic.AuthenticationError:
            raise RuntimeError("clé d'API Claude absente ou invalide : renseigner ANTHROPIC_API_KEY dans .env")
        except self.anthropic.RateLimitError as e:
            return {"texte": "", "erreur": f"limite de débit : {e.message[:150]}", "secondes": time.perf_counter() - t0}
        except self.anthropic.APIStatusError as e:
            return {"texte": "", "erreur": f"API {e.status_code} : {e.message[:150]}", "secondes": time.perf_counter() - t0}
        except self.anthropic.APIConnectionError as e:
            return {"texte": "", "erreur": f"connexion : {str(e)[:150]}", "secondes": time.perf_counter() - t0}
        except Exception as e:          # noqa: BLE001  identifiants absents ou expirés (profil « ant » sans jeton valide…)
            if "credential" in type(e).__module__.lower() or "Identity" in type(e).__name__:
                raise RuntimeError("aucune clé d'API Claude utilisable : renseigner ANTHROPIC_API_KEY dans le fichier .env "
                                   "(ou se reconnecter avec « ant auth login »)") from None
            raise
        secondes = time.perf_counter() - t0
        texte = next((b.text for b in r.content if b.type == "text"), "")
        pe, ps = PRIX_CLAUDE.get(self.modele, (0.0, 0.0))
        sortie = {"texte": texte, "secondes": secondes, "modele_servi": r.model, "stop_reason": r.stop_reason,
                  "jetons_entree": r.usage.input_tokens, "jetons_sortie": r.usage.output_tokens,
                  "cout_usd": (r.usage.input_tokens * pe + r.usage.output_tokens * ps) / 1e6}
        if r.stop_reason == "refusal":
            sortie["erreur"] = "refus du modèle"
        return sortie


class GenerateurQwen:
    """Qwen2.5-VL-Instruct à poids ouverts, exécuté localement avec Transformers (GPU)."""

    famille = "qwen"

    def __init__(self, modele: str = "Qwen/Qwen2.5-VL-7B-Instruct", quantif: str | None = None, revision: str | None = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        options = {"device_map": "auto", "revision": revision}
        if quantif == "4bit":
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                bnb_4bit_compute_dtype=torch.float16)
        else:
            options["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.modele = Qwen2_5_VLForConditionalGeneration.from_pretrained(modele, **options).eval()
        # Taille des images bornée (cahier des charges : « limites sur la taille des images »).
        self.processeur = AutoProcessor.from_pretrained(modele, revision=revision, min_pixels=256 * 28 * 28,
                                                        max_pixels=1024 * 28 * 28)
        self.nom = f"{modele} ({quantif or str(options.get('torch_dtype')).replace('torch.', '')}), Transformers"

    def generer(self, systeme: str, blocs: list[dict], schema: dict, max_jetons: int = 1024) -> dict:
        import json

        from PIL import Image

        images, contenu = [], []
        for b in blocs:
            if b["type"] == "image":
                images.append(Image.open(b["chemin"]).convert("RGB"))
                contenu.append({"type": "image"})
            else:
                contenu.append({"type": "text", "text": b["text"]})
        # Pas de décodage contraint ici : le schéma attendu est donné dans la consigne.
        contenu.append({"type": "text", "text": "Réponds uniquement par un objet JSON valide conforme à ce schéma, "
                                                "sans texte autour :\n" + json.dumps(schema, ensure_ascii=False)})
        messages = [{"role": "system", "content": [{"type": "text", "text": systeme}]},
                    {"role": "user", "content": contenu}]
        texte_modele = self.processeur.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        entree = self.processeur(text=[texte_modele], images=images or None, return_tensors="pt").to(self.modele.device)
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            sortie = self.modele.generate(**entree, max_new_tokens=max_jetons, do_sample=False)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        secondes = time.perf_counter() - t0
        produit = sortie[:, entree["input_ids"].shape[1]:]
        texte = self.processeur.batch_decode(produit, skip_special_tokens=True)[0]
        return {"texte": texte, "secondes": secondes, "jetons_entree": int(entree["input_ids"].shape[1]),
                "jetons_sortie": int(produit.shape[1]), "cout_usd": 0.0}


def charger_generateur(famille: str, **options):
    if famille == "claude":
        return GenerateurClaude(**options)
    if famille == "qwen":
        return GenerateurQwen(**options)
    raise ValueError(f"générateur inconnu : {famille}")


def legende_voyants() -> str:
    """Liste des voyants de la flotte, telle qu'écrite dans le tableau 5.1 des manuels (référence commune)."""
    return config.RACINE.joinpath("eval", "vlm", "legende_voyants.txt").read_text(encoding="utf-8").strip()
