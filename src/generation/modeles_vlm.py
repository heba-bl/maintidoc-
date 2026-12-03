"""Générateurs vision-langage à interface commune.

Un message est une liste de blocs neutres : {"type": "text", "text": ...} ou {"type": "image", "chemin": ...}.
`generer(systeme, blocs, schema)` renvoie un dict : texte brut, durée, jetons, raison de l'arrêt, et le cas échéant
le coût et une erreur. Une erreur qui rend la suite inutile (clé absente, crédit épuisé, modèle inconnu, requête
refusée par l'API) lève ErreurFatale : le benchmark s'arrête après avoir enregistré ce qui est déjà fait.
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
TRONQUEE = "réponse tronquée (limite de jetons atteinte)"
REFUS = "refus du modèle"
ERREURS_DU_MODELE = (TRONQUEE, REFUS)     # comportements du modèle, notés comme tels (pas des pannes)
# Panne numérique (débordement en float16 : « !!!! » jusqu'à la limite de jetons). Elle vient de NOTRE choix de précision,
# pas du modèle : non notée, signalée par noter, qui conseille de tout relancer en bfloat16.
DEGENEREE = "sortie dégénérée (précision numérique)"


class ErreurFatale(RuntimeError):
    """Inutile de continuer : chaque requête suivante échouerait de la même façon."""


def PLAFONDS(a) -> tuple:  # noqa: N802
    """Erreurs « plafond de dépense atteint » du SDK (sous-classes de RateLimitError, absentes des anciens SDK)."""
    return tuple(getattr(a, n) for n in ("EnforcedSpendLimitReachedError", "ContractSpendLimitReachedError") if hasattr(a, n))


class GenerateurClaude:
    """API Claude (SDK officiel anthropic). La clé est lue dans l'environnement (ANTHROPIC_API_KEY, fichier .env).

    Sortie JSON contrainte par l'API (output_config.format), repli côté serveur activé (fallbacks="default")."""

    famille = "claude"

    def __init__(self, modele: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic

        self.anthropic = anthropic
        # 6 nouvelles tentatives (attente croissante, en-tête retry-after respecté) pour les erreurs passagères.
        self.client = anthropic.Anthropic(max_retries=6)
        self.modele, self.effort = modele, effort
        self.nom = f"API Claude, {modele} (effort {effort})"
        self.parametres = {"modele": modele, "effort": effort, "json": "contraint par l'API (json_schema)",
                           "max_jetons_sortie": 16000, "images": "originales"}

    def _cout(self, r) -> tuple[float, bool]:
        """Coût au tarif public : somme des passages (usage.iterations), chacun au prix de son modèle. Si le prix d'un
        modèle de repli n'est pas connu, la somme est partielle (minimum) et le second élément vaut False."""
        tentatives = getattr(r.usage, "iterations", None) or [r.usage]
        total, connu = 0.0, True
        for it in tentatives:
            prix = PRIX_CLAUDE.get(getattr(it, "model", None) or r.model)
            if prix is None:
                connu = False
                continue
            total += ((it.input_tokens or 0) * prix[0] + (it.output_tokens or 0) * prix[1]) / 1e6
        return total, connu

    def generer(self, systeme: str, blocs: list[dict], schema: dict, max_jetons: int = 16000) -> dict:
        a = self.anthropic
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
            brut = self.client.beta.messages.with_raw_response.create(
                model=self.modele, max_tokens=max_jetons, system=systeme,
                messages=[{"role": "user", "content": contenu}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
            r = brut.parse()
        except a.AuthenticationError:
            raise ErreurFatale("clé d'API Claude absente ou invalide : renseigner ANTHROPIC_API_KEY dans .env") from None
        except PLAFONDS(a) as e:        # plafond de dépense atteint (429 particulier) : chaque requête suivante échouerait
            raise ErreurFatale(f"API {e.status_code} : plafond de dépense atteint : {e.message[:200]}") from None
        except (a.RateLimitError, a.InternalServerError) as e:      # passagères, encore là après 6 tentatives
            return {"texte": "", "erreur": f"API {e.status_code} : {e.message[:150]}", "secondes": time.perf_counter() - t0}
        except a.APIStatusError as e:
            if e.status_code in (408, 409) or e.status_code >= 500:
                return {"texte": "", "erreur": f"API {e.status_code} : {e.message[:150]}", "secondes": time.perf_counter() - t0}
            # 400, 402, 403, 404, 413, 422… : crédit, droits, modèle ou forme de la requête ; inutile de continuer.
            raise ErreurFatale(f"API {e.status_code} : {e.message[:300]}") from None
        except a.APIConnectionError as e:
            return {"texte": "", "erreur": f"connexion : {str(e)[:150]}", "secondes": time.perf_counter() - t0}
        except Exception as e:          # noqa: BLE001  identifiants absents ou expirés (profil « ant » sans jeton valide…)
            if ("credential" in type(e).__module__.lower() or "Identity" in type(e).__name__
                    or "Credentials" in type(e).__name__ or "authentication method" in str(e)):
                raise ErreurFatale("aucune clé d'API Claude utilisable : renseigner ANTHROPIC_API_KEY dans le fichier .env "
                                   "(ou se reconnecter avec « ant auth login »)") from None
            raise
        secondes = time.perf_counter() - t0
        texte = next((b.text for b in r.content if b.type == "text"), "")
        cout, connu = self._cout(r)
        tentatives = getattr(r.usage, "iterations", None) or []
        sortie = {"texte": texte, "secondes": secondes, "modele_servi": r.model, "stop_reason": r.stop_reason,
                  "repli": r.model != self.modele or any(getattr(t, "type", "") == "fallback_message" for t in tentatives),
                  "jetons_entree": r.usage.input_tokens, "jetons_sortie": r.usage.output_tokens, "cout_usd": cout,
                  # Requête relancée par le SDK après une surcharge : sa durée inclut l'attente, exclue de la latence.
                  "nouvelles_tentatives": int(getattr(brut, "retries_taken", 0) or 0)}
        if not connu:
            sortie["cout_partiel"] = True
        if r.stop_reason == "refusal":
            sortie["erreur"] = REFUS
        elif r.stop_reason == "max_tokens":
            sortie["erreur"] = TRONQUEE
        return sortie


class GenerateurQwen:
    """Qwen2.5-VL-Instruct à poids ouverts, exécuté localement avec Transformers (GPU).

    dtype « auto » : bfloat16 si le GPU le gère en natif (architecture Ampere ou plus récente), sinon float16 ;
    un T4 (Kaggle) n'a pas de bfloat16 natif, PyTorch l'y émule beaucoup plus lentement."""

    famille = "qwen"

    def __init__(self, modele: str = "Qwen/Qwen2.5-VL-7B-Instruct", quantif: str | None = None, revision: str | None = None,
                 dtype: str = "auto"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        natif_bf16 = (torch.cuda.is_available() and torch.cuda.device_count() > 0
                      and torch.cuda.get_device_capability(0)[0] >= 8)
        if dtype == "auto":
            dtype = "bfloat16" if natif_bf16 else "float16"
        options = {"device_map": "auto", "revision": revision, "attn_implementation": "sdpa"}
        if quantif == "4bit":
            from transformers import BitsAndBytesConfig

            # Seul le modèle de langage est quantifié ; l'encodeur visuel garde sa précision (comme la version AWQ de Qwen).
            options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                bnb_4bit_compute_dtype=torch.float16,
                                                                llm_int8_skip_modules=["visual", "lm_head"])
            dtype = "float16"
        options["torch_dtype"] = getattr(torch, dtype)
        self.modele = Qwen2_5_VLForConditionalGeneration.from_pretrained(modele, **options).eval()
        # Taille des images bornée (cahier des charges : « limites sur la taille des images »).
        self.processeur = AutoProcessor.from_pretrained(modele, revision=revision, min_pixels=256 * 28 * 28,
                                                        max_pixels=1024 * 28 * 28)
        self.nom = f"{modele} ({quantif + ', ' if quantif else ''}{dtype}), Transformers"
        self.parametres = {"modele": modele, "dtype": dtype, "quantif": quantif or "aucune",
                           "bf16_emule": dtype == "bfloat16" and not natif_bf16, "attention": "sdpa",
                           "json": "non contraint (forme demandée dans la consigne)", "max_jetons_sortie": 1024,
                           "images": "réduites à 0,8 Mpx au plus (max_pixels du processeur)",
                           "repartition": str(getattr(self.modele, "hf_device_map", {}))[:300]}

    def _entree(self, systeme: str, blocs: list[dict], schema: dict | None):
        from PIL import Image

        from src.generation.schemas import exemple_json

        images, contenu = [], []
        for b in blocs:
            if b["type"] == "image":
                images.append(Image.open(b["chemin"]).convert("RGB"))
                contenu.append({"type": "image"})
            else:
                contenu.append({"type": "text", "text": b["text"]})
        if schema is not None:
            # Pas de décodage contraint ici : la forme attendue est donnée dans la consigne (objet d'exemple).
            contenu.append({"type": "text", "text": exemple_json(schema)})
        messages = [{"role": "system", "content": [{"type": "text", "text": systeme}]},
                    {"role": "user", "content": contenu}]
        texte_modele = self.processeur.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processeur(text=[texte_modele], images=images or None, return_tensors="pt").to(self.modele.device)

    def prechauffer(self) -> None:
        """Une courte génération non chronométrée : l'initialisation de CUDA n'est pas comptée dans la 1re tâche."""
        entree = self._entree("Réponds brièvement.", [{"type": "text", "text": "Bonjour"}], None)
        with self.torch.inference_mode():
            self.modele.generate(**entree, max_new_tokens=2, do_sample=False)

    def generer(self, systeme: str, blocs: list[dict], schema: dict, max_jetons: int = 1024) -> dict:
        t0 = time.perf_counter()            # préparation de l'image comprise, comme l'envoi de l'image pour Claude
        entree = self._entree(systeme, blocs, schema)
        with self.torch.inference_mode():
            sortie = self.modele.generate(**entree, max_new_tokens=max_jetons, do_sample=False)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        secondes = time.perf_counter() - t0
        produit = sortie[:, entree["input_ids"].shape[1]:]
        texte = self.processeur.batch_decode(produit, skip_special_tokens=True)[0]
        tronquee = int(produit.shape[1]) >= max_jetons
        resultat = {"texte": texte, "secondes": secondes, "jetons_entree": int(entree["input_ids"].shape[1]),
                    "jetons_sortie": int(produit.shape[1]), "stop_reason": "max_tokens" if tronquee else "end_turn",
                    "cout_usd": 0.0}
        if sortie_degeneree(produit[0].tolist()):
            resultat["erreur"] = DEGENEREE
        elif tronquee:
            resultat["erreur"] = TRONQUEE
        return resultat


def sortie_degeneree(jetons: list[int]) -> bool:
    """Au moins 32 jetons produits, dont 80 % ou plus identiques : la signature d'un débordement numérique (« !!!! »),
    jamais celle d'un objet JSON, même maladroit."""
    if len(jetons) < 32:
        return False
    return max(jetons.count(j) for j in set(jetons)) >= 0.8 * len(jetons)


def charger_generateur(famille: str, **options):
    if famille == "claude":
        return GenerateurClaude(**options)
    if famille == "qwen":
        return GenerateurQwen(**options)
    raise ValueError(f"générateur inconnu : {famille}")


def legende_voyants() -> str:
    """Liste des voyants de la flotte, telle qu'écrite dans le tableau 5.1 des manuels (référence commune)."""
    return config.RACINE.joinpath("eval", "vlm", "legende_voyants.txt").read_text(encoding="utf-8").strip()
