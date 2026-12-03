"""Benchmark des encodeurs texte-image compatibles CLIP : une question en français retrouve-t-elle la bonne image ?

    python scripts/benchmark_clip.py [--encodeurs clip-multilingue clip-anglais openclip-xlmr]

Mêmes conditions pour chaque encodeur : les 26 images de l'index visuel (12 figures extraites des PDF + 14 photos,
data/elements.jsonl après `scripts/ingest.py`), les 20 questions de eval/clip_requetes.json, la même machine.
Qualité : nombre de questions dont une image attendue est dans les 5 premières (Hits@5), et MRR@10.
Temps : encodage des 26 images et des 20 questions. Mémoire : pic pendant le chargement et l'encodage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.mesures import ecrire_benchmark, machine, mesurer  # noqa: E402
from src.indexation.encodeur_image import ENCODEURS, charger_encodeur_image  # noqa: E402
from src.stockage.fichiers import ouvrir_depot  # noqa: E402


def attendu(cle: str, e: dict) -> bool:
    return cle == e["document_id"] or cle == f"{e['document_id']}#{e['element_id']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encodeurs", nargs="+", default=["clip-multilingue", "clip-anglais"], choices=list(ENCODEURS))
    a = ap.parse_args()
    elements = [json.loads(l) for l in open(config.DOSSIER_DONNEES / "elements.jsonl", encoding="utf-8")]
    visuels = [e for e in elements if e["element_type"] in ("figure", "photo") and e["cle_image"]]
    requetes = json.loads((RACINE / "eval" / "clip_requetes.json").read_text(encoding="utf-8"))["requetes"]
    depot = ouvrir_depot()
    images = [depot.lire(e["cle_image"]) for e in visuels]
    lignes, details = [], {}
    for cle in a.encodeurs:
        with mesurer() as m_charge:
            enc = charger_encodeur_image(cle)
        with mesurer() as m_enc:
            vi = enc.encoder_images(images)
            vq = enc.encoder_textes([r["question"] for r in requetes])
        scores = vq @ vi.T
        hits, rr, par_question = 0, 0.0, []
        for r, s in zip(requetes, scores):
            ordre = np.argsort(-s)
            rangs = [k + 1 for k, i in enumerate(ordre) if any(attendu(c, visuels[i]) for c in r["attendus"])]
            premier = rangs[0] if rangs else None
            hits += bool(premier and premier <= 5)
            rr += 1 / premier if premier and premier <= 10 else 0.0
            par_question.append({"id": r["id"], "rang": premier,
                                 "top3": [f"{visuels[i]['document_id']}#{visuels[i]['element_id']}" for i in ordre[:3]]})
        n = len(requetes)
        qualite = f"{hits}/{n} questions avec une image attendue dans le top 5 ; MRR@10 = {rr / n:.3f}"
        memoire = f"{max(m_charge.gpu_pic_mo, m_enc.gpu_pic_mo) / 1024:.2f} Go GPU, {(m_charge.ram_pic_mo + m_enc.ram_pic_mo) / 1024:.2f} Go RAM"
        print(f"{enc.nom}\n   {qualite} | encodage {m_enc.secondes:.2f} s (chargement {m_charge.secondes:.1f} s) | {memoire}")
        for p in par_question:
            if not p["rang"] or p["rang"] > 5:
                print(f"     raté {p['id']} (rang {p['rang']}) : {p['top3']}")
        details[cle] = {"nom": enc.nom, "hits5": hits, "mrr10": rr / n, "questions": par_question}
        lignes.append({"composant": "Encodeur texte-image", "option": enc.nom, "qualite": qualite,
                       "temps": f"{m_enc.secondes:.2f} s pour {len(images)} images et {n} questions (chargement {m_charge.secondes:.1f} s)",
                       "memoire": memoire, "licence": enc.licence, "_score": (hits, rr),
                       "conditions": f"{len(images)} images de l'index (figures et photos), {n} questions en français, {machine()}"})
        del enc
    meilleur = max(lignes, key=lambda l: l["_score"])
    for l in lignes:
        l["decision"] = "Retenu" if l is meilleur else "Écarté"
        l.pop("_score")
    ecrire_benchmark("Encodeur texte-image", lignes)
    (config.DOSSIER_DONNEES / "benchmark_clip.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Retenu : {meilleur['option']}. Écrit dans eval/benchmark_outils.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
