"""Benchmark OCR sur les documents scannés du corpus (format = pdf_scanne dans l'inventaire).

    python scripts/benchmark_ocr.py

Référence : eval/references/ocr_reference.json, texte exact des deux pages scannées, tiré du référentiel qui a
généré le corpus (le scan a été simulé à partir d'un PDF texte connu).

Mesures, même traitement pour toutes les options (lignes remises dans l'ordre de lecture, en-tête et pied de page
retirés, puces retirées) :
  - CER : taux d'erreur par caractère (distance d'édition / longueur de la référence), plus bas = meilleur ;
  - mots retrouvés : part des mots de la référence présents dans le texte lu ;
  - faits clés : valeurs critiques retrouvées à l'identique (couples, volumes, codes, masses de suie…).
"""
from __future__ import annotations

import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

import pymupdf  # noqa: E402
from PIL import Image  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.mesures import ecrire_benchmark, machine, mesurer  # noqa: E402
from src.ingestion import ocr  # noqa: E402
from src.ingestion.inventaire import lire_inventaire  # noqa: E402

PUCE = re.compile(r"^[•·▪◦.\-–]\s*")


def texte_page(lignes, hauteur) -> str:
    corps = [l for l in lignes if not (l.bbox[3] < 0.055 * hauteur or l.bbox[1] > 0.945 * hauteur)]
    return "\n".join(PUCE.sub("", l.texte).strip() for l in corps if PUCE.sub("", l.texte).strip())


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("’", "'")).strip()


def mots(t: str) -> Counter:
    return Counter(re.findall(r"[\wÀ-ÿ·',\-()]+", norm(t)))


def options():
    """(clé, nom, licence, fabrique du moteur). Chaque fabrique renvoie un objet avec .lire(image)."""
    def rapid(params):
        return lambda: ocr.MoteurRapidOCR(params)

    def latin_v5():
        from rapidocr import LangRec, ModelType, OCRVersion

        return ocr.MoteurRapidOCR({"Rec.lang_type": LangRec.LATIN, "Rec.ocr_version": OCRVersion.PPOCRV5,
                                   "Rec.model_type": ModelType.MOBILE})

    return [
        ("rapidocr_v6", "RapidOCR 3.10, PP-OCRv6 small multilingue (défaut)", "Apache 2.0 (code et modèles)", rapid({})),
        ("rapidocr_fr", "RapidOCR 3.10, reconnaissance « fr »", "Apache 2.0 (code et modèles)", rapid({"Rec.lang_type": "fr"})),
        ("rapidocr_latin_v5", "RapidOCR 3.10, PP-OCRv5 latin mobile", "Apache 2.0 (code et modèles)", latin_v5),
        ("doctr", "docTR 1.2 (Mindee), db_resnet50 + crnn_vgg16_bn, GPU", "Apache 2.0 (code et modèles)", ocr.MoteurDocTR),
    ]


def main() -> int:
    ref = json.loads((RACINE / "eval" / "references" / "ocr_reference.json").read_text(encoding="utf-8"))
    docs = {d.document_id: d for d in lire_inventaire(config.CORPUS_DEFAUT)}
    scans = [d for d in docs.values() if d.format == "pdf_scanne"]
    assert {d.document_id for d in scans} == {p["document_id"] for p in ref["pages"]}, "références à mettre à jour"
    images = {}
    for p in ref["pages"]:
        d = pymupdf.open(config.CORPUS_DEFAUT / docs[p["document_id"]].fichier)
        xref = d[p["page"] - 1].get_images(full=True)[0][0]
        images[p["document_id"]] = pymupdf.Pixmap(d, xref).tobytes("png")

    lignes_csv, details = [], {}
    for cle, nom, licence, fabrique in options():
        try:
            t0 = time.perf_counter()
            moteur = fabrique()
            chargement = time.perf_counter() - t0
        except Exception as e:      # noqa: BLE001
            print(f"{nom} : indisponible ({type(e).__name__}: {str(e)[:160]})")
            details[cle] = {"erreur": str(e)[:300]}
            continue
        moteur.lire(Image.new("RGB", (64, 64), "white"))          # premier appel (initialisation), hors mesure
        cer, rappel, faits_ok, faits_tot, textes = [], [], 0, 0, {}
        with mesurer() as m:
            for p in ref["pages"]:
                im = Image.open(io.BytesIO(images[p["document_id"]])).convert("RGB")
                lignes = ocr.ordonner([l for l in moteur.lire(im) if l.texte])
                texte = texte_page(lignes, im.height)
                textes[p["document_id"]] = texte
                attendu = p["texte"]
                cer.append(Levenshtein.distance(norm(texte), norm(attendu)) / len(norm(attendu)))
                mr, ma = mots(texte), mots(attendu)
                rappel.append(sum((mr & ma).values()) / sum(ma.values()))
                faits_ok += sum(f in norm(texte) for f in p["faits"])
                faits_tot += len(p["faits"])
        cer_moy, rap_moy = sum(cer) / len(cer), sum(rappel) / len(rappel)
        qualite = (f"CER {100 * cer_moy:.1f} %, mots retrouvés {100 * rap_moy:.1f} %, "
                   f"faits clés {faits_ok}/{faits_tot}")
        print(f"{nom}\n   {qualite} | {m.secondes:.1f} s pour {len(ref['pages'])} pages (+ chargement {chargement:.1f} s) | {m.memoire}")
        details[cle] = {"nom": nom, "cer": cer, "rappel": rappel, "faits": f"{faits_ok}/{faits_tot}", "textes": textes,
                        "secondes": m.secondes, "chargement_s": chargement, "memoire": m.memoire}
        lignes_csv.append({"composant": "OCR", "option": nom, "qualite": qualite,
                           "temps": f"{m.secondes:.1f} s pour {len(ref['pages'])} pages scannées (chargement {chargement:.1f} s)",
                           "memoire": m.memoire, "licence": licence, "_score": (faits_ok, -cer_moy),
                           "conditions": f"{len(ref['pages'])} pages scannées du corpus, {machine()}"})
        del moteur

    # Retenu : la meilleure option ; à égalité, celle déjà configurée dans src/ingestion/ocr.py (réglage « fr »).
    meilleur = max(l["_score"] for l in lignes_csv) if lignes_csv else None
    ex_aequo = [l for l in lignes_csv if l["_score"] == meilleur]
    retenu = next((l for l in ex_aequo if "« fr »" in l["option"]), ex_aequo[0] if ex_aequo else None)
    for l in lignes_csv:
        if l is retenu:
            l["decision"] = "Retenu (réglage du projet)"
        elif l["_score"] == meilleur:
            l["decision"] = "Équivalent (même texte lu), non retenu"
        else:
            l["decision"] = "Écarté"
        l.pop("_score")
    lignes_csv.append({"composant": "OCR", "option": "EasyOCR 1.7.2", "qualite": "non mesurée",
                       "temps": "", "memoire": "", "licence": "Apache 2.0",
                       "decision": "Écarté", "conditions": "dépendance python-bidi bloquée par Windows Smart App Control sur le poste ; "
                                                          "aucune version publiée depuis 2024"})
    ecrire_benchmark("OCR", lignes_csv)
    (config.DOSSIER_DONNEES / "benchmark_ocr.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Retenu : {retenu['option'] if retenu else 'aucun'}. Écrit dans eval/benchmark_outils.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
