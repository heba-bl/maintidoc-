"""Benchmark de l'extraction des tableaux : PyMuPDF seul, pdfplumber seul, et la méthode retenue par MaintiDoc.

    python scripts/benchmark_tableaux.py

Référence : eval/references/tableaux_reference.json, le contenu exact de 10 tableaux du corpus (historiques,
tables de codes, tableaux des voyants des manuels), tiré du référentiel qui a généré les PDF.

Mesure de qualité : part des cellules (en-tête compris) dont le texte extrait est exactement celui de la référence,
espaces multiples ramenés à un seul. Un tableau non trouvé compte toutes ses cellules comme fausses.

Options comparées, mêmes PDF, même machine :
  A. PyMuPDF find_tables(), réglages par défaut de la version 2.x (filtrage par l'analyseur de mise en page)
  B. PyMuPDF find_tables(use_layout=False), texte de cellule brut (retours à la ligne remplacés par un espace)
  C. pdfplumber extract_tables(), texte de cellule brut
  D. MaintiDoc : B + relecture géométrique de chaque cellule (réparation des mots coupés) + contrôle croisé par C
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

import pdfplumber  # noqa: E402
import pymupdf  # noqa: E402

from src import config  # noqa: E402
from src.evaluation.mesures import ecrire_benchmark, machine, mesurer  # noqa: E402
from src.ingestion.inventaire import lire_inventaire  # noqa: E402
from src.ingestion.tableaux import controle_croise, extraire_tableaux  # noqa: E402


def norm(c) -> str:
    return re.sub(r"\s+", " ", c or "").strip()


def brut(grille) -> list[list[str]]:
    return [[norm(c) for c in r] for r in grille]


def score(ref: dict, candidates: list[list[list[str]]]) -> tuple[int, int, bool]:
    """(cellules exactes, cellules attendues, tableau trouvé) en prenant le meilleur candidat de la page."""
    attendu = [ref["entete"], *ref["lignes"]]
    total = sum(len(r) for r in attendu)
    meilleur, trouve = 0, False
    for g in candidates:
        if len(g) != len(attendu) or any(len(a) != len(b) for a, b in zip(g, attendu)):
            # Grille de dimensions différentes : on compte quand même les cellules alignées.
            justes = sum(norm(x) == norm(y) for a, b in zip(g, attendu) for x, y in zip(a, b))
        else:
            justes = sum(norm(x) == norm(y) for a, b in zip(g, attendu) for x, y in zip(a, b))
            trouve = True
        meilleur = max(meilleur, justes)
    return meilleur, total, trouve or meilleur > 0


def option_pymupdf(page, **kw):
    try:
        res = page.find_tables(**kw)
    except Exception:          # noqa: BLE001
        return None
    if res is None:
        return None
    return [brut(t.extract()) for t in res.tables]


def option_pdfplumber(chemin, numero):
    with pdfplumber.open(chemin) as pdf:
        return [brut(t) for t in pdf.pages[numero - 1].extract_tables()]


def option_maintidoc(page, chemin, numero):
    tabs = extraire_tableaux(page)
    with pdfplumber.open(chemin) as pdf:
        tabs = controle_croise(pdf.pages[numero - 1], tabs, numero)
    return [[t.entete, *t.lignes] for t in tabs]


def main() -> int:
    ref = json.loads((RACINE / "eval" / "references" / "tableaux_reference.json").read_text(encoding="utf-8"))
    docs = {d.document_id: d for d in lire_inventaire(config.CORPUS_DEFAUT)}
    options = {
        "A": ("PyMuPDF 2.2 find_tables (défaut)", "AGPL-3.0 (ou licence commerciale Artifex)"),
        "B": ("PyMuPDF 2.2 find_tables(use_layout=False), texte brut", "AGPL-3.0 (ou licence commerciale Artifex)"),
        "C": ("pdfplumber 0.11, texte brut", "MIT"),
        "D": ("MaintiDoc : PyMuPDF + réparation des mots coupés + contrôle croisé pdfplumber", "AGPL-3.0 + MIT"),
    }
    resultats = {k: {"justes": 0, "total": 0, "trouves": 0, "echecs": 0, "par_tableau": []} for k in options}
    mesures = {}
    for k in options:
        with mesurer(gpu=False) as m:
            for t in ref["tableaux"]:
                chemin = config.CORPUS_DEFAUT / docs[t["document_id"]].fichier
                doc = pymupdf.open(chemin)
                page = doc[t["page"] - 1]
                if k == "A":
                    cands = option_pymupdf(page)
                elif k == "B":
                    cands = option_pymupdf(page, use_layout=False)
                elif k == "C":
                    cands = option_pdfplumber(chemin, t["page"])
                else:
                    cands = option_maintidoc(page, chemin, t["page"])
                doc.close()
                r = resultats[k]
                if cands is None:
                    r["echecs"] += 1
                    cands = []
                justes, total, trouve = score(t, cands)
                r["justes"] += justes
                r["total"] += total
                r["trouves"] += int(trouve)
                r["par_tableau"].append({"document_id": t["document_id"], "tableau": t["tableau"], "justes": justes,
                                         "total": total})
        mesures[k] = m

    n = len(ref["tableaux"])
    lignes = []
    meilleur = max(options, key=lambda k: resultats[k]["justes"])
    for k, (nom, licence) in options.items():
        r, m = resultats[k], mesures[k]
        taux = 100 * r["justes"] / r["total"]
        qualite = f"{r['justes']}/{r['total']} cellules exactes ({taux:.1f} %), {r['trouves']}/{n} tableaux trouvés"
        if r["echecs"]:
            qualite += f", {r['echecs']} appels en erreur"
        print(f"{k}. {nom}\n   {qualite} | {m.secondes:.2f} s | {m.memoire}")
        for p in r["par_tableau"]:
            if p["justes"] != p["total"]:
                print(f"     {p['document_id']} tableau {p['tableau']} : {p['justes']}/{p['total']}")
        lignes.append({"composant": "Extraction des tableaux", "option": nom, "qualite": qualite,
                       "temps": f"{m.secondes:.2f} s pour {n} tableaux", "memoire": m.memoire, "licence": licence,
                       "decision": "Retenu" if k == meilleur else "Écarté",
                       "conditions": f"{n} tableaux du corpus ({r['total']} cellules), {machine()}"})
    ecrire_benchmark("Extraction des tableaux", lignes)
    (config.DOSSIER_DONNEES / "benchmark_tableaux.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Écrit dans eval/benchmark_outils.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
