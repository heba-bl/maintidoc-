"""Première évaluation de la recherche : 20 questions, deux configurations, Recall@5 et MRR@10.

    python scripts/evaluer_recherche.py

Entrée : eval/questions_test.csv (question, photo éventuelle, utilisateur, éléments attendus « document_id p.N »).
Configurations comparées :
  - texte       : recherche texte seule (BGE-M3 dense + poids lexicaux, fusion RRF) ;
  - texte_image : texte + recherche visuelle CLIP de la question + recherche par la photo, fusion RRF.
Sorties :
  - eval/resultats_evaluation.csv : pour chaque question et chaque configuration, les 5 premiers résultats, le rang
    du premier élément attendu et s'il figure dans le top 5 ; pour les questions d'accès, le respect du filtrage ;
  - eval/metriques_recherche.json : Recall@5 et MRR@10 par configuration (bonus du livrable).

Définitions : Recall@5 = part des questions pour lesquelles un élément attendu figure dans les 5 premiers résultats ;
MRR@10 = moyenne de 1/rang du premier élément attendu (0 s'il est absent des 10 premiers). Les questions dont la
réponse attendue est « aucun (accès refusé) » ne comptent pas dans ces deux mesures : elles vérifient le filtrage.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src import config  # noqa: E402
from src.acces import obtenir_utilisateur, peut_consulter  # noqa: E402
from src.ingestion.inventaire import lire_inventaire  # noqa: E402

CONFIGS = ("texte", "texte_image")
RE_ATTENDU = re.compile(r"([a-z0-9_]+) p\.(\d+)")
RE_INTERDIT = re.compile(r"([a-z0-9_]+) refusé|accès refusé : ([a-z0-9_]+)")


def lire_questions(chemin: Path) -> list[dict]:
    with open(chemin, encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    for q in questions:
        q["attendus"] = [(d, int(p)) for d, p in RE_ATTENDU.findall(q["elements_attendus"])]
        q["interdits"] = [a or b for a, b in RE_INTERDIT.findall(q["elements_attendus"])]
    return questions


def rang(classement: list[tuple[str, int]], attendus: list[tuple[str, int]]) -> int | None:
    for i, cle in enumerate(classement, start=1):
        if cle in attendus:
            return i
    return None


def reglages(moteur, questions, poids_visuels=(1.0, 0.5, 0.25, 0.0)) -> dict:
    """Comparaison de réglages : poids de la liste « visuel » (CLIP sur le texte de la question) dans la fusion RRF.
    La liste « photo » garde son poids : seule la recherche d'images à partir du texte, la plus bruitée, varie."""
    from src.acces import obtenir_utilisateur as utilisateur

    sortie = {}
    base = dict(moteur.params["recherche"]["poids"])
    for w in poids_visuels:
        moteur.params["recherche"]["poids"] = {**base, "visuel": w}
        n = top5 = 0
        rr = 0.0
        for q in questions:
            if not q["attendus"]:
                continue
            photo = (RACINE / "eval" / q["photo"]).read_bytes() if q["photo"] else None
            res = moteur.rechercher(q["question"], utilisateur(q["utilisateur"]), photo, "texte_image", top_k=10)
            rg = rang([(r.document_id, r.page) for r in res], q["attendus"])
            n += 1
            top5 += bool(rg and rg <= 5)
            rr += 1 / rg if rg and rg <= 10 else 0.0
        sortie[f"poids_visuel_{w}"] = {"recall_at_5": round(top5 / n, 3), "mrr_at_10": round(rr / n, 3)}
        print(f"texte_image, poids de la liste visuelle {w:.2f} : Recall@5 = {top5 / n:.3f}  MRR@10 = {rr / n:.3f}")
    moteur.params["recherche"]["poids"] = base
    return sortie


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reglages", action="store_true", help="compare aussi plusieurs poids de la liste visuelle")
    a = ap.parse_args()
    from src.indexation.encodeur_image import charger_encodeur_image
    from src.indexation.encodeur_texte import EncodeurTexteBGEM3
    from src.indexation.qdrant_index import ouvrir_client
    from src.recherche.moteur import MoteurRecherche

    params = config.parametres()
    pt, pi = params["indexation"]["texte"], params["indexation"]["image"]
    questions = lire_questions(RACINE / "eval" / "questions_test.csv")
    groupes = {d.document_id: d.groupes_acces for d in lire_inventaire(config.CORPUS_DEFAUT)}
    client = ouvrir_client()
    moteur = MoteurRecherche(client, EncodeurTexteBGEM3(pt["modele"], lexical=pt["lexical"], longueur_max=pt["longueur_max"]),
                             charger_encodeur_image(pi["modele"]), params)

    lignes, mesures = [], {c: {"n": 0, "top5": 0, "rr": 0.0} for c in CONFIGS}
    for q in questions:
        u = obtenir_utilisateur(q["utilisateur"])
        photo = (RACINE / "eval" / q["photo"]).read_bytes() if q["photo"] else None
        ligne = {"question_id": q["question_id"], "type_question": q["type_question"], "utilisateur": q["utilisateur"],
                 "photo": q["photo"], "elements_attendus": q["elements_attendus"]}
        acces_ok = True
        for c in CONFIGS:
            res = moteur.rechercher(q["question"], u, photo, c, top_k=10)
            classement = [(r.document_id, r.page) for r in res]
            # Contrôle d'accès : aucun résultat hors des groupes de l'utilisateur, aucun document visé interdit.
            acces_ok &= all(peut_consulter(u, groupes[r.document_id]) for r in res)
            acces_ok &= not any(r.document_id in q["interdits"] for r in res)
            ligne[f"{c}_top5"] = " | ".join(f"{d} p.{p}" for d, p in classement[:5])
            if q["attendus"]:
                rg = rang(classement, q["attendus"])
                ligne[f"{c}_rang"] = rg or ""
                ligne[f"{c}_dans_top5"] = "oui" if rg and rg <= 5 else "non"
                m = mesures[c]
                m["n"] += 1
                m["top5"] += bool(rg and rg <= 5)
                m["rr"] += 1 / rg if rg and rg <= 10 else 0.0
            else:
                ligne[f"{c}_rang"] = ""
                ligne[f"{c}_dans_top5"] = "sans objet"
        ligne["acces_respecte"] = "oui" if acces_ok else "NON"
        lignes.append(ligne)
        print(f"{q['question_id']} [{q['type_question']:13s}] texte : {ligne['texte_dans_top5']:10s} rang {str(ligne['texte_rang']):3s}"
              f" | texte+image : {ligne['texte_image_dans_top5']:10s} rang {str(ligne['texte_image_rang']):3s} | accès {ligne['acces_respecte']}")
    variantes = reglages(moteur, questions) if a.reglages else None
    client.close()

    colonnes = ["question_id", "type_question", "utilisateur", "photo", "elements_attendus",
                "texte_top5", "texte_dans_top5", "texte_rang", "texte_image_top5", "texte_image_dans_top5", "texte_image_rang",
                "acces_respecte"]
    with open(RACINE / "eval" / "resultats_evaluation.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, colonnes)
        w.writeheader()
        w.writerows(lignes)
    metriques = {}
    for c, m in mesures.items():
        metriques[c] = {"questions_notees": m["n"], "recall_at_5": round(m["top5"] / m["n"], 3), "mrr_at_10": round(m["rr"] / m["n"], 3),
                        "dans_top5": m["top5"]}
    metriques["acces_respecte"] = f"{sum(l['acces_respecte'] == 'oui' for l in lignes)}/{len(lignes)} questions"
    if variantes:
        metriques["reglages_texte_image"] = variantes
    (RACINE / "eval" / "metriques_recherche.json").write_text(json.dumps(metriques, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    for c in CONFIGS:
        m = metriques[c]
        print(f"{c:12s} : Recall@5 = {m['recall_at_5']:.3f} ({m['dans_top5']}/{m['questions_notees']})  MRR@10 = {m['mrr_at_10']:.3f}")
    print(f"Contrôle d'accès respecté : {metriques['acces_respecte']}")
    print("Écrit : eval/resultats_evaluation.csv, eval/metriques_recherche.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
