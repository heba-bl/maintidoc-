"""Recherche dans le terminal, en tant qu'un utilisateur fictif.

Question unique :
    python scripts/rechercher.py -u tech_obd -q "Que vérifier après un code P0420 sur la CX-20 ?"
    python scripts/rechercher.py -u tech_dashboard -q "Que signifie ce voyant ?" --photo corpus/images/img_panneau_fx30_prechauffage.jpg

Mode interactif (sans -q) : taper une question, ou une commande :
    :u <utilisateur>        changer d'utilisateur (tech_dashboard, tech_obd, responsable…)
    :photo <chemin>         joindre une photo à la prochaine question (:photo seul pour l'enlever)
    :config texte|texte_image
    :ouvrir <n>             ouvrir la page du résultat n (contrôle d'accès appliqué)
    :doc <document_id> <p>  tenter d'ouvrir une page quelconque (montre le refus d'accès)
    :q                      quitter

Le système renvoie les 5 éléments les plus pertinents parmi les documents autorisés. La rédaction d'une réponse
par le modèle vision-langage est prévue en semaine 3 ; l'option --repondre en donne un aperçu avec l'API Claude
(clé ANTHROPIC_API_KEY dans .env) : la réponse ne s'appuie que sur les 5 éléments retrouvés et autorisés.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src import config  # noqa: E402
from src.acces import AccesRefuse, charger_utilisateurs, obtenir_utilisateur, peut_consulter  # noqa: E402

GRAS, GRIS, VERT, ROUGE, JAUNE, FIN = "\033[1m", "\033[90m", "\033[32m", "\033[31m", "\033[33m", "\033[0m"
if os.name == "nt":
    os.system("")      # active les couleurs ANSI dans la console Windows


def afficher(resultats, utilisateur, configuration, photo) -> None:
    print(f"\n{GRIS}utilisateur {utilisateur.id} (groupes : {', '.join(utilisateur.groupes)}) · configuration "
          f"{configuration}{' · photo ' + Path(photo).name if photo else ''}{FIN}")
    if not resultats:
        print(f"{JAUNE}Aucun élément autorisé ne correspond à la question.{FIN}")
        return
    for r in resultats:
        listes = ", ".join(f"{k} n°{v}" for k, v in r.listes.items())
        print(f"\n{GRAS}{r.rang}. {r.document_id}{FIN} · page {r.page} · {r.element_type} {GRIS}({r.element_id}){FIN}"
              f" · score RRF {r.score:.4f}")
        print(f"   {GRIS}{r.titre_document} — {r.version}{FIN}")
        if r.section:
            print(f"   {GRIS}section : {r.section}{FIN}")
        texte = r.extrait or r.legende
        if r.element_type in ("figure", "photo"):
            print(f"   {VERT}image : {r.cle_image}{FIN}")
        if texte:
            court = texte.replace("\n", " ")
            print(textwrap.indent(textwrap.fill(court[:420] + ("…" if len(court) > 420 else ""), 110), "   "))
        print(f"   {GRIS}trouvé par : {listes}{FIN}")


def repondre(generateur, question: str, resultats, photo: str | None) -> None:
    """Aperçu de la semaine 3 : réponse sourcée rédigée par le modèle à partir des SEULS éléments retrouvés."""
    from src.generation.schemas import ReponseSourcee, lire_json, prompt, schema_json

    if not resultats:
        return
    p = prompt("answer_v1")
    extraits = "\n\n".join(f"[{r.rang}] document_id={r.document_id} | page={r.page} | element_id={r.element_id} | "
                           f"type={r.element_type} | version={r.version} | {r.titre_document}\n{r.extrait or r.legende}"
                           for r in resultats)
    blocs = ([{"type": "image", "chemin": photo}] if photo else []) + [
        {"type": "text", "text": p["utilisateur"].format(question=question, extraits=extraits)}]
    print(f"\n{GRIS}Rédaction de la réponse ({generateur.nom})…{FIN}", flush=True)
    sortie = generateur.generer(p["systeme"], blocs, schema_json(ReponseSourcee))
    if sortie.get("erreur"):
        print(f"{ROUGE}Réponse impossible : {sortie['erreur']}{FIN}")
        return
    rep, err = lire_json(sortie["texte"], ReponseSourcee)
    if rep is None:
        print(f"{ROUGE}Réponse non conforme au schéma : {err}{FIN}")
        return
    recuperes = {(r.document_id, r.page) for r in resultats}
    print(f"\n{GRAS}Réponse [{rep.status}]{FIN}")
    print(textwrap.indent(textwrap.fill(rep.answer, 110), "   "))
    for c in rep.citations:
        valide = (c.document_id, c.page) in recuperes          # une citation doit renvoyer à un élément récupéré
        print(f"   {VERT if valide else ROUGE}• {c.document_id} p.{c.page} · {c.element_id}"
              f"{'' if valide else '  (citation hors des éléments retrouvés : rejetée)'}{FIN}")
    for u in rep.uncertainties:
        print(f"   {JAUNE}? {u}{FIN}")
    if rep.clarification_question:
        print(f"   {JAUNE}Question de clarification : {rep.clarification_question}{FIN}")
    print(f"   {GRIS}{sortie['secondes']:.1f} s · {sortie.get('jetons_entree', 0)} + {sortie.get('jetons_sortie', 0)} jetons"
          f" · {sortie.get('cout_usd', 0):.4f} ${FIN}")


def ouvrir_page(base, depot, utilisateur, document_id: str, page: int) -> None:
    """Ouverture d'une page : les groupes sont relus dans la base, pas dans le résultat affiché."""
    doc = base.document(document_id)
    autorise = bool(doc) and peut_consulter(utilisateur, doc["groupes_acces"])
    base.tracer(utilisateur.id, "ouverture_page", f"{document_id} p.{page}", autorise)
    if not autorise:
        print(f"{ROUGE}Accès refusé : document inexistant ou hors des groupes de {utilisateur.id}.{FIN}")
        return
    cle = f"pages/{document_id}/p{page}.png"
    if not depot.existe(cle):
        print(f"{JAUNE}Page {page} introuvable pour {document_id}.{FIN}")
        return
    sortie = config.DOSSIER_DONNEES / "ouvertures" / f"{document_id}_p{page}.png"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_bytes(depot.lire(cle))
    print(f"{VERT}Page autorisée, image enregistrée : {sortie}{FIN}")
    if os.name == "nt":
        os.startfile(sortie)      # noqa: S606  ouvre la page dans la visionneuse d'images


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-u", "--utilisateur", default="tech_obd", help=f"choix : {', '.join(charger_utilisateurs())}")
    ap.add_argument("-q", "--question")
    ap.add_argument("--photo", help="chemin d'une photo à joindre")
    ap.add_argument("--config", default="texte_image", choices=["texte", "texte_image"])
    ap.add_argument("-k", type=int, default=5, help="nombre de résultats")
    ap.add_argument("--repondre", action="store_true",
                    help="aperçu semaine 3 : faire rédiger une réponse sourcée par l'API Claude (ANTHROPIC_API_KEY dans .env)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    try:
        utilisateur = obtenir_utilisateur(a.utilisateur)
    except AccesRefuse:
        print(f"Utilisateur inconnu : {a.utilisateur}. Choix : {', '.join(charger_utilisateurs())}")
        return 2

    print(f"{GRIS}Chargement des modèles et de l'index…{FIN}", flush=True)
    from src.indexation.encodeur_image import charger_encodeur_image
    from src.indexation.encodeur_texte import EncodeurTexteBGEM3
    from src.indexation.qdrant_index import ouvrir_client
    from src.recherche.moteur import MoteurRecherche
    from src.stockage.fichiers import ouvrir_depot
    from src.stockage.metadonnees import BaseMetadonnees

    params = config.parametres()
    pt, pi = params["indexation"]["texte"], params["indexation"]["image"]
    client = ouvrir_client()
    enc_img = None
    if client.collection_exists(params["indexation"]["qdrant"]["collection_image"]):
        enc_img = charger_encodeur_image(pi["modele"])
    moteur = MoteurRecherche(client, EncodeurTexteBGEM3(pt["modele"], lexical=pt["lexical"], longueur_max=pt["longueur_max"]),
                             enc_img, params)
    base, depot = BaseMetadonnees(), ouvrir_depot()
    generateur = None
    if a.repondre:
        from src.generation.modeles_vlm import GenerateurClaude

        generateur = GenerateurClaude()

    def chercher(question, photo, configuration):
        donnees = Path(photo).read_bytes() if photo else None
        resultats = moteur.rechercher(question, utilisateur, donnees, configuration, a.k)
        base.tracer(utilisateur.id, "recherche", f"{len(resultats)} résultats", True, configuration)
        afficher(resultats, utilisateur, configuration, photo)
        if generateur is not None:
            try:
                repondre(generateur, question, resultats, photo)
            except RuntimeError as e:
                print(f"{ROUGE}{e}{FIN}")
        return resultats

    if a.question is not None:
        chercher(a.question, a.photo, a.config)
        client.close()
        return 0

    photo, configuration, derniers = a.photo, a.config, []
    print(f"{GRAS}MaintiDoc — recherche multimodale (livrable 2){FIN}  utilisateur : {utilisateur.id}. "
          f"Tapez une question, ou :aide.")
    while True:
        try:
            ligne = input(f"\n{GRAS}{utilisateur.id}>{FIN} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not ligne:
            continue
        if ligne in (":q", ":quitter", "exit", "quit"):
            break
        if ligne in (":aide", ":help", "?"):
            print(__doc__)
            continue
        if ligne.startswith(":u"):
            try:
                utilisateur = obtenir_utilisateur(ligne[2:].strip())
                print(f"Utilisateur : {utilisateur.id} ({', '.join(utilisateur.groupes)})")
            except AccesRefuse:
                print(f"Utilisateur inconnu. Choix : {', '.join(charger_utilisateurs())}")
            continue
        if ligne.startswith(":photo"):
            chemin = ligne[6:].strip().strip('"')
            if chemin and not Path(chemin).is_file():
                print(f"{JAUNE}Fichier introuvable : {chemin}{FIN}")
            else:
                photo = chemin or None
                print(f"Photo : {photo or 'aucune'}")
            continue
        if ligne.startswith(":config"):
            choix = ligne[7:].strip()
            if choix in ("texte", "texte_image"):
                configuration = choix
            print(f"Configuration : {configuration}")
            continue
        if ligne.startswith(":ouvrir"):
            try:
                r = derniers[int(ligne[7:].strip()) - 1]
                ouvrir_page(base, depot, utilisateur, r.document_id, r.page)
            except (ValueError, IndexError):
                print("Usage : :ouvrir <numéro du résultat>")
            continue
        if ligne.startswith(":doc"):
            morceaux = ligne.split()
            if len(morceaux) == 3 and morceaux[2].isdigit():
                ouvrir_page(base, depot, utilisateur, morceaux[1], int(morceaux[2]))
            else:
                print("Usage : :doc <document_id> <page>")
            continue
        derniers = chercher(ligne, photo, configuration)
        photo = None if photo and photo != a.photo else photo
    client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
