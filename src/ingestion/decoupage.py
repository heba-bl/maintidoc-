"""Découpage d'un document extrait en éléments recherchables : passages, tableaux, figures.

Principe : on découpe selon la structure du document (titres, listes, tableaux, figures), pas en blocs de taille fixe.
- Un passage ne franchit jamais une page ni un titre de niveau 1 : la page citée est donc exacte.
- Les petites sous-sections voisines sont regroupées (une procédure d'une page reste un seul passage, avec sa
  consigne de sécurité) ; une section trop longue est coupée entre deux paragraphes, avec un léger chevauchement.
- Chaque élément est vectorisé avec un en-tête de contexte « titre du document — section », car les quatre manuels
  ont des pages presque identiques : sans le modèle du véhicule dans le texte, on ne peut pas les départager.
"""
from __future__ import annotations

import re

from src.ingestion.extraction_pdf import Bloc, DocumentExtrait, PageExtraite
from src.ingestion.tableaux import grouper_lignes, lineariser, vers_markdown
from src.modeles import DocumentInventaire, Element


def _couper_phrases(texte: str, taille_max: int) -> list[str]:
    """Coupe un paragraphe trop long entre deux phrases."""
    phrases = re.split(r"(?<=[.;!?])\s+", texte)
    morceaux, courant = [], ""
    for p in phrases:
        if courant and len(courant) + len(p) + 1 > taille_max:
            morceaux.append(courant)
            courant = p
        else:
            courant = f"{courant} {p}".strip()
    if courant:
        morceaux.append(courant)
    return morceaux


def _contexte(doc: DocumentInventaire, section: str) -> str:
    return f"{doc.titre} — {section}" if section and section != doc.titre else doc.titre


def _passages_page(doc: DocumentInventaire, page: PageExtraite, etat: dict, p: dict) -> list[Element]:
    """Passages d'une page. `etat` porte le titre de niveau 1 courant d'une page à la suivante."""
    cible, maxi, mini, chev = p["taille_cible"], p["taille_max"], p["taille_min"], p["chevauchement"]
    groupes: list[dict] = []          # {"h1", "h2", "unites": [texte]}
    courant: dict | None = None

    def longueur(g):
        return sum(len(u) + 1 for u in g["unites"])

    def ouvrir(h2=""):
        nonlocal courant
        courant = {"h1": etat["h1"], "h2": h2, "unites": []}
        groupes.append(courant)

    for bloc in page.blocs:
        if bloc.type == "titre1":
            etat["h1"] = bloc.texte
            ouvrir()
            continue
        if courant is None:
            ouvrir()
        if bloc.type == "titre2":
            if longueur(courant) >= mini:
                ouvrir(bloc.texte)
            else:
                if not courant["h2"]:
                    courant["h2"] = bloc.texte
            courant["unites"].append(f"{bloc.texte} :")
            continue
        texte = f"Avertissement : {bloc.texte}" if bloc.type == "avertissement" else bloc.texte
        for morceau in (_couper_phrases(texte, maxi) if len(texte) > maxi else [texte]):
            if courant["unites"] and longueur(courant) + len(morceau) > cible and longueur(courant) >= mini:
                precedent = courant
                ouvrir(precedent["h2"])
                dernier = precedent["unites"][-1]
                if len(dernier) <= chev and not dernier.endswith(" :"):
                    courant["unites"].append(dernier)          # chevauchement : dernière unité répétée
            courant["unites"].append(morceau)

    # Un groupe réduit à un titre, ou trop court, rejoint son voisin de la même section.
    groupes = [g for g in groupes if any(not u.endswith(" :") for u in g["unites"])]
    fusion: list[dict] = []
    for g in groupes:
        if fusion and g["h1"] == fusion[-1]["h1"] and longueur(g) < mini and longueur(fusion[-1]) + longueur(g) <= maxi:
            fusion[-1]["unites"] += g["unites"]
        else:
            fusion.append(g)

    elements = []
    for n, g in enumerate(fusion, start=1):
        section = " › ".join(x for x in (g["h1"], g["h2"]) if x)
        texte = "\n".join(g["unites"])
        e = Element(document_id=doc.document_id, version=doc.version, page=page.numero,
                    element_id=f"passage_p{page.numero}_{n}", element_type="passage", texte=texte,
                    texte_index=f"{_contexte(doc, section)}\n{texte}", section=section,
                    source_ocr=page.scannee, extraction="ocr" if page.scannee else "pymupdf")
        elements.append(e.appliquer_inventaire(doc))
    return elements


def _section_a(page: PageExtraite, y: float, etat: dict) -> str:
    """Titre de niveau 1 (et 2) en vigueur à la hauteur y de la page."""
    h1, h2 = etat.get("h1_debut", ""), ""
    for b in page.blocs:
        if b.bbox[1] > y:
            break
        if b.type == "titre1":
            h1, h2 = b.texte, ""
        elif b.type == "titre2":
            h2 = b.texte
    return " › ".join(x for x in (h1, h2) if x)


def construire_elements(doc: DocumentInventaire, extrait: DocumentExtrait, params: dict) -> list[Element]:
    """Tous les éléments d'un PDF. Les images (figure, page) sont rattachées plus tard par le pipeline."""
    p_passage, p_tableau = params["passage"], params["tableau"]
    elements: list[Element] = []
    etat = {"h1": "", "h1_debut": ""}
    vus: set[str] = set()

    def identifiant(base: str, page: int) -> str:
        ident = base if base not in vus else f"{base}_p{page}"
        vus.add(ident)
        return ident

    for page in extrait.pages:
        etat["h1_debut"] = etat["h1"]
        elements += _passages_page(doc, page, etat, p_passage)

        for k, t in enumerate(page.tableaux, start=1):
            base = identifiant(f"tableau_{t.numero.replace('.', '_')}" if t.numero else f"tableau_p{page.numero}_{k}",
                               page.numero)
            section = _section_a(page, t.bbox[1], etat)
            titre = t.legende or "Tableau"
            phrases = lineariser(t.entete, t.lignes)
            groupes = grouper_lignes(phrases, p_tableau["taille_cible"])
            for a, b in groupes:
                ident = base if len(groupes) == 1 else f"{base}_l{a + 1}-{b + 1}"
                lignes = t.lignes[a:b + 1]
                portee = "" if len(groupes) == 1 else f" (lignes {a + 1} à {b + 1} sur {len(t.lignes)})"
                e = Element(
                    document_id=doc.document_id, version=doc.version, page=page.numero, element_id=ident,
                    element_type="tableau", legende=t.legende, section=section,
                    texte=f"{titre}{portee}\n{vers_markdown(t.entete, lignes)}",
                    texte_index=(f"{_contexte(doc, section)} — {titre}\nColonnes : {' | '.join(t.entete)}\n"
                                 + "\n".join(phrases[a:b + 1])),
                    source_ocr=t.source == "ocr", extraction=t.source, bbox=t.bbox,
                    donnees={"entete": t.entete, "lignes": lignes, "accord_pdfplumber": t.accord_pdfplumber,
                             "cesures_reparees": t.cesures_reparees},
                )
                elements.append(e.appliquer_inventaire(doc))

        for k, f in enumerate(page.figures, start=1):
            ident = identifiant(f"fig_{f.numero.replace('.', '_')}" if f.numero else f"fig_p{page.numero}_{k}",
                                page.numero)
            section = _section_a(page, f.bbox[1], etat)
            texte = f.legende or f"Figure de la page {page.numero}"
            if f.texte_interne:
                texte += f"\nLibellés du schéma : {f.texte_interne}"
            e = Element(document_id=doc.document_id, version=doc.version, page=page.numero, element_id=ident,
                        element_type="figure", legende=f.legende, section=section, texte=texte,
                        texte_index=f"{_contexte(doc, section)}\n{texte}", bbox=f.bbox,
                        donnees={"nature": f.nature})
            elements.append(e.appliquer_inventaire(doc))
    return elements
