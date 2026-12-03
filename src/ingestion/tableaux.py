"""Extraction des tableaux des PDF.

Outil principal : PyMuPDF (`page.find_tables`), imposé par le cahier des charges. Trois compléments répondent aux
défauts constatés sur notre corpus (mesures dans eval/benchmark_outils.csv, composant « Extraction des tableaux ») :

1. `use_layout=False` : depuis PyMuPDF 2.x, `find_tables` s'appuie par défaut sur un analyseur de mise en page.
   Sur nos PDF il rogne certains tableaux, et il n'est pas disponible sur tous les postes. La détection par les
   traits du tableau est déterministe et donne ici la bonne grille.
2. Réparation des césures : dans une colonne étroite, un mot trop long est coupé en plein milieu
   (« TECH-0 / 5 », « 2024-01-3 / 0 »). Le texte brut d'une cellule ne distingue pas cette coupure d'un retour à la
   ligne entre deux mots. On la reconnaît à la géométrie : la ligne remplit toute la largeur de la cellule.
3. Contrôle croisé avec pdfplumber : second extracteur indépendant. Il confirme la grille de chaque tableau et
   sert de secours si PyMuPDF n'en trouve pas.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import pymupdf

journal = logging.getLogger(__name__)


@dataclass
class TableauExtrait:
    page: int
    bbox: tuple[float, float, float, float]
    entete: list[str]
    lignes: list[list[str]]                 # lignes de données, sans l'en-tête
    numero: str = ""                        # « 5.1 » si la légende est « Tableau 5.1 »
    legende: str = ""
    source: str = "pymupdf"                 # pymupdf | pdfplumber | ocr
    accord_pdfplumber: bool | None = None   # None : contrôle non effectué
    cesures_reparees: int = 0

    @property
    def nb_colonnes(self) -> int:
        return len(self.entete)


# ---------------------------------------------------------------- texte d'une cellule

_FIN_DE_MOT = re.compile(r"[.,;:!?)»]$")


def _lignes_cellule(page: pymupdf.Page, rect: pymupdf.Rect) -> list[dict]:
    """Lignes de texte d'une cellule, avec leurs abscisses et la largeur moyenne d'un caractère."""
    lignes = []
    donnees = page.get_text("dict", clip=rect)
    for bloc in donnees.get("blocks", []):
        if bloc.get("type") != 0:
            continue
        for ligne in bloc["lines"]:
            texte = "".join(s["text"] for s in ligne["spans"]).strip()
            if not texte:
                continue
            x0, y0, x1, y1 = ligne["bbox"]
            lignes.append({"texte": texte, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                           "car": (x1 - x0) / max(len(texte), 1)})
    lignes.sort(key=lambda l: (round(l["y0"], 1), l["x0"]))
    # Deux fragments sur la même ligne de base : un seul segment
    fusion: list[dict] = []
    for l in lignes:
        if fusion and abs(l["y0"] - fusion[-1]["y0"]) < 2.5:
            p = fusion[-1]
            p["texte"] += " " + l["texte"]
            p["x1"] = max(p["x1"], l["x1"])
        else:
            fusion.append(dict(l))
    return fusion


def texte_cellule(page: pymupdf.Page, bbox) -> tuple[str, int]:
    """Texte d'une cellule sur une seule ligne. Renvoie (texte, nombre de césures réparées)."""
    if bbox is None:
        return "", 0
    rect = pymupdf.Rect(bbox)
    lignes = _lignes_cellule(page, rect)
    if not lignes:
        return "", 0
    marge = max(0.0, min(l["x0"] for l in lignes) - rect.x0)   # marge intérieure observée à gauche
    droite = rect.x1 - marge
    texte, cesures = lignes[0]["texte"], 0
    for precedente, suivante in zip(lignes, lignes[1:]):
        reste = droite - precedente["x1"]
        fragment_seul = " " not in precedente["texte"]
        coupee = (
            fragment_seul
            and reste < suivante["car"] + 0.6               # plus de place pour un caractère de plus
            and not _FIN_DE_MOT.search(precedente["texte"])
            and not suivante["texte"][:1].isupper()
        )
        if coupee:
            texte += suivante["texte"]
            cesures += 1
        else:
            texte += " " + suivante["texte"]
    return re.sub(r"\s+", " ", texte).strip(), cesures


# ---------------------------------------------------------------- PyMuPDF

def _trouver(page: pymupdf.Page):
    """Appel protégé de find_tables : selon la version et le poste, il peut échouer ou renvoyer None."""
    for options in ({"use_layout": False}, {}):
        try:
            resultat = page.find_tables(**options)
        except TypeError:
            continue                      # version de PyMuPDF sans le paramètre use_layout
        except Exception as e:            # noqa: BLE001
            journal.warning("find_tables a échoué (page %s) : %s", page.number + 1, e)
            return []
        if resultat is not None:
            return list(resultat.tables)
    return []


def extraire_tableaux(page: pymupdf.Page) -> list[TableauExtrait]:
    """Tableaux d'une page avec PyMuPDF, cellules relues une à une pour réparer les césures."""
    sortie = []
    for table in _trouver(page):
        if table.row_count * table.col_count < 2:
            continue                      # encadré d'une seule cellule : ce n'est pas un tableau
        grille, cesures = [], 0
        try:
            for rangee in table.rows:
                cellules = []
                for bbox in rangee.cells:
                    texte, n = texte_cellule(page, bbox)
                    cesures += n
                    cellules.append(texte)
                grille.append(cellules)
        except Exception as e:            # noqa: BLE001  secours : texte brut de PyMuPDF
            journal.warning("lecture cellule par cellule impossible (page %s) : %s", page.number + 1, e)
            grille = [[re.sub(r"\s+", " ", c or "").strip() for c in r] for r in table.extract()]
            cesures = 0
        grille = [r for r in grille if any(c for c in r)]
        if len(grille) < 2:
            continue
        entete, lignes = grille[0], grille[1:]
        en_tete_externe = bool(getattr(table.header, "external", False)) if table.header is not None else False
        if en_tete_externe and table.header is not None:
            entete, lignes = [re.sub(r"\s+", " ", n or "").strip() for n in table.header.names], grille
        sortie.append(TableauExtrait(page=page.number + 1, bbox=tuple(table.bbox), entete=entete, lignes=lignes,
                                     source="pymupdf", cesures_reparees=cesures))
    return sortie


# ---------------------------------------------------------------- contrôle croisé pdfplumber

def _norm(texte: str | None) -> str:
    return re.sub(r"\s+", "", texte or "").lower()


def _recouvrement(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def controle_croise(page_plumber, tableaux: list[TableauExtrait], numero_page: int) -> list[TableauExtrait]:
    """Compare les tableaux PyMuPDF à ceux de pdfplumber sur la même page.

    - même grille et mêmes textes (espaces ignorés) : accord_pdfplumber = True ;
    - tableau vu par pdfplumber seul : ajouté avec source = « pdfplumber ».
    """
    try:
        trouves = page_plumber.find_tables()
    except Exception as e:                # noqa: BLE001
        journal.warning("pdfplumber a échoué (page %s) : %s", numero_page, e)
        return tableaux
    candidats = []
    for t in trouves:
        lignes = t.extract()
        if lignes and len(lignes) * len(lignes[0]) >= 2:
            candidats.append((tuple(t.bbox), lignes))
    restants = list(candidats)
    for tab in tableaux:
        meilleur = max(restants, key=lambda c: _recouvrement(tab.bbox, c[0]), default=None)
        if meilleur is None or _recouvrement(tab.bbox, meilleur[0]) < 0.5:
            tab.accord_pdfplumber = False
            continue
        restants.remove(meilleur)
        notre = [_norm(c) for r in [tab.entete, *tab.lignes] for c in r]
        leur = [_norm(c) for r in meilleur[1] for c in r]
        tab.accord_pdfplumber = notre == leur
        if not tab.accord_pdfplumber:
            journal.info("page %s : PyMuPDF et pdfplumber diffèrent sur un tableau", numero_page)
    for bbox, lignes in restants:
        if len(lignes) < 2 or len(lignes[0]) < 2:
            continue                      # encadré d'une cellule ou d'une colonne
        propre = [[re.sub(r"\s+", " ", c or "").strip() for c in r] for r in lignes]
        tableaux.append(TableauExtrait(page=numero_page, bbox=bbox, entete=propre[0], lignes=propre[1:],
                                       source="pdfplumber", accord_pdfplumber=None))
        journal.info("page %s : tableau vu par pdfplumber seul, ajouté", numero_page)
    return tableaux


# ---------------------------------------------------------------- mise en texte

def _echapper(cellule: str) -> str:
    return cellule.replace("|", "\\|").replace("\n", " ")


def vers_markdown(entete: list[str], lignes: list[list[str]]) -> str:
    """Tableau Markdown, forme conservée pour l'affichage et pour le modèle vision-langage."""
    n = len(entete)
    sortie = ["| " + " | ".join(_echapper(c) for c in entete) + " |", "|" + "---|" * n]
    for r in lignes:
        r = (r + [""] * n)[:n]
        sortie.append("| " + " | ".join(_echapper(c) for c in r) + " |")
    return "\n".join(sortie)


def lineariser(entete: list[str], lignes: list[list[str]]) -> list[str]:
    """Une phrase par ligne du tableau, chaque valeur précédée du nom de sa colonne.

    C'est cette forme qui est vectorisée : une ligne isolée reste compréhensible (« Code : P0420 ; Intitulé : … »).
    Tableau à deux colonnes : « libellé : valeur ».
    """
    n = len(entete)
    phrases = []
    for r in lignes:
        r = (r + [""] * n)[:n]
        if n == 2:
            phrases.append(f"{r[0]} : {r[1]}".strip())
        else:
            phrases.append(" ; ".join(f"{h} : {c}" for h, c in zip(entete, r) if c))
    return phrases


def grouper_lignes(phrases: list[str], taille_cible: int) -> list[tuple[int, int]]:
    """Découpe un tableau long en groupes de lignes consécutives : [(début, fin)], indices inclus, base 0."""
    groupes, debut, longueur = [], 0, 0
    for i, p in enumerate(phrases):
        if i > debut and longueur + len(p) > taille_cible:
            groupes.append((debut, i - 1))
            debut, longueur = i, 0
        longueur += len(p) + 1
    if phrases:
        groupes.append((debut, len(phrases) - 1))
    return groupes
