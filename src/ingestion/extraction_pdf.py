"""Extraction du contenu d'un PDF avec PyMuPDF : texte structuré, tableaux, figures et image de chaque page.

Le texte est rendu sous forme de blocs typés (titre, paragraphe, élément de liste, avertissement), dans l'ordre de
lecture, débarrassés des en-têtes et pieds de page. Les lignes situées dans un tableau ou dans une figure en sont
retirées : elles appartiennent à l'élément « tableau » ou « figure » correspondant.

Deux natures de figures :
- image incrustée (ex. la planche des voyants d'un manuel) : on conserve les pixels d'origine ;
- dessin vectoriel (ex. un schéma par blocs) : `page.get_images()` ne voit rien, on repère donc le groupe de
  tracés avec `page.cluster_drawings()` et on en fait le rendu en image.
"""
from __future__ import annotations

import logging
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from src.ingestion.tableaux import TableauExtrait, controle_croise, extraire_tableaux

journal = logging.getLogger(__name__)

RE_LEGENDE_FIG = re.compile(r"^\s*fig(?:ure)?\.?\s*([0-9]+(?:\.[0-9]+)*)\s*[:\-–—.]?\s*(.*)$", re.I)
RE_LEGENDE_TAB = re.compile(r"^\s*(?:tableau|table)\s+([0-9]+(?:\.[0-9]+)*)\s*[:\-–—.]?\s*(.*)$", re.I)
RE_MARQUE = re.compile(r"[•▪◦·\-–]|\d{1,2}[.)]?")                 # marque de liste isolée
RE_PUCE = re.compile(r"^([•▪◦]|\d{1,2}[.)])\s+(.*)$", re.S)          # marque écrite dans la ligne elle-même


@dataclass
class Ligne:
    texte: str
    bbox: tuple[float, float, float, float]
    taille: float
    gras: bool
    italique: bool
    marque: str = ""            # marque de liste (« 3 », « • ») trouvée devant la ligne


@dataclass
class Bloc:
    """Unité de texte : titre1, titre2, paragraphe, item (liste) ou avertissement (encadré)."""
    type: str
    texte: str
    page: int
    bbox: tuple[float, float, float, float]


@dataclass
class FigureExtraite:
    page: int
    bbox: tuple[float, float, float, float]
    png: bytes
    nature: str                 # « image » (incrustée) ou « vectoriel »
    numero: str = ""            # « 4.1 » si la légende est « Fig 4.1 : … »
    legende: str = ""
    texte_interne: str = ""     # libellés écrits dans le schéma


@dataclass
class PageExtraite:
    numero: int
    largeur: float
    hauteur: float
    png: bytes
    scannee: bool = False
    image_scan: bytes = b""     # pixels d'origine de la page scannée, pour l'OCR
    blocs: list[Bloc] = field(default_factory=list)
    tableaux: list[TableauExtrait] = field(default_factory=list)
    figures: list[FigureExtraite] = field(default_factory=list)


@dataclass
class DocumentExtrait:
    pages: list[PageExtraite]
    taille_corps: float = 0.0


# ---------------------------------------------------------------- lignes de texte

def _lignes_page(page: pymupdf.Page) -> list[Ligne]:
    lignes = []
    for bloc in page.get_text("dict").get("blocks", []):
        if bloc.get("type") != 0:
            continue
        for l in bloc["lines"]:
            morceaux = [s for s in l["spans"] if s["text"].strip()]
            if not morceaux:
                continue
            texte = "".join(s["text"] for s in l["spans"]).strip()
            total = sum(len(s["text"]) for s in morceaux)
            gras = sum(len(s["text"]) for s in morceaux if (s["flags"] & 16) or "bold" in s["font"].lower()) / total
            ital = sum(len(s["text"]) for s in morceaux if (s["flags"] & 2) or "italic" in s["font"].lower()
                       or "oblique" in s["font"].lower()) / total
            taille = max(morceaux, key=lambda s: len(s["text"]))["size"]
            lignes.append(Ligne(texte, tuple(l["bbox"]), round(taille, 1), gras >= 0.7, ital >= 0.7))
    # Fragments posés sur la même ligne de base (numéro de liste + texte, par exemple) : une seule ligne.
    lignes.sort(key=lambda l: l.bbox[1])
    rangees: list[list[Ligne]] = []
    for l in lignes:
        if rangees:
            haut = min(x.bbox[1] for x in rangees[-1])
            bas = max(x.bbox[3] for x in rangees[-1])
            commun = min(bas, l.bbox[3]) - max(haut, l.bbox[1])
            if commun >= 0.5 * min(bas - haut, l.bbox[3] - l.bbox[1]):
                rangees[-1].append(l)
                continue
        rangees.append([l])
    fusion: list[Ligne] = []
    for rangee in rangees:
        rangee.sort(key=lambda l: l.bbox[0])
        courante = rangee[0]
        for l in rangee[1:]:
            bbox = (courante.bbox[0], min(courante.bbox[1], l.bbox[1]), l.bbox[2], max(courante.bbox[3], l.bbox[3]))
            if RE_MARQUE.fullmatch(courante.texte) and not courante.marque and l.bbox[0] - courante.bbox[2] >= 2.0:
                # « 3 » ou « • » isolé devant le texte : marque d'un élément de liste
                courante = Ligne(l.texte, bbox, l.taille, l.gras, l.italique, marque=courante.texte)
            else:
                courante = Ligne(courante.texte + " " + l.texte, bbox, max(courante.taille, l.taille),
                                 courante.gras and l.gras, courante.italique and l.italique, marque=courante.marque)
        fusion.append(courante)
    return fusion


def _dans(bbox, zone, marge: float = 2.0) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return zone[0] - marge <= cx <= zone[2] + marge and zone[1] - marge <= cy <= zone[3] + marge


def _part_couverte(a, b) -> float:
    """Part de la surface de a couverte par b."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    aire = (a[2] - a[0]) * (a[3] - a[1])
    if x1 <= x0 or y1 <= y0 or aire <= 0:
        return 0.0
    return (x1 - x0) * (y1 - y0) / aire


# ---------------------------------------------------------------- figures

def _zones_dessin(page: pymupdf.Page, tableaux: list[TableauExtrait]) -> tuple[list[tuple], list[tuple]]:
    """Sépare les groupes de tracés vectoriels en figures et en encadrés (boîtes d'avertissement)."""
    try:
        groupes = [tuple(r) for r in page.cluster_drawings()]
    except Exception as e:                # noqa: BLE001
        journal.warning("cluster_drawings a échoué (page %s) : %s", page.number + 1, e)
        return [], []
    dessins = page.get_drawings()
    figures, encadres = [], []
    for g in groupes:
        if any(_part_couverte(g, t.bbox) > 0.5 for t in tableaux):
            continue                      # traits d'un tableau
        aire = (g[2] - g[0]) * (g[3] - g[1])
        formes = 0
        for d in dessins:
            r = d["rect"]
            if r.width > 8 and r.height > 8 and _part_couverte(tuple(r), g) > 0.9 and r.get_area() < 0.5 * aire:
                formes += 1               # une vraie forme (bloc d'un schéma), pas un simple trait ni le cadre
        if formes >= 2 and (g[3] - g[1]) >= 25 and (g[2] - g[0]) >= 60:
            figures.append(g)
        else:
            encadres.append(g)
    return figures, encadres


def _images_incrustees(page: pymupdf.Page) -> list[tuple[tuple, int]]:
    sortie = []
    for info in page.get_image_info(xrefs=True):
        b = tuple(info["bbox"])
        if (b[2] - b[0]) >= 40 and (b[3] - b[1]) >= 30:
            sortie.append((b, info.get("xref", 0)))
    return sortie


def _png_image(doc: pymupdf.Document, xref: int) -> bytes:
    pix = pymupdf.Pixmap(doc, xref)
    if pix.colorspace is not None and pix.colorspace.n > 3 or pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return pix.tobytes("png")


# ---------------------------------------------------------------- blocs de texte

def _blocs(lignes: list[Ligne], encadres: list[tuple], corps: float, numero_page: int) -> list[Bloc]:
    blocs: list[Bloc] = []
    courant: dict | None = None

    def clore():
        nonlocal courant
        if courant:
            blocs.append(Bloc(courant["type"], re.sub(r"\s+", " ", courant["texte"]).strip(), numero_page,
                              tuple(courant["bbox"])))
        courant = None

    for l in lignes:
        if any(_dans(l.bbox, e) for e in encadres):
            genre = "avertissement"
        elif l.gras and l.taille >= corps + 2.5:
            genre = "titre1"
        elif l.gras and l.taille >= corps + 0.6:
            genre = "titre2"
        else:
            genre = "paragraphe"
        texte, marque = l.texte, l.marque
        if genre == "paragraphe" and not marque:
            puce = RE_PUCE.match(texte)
            if puce:
                marque, texte = puce.group(1), puce.group(2)
        if genre == "paragraphe" and marque:
            genre = "item"
            texte = (f"{marque.rstrip('.)')}. " if marque[0].isdigit() else "- ") + texte

        suite = False
        if courant and courant["type"] == "item" and genre == "paragraphe" and not marque:
            # ligne suivante d'un élément de liste : en retrait par rapport à la marque
            suite = l.bbox[1] - courant["y"] <= 1.6 * l.taille and l.bbox[0] > courant["x"] + 3
        elif courant and courant["type"] == genre and not marque:
            ecart = l.bbox[1] - courant["y"]
            if genre == "item":
                suite = False
            elif genre in ("titre1", "titre2"):
                suite = ecart <= 1.6 * l.taille and abs(l.taille - courant["taille"]) < 0.2
            else:
                suite = ecart <= 1.55 * l.taille and abs(l.bbox[0] - courant["x"]) <= 3
        if suite:
            courant["texte"] += " " + texte
            courant["y"] = l.bbox[1]
            b = courant["bbox"]
            courant["bbox"] = [min(b[0], l.bbox[0]), min(b[1], l.bbox[1]), max(b[2], l.bbox[2]), max(b[3], l.bbox[3])]
        else:
            clore()
            courant = {"type": genre, "texte": texte, "y": l.bbox[1], "x": l.bbox[0], "taille": l.taille,
                       "bbox": list(l.bbox)}
    clore()
    return blocs


# ---------------------------------------------------------------- document

def extraire_pdf(chemin: Path, page_dpi: int = 110, figure_dpi: int = 200, croiser: bool = True) -> DocumentExtrait:
    """Extrait un PDF. Une page sans texte couverte par une image est marquée « scannée » : l'OCR s'en charge."""
    doc = pymupdf.open(chemin)
    plumber = None
    if croiser:
        try:
            import pdfplumber

            plumber = pdfplumber.open(chemin)
        except Exception as e:            # noqa: BLE001
            journal.warning("pdfplumber indisponible pour %s : %s", Path(chemin).name, e)

    pages: list[PageExtraite] = []
    en_attente = []            # (page extraite, lignes du flux, encadrés) : les blocs sont construits à la fin
    for page in doc:
        numero = page.number + 1
        h = page.rect.height
        # En-tête et pied de page courants : dans les marges haute et basse.
        lignes = [l for l in _lignes_page(page) if not (l.bbox[3] < 0.055 * h or l.bbox[1] > 0.945 * h)]
        png = page.get_pixmap(dpi=page_dpi).tobytes("png")
        images = _images_incrustees(page)
        aire_page = page.rect.get_area()
        plein = [im for im in images if (im[0][2] - im[0][0]) * (im[0][3] - im[0][1]) >= 0.8 * aire_page]
        if plein and not lignes:
            pages.append(PageExtraite(numero, page.rect.width, page.rect.height, png, scannee=True,
                                      image_scan=_png_image(doc, plein[0][1]) if plein[0][1] else png))
            continue

        legendes_fig = [(l, RE_LEGENDE_FIG.match(l.texte)) for l in lignes
                        if RE_LEGENDE_FIG.match(l.texte) and (l.italique or len(l.texte) <= 120)]

        tableaux = extraire_tableaux(page)
        if plumber is not None:
            tableaux = controle_croise(plumber.pages[page.number], tableaux, numero)
        # Faux tableaux : un schéma par blocs ressemble à une grille. On l'écarte s'il est presque vide
        # ou si une légende de figure se trouve juste dessous.
        vrais = []
        for t in tableaux:
            cellules = [c for r in [t.entete, *t.lignes] for c in r]
            remplissage = sum(1 for c in cellules if c) / max(len(cellules), 1)
            sous_figure = any(0 <= l.bbox[1] - t.bbox[3] <= 45 or _dans(l.bbox, t.bbox) for l, _ in legendes_fig)
            if remplissage < 0.5 or sous_figure:
                journal.info("page %s : grille écartée (remplissage %.0f %%, légende de figure : %s)", numero,
                             100 * remplissage, sous_figure)
            else:
                vrais.append(t)
        tableaux = sorted(vrais, key=lambda t: t.bbox[1])
        zones_fig, encadres = _zones_dessin(page, tableaux)

        # Légendes : « Fig 4.1 : … » sous une figure, « Tableau 5.1 » sous un tableau.
        lignes_legende_fig = {id(l) for l, _ in legendes_fig}
        legendes_tab, flux = [], []
        for l in lignes:
            if id(l) in lignes_legende_fig or any(_dans(l.bbox, t.bbox) for t in tableaux):
                continue
            mt = RE_LEGENDE_TAB.match(l.texte)
            if mt and (l.italique or len(l.texte) <= 40):
                legendes_tab.append((l, mt))
            else:
                flux.append(l)

        for l, m in legendes_tab:
            dessus = [t for t in tableaux if t.bbox[3] <= l.bbox[1] + 6 and l.bbox[1] - t.bbox[3] <= 45 and not t.numero]
            if dessus:
                t = max(dessus, key=lambda t: t.bbox[3])
                t.numero, t.legende = m.group(1), l.texte
            else:
                flux.append(l)

        candidats = [(z, "vectoriel", 0) for z in zones_fig] + [(b, "image", x) for b, x in images]
        figures, pris = [], set()

        def rien_entre(zone, legende) -> bool:
            """Aucune ligne de texte (hors figure) entre le bas de la figure et la légende."""
            return not any(zone[3] + 2 < x.bbox[1] < legende.bbox[1] - 2 and not _dans(x.bbox, zone, 3.0)
                           for x in flux)

        for l, m in legendes_fig:
            dessus = [(i, c) for i, c in enumerate(candidats)
                      if i not in pris and c[0][3] <= l.bbox[1] + 6
                      and (l.bbox[1] - c[0][3] <= 45 or rien_entre(c[0], l))]
            if not dessus:
                flux.append(l)
                continue
            i, (zone, nature, xref) = max(dessus, key=lambda ic: ic[1][0][3])
            pris.add(i)
            figures.append((zone, nature, xref, m.group(1), l.texte))
        for i, (zone, nature, xref) in enumerate(candidats):
            if i not in pris:
                figures.append((zone, nature, xref, "", ""))        # figure sans légende

        extraites = []
        for zone, nature, xref, numero_fig, legende in sorted(figures, key=lambda f: f[0][1]):
            flux = [l for l in flux if not _dans(l.bbox, zone, 3.0)]
            if nature == "image" and xref:
                image = _png_image(doc, xref)
            else:
                cadre = pymupdf.Rect(zone) + (-6, -6, 6, 6)
                image = page.get_pixmap(clip=cadre & page.rect, dpi=figure_dpi).tobytes("png")
            extraites.append(FigureExtraite(numero, tuple(zone), image, nature, numero_fig, legende,
                                            _libelles_figure(page, zone) if nature == "vectoriel" else ""))

        flux.sort(key=lambda l: (round(l.bbox[1]), l.bbox[0]))
        extraite = PageExtraite(numero, page.rect.width, page.rect.height, png, tableaux=tableaux, figures=extraites)
        pages.append(extraite)
        en_attente.append((extraite, flux, encadres))
    if plumber is not None:
        plumber.close()
    doc.close()

    # Taille du corps de texte : la plus fréquente dans le flux (hors tableaux, figures, en-têtes).
    tailles = [l.taille for _, flux, _ in en_attente for l in flux for _ in range(max(1, len(l.texte) // 10))]
    corps = statistics.mode(tailles) if tailles else 10.0
    for extraite, flux, encadres in en_attente:
        extraite.blocs = _blocs(flux, encadres, corps, extraite.numero)
    return DocumentExtrait(pages, corps)


def _libelles_figure(page: pymupdf.Page, zone) -> str:
    """Libellés écrits dans un schéma, regroupés par bloc (« Fusible F14 60 A ») et non par ligne de base."""
    lignes = []
    for bloc in page.get_text("dict", clip=pymupdf.Rect(zone) + (-3, -3, 3, 3)).get("blocks", []):
        if bloc.get("type") != 0:
            continue
        for l in bloc["lines"]:
            texte = "".join(s["text"] for s in l["spans"]).strip()
            if texte:
                x0, y0, x1, y1 = l["bbox"]
                lignes.append({"texte": texte, "xc": (x0 + x1) / 2, "y0": y0, "y1": y1})
    lignes.sort(key=lambda l: (l["y0"], l["xc"]))
    groupes: list[dict] = []
    for l in lignes:
        for g in groupes:
            if abs(g["xc"] - l["xc"]) < 14 and 0 <= l["y0"] - g["y1"] < 6:
                g["texte"] += " " + l["texte"]
                g["y1"] = l["y1"]
                break
        else:
            groupes.append(dict(l))
    groupes.sort(key=lambda g: (round(g["y0"] / 12), g["xc"]))
    return " ; ".join(g["texte"] for g in groupes)
