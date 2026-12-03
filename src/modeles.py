"""Structures de données partagées : document de l'inventaire et élément recherchable."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

# Espace de noms fixe : le même élément reçoit toujours le même identifiant de point Qdrant (réindexation idempotente).
ESPACE_UUID = uuid.UUID("3b7f6c1e-52a4-4d0b-9c3a-0f6d2b1a7e11")

TYPES_ELEMENT = ("passage", "tableau", "figure", "photo")


@dataclass
class DocumentInventaire:
    """Une ligne de corpus/inventaire.csv. Toutes les métadonnées des éléments en proviennent."""

    document_id: str
    fichier: str
    titre: str
    famille_equipement: str
    equipement_id: list[str]
    type_document: str
    version: str
    nb_pages: int
    langue: str
    format: str                  # pdf_texte, pdf_scanne ou image
    elements_visuels: str
    provenance: str
    licence: str
    groupes_acces: list[str]
    usage_test: str
    remarques: str = ""

    @property
    def carburant(self) -> str:
        """essence, diesel ou mixte, déduit des identifiants d'équipement (schéma de métadonnées du livrable 1)."""
        ess = any("ESS" in e for e in self.equipement_id)
        dsl = any("DSL" in e for e in self.equipement_id)
        if ess and not dsl:
            return "essence"
        if dsl and not ess:
            return "diesel"
        return "mixte"


@dataclass
class Element:
    """Élément recherchable : passage de texte, tableau, figure (ou schéma) ou photo."""

    document_id: str
    version: str
    page: int
    element_id: str               # ex. passage_p3_1, tableau_5_1, fig_4_1, photo
    element_type: str             # passage | tableau | figure | photo
    texte: str = ""               # contenu affichable (extrait, tableau Markdown, légende)
    texte_index: str = ""         # texte réellement vectorisé (avec en-tête de contexte)
    section: str = ""
    legende: str = ""
    source_ocr: bool = False
    extraction: str = "pymupdf"   # outil qui a produit le contenu
    bbox: tuple[float, float, float, float] | None = None
    cle_image: str = ""           # image de la figure ou de la photo conservée (dépôt de fichiers)
    cle_miniature: str = ""
    cle_page: str = ""            # image de la page d'origine
    donnees: dict[str, Any] = field(default_factory=dict)   # ex. lignes structurées d'un tableau
    # Métadonnées reprises de l'inventaire
    titre_document: str = ""
    famille_equipement: str = ""
    equipement_id: list[str] = field(default_factory=list)
    type_document: str = ""
    carburant: str = ""
    licence: str = ""
    langue: str = ""
    usage_test: str = ""
    groupes_acces: list[str] = field(default_factory=list)

    @property
    def uid(self) -> str:
        return f"{self.document_id}#{self.element_id}"

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(ESPACE_UUID, self.uid))

    def appliquer_inventaire(self, doc: DocumentInventaire) -> "Element":
        self.version = doc.version
        self.titre_document = doc.titre
        self.famille_equipement = doc.famille_equipement
        self.equipement_id = list(doc.equipement_id)
        self.type_document = doc.type_document
        self.carburant = doc.carburant
        self.licence = doc.licence
        self.langue = doc.langue
        self.usage_test = doc.usage_test
        self.groupes_acces = list(doc.groupes_acces)
        return self

    def charge_utile(self, longueur_extrait: int = 700) -> dict[str, Any]:
        """Charge utile Qdrant : métadonnées de filtrage et de citation, plus un extrait pour l'affichage."""
        extrait = self.texte if len(self.texte) <= longueur_extrait else self.texte[:longueur_extrait].rstrip() + " […]"
        return {
            "uid": self.uid,
            "document_id": self.document_id,
            "version": self.version,
            "page": self.page,
            "element_id": self.element_id,
            "element_type": self.element_type,
            "equipement_id": self.equipement_id,
            "famille_equipement": self.famille_equipement,
            "groupes_acces": self.groupes_acces,
            "type_document": self.type_document,
            "carburant": self.carburant,
            "licence": self.licence,
            "langue": self.langue,
            "usage_test": self.usage_test,
            "source_ocr": self.source_ocr,
            "titre_document": self.titre_document,
            "section": self.section,
            "legende": self.legende,
            "extrait": extrait,
            "cle_image": self.cle_image,
            "cle_miniature": self.cle_miniature,
            "cle_page": self.cle_page,
        }
