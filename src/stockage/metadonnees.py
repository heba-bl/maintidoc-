"""Base de métadonnées (PostgreSQL, ou SQLite local sans Docker) : documents, éléments, journal des accès.

Qdrant porte les métadonnées utiles au filtrage ; cette base est le registre complet et interrogeable en SQL
(un élément = une ligne, avec sa page, ses clés de fichiers et son texte). Le journal des accès ne garde que des
métadonnées techniques (qui, quoi, autorisé ou non), jamais le contenu d'une question ou d'un document.

Pilote PostgreSQL : pg8000 (Python pur), via SQLAlchemy.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, Integer, MetaData, String, Table, Text, create_engine, delete,
                        insert, select)

from src import config
from src.modeles import DocumentInventaire, Element

meta = MetaData()

documents = Table(
    "documents", meta,
    Column("document_id", String(80), primary_key=True),
    Column("fichier", String(200), nullable=False),
    Column("titre", Text, nullable=False),
    Column("famille_equipement", String(40)),
    Column("equipement_id", JSON),
    Column("type_document", String(40)),
    Column("version", String(60)),
    Column("nb_pages", Integer),
    Column("langue", String(4)),
    Column("format", String(20)),
    Column("licence", Text),
    Column("groupes_acces", JSON, nullable=False),
    Column("usage_test", String(20)),
)

elements = Table(
    "elements", meta,
    Column("uid", String(160), primary_key=True),
    Column("point_id", String(40), nullable=False),
    Column("document_id", String(80), nullable=False, index=True),
    Column("version", String(60)),
    Column("page", Integer, nullable=False),
    Column("element_id", String(80), nullable=False),
    Column("element_type", String(20), nullable=False),
    Column("section", Text),
    Column("legende", Text),
    Column("texte", Text),
    Column("source_ocr", Boolean),
    Column("extraction", String(20)),
    Column("cle_image", String(250)),
    Column("cle_miniature", String(250)),
    Column("cle_page", String(250)),
    Column("groupes_acces", JSON, nullable=False),
    Column("donnees", JSON),
)

journal_acces = Table(
    "journal_acces", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("horodatage", DateTime(timezone=True), nullable=False),
    Column("utilisateur", String(60)),
    Column("action", String(30)),          # recherche | ouverture_page | ouverture_image
    Column("cible", String(200)),          # identifiant d'élément ou de page, jamais le texte de la question
    Column("autorise", Boolean),
    Column("detail", String(200)),
)


class BaseMetadonnees:
    def __init__(self, url: str | None = None):
        self.url = url or config.base_url()
        self.moteur = create_engine(self.url, future=True)
        meta.create_all(self.moteur)

    @property
    def description(self) -> str:
        return "PostgreSQL" if self.url.startswith("postgresql") else "SQLite local"

    def remplacer(self, docs: list[DocumentInventaire], els: list[Element]) -> None:
        with self.moteur.begin() as cx:
            cx.execute(delete(elements))
            cx.execute(delete(documents))
            cx.execute(insert(documents), [{
                "document_id": d.document_id, "fichier": d.fichier, "titre": d.titre,
                "famille_equipement": d.famille_equipement, "equipement_id": d.equipement_id,
                "type_document": d.type_document, "version": d.version, "nb_pages": d.nb_pages, "langue": d.langue,
                "format": d.format, "licence": d.licence, "groupes_acces": d.groupes_acces, "usage_test": d.usage_test,
            } for d in docs])
            if els:
                cx.execute(insert(elements), [{
                    "uid": e.uid, "point_id": e.point_id, "document_id": e.document_id, "version": e.version,
                    "page": e.page, "element_id": e.element_id, "element_type": e.element_type, "section": e.section,
                    "legende": e.legende, "texte": e.texte, "source_ocr": e.source_ocr, "extraction": e.extraction,
                    "cle_image": e.cle_image, "cle_miniature": e.cle_miniature, "cle_page": e.cle_page,
                    "groupes_acces": e.groupes_acces, "donnees": json.loads(json.dumps(e.donnees, default=str)),
                } for e in els])

    def document(self, document_id: str) -> dict | None:
        with self.moteur.connect() as cx:
            r = cx.execute(select(documents).where(documents.c.document_id == document_id)).mappings().first()
            return dict(r) if r else None

    def element(self, uid: str) -> dict | None:
        with self.moteur.connect() as cx:
            r = cx.execute(select(elements).where(elements.c.uid == uid)).mappings().first()
            return dict(r) if r else None

    def tracer(self, utilisateur: str, action: str, cible: str, autorise: bool, detail: str = "") -> None:
        with self.moteur.begin() as cx:
            cx.execute(insert(journal_acces).values(horodatage=datetime.now(timezone.utc), utilisateur=utilisateur,
                                                    action=action, cible=cible[:200], autorise=autorise, detail=detail[:200]))
