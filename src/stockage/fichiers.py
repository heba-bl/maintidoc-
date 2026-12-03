"""Dépôt de fichiers : originaux, images des pages, figures et miniatures.

- MinIO (outil du cahier des charges) quand MINIO_ENDPOINT est défini : accès par l'API S3 avec boto3.
- Dossier local `data/objets/` sinon (tests, développement sans Docker).

Clés utilisées : originaux/<fichier>, pages/<document_id>/p<n>.png, figures/<document_id>/<element_id>.png,
miniatures/<document_id>/<element_id>.jpg.
"""
from __future__ import annotations

from pathlib import Path

from src import config


class DepotLocal:
    def __init__(self, racine: Path | None = None):
        self.racine = Path(racine or config.DOSSIER_DONNEES / "objets")
        self.racine.mkdir(parents=True, exist_ok=True)

    def _chemin(self, cle: str) -> Path:
        chemin = (self.racine / cle).resolve()
        if self.racine.resolve() not in chemin.parents:
            raise ValueError(f"clé hors du dépôt : {cle}")
        return chemin

    def ecrire(self, cle: str, donnees: bytes, type_mime: str = "application/octet-stream") -> str:
        chemin = self._chemin(cle)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_bytes(donnees)
        return cle

    def lire(self, cle: str) -> bytes:
        return self._chemin(cle).read_bytes()

    def existe(self, cle: str) -> bool:
        return self._chemin(cle).is_file()

    def description(self) -> str:
        return f"dossier local {self.racine}"


class DepotMinio:
    """MinIO par son API S3. boto3 est en Python pur, donc installable partout."""

    def __init__(self):
        import boto3
        from botocore.config import Config

        point = config.env("MINIO_ENDPOINT")
        if not point.startswith("http"):
            point = "http://" + point
        self.seau = config.env("MINIO_BUCKET", "maintidoc")
        self.client = boto3.client(
            "s3", endpoint_url=point, aws_access_key_id=config.env("MINIO_ROOT_USER"),
            aws_secret_access_key=config.env("MINIO_ROOT_PASSWORD"), region_name="us-east-1",
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        noms = [b["Name"] for b in self.client.list_buckets().get("Buckets", [])]
        if self.seau not in noms:
            self.client.create_bucket(Bucket=self.seau)

    def ecrire(self, cle: str, donnees: bytes, type_mime: str = "application/octet-stream") -> str:
        self.client.put_object(Bucket=self.seau, Key=cle, Body=donnees, ContentType=type_mime)
        return cle

    def lire(self, cle: str) -> bytes:
        return self.client.get_object(Bucket=self.seau, Key=cle)["Body"].read()

    def existe(self, cle: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.seau, Key=cle)
            return True
        except ClientError:
            return False

    def description(self) -> str:
        return f"MinIO, seau {self.seau}"


def ouvrir_depot():
    return DepotMinio() if config.minio_actif() else DepotLocal()
