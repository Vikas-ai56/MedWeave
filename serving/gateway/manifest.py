"""Serving-manifest sources for local operation and the future SSM-backed node deployment."""

from pathlib import Path
from typing import Protocol

from serving.contract import ServingManifest


class ManifestLoadError(RuntimeError):
    """A configured manifest source could not be read or validated."""


class ManifestSource(Protocol):
    def load(self) -> ServingManifest: ...


class FileSource:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> ServingManifest:
        try:
            return ServingManifest.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ManifestLoadError("serving manifest file could not be read or validated") from error


class SsmSource:
    def __init__(self, name: str = "/medweave/serving/manifest", region: str | None = None) -> None:
        self.name = name
        self.region = region

    def load(self) -> ServingManifest:
        try:
            import boto3

            response = boto3.client("ssm", region_name=self.region).get_parameter(Name=self.name, WithDecryption=True)
            return ServingManifest.model_validate_json(response["Parameter"]["Value"])
        except Exception as error:
            raise ManifestLoadError("serving manifest parameter could not be read or validated") from error
