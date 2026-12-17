"""Text sources for the device-certificate fingerprint deny-list."""

from pathlib import Path
from typing import Protocol


class DenyListLoadError(RuntimeError):
    """The configured deny-list could not be read."""


class TextSource(Protocol):
    def load(self) -> str: ...


class FileTextSource:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except OSError as error:
            raise DenyListLoadError("device deny-list file could not be read") from error


class SsmTextSource:
    def __init__(self, name: str = "/medweave/serving/deny-list", region: str | None = None) -> None:
        self.name = name
        self.region = region

    def load(self) -> str:
        try:
            import boto3

            response = boto3.client("ssm", region_name=self.region).get_parameter(Name=self.name, WithDecryption=True)
            return response["Parameter"]["Value"]
        except Exception as error:
            raise DenyListLoadError("device deny-list parameter could not be read") from error
