"""Read and version serving manifests in AWS Systems Manager Parameter Store."""

from serving.contract import ServingManifest


class SsmReleaseError(RuntimeError):
    """An SSM manifest operation failed."""


class SsmManifestStore:
    def __init__(self, name: str = "/medweave/serving/manifest", region: str | None = None) -> None:
        self.name = name
        self.region = region

    def load(self, allow_missing: bool = False) -> ServingManifest:
        try:
            import boto3

            response = boto3.client("ssm", region_name=self.region).get_parameter(Name=self.name, WithDecryption=True)
            return ServingManifest.model_validate_json(response["Parameter"]["Value"])
        except Exception as error:
            if allow_missing and getattr(error, "response", {}).get("Error", {}).get("Code") == "ParameterNotFound":
                return ServingManifest(version=1, models=())
            raise SsmReleaseError("serving manifest could not be read from SSM") from error

    def save(self, manifest: ServingManifest) -> int:
        try:
            import boto3

            response = boto3.client("ssm", region_name=self.region).put_parameter(
                Name=self.name,
                Value=manifest.model_dump_json(),
                Type="String",
                Overwrite=True,
            )
            return int(response["Version"])
        except Exception as error:
            raise SsmReleaseError("serving manifest could not be written to SSM") from error

    def history(self) -> list[dict[str, str | int]]:
        try:
            import boto3

            client = boto3.client("ssm", region_name=self.region)
            response = client.get_parameter_history(Name=self.name, WithDecryption=False)
            versions = response["Parameters"]
            while "NextToken" in response:
                response = client.get_parameter_history(
                    Name=self.name, WithDecryption=False, NextToken=response["NextToken"]
                )
                versions.extend(response["Parameters"])
            return [
                {
                    "version": int(item["Version"]),
                    "last_modified": item["LastModifiedDate"].isoformat(),
                    "modified_by": str(item.get("LastModifiedUser", "")),
                }
                for item in versions
            ]
        except Exception as error:
            raise SsmReleaseError("serving manifest history could not be read from SSM") from error
