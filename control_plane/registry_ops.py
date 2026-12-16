"""Model registry, checkpoint-to-ONNX release pipeline, SSM manifest handover, PKI & deny-list management."""

from __future__ import annotations

import concurrent.futures
import os
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import NameOID

from control_plane.aws_ops import boto_session, run_ssm_shell
from control_plane.config import (
    CLIENT_PKI_DIR,
    HOSPITALS,
    IN_VPC,
    INFERENCE_REGIONS,
    NODES_BY_SITE,
    OPT_ROOT,
    RELEASE_CACHE_DIR,
    REPO_ROOT,
)
from control_plane.events import BUS
from serving.artifacts import read_release
from serving.artifacts.regional import RegionalArtifactStore
from serving.contract import Criticality, FileFormat, ServedRelease, ServingManifest
from serving.pki.authority import PkiError, issue_device
from serving.release.assemble import assemble
from serving.release.transitions import expire as expire_manifest
from serving.release.transitions import publish as publish_manifest
from serving.release.transitions import withdraw as withdraw_manifest
from serving.release.verify import verify_worker

MANIFEST_PARAMETER = "/medweave/serving/manifest"
DENY_LIST_PARAMETER = "/medweave/serving/deny-list"
_PROMOTE_LOCK = threading.Lock()


def _layout_path() -> Path:
    for cand in (
        OPT_ROOT / "regional-artifacts.json",
        REPO_ROOT / "regional-artifacts.json",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Missing regional-artifacts.json")


def _pathmnist_data_path() -> Path:
    for cand in (
        OPT_ROOT / "site" / "data" / "pathmnist" / "pathmnist.npz",
        REPO_ROOT / "data" / "pathmnist" / "pathmnist.npz",
        REPO_ROOT.parent / "MedWeave" / "data" / "pathmnist" / "pathmnist.npz",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Missing pathmnist.npz dataset for plug calibration/parity check")


def _load_manifest_ssm(session: Any, region: str, *, allow_missing: bool = True) -> ServingManifest:
    ssm = session.client("ssm", region_name=region)
    try:
        resp = ssm.get_parameter(Name=MANIFEST_PARAMETER, WithDecryption=True)
        return ServingManifest.model_validate_json(resp["Parameter"]["Value"])
    except ClientError as exc:
        if allow_missing and exc.response.get("Error", {}).get("Code") == "ParameterNotFound":
            return ServingManifest(version=1, models=())
        raise


def _save_manifest_ssm(session: Any, region: str, manifest: ServingManifest) -> int:
    ssm = session.client("ssm", region_name=region)
    resp = ssm.put_parameter(
        Name=MANIFEST_PARAMETER,
        Value=manifest.model_dump_json(),
        Type="String",
        Overwrite=True,
    )
    return int(resp["Version"])


def _manifest_to_ui_dicts(manifest: ServingManifest) -> tuple[dict[str, Any], dict[str, Any]]:
    active: dict[str, Any] = {}
    previous: dict[str, Any] = {}
    for m in manifest.models:
        active[m.model_name] = {
            "release_id": m.latest.release_id,
            "criticality": m.criticality.value,
            "contract_id": m.latest.contract.inputs[0].name if m.latest.contract.inputs else "",
            "site_ids": list(m.latest.site_ids),
            "worker_url": str(m.latest.worker_url),
        }
        if m.previous is not None:
            previous[m.model_name] = {
                "release_id": m.previous.release_id,
                "until": m.previous_until.isoformat() if m.previous_until else "",
            }
    return active, previous


def discover_checkpoints() -> list[dict[str, Any]]:
    """Scan local and EC2 training state directories for promotable model checkpoints."""
    roots = [
        OPT_ROOT / "site" / "state",
        OPT_ROOT / "out",
        OPT_ROOT / "checkpoints",
        REPO_ROOT / ".medweave_local" / "checkpoints",
        REPO_ROOT.parent / "MedWeave" / "out",
    ]
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]:
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            stat = path.stat()
            found.append(
                {
                    "name": path.name,
                    "path": resolved,
                    "parent": str(path.parent),
                    "size_bytes": stat.st_size,
                    "mtime": stat.st_mtime,
                    "is_backbone": "backbone" in path.name.lower(),
                }
            )
    return found


def list_models_and_releases() -> dict[str, Any]:
    """Read live SSM manifest across all 4 regions, S3 shared release index, and local worker store."""
    session = boto_session()
    manifests_by_region: dict[str, Any] = {}
    errors: dict[str, str] = {}

    def load_region(region: str) -> tuple[str, dict[str, Any] | None, str | None]:
        ssm = session.client("ssm", region_name=region)
        try:
            manifest = _load_manifest_ssm(session, region, allow_missing=True)
            active, previous = _manifest_to_ui_dicts(manifest)
            hist_resp = ssm.get_parameter_history(Name=MANIFEST_PARAMETER, WithDecryption=False)
            hist = [
                {
                    "version": int(item["Version"]),
                    "modified": item["LastModifiedDate"].isoformat(),
                }
                for item in hist_resp.get("Parameters", [])[-8:]
            ]
            return region, {
                "version": manifest.version,
                "active": active,
                "previous": previous,
                "history": list(reversed(hist)),
            }, None
        except (ClientError, BotoCoreError, ValueError, RuntimeError) as exc:
            return region, None, str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for region, payload, err in pool.map(load_region, INFERENCE_REGIONS):
            if payload is not None:
                manifests_by_region[region] = payload
            if err:
                errors[region] = err

    primary = manifests_by_region.get("ap-south-1", {"active": {}, "previous": {}, "history": []})

    installed_local: list[str] = []
    if (OPT_ROOT / "releases").is_dir():
        installed_local = sorted(p.name for p in (OPT_ROOT / "releases").iterdir() if p.is_dir())

    s3_releases: list[dict[str, Any]] = []
    try:
        s3 = session.client("s3", region_name="ap-south-1")
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket="medweave-mumbai-bucket-shared", Prefix="medweave/inference/models/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/index.json"):
                    parts = key.split("/")
                    if len(parts) >= 6:
                        s3_releases.append(
                            {
                                "model_name": parts[-3],
                                "release_id": parts[-2],
                                "last_modified": obj["LastModified"].isoformat(),
                                "installed_on_mumbai": parts[-2] in installed_local,
                            }
                        )
    except (ClientError, BotoCoreError) as err:
        errors["s3_ap-south-1"] = str(err)

    return {
        "primary_region": "ap-south-1",
        "active": primary["active"],
        "previous": primary["previous"],
        "history": primary["history"],
        "manifests_by_region": manifests_by_region,
        "installed_local": installed_local,
        "s3_releases": sorted(s3_releases, key=lambda r: r["last_modified"], reverse=True),
        "checkpoints": discover_checkpoints(),
        "errors": errors,
    }


def _save_manifest_all_regions(session: Any, updated_manifest: ServingManifest) -> dict[str, Any]:
    results: dict[str, Any] = {}

    def push_one(region: str) -> tuple[str, dict[str, Any]]:
        try:
            version = _save_manifest_ssm(session, region, updated_manifest)
            return region, {"ok": True, "version": version}
        except (ClientError, BotoCoreError, RuntimeError) as exc:
            return region, {"ok": False, "error": str(exc)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for reg, res in pool.map(push_one, INFERENCE_REGIONS):
            results[reg] = res
    return results


def _default_worker_url(current: ServingManifest) -> str:
    for m in current.models:
        if m.latest.worker_url:
            return str(m.latest.worker_url)
    return "http://127.0.0.1:8100"


def _install_release_everywhere(model_name: str, release_id: str) -> dict[str, Any]:
    """Run serving/deploy/aws/install_release.sh on all 4 hospital EC2 nodes via SSM."""
    out: dict[str, Any] = {}

    def install_node(node: Any) -> tuple[str, dict[str, Any]]:
        script = (
            f"installer=/opt/medweave/serving/deploy/aws/install_release.sh; "
            f"[ -f \"$installer\" ] || installer=/opt/medweave/serving/serving/deploy/aws/install_release.sh; "
            f"sudo bash \"$installer\" "
            f"--model {model_name} --release {release_id} --site {node.site_id} --region {node.region}"
        )
        return node.name, run_ssm_shell(node, [script], timeout_s=120)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, res in pool.map(install_node, HOSPITALS):
            out[name] = res
            site_id = next((h.site_id for h in HOSPITALS if h.name == name), None)
            BUS.emit("s3_replicate", {"node": name, "site_id": site_id, "release_id": release_id, "ok": res.get("ok")})
    return out


def transition_model(
    action: str,
    model_name: str,
    release_id: str | None = None,
    handover_seconds: int = 300,
) -> dict[str, Any]:
    """Perform withdraw, expire, or activate transition on SSM manifest across all 4 regions."""
    session = boto_session()
    current = _load_manifest_ssm(session, "ap-south-1", allow_missing=True)
    now = datetime.now(UTC)

    if action == "withdraw":
        updated = withdraw_manifest(current, model_name)
    elif action == "expire":
        updated = expire_manifest(current, now=now)
    elif action == "activate":
        if not release_id:
            raise ValueError("release_id is required to activate an existing release")
        install_results = _install_release_everywhere(model_name, release_id)
        layout = _layout_path()
        store = RegionalArtifactStore.from_layout_file(layout)
        cache_root = RELEASE_CACHE_DIR
        cache_root.mkdir(parents=True, exist_ok=True)
        local_rel = store.install(model_name, release_id, "ap-south-1", cache_root, site_id="inst-1")
        rel_manifest = read_release(local_rel)
        served_release = ServedRelease(
            release_id=rel_manifest.release_id,
            contract=rel_manifest.contract,
            site_ids=tuple(sorted({card.site_id for card in rel_manifest.heads})),
            worker_url=_default_worker_url(current),
        )
        updated = publish_manifest(
            current,
            model_name,
            served_release,
            handover=timedelta(seconds=max(10, int(handover_seconds))),
            now=now,
            criticality=rel_manifest.criticality,
        )
        region_results = _save_manifest_all_regions(session, updated)
        BUS.emit("registry_updated", {"action": action, "model_name": model_name, "release_id": release_id})
        return {
            "action": action,
            "model_name": model_name,
            "release_id": release_id,
            "install_results": install_results,
            "region_results": region_results,
            "manifest": updated.model_dump(mode="json"),
        }
    else:
        raise ValueError(f"Unsupported transition action: {action}")

    region_results = _save_manifest_all_regions(session, updated)
    BUS.emit("registry_updated", {"action": action, "model_name": model_name})
    return {
        "action": action,
        "model_name": model_name,
        "region_results": region_results,
        "manifest": updated.model_dump(mode="json"),
    }


def promote_checkpoint(
    *,
    model_name: str,
    backbone_checkpoint: str,
    plug_checkpoints: dict[str, str] | None = None,
    adapter_name: str = "path_cnn_v1-group",
    criticality: str = "high",
    handover_seconds: int = 300,
) -> dict[str, Any]:
    """Export backbone + 4-site plugs to ONNX, assemble, publish to S3, install on 4 nodes, and update SSM."""
    from serving.importers.adapters import find_adapter
    from serving.importers.pipeline import import_backbone, import_plugs

    if not _PROMOTE_LOCK.acquire(blocking=False):
        raise RuntimeError("Another model promotion is already running")
    try:
        backbone_path = Path(backbone_checkpoint).expanduser().resolve()
        if not backbone_path.is_file():
            raise FileNotFoundError(f"Backbone checkpoint not found: {backbone_path}")
        data_path = _pathmnist_data_path()
        layout_path = _layout_path()
        adapter = find_adapter(adapter_name)
        crit = Criticality(criticality)

        BUS.emit("promote_step", {"step": "export_onnx", "model_name": model_name})
        with tempfile.TemporaryDirectory(prefix="medweave-promote-") as tmp:
            release_dir = Path(tmp) / model_name
            release_dir.mkdir(parents=True, exist_ok=True)
            bb_report = import_backbone(
                adapter,
                file_format=FileFormat.ONNX,
                model_name=model_name,
                checkpoint=backbone_path,
                release=release_dir,
                max_batch=8,
            )
            if not bb_report.check.passed:
                raise RuntimeError("Backbone ONNX parity check failed")

            for hospital in HOSPITALS:
                assert hospital.site_id is not None
                site_ckpt = Path((plug_checkpoints or {}).get(hospital.site_id) or backbone_path).expanduser().resolve()
                if not site_ckpt.is_file():
                    raise FileNotFoundError(f"Plug checkpoint missing for {hospital.site_id}: {site_ckpt}")
                plug_report = import_plugs(
                    adapter,
                    file_format=FileFormat.ONNX,
                    site_id=hospital.site_id,
                    checkpoint=site_ckpt,
                    backbone_checkpoint=backbone_path,
                    data=data_path,
                    release=release_dir,
                )
                if not plug_report.passed:
                    raise RuntimeError(f"Plug ONNX parity check failed for {hospital.site_id}")

            BUS.emit("promote_step", {"step": "assemble", "model_name": model_name})
            rel_manifest = assemble(release_dir, criticality=crit, now=datetime.now(UTC))
            (release_dir / "release.json").write_text(rel_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

            BUS.emit("promote_step", {"step": "publish_s3", "model_name": model_name, "release_id": rel_manifest.release_id})
            store = RegionalArtifactStore.from_layout_file(layout_path)
            pub_summary = store.publish(release_dir.resolve())

            BUS.emit("promote_step", {"step": "install_ec2", "model_name": model_name, "release_id": rel_manifest.release_id})
            install_results = _install_release_everywhere(model_name, rel_manifest.release_id)

            if IN_VPC:
                BUS.emit("promote_step", {"step": "verify_worker", "release_id": rel_manifest.release_id})
                worker_key = os.environ.get("MEDWEAVE_WORKER_KEY", "").strip() or None
                secrets_file = Path("/etc/medweave/serving/secrets.env")
                if worker_key is None and secrets_file.is_file():
                    for line in secrets_file.read_text(encoding="utf-8").splitlines():
                        if line.startswith("MEDWEAVE_WORKER_KEY="):
                            worker_key = line.split("=", 1)[1].strip()
                installed_folder = OPT_ROOT / "releases" / rel_manifest.release_id
                if installed_folder.is_dir():
                    verify_worker(installed_folder, "http://127.0.0.1:8100", worker_key=worker_key, timeout=8.0)

            BUS.emit("promote_step", {"step": "ssm_manifest", "release_id": rel_manifest.release_id})
            session = boto_session()
            current = _load_manifest_ssm(session, "ap-south-1", allow_missing=True)
            served_release = ServedRelease(
                release_id=rel_manifest.release_id,
                contract=rel_manifest.contract,
                site_ids=tuple(sorted({card.site_id for card in rel_manifest.heads})),
                worker_url=_default_worker_url(current),
            )
            updated = publish_manifest(
                current,
                model_name,
                served_release,
                handover=timedelta(seconds=max(10, int(handover_seconds))),
                now=datetime.now(UTC),
                criticality=crit,
            )
            region_results = _save_manifest_all_regions(session, updated)

        BUS.emit("registry_updated", {"action": "promote", "model_name": model_name, "release_id": rel_manifest.release_id})
        return {
            "model_name": model_name,
            "release_id": rel_manifest.release_id,
            "s3_publish": pub_summary,
            "install_results": install_results,
            "region_results": region_results,
        }
    finally:
        _PROMOTE_LOCK.release()


def _parse_deny_list_text(text: str) -> set[str]:
    fps: set[str] = set()
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip().lower()
        if len(clean) == 64:
            fps.add(clean)
    return fps


def list_pki_and_denylist() -> dict[str, Any]:
    """List known device certificates alongside live SSM /medweave/serving/deny-list status."""
    session = boto_session()
    denylists_by_region: dict[str, list[str]] = {}

    def fetch_deny(region: str) -> tuple[str, list[str]]:
        try:
            ssm = session.client("ssm", region_name=region)
            val = ssm.get_parameter(Name=DENY_LIST_PARAMETER)["Parameter"]["Value"]
            return region, sorted(_parse_deny_list_text(val))
        except (ClientError, BotoCoreError, KeyError) as exc:
            BUS.emit("ssm_warn", {"region": region, "error": str(exc)})
            return region, []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for reg, fps in pool.map(fetch_deny, INFERENCE_REGIONS):
            denylists_by_region[reg] = fps

    revoked_set = set(denylists_by_region.get("ap-south-1", []))
    devices_dir = CLIENT_PKI_DIR / "devices"
    devices: list[dict[str, Any]] = []
    if devices_dir.is_dir():
        for crt_path in sorted(devices_dir.glob("*.crt")):
            try:
                cert = x509.load_pem_x509_certificate(crt_path.read_bytes())
                fp = cert.fingerprint(hashes.SHA256()).hex().lower()
                san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
                dns_names = san.get_values_for_type(x509.DNSName)
                cns = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
                devices.append(
                    {
                        "device_id": cns[0].value if cns else crt_path.stem,
                        "site_id": dns_names[0] if dns_names else "unknown",
                        "fingerprint": fp,
                        "not_valid_after": cert.not_valid_after_utc.isoformat(),
                        "revoked": fp in revoked_set,
                        "path": str(crt_path),
                    }
                )
            except (OSError, ValueError) as exc:
                BUS.emit("pki_parse_warn", {"path": str(crt_path), "error": str(exc)})
                continue

    can_issue = (CLIENT_PKI_DIR / "ca.key").is_file() or (REPO_ROOT / "inference-ca" / "ca.key").is_file()
    return {
        "pki_dir": str(CLIENT_PKI_DIR),
        "can_issue": can_issue,
        "devices": devices,
        "denylist": sorted(revoked_set),
        "denylists_by_region": denylists_by_region,
    }


def issue_device_cert(site_id: str, device_id: str) -> dict[str, Any]:
    if site_id not in NODES_BY_SITE:
        raise ValueError(f"Unknown site_id: {site_id}")
    ca_dir = CLIENT_PKI_DIR if (CLIENT_PKI_DIR / "ca.key").is_file() else (REPO_ROOT / "inference-ca")
    if not (ca_dir / "ca.key").is_file():
        raise PkiError(f"CA private key (ca.key) not present in {ca_dir}; copy ca.key to issue new device certs")
    crt_path, key_path = issue_device(ca_dir, site_id, device_id)
    cert = x509.load_pem_x509_certificate(crt_path.read_bytes())
    fp = cert.fingerprint(hashes.SHA256()).hex().lower()
    BUS.emit("security_event", {"action": "issue_device", "site_id": site_id, "device_id": device_id, "fingerprint": fp})
    return {
        "site_id": site_id,
        "device_id": device_id,
        "fingerprint": fp,
        "cert_path": str(crt_path),
        "key_path": str(key_path),
    }


def update_denylist(action: str, fingerprint: str) -> dict[str, Any]:
    fp = fingerprint.strip().lower()
    if len(fp) != 64 or any(c not in "0123456789abcdef" for c in fp):
        raise ValueError("Fingerprint must be a 64-character SHA-256 hex digest")

    session = boto_session()
    try:
        ssm0 = session.client("ssm", region_name="ap-south-1")
        current = _parse_deny_list_text(ssm0.get_parameter(Name=DENY_LIST_PARAMETER)["Parameter"]["Value"])
    except (ClientError, BotoCoreError, KeyError):
        current = set()

    if action == "revoke":
        current.add(fp)
    elif action == "unblock":
        current.discard(fp)
    else:
        raise ValueError("action must be 'revoke' or 'unblock'")

    payload = "# MedWeave revoked device certificate SHA-256 fingerprints\n" + "".join(f"{x}\n" for x in sorted(current))

    def put_one(region: str) -> tuple[str, dict[str, Any]]:
        try:
            ssm = session.client("ssm", region_name=region)
            resp = ssm.put_parameter(Name=DENY_LIST_PARAMETER, Value=payload, Type="String", Overwrite=True)
            return region, {"ok": True, "version": resp.get("Version")}
        except (ClientError, BotoCoreError, RuntimeError) as exc:
            return region, {"ok": False, "error": str(exc)}

    results: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for reg, res in pool.map(put_one, INFERENCE_REGIONS):
            results[reg] = res

    BUS.emit("security_event", {"action": action, "fingerprint": fp, "regions": results})
    return {"action": action, "fingerprint": fp, "denylist": sorted(current), "regions": results}
