"""The smoke-2r estimate from AWS's own public price list (no account, no credentials).

    python -m experiments.distributed.aws_pricing --out .medweave_local/pricing/smoke-2r.json

It streams each region's price-list file for the offers the stage uses
(`https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/<offer>/current/<region>/index.csv`), records
the offer's version, publication date and the SHA-256 of the file as read, and takes exactly one row per
rate: c7i.xlarge Linux On-Demand hours, gp3 GB-months, an in-use public IPv4 hour, a KMS key-month and
request, S3 Standard GB-months and requests, inter-region transfer to the peer, and internet egress. A
rate that matches no row, or more than one, is an error: a guessed price is worse than none.

The cost model prices one stage for a number of compute hours (instances, their disks and public IPv4
addresses exist only that long) and leftover hours (after the hosts terminate themselves, the keys and
buckets wait for `tofu destroy`; a KMS key pending deletion is not billed). Month-based prices are
prorated over 730 hours, as AWS does. Free tiers are ignored, so the figures are upper bounds.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiments.distributed.aws_preflight import CATALOG, INSTANCE_TYPES, STAGES

URL = "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/{offer}/current/{region}/index.csv"
HOURS_PER_MONTH = 730
METADATA_LINES = 5


@dataclass(frozen=True)
class Want:
    name: str
    offer: str
    unit: str
    match: dict[str, str] = field(default_factory=dict)
    usage: str = ".*"


def wants(region: str, peer: str, instance_type: str) -> list[Want]:
    on_demand = {"TermType": "OnDemand"}
    return [
        Want("instance_hour", "AmazonEC2", "Hrs", on_demand | {
            "Instance Type": instance_type, "Operating System": "Linux", "Tenancy": "Shared", "CapacityStatus": "Used",
            "Pre Installed S/W": "NA", "License Model": "No License required", "MarketOption": "OnDemand"}),
        Want("gp3_gb_month", "AmazonEC2", "GB-Mo", on_demand | {"Volume API Name": "gp3"}, r"[A-Z0-9]+-EBS:VolumeUsage\.gp3"),
        Want("ipv4_hour", "AmazonVPC", "Hrs", on_demand, r"[A-Z0-9]+-PublicIPv4:InUseAddress"),
        Want("kms_key_month", "awskms", "Keys", on_demand, rf"{region}-KMS-Keys"),
        Want("kms_request", "awskms", "Requests", on_demand, rf"{region}-KMS-Requests"),
        Want("s3_gb_month", "AmazonS3", "GB-Mo", on_demand | {"Storage Class": "General Purpose", "StartingRange": "0"},
             r"[A-Z0-9]+-TimedStorage-ByteHrs"),
        Want("s3_put", "AmazonS3", "Requests", on_demand, r"[A-Z0-9]+-Requests-Tier1"),
        Want("s3_get", "AmazonS3", "Requests", on_demand, r"[A-Z0-9]+-Requests-Tier2"),
        Want("peer_gb", "AWSDataTransfer", "GB", {"Transfer Type": "InterRegion Outbound", "From Region Code": region,
                                                   "To Region Code": peer}),
        Want("internet_gb", "AWSDataTransfer", "GB", {"Transfer Type": "AWS Outbound", "From Region Code": region,
                                                       "StartingRange": "0"}, r"[A-Z0-9]+-DataTransfer-Out-Bytes"),
    ]  # fmt: skip


def read_offer(lines: Iterable[str]) -> tuple[dict[str, str], Iterator[dict[str, str]]]:
    """A price-list CSV: five `"Key","Value"` metadata lines, then the header and the rows."""
    lines = iter(lines)
    meta = dict(next(csv.reader([next(lines)])) for _ in range(METADATA_LINES))
    return meta, csv.DictReader(lines)


def matches(row: dict[str, str], want: Want) -> bool:
    return row.get("Unit") == want.unit and all(row.get(k) == v for k, v in want.match.items()) and re.fullmatch(want.usage, row.get("usageType", "")) is not None


def select(rows: Iterable[dict[str, str]], offer_wants: list[Want]) -> dict[str, dict[str, Any]]:
    found: dict[str, list[dict[str, str]]] = {w.name: [] for w in offer_wants}
    for row in rows:
        for want in offer_wants:
            if matches(row, want):
                found[want.name].append(row)
    picked = {}
    for name, hits in found.items():
        if len(hits) != 1:
            raise LookupError(f"{name}: {len(hits)} price rows match, expected exactly 1")
        row = hits[0]
        picked[name] = {"price_usd": float(row["PricePerUnit"]), "unit": row["Unit"], "sku": row["SKU"],
                        "rate_code": row["RateCode"], "description": row["PriceDescription"].strip(),
                        "effective": row["EffectiveDate"]}  # fmt: skip
    return picked


class Digesting(io.RawIOBase):
    """Passes bytes through and hashes them, so the record says exactly which file was priced."""

    def __init__(self, raw: Any):
        self.raw, self.sha256 = raw, hashlib.sha256()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        data = self.raw.read(len(buffer))
        self.sha256.update(data)
        buffer[: len(data)] = data
        return len(data)


def fetch(offer: str, region: str, offer_wants: list[Want]) -> dict[str, Any]:
    url = URL.format(offer=offer, region=region)
    with urllib.request.urlopen(url, timeout=120) as response:
        raw = Digesting(response)
        meta, rows = read_offer(io.TextIOWrapper(io.BufferedReader(raw, 1 << 20), encoding="utf-8", newline=""))
        rates = select(rows, offer_wants)
    return {"url": url, "version": meta.get("Version"), "published": meta.get("Publication Date"),
            "sha256": raw.sha256.hexdigest(), "rates": rates}  # fmt: skip


def region_rates(region: str, peer: str, instance_type: str, fetcher=fetch) -> dict[str, Any]:
    by_offer: dict[str, list[Want]] = {}
    for want in wants(region, peer, instance_type):
        by_offer.setdefault(want.offer, []).append(want)
    offers = {offer: fetcher(offer, region, offer_wants) for offer, offer_wants in by_offer.items()}
    flat = {name: rate for record in offers.values() for name, rate in record["rates"].items()}
    return {"instance_type": instance_type, "peer": peer, "offers": offers, "rates": flat}


@dataclass(frozen=True)
class Usage:
    """One site's use in a scenario. Defaults are the smoke's upper bounds (docs/distributed/aws-readiness.md §7)."""

    compute_hours: float
    leftover_hours: float = 0.0
    volume_gb: float = 30
    bucket_gb: float = 0.1  # the site bundle: a 53 MB shard, the source archive, certificates
    peer_gb: float = 0.5  # 63 batches x 3.2 MB each way is 0.2 GB; retries and probes on top
    internet_gb: float = 0.2  # SSM and package requests out; downloads in are free
    kms_requests: int = 1000
    s3_puts: int = 200
    s3_gets: int = 200


def site_cost(rates: dict[str, dict[str, Any]], use: Usage) -> dict[str, float]:
    price = {name: rate["price_usd"] for name, rate in rates.items()}
    stored_hours = use.compute_hours + use.leftover_hours
    lines = {
        "ec2": price["instance_hour"] * use.compute_hours,
        "ebs": price["gp3_gb_month"] * use.volume_gb * use.compute_hours / HOURS_PER_MONTH,
        "public_ipv4": price["ipv4_hour"] * use.compute_hours,
        "kms": price["kms_key_month"] * stored_hours / HOURS_PER_MONTH + price["kms_request"] * use.kms_requests,
        "s3": price["s3_gb_month"] * use.bucket_gb * stored_hours / HOURS_PER_MONTH
              + price["s3_put"] * use.s3_puts + price["s3_get"] * use.s3_gets,
        "transfer": price["peer_gb"] * use.peer_gb + price["internet_gb"] * use.internet_gb,
    }  # fmt: skip
    return lines | {"total": sum(lines.values())}


SCENARIOS = {
    "expected": Usage(compute_hours=1.0),
    "cutoff, destroyed by the watchdog": Usage(compute_hours=3.0),
    "watchdog failed, hosts end themselves, destroy a day later": Usage(compute_hours=3.25, leftover_hours=24),
    "watchdog failed, destroy a week later": Usage(compute_hours=3.25, leftover_hours=168),
}


def estimate(sites: dict[str, dict[str, Any]], scenarios: dict[str, Usage] = SCENARIOS) -> dict[str, Any]:
    result = {}
    for scenario, use in scenarios.items():
        per_site = {key: site_cost(site["rates"], use) for key, site in sites.items()}
        lines = {line: round(sum(cost[line] for cost in per_site.values()), 4) for line in next(iter(per_site.values()))}
        result[scenario] = {"usage_per_site": use.__dict__, "lines_usd": lines}
    hourly = {key: site_cost(site["rates"], Usage(compute_hours=1, bucket_gb=0, peer_gb=0, internet_gb=0, kms_requests=0, s3_puts=0, s3_gets=0))
              for key, site in sites.items()}  # fmt: skip
    result["each further compute hour if every cutoff failed"] = {"lines_usd": {"total": round(sum(h["total"] for h in hourly.values()), 4)}}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Price the smoke-2r stage from AWS's public price list")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    keys = STAGES["smoke-2r"]
    regions = {key: CATALOG[key][0] for key in keys}
    sites = {key: region_rates(region, next(r for k, r in regions.items() if k != key), INSTANCE_TYPES[CATALOG[key][1]])
             for key, region in regions.items()}  # fmt: skip
    record = {"stage": "smoke-2r", "regions": regions, "sites": sites, "estimate": estimate(sites)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    print(json.dumps(record["estimate"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
