"""The smoke estimate: rates are taken from exactly one price-list row each, and the cost model bills
compute only while the hosts exist and keys and buckets until destroy."""

import csv
import io

import pytest

from experiments.distributed import aws_pricing as ap

HEADER = ["SKU", "OfferTermCode", "RateCode", "TermType", "PriceDescription", "EffectiveDate", "StartingRange", "EndingRange",
          "Unit", "PricePerUnit", "Currency", "usageType", "Transfer Type", "From Region Code", "To Region Code"]  # fmt: skip
META = ['"FormatVersion","v1.0"', '"Disclaimer","informational"', '"Publication Date","2026-11-19T10:58:41Z"',
        '"Version","20261119105841"', '"OfferCode","AWSDataTransfer"']  # fmt: skip


def offer_csv(rows: list[dict[str, str]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, HEADER, quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows([{k: "" for k in HEADER} | row for row in rows])
    return "\n".join(META) + "\n" + out.getvalue()


def transfer(to: str, price: str, usage: str = "APS3-APS1-AWS-Out-Bytes", kind: str = "InterRegion Outbound") -> dict[str, str]:
    return {"SKU": f"S-{to}-{usage}", "RateCode": "R", "TermType": "OnDemand", "PriceDescription": f"${price} per GB",
            "Unit": "GB", "PricePerUnit": price, "usageType": usage, "Transfer Type": kind, "StartingRange": "0",
            "From Region Code": "ap-south-1", "To Region Code": to}  # fmt: skip


PEER = ap.Want("peer_gb", "AWSDataTransfer", "GB", {"Transfer Type": "InterRegion Outbound", "From Region Code": "ap-south-1",
                                                    "To Region Code": "ap-southeast-1"})  # fmt: skip


def test_the_offer_metadata_and_the_one_matching_row_are_read():
    meta, rows = ap.read_offer(io.StringIO(offer_csv([transfer("ap-southeast-1", "0.086"), transfer("ap-northeast-1", "0.09")])))
    assert meta["Version"] == "20261119105841" and meta["Publication Date"] == "2026-11-19T10:58:41Z"
    assert ap.select(rows, [PEER])["peer_gb"]["price_usd"] == 0.086


@pytest.mark.parametrize("rows", [[], [transfer("ap-southeast-1", "0.086"), transfer("ap-southeast-1", "0.02", usage="APS3-APS1-AWS-Out-Bytes")]])
def test_no_row_or_two_rows_is_an_error_not_a_guess(rows):
    _, parsed = ap.read_offer(io.StringIO(offer_csv(rows)))
    with pytest.raises(LookupError, match="expected exactly 1"):
        ap.select(parsed, [PEER])


def test_the_usage_pattern_must_match_whole():
    rows = [transfer("", "0.1093", usage="APS3-DataTransfer-Out-Bytes", kind="AWS Outbound"),
            transfer("", "0.04", usage="APS3-DataTransfer-Out-Bytes-Accelerated", kind="AWS Outbound")]  # fmt: skip
    _, parsed = ap.read_offer(io.StringIO(offer_csv(rows)))
    internet = next(w for w in ap.wants("ap-south-1", "ap-southeast-1", "c7i.xlarge") if w.name == "internet_gb")
    assert ap.select(parsed, [internet])["internet_gb"]["price_usd"] == 0.1093


RATES = {name: {"price_usd": price} for name, price in {
    "instance_hour": 0.2, "gp3_gb_month": 0.0876, "ipv4_hour": 0.005, "kms_key_month": 1.0, "kms_request": 0.000003,
    "s3_gb_month": 0.025, "s3_put": 0.000005, "s3_get": 0.0000004, "peer_gb": 0.086, "internet_gb": 0.1093}.items()}  # fmt: skip


def test_compute_stops_with_the_hosts_while_keys_and_buckets_wait_for_destroy():
    quiet = {"kms_requests": 0, "s3_puts": 0, "s3_gets": 0, "peer_gb": 0, "internet_gb": 0}
    now = ap.site_cost(RATES, ap.Usage(compute_hours=3.25, **quiet))
    later = ap.site_cost(RATES, ap.Usage(compute_hours=3.25, leftover_hours=168, **quiet))
    for line in ("ec2", "ebs", "public_ipv4"):
        assert later[line] == now[line]
    assert later["kms"] == pytest.approx(1.0 * (3.25 + 168) / 730)
    assert later["s3"] == pytest.approx(0.025 * 0.1 * (3.25 + 168) / 730)
    assert now["ec2"] == pytest.approx(0.65) and now["public_ipv4"] == pytest.approx(0.01625)


def test_the_estimate_adds_both_sites_and_states_the_hourly_burn():
    result = ap.estimate({"a": {"rates": RATES}, "b": {"rates": RATES}}, {"expected": ap.Usage(compute_hours=1)})
    one = ap.site_cost(RATES, ap.Usage(compute_hours=1))
    assert result["expected"]["lines_usd"]["total"] == pytest.approx(2 * one["total"], abs=1e-4)
    hourly = result["each further compute hour if every cutoff failed"]["lines_usd"]["total"]
    assert hourly == pytest.approx(2 * (0.2 + 0.0876 * 30 / 730 + 0.005 + 1 / 730), abs=1e-4)
