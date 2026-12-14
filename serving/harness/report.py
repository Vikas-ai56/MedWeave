"""Turn a scenario's result into a table a person can read, and write both forms to a folder."""

import json
from pathlib import Path

LAG_WARNING_MS = 100
COLUMNS = (
    ("requests", "requests", "{}"),
    ("availability", "answered", "{:.1%}"),
    ("throughput_per_s", "answers/s", "{:.1f}"),
    ("p50_ms", "p50 ms", "{}"),
    ("p95_ms", "p95 ms", "{}"),
    ("p99_ms", "p99 ms", "{}"),
    ("forwarded_share", "forwarded", "{:.0%}"),
    ("refused_as_busy", "busy", "{}"),
    ("not_answered", "no answer", "{}"),
    ("outage_s", "outage s", "{}"),
    ("generator_lag_p95_ms", "gen lag ms", "{}"),
)


def rows(value, path=()):
    """Every dict that looks like a summary, with the keys leading to it as its label."""
    if isinstance(value, dict):
        if "requests" in value and "answered" in value:
            yield " / ".join(path), value
            return
        for key, inner in value.items():
            if key not in ("timeline", "events"):
                yield from rows(inner, (*path, str(key)))
    elif isinstance(value, list) and value and isinstance(value[0], dict) and "requests" in value[0]:
        for index, inner in enumerate(value):
            label = next((f"{key}={inner[key]}" for key in ("nodes", "capacity", "served_by") if key in inner), str(index))
            yield " / ".join((*path, label)), inner


def cell(summary: dict, key: str, template: str) -> str:
    value = summary.get(key)
    return "-" if value is None else template.format(value)


def render(report: dict) -> str:
    table = [row for row in rows({k: v for k, v in report.items() if k != "scenario"})]
    header = ["", *(title for _, title, _ in COLUMNS)]
    lines = [f"### {report.get('scenario', 'run')}", ""]
    for key in ("fault", "offered_per_s", "offered_batch_per_s"):
        if key in report:
            lines.append(f"- {key.replace('_', ' ')}: {report[key]}")
    lines += ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, summary in table:
        lines.append("| " + " | ".join([label or "all", *(cell(summary, key, template) for key, _, template in COLUMNS)]) + " |")
    slow = [label for label, summary in table if (summary.get("generator_lag_p95_ms") or 0) > LAG_WARNING_MS]
    if slow:
        lines += ["", f"**Warning:** the load generator fell behind (p95 lag over {LAG_WARNING_MS} ms) in: {', '.join(slow)}. Those latencies measure the generator, not the system."]
    return "\n".join(lines) + "\n"


def write(report: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = report.get("scenario", "run")
    (folder / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    (folder / f"{name}.md").write_text(render(report))
    return folder / f"{name}.md"
