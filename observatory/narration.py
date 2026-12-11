"""Plain-language lines for what the processes report. One place, so every screen tells it the same way."""

import threading
import time

LETTER = {"inst-1": "A", "inst-2": "B", "inst-3": "C", "inst-4": "D"}


def name(site: str) -> str:
    return f"Hospital {LETTER.get(site, site)}"


def letter(site: str) -> str:
    return LETTER.get(site, site)


def owner_of(contribution: str) -> str:
    """`four-process-1/r1-inst-2/1` -> `inst-2`."""
    return contribution.split("/")[1].split("-", 1)[1]


def letters(contributions) -> str:
    return ", ".join(letter(owner_of(c)) for c in contributions) or "nobody"


class EventLog:
    """What happened, oldest first. Each entry: a sentence for people and the record it came from."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._origin = time.monotonic()

    def add(self, text: str, *, who: str = "lab", tone: str = "info", screen: str | None = None, record: object = None) -> None:
        with self._lock:
            self._events.append({
                "seq": len(self._events), "at": round(time.monotonic() - self._origin, 2), "who": who,
                "text": text, "tone": tone, "screen": screen, "record": record,
            })  # fmt: skip

    def now(self) -> float:
        return round(time.monotonic() - self._origin, 2)

    def since(self, seq: int = 0, limit: int = 200) -> list[dict]:
        with self._lock:
            return self._events[seq:][-limit:]


CLOSURE = {
    "complete": "because every update had arrived",
    "deadline": "at its deadline with enough updates",
    "below_floor": "at its deadline with too few updates (fewer than the floor)",
}


def report_line(entry: dict) -> tuple[str, str]:
    """A coordinator report line as (sentence, tone)."""
    kind = entry["kind"]
    if kind == "leader":
        fence = entry["fence"]
        text = (f"{name(fence['holder_id'])} became the coordinator (epoch {fence['epoch']}). The claim sits in etcd under a "
                "3-second lease it keeps renewing; if it stops renewing, the claim disappears on its own.")
        return text, "gold"
    if kind == "manifest":
        return f"The run was opened with the model preset {entry['adapter']} pinned in its manifest, so every hospital builds the same layers.", "info"
    if kind == "window-opened":
        window = entry["window"]
        text = (f"An aggregation window opened on v{window['parent_version']}: four places, at least {window['floor']} updates needed, "
                f"deadline {window['deadline_seconds']:.0f} s. etcd keeps the clock, not the coordinator.")
        return text, "info"
    if kind == "trained":
        parts = [f"{letter(a['owner'])} {a['summary']['num_samples']} images" for a in entry["attempts"]]
        return f"{len(parts)} hospitals finished training from v0, having started together ({', '.join(parts)}).", "teal"
    if kind == "offered":
        who = letter(owner_of(entry["contribution"]))
        if entry["verdict"] == "accepted":
            return f"{who}'s Backbone update was checked and admitted. Its copies were verified by SHA-256 before etcd recorded it.", "teal"
        return f"{who}'s update was not admitted: {entry['verdict']} ({entry['reason']}).", "warn"
    if kind == "frozen":
        window = entry["window"]
        how = CLOSURE.get(window["closure"], window["closure"])
        if not window["frozen"]:
            return f"The window closed {how}. Nothing will be published from it.", "warn"
        text = (f"The window closed {how}, and the list was locked: {letters(window['frozen'])}. "
                "That list is now written in etcd, so whoever publishes must use exactly it.")
        return text, "gold"
    if kind == "outcome":
        if entry.get("state") == "published":
            return f"Published v{entry['version']} from {letters(entry['included'])} in one atomic write.", "gold"
        return f"Nothing was published ({entry.get('state')}).", "warn"
    if kind == "settled":
        kept = [f"{letter(site)} {verdict}" for site, outcomes in entry["settled"].items() for verdict in outcomes.values()]
        return "Each hospital read the outcome from etcd before touching its private Head and Tail: " + ", ".join(kept) + ".", "teal"
    if kind == "done":
        return "The coordinator finished the round.", "info"
    return kind, "info"
