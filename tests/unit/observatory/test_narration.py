from observatory import recorded
from observatory.narration import EventLog, letters, report_line


def test_trained_line_counts_attempts_and_does_not_claim_they_finished_together():
    entry = {"kind": "trained", "attempts": [
        {"owner": "inst-1", "summary": {"num_samples": 128}},
        {"owner": "inst-3", "summary": {"num_samples": 96}},
    ]}  # fmt: skip

    text, tone = report_line(entry)

    assert text.startswith("2 hospitals finished training from v0")
    assert "started together" in text
    assert "A 128 images" in text and "C 96 images" in text
    assert "same time" not in text
    assert tone == "teal"


def test_frozen_line_names_the_locked_list_or_says_nothing_is_published():
    locked = {"kind": "frozen", "window": {"closure": "deadline", "frozen": ["run/r1-inst-1/1", "run/r1-inst-2/1"]}}
    empty = {"kind": "frozen", "window": {"closure": "below_floor", "frozen": []}}

    assert "locked: A, B" in report_line(locked)[0]
    text, tone = report_line(empty)
    assert "too few updates" in text and "Nothing will be published" in text
    assert tone == "warn"


def test_unknown_report_kind_is_shown_as_is():
    assert report_line({"kind": "heartbeat"}) == ("heartbeat", "info")
    assert letters([]) == "nobody"


def test_event_log_returns_entries_after_a_sequence_number():
    log = EventLog()
    for text in ("one", "two", "three"):
        log.add(text)

    assert [event["text"] for event in log.since(1)] == ["two", "three"]
    assert [event["seq"] for event in log.since(0, limit=1)] == [2]


def test_every_recorded_headline_carries_a_commit_and_date():
    evidence = recorded.evidence()

    assert evidence["headlines"]
    for headline in evidence["headlines"]:
        assert headline["revision"] and headline["date"]
    assert {row["status"] for row in evidence["properties"]} <= {"Shown", "Partial", "Built", "Pending"}
