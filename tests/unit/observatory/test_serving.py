from subprocess import CalledProcessError

import pytest

from observatory import serving


def test_missing_scheduler_can_be_fetched_after_branch_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_commit(*args: str) -> str:
        raise CalledProcessError(1, args)

    monkeypatch.setattr(serving, "_git", missing_commit)

    status = serving.available()
    assert not status["available"]
    assert status["hint"] == f"git fetch origin {serving.PINNED}"
