from datetime import UTC, datetime, timedelta

import pytest

from serving.contract import Criticality, ServedRelease, ServingManifest
from serving.release.transitions import TransitionError, expire, publish, withdraw


def replacement(served_release: ServedRelease) -> ServedRelease:
    return served_release.model_copy(update={"release_id": "release-b"})


def test_publish_handover_keeps_old_release_until_deadline(serving_manifest, served_release):
    now = datetime(2026, 12, 16, tzinfo=UTC)
    next_release = replacement(served_release)
    result = publish(serving_manifest, "pathmnist", next_release, timedelta(hours=24), now)
    model = result.models[0]
    assert result.version == 2
    assert model.latest == next_release
    assert model.previous == served_release
    assert model.previous_until == now + timedelta(hours=24)


def test_publish_without_handover_replaces_old_release(serving_manifest, served_release):
    result = publish(serving_manifest, "pathmnist", replacement(served_release), timedelta(0))
    assert result.models[0].previous is None
    assert result.models[0].previous_until is None


def test_first_publish_creates_a_model_entry_with_the_release_criticality(served_release):
    empty = ServingManifest(version=1, models=())

    result = publish(
        empty,
        "new-generic-model",
        served_release,
        timedelta(0),
        criticality=Criticality.CRITICAL,
    )

    assert result.version == 2
    assert result.models[0].model_name == "new-generic-model"
    assert result.models[0].criticality is Criticality.CRITICAL
    assert result.models[0].latest == served_release


def test_withdraw_restores_previous_release(serving_manifest, served_release):
    published = publish(serving_manifest, "pathmnist", replacement(served_release), timedelta(hours=1))
    result = withdraw(published, "pathmnist")
    assert result.models[0].latest == served_release
    assert result.models[0].previous is None
    assert result.version == 3


def test_withdraw_without_previous_removes_model(serving_manifest):
    assert withdraw(serving_manifest, "pathmnist").models == ()


def test_expire_removes_only_elapsed_previous_release(serving_manifest, served_release):
    now = datetime(2026, 12, 16, tzinfo=UTC)
    published = publish(serving_manifest, "pathmnist", replacement(served_release), timedelta(seconds=1), now)
    still_valid = expire(published, now + timedelta(milliseconds=999))
    assert still_valid.version == published.version
    expired = expire(published, now + timedelta(seconds=1))
    assert expired.models[0].previous is None
    assert expired.version == published.version + 1


def test_expire_is_idempotent_when_nothing_expired(serving_manifest):
    assert expire(serving_manifest) is serving_manifest


def test_publish_rejects_unknown_or_duplicate_release(serving_manifest, served_release):
    with pytest.raises(TransitionError):
        publish(serving_manifest, "missing", replacement(served_release), timedelta(0))
    with pytest.raises(TransitionError):
        publish(serving_manifest, "pathmnist", served_release, timedelta(0))
