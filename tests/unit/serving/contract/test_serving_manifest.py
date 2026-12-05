"""Serving manifest rules and its JSON form."""

from datetime import UTC, datetime

import pytest

from serving.contract import Criticality, ServedModel, ServingManifest, ValidationError

UNTIL = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)


def test_a_serving_manifest_survives_a_json_round_trip(serving_manifest):
    assert ServingManifest.model_validate_json(serving_manifest.model_dump_json()) == serving_manifest


def test_a_previous_release_and_its_end_time_go_together(served_release):
    previous = served_release.model_copy(update={"release_id": "previous"})
    ServedModel(model_name="pathmnist", criticality=Criticality.ROUTINE, latest=served_release, previous=previous, previous_until=UNTIL)
    for fields in ({"previous": previous}, {"previous_until": UNTIL}):
        with pytest.raises(ValidationError):
            ServedModel(model_name="pathmnist", criticality=Criticality.ROUTINE, latest=served_release, **fields)


def test_model_names_and_release_ids_are_unique(serving_manifest):
    model = serving_manifest.models[0]
    renamed = model.model_copy(update={"model_name": "dermamnist"})
    with pytest.raises(ValidationError, match="model names must be unique"):
        ServingManifest(version=2, models=(model, model))
    with pytest.raises(ValidationError, match="release ids must be unique"):
        ServingManifest(version=2, models=(model, renamed))
