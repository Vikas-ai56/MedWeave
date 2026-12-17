"""Pure serving-manifest transitions for publish, withdraw, and handover expiry."""

from datetime import UTC, datetime, timedelta

from serving.contract import Criticality, ServedModel, ServedRelease, ServingManifest


class TransitionError(ValueError):
    """The requested release transition is not valid for the current manifest."""


def next_manifest(manifest: ServingManifest, models: list[ServedModel]) -> ServingManifest:
    return ServingManifest(version=manifest.version + 1, models=tuple(models), sites=manifest.sites)


def publish(
    manifest: ServingManifest,
    model_name: str,
    release: ServedRelease,
    handover: timedelta,
    now: datetime | None = None,
    criticality: Criticality | None = None,
) -> ServingManifest:
    if handover < timedelta(0):
        raise ValueError("handover cannot be negative")
    moment = now or datetime.now(UTC)
    models = list(manifest.models)
    index = next((i for i, model in enumerate(models) if model.model_name == model_name), None)
    if index is None:
        if criticality is None:
            raise TransitionError(f"unknown model {model_name}; criticality is required for its first release")
        if release.release_id in {item.release_id for model in models for item in (model.latest, model.previous) if item}:
            raise TransitionError("release is already published")
        models.append(ServedModel(model_name=model_name, criticality=criticality, latest=release))
        return next_manifest(manifest, models)
    current = models[index]
    if current.latest.release_id == release.release_id:
        raise TransitionError("release is already latest")
    if release.release_id in {item.release_id for model in models for item in (model.latest, model.previous) if item}:
        raise TransitionError("release is already published")
    models[index] = current.model_copy(update={
        "latest": release,
        "previous": current.latest if handover > timedelta(0) else None,
        "previous_until": moment + handover if handover > timedelta(0) else None,
    })
    return next_manifest(manifest, models)


def withdraw(manifest: ServingManifest, model_name: str) -> ServingManifest:
    models = list(manifest.models)
    index = next((i for i, model in enumerate(models) if model.model_name == model_name), None)
    if index is None:
        raise TransitionError(f"unknown model {model_name}")
    current = models[index]
    if current.previous is None:
        models.pop(index)
    else:
        models[index] = current.model_copy(update={"latest": current.previous, "previous": None, "previous_until": None})
    return next_manifest(manifest, models)


def expire(manifest: ServingManifest, now: datetime | None = None) -> ServingManifest:
    moment = now or datetime.now(UTC)
    changed = False
    models = []
    for model in manifest.models:
        if model.previous is not None and model.previous_until is not None and model.previous_until <= moment:
            models.append(model.model_copy(update={"previous": None, "previous_until": None}))
            changed = True
        else:
            models.append(model)
    if not changed:
        return manifest
    return next_manifest(manifest, models)
