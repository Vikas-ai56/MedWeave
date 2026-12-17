from serving.providers.modal_server import app_name, validate_release


def test_modal_worker_name_is_stable_per_model_and_release(live_release):
    manifest, backbone = validate_release(live_release.folder)
    assert backbone.is_file()
    assert app_name(manifest.model.model_name, manifest.release_id) == f"medweave-pathmnist-{manifest.release_id[:10]}"
