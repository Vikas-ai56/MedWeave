"""The command-line client batches named tensors without assuming a dataset layout."""

import argparse

import numpy as np

from serving.client.__main__ import load_requests


def test_named_npz_inputs_support_multiple_tensors_and_ignore_label_fields(tmp_path):
    dataset = tmp_path / "dataset.npz"
    token_ids = np.arange(12, dtype=np.int64).reshape(3, 4)
    attention = np.ones((3, 4), dtype=np.float32)
    np.savez(dataset, token_ids=token_ids, attention=attention, labels=np.array([0, 1, 0]))
    args = argparse.Namespace(inputs_npz=dataset, images=None, count=2, input=[], collect=False)

    samples = load_requests(args, ("token_ids", "attention"))

    assert len(samples) == 2
    assert samples[0]["token_ids"].shape == (1, 4)
    assert samples[1]["token_ids"].tolist() == [[4, 5, 6, 7]]
    assert samples[0]["attention"].dtype == np.float32


def test_named_npy_inputs_form_one_multi_tensor_request(tmp_path):
    token_ids = tmp_path / "tokens.npy"
    attention = tmp_path / "attention.npy"
    np.save(token_ids, np.array([[4, 5, 6]], dtype=np.int64))
    np.save(attention, np.ones((1, 3), dtype=np.float32))
    args = argparse.Namespace(
        inputs_npz=None,
        images=None,
        count=None,
        input=[f"token_ids={token_ids}", f"attention={attention}"],
        collect=False,
    )

    samples = load_requests(args, ("token_ids", "attention"))

    assert len(samples) == 1
    assert set(samples[0]) == {"token_ids", "attention"}
