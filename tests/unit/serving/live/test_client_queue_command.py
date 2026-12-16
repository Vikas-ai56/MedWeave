"""`python -m serving.client --queue`: accept now, deliver when a node is there, collect later."""

import numpy as np

from serving.client.__main__ import main


def arguments(stack, live_release, tmp_path, address, *extra):
    credentials = stack.credentials("inst-1")
    images = tmp_path / "images.npz"
    if not images.exists():
        np.savez(images, test_images=live_release.images)
    return [
        str(live_release.folder),
        "--site",
        "inst-1",
        "--node",
        address,
        "--authority",
        str(credentials.authority),
        "--cert",
        str(credentials.certificate),
        "--key",
        str(credentials.key),
        "--images",
        str(images),
        "--queue",
        str(tmp_path / "queue"),
        *extra,
    ]


def test_requests_are_accepted_while_no_node_is_there_and_collected_after_one_comes_back(
    stack, live_release, tmp_path, capsys
):
    address, recorder, server = stack.node("node-a")
    server.stop(grace=0).wait()

    accepted = main(arguments(stack, live_release, tmp_path, address, "--count", "3", "--submit-only"))
    first = capsys.readouterr().out
    stack.node("node-a-again", address=address)
    collected = main(arguments(stack, live_release, tmp_path, address, "--collect", "--wait", "30"))
    second = capsys.readouterr().out

    assert accepted == 0
    assert first.count("accepted as") == 3
    assert collected == 0
    assert second.count("waited") == 3
    assert "STILL WAITING" not in second
    assert len(recorder.requests) == 0  # the first node never saw a request; the revived one answered them


def test_the_queued_run_answers_at_once_when_a_node_is_up(stack, live_release, tmp_path, capsys):
    address, _, _ = stack.node("node-a")

    status = main(arguments(stack, live_release, tmp_path, address, "--count", "2", "--class", "urgent"))
    output = capsys.readouterr().out

    assert status == 0
    assert output.count("accepted as") == 2
    assert output.count("via node-a") == 2
