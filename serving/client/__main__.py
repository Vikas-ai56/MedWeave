"""`python -m serving.client <release> --site inst-1 --node host:port [--node ...] --authority ca.crt --cert d.crt
--key d.key --images pathmnist.npz --count 5` classifies test images through the nodes and prints each answer,
the node that gave it and the time taken. Exit code 2 if a request was refused, 3 if none answered in time.

With `--queue FOLDER` the requests go through the durable queue instead: each image is saved under
`FOLDER/inputs/` (standing in for the hospital's own storage), the request is accepted onto disk, and it is
delivered however long that takes, up to `--wait` seconds of waiting here. `--submit-only` accepts the
requests and exits; a later run with `--collect` delivers what is still waiting and prints the answers."""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from serving.artifacts import read_release
from serving.client.client import (
    Credentials,
    InferenceClient,
    NotAnswered,
    Prediction,
    Rejected,
)
from serving.client.durable import DurableClient, RequestFailed
from serving.contract import RequestClass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.client")
    parser.add_argument("release", type=Path)
    parser.add_argument("--site", required=True)
    parser.add_argument("--node", action="append", required=True, help="host:port, in order of preference; repeatable")
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="an .npz file with test_images [N, ...]")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--deadline", type=float, default=5.0)
    parser.add_argument("--class", dest="request_class", choices=[c.value for c in RequestClass], default="routine")
    parser.add_argument("--queue", type=Path, help="keep requests in this folder so they survive restarts and outages")
    parser.add_argument("--submit-only", action="store_true", help="with --queue: accept the requests and exit")
    parser.add_argument("--collect", action="store_true", help="with --queue: deliver what is waiting, submit nothing new")
    parser.add_argument("--wait", type=float, default=60.0, help="with --queue: seconds to wait for answers")
    parser.add_argument("--head")
    parser.add_argument("--tail")
    args = parser.parse_args(argv)
    manifest = read_release(args.release)
    head = args.head or next(card.name for card in manifest.heads if card.site_id == args.site)
    tail = args.tail or next(card.name for card in manifest.tails if card.site_id == args.site)
    client = InferenceClient(args.release, args.site, head, tail, args.node, Credentials(args.authority, args.cert, args.key))
    input_name = client.plugs.head_card.inputs[0].name
    if args.queue is not None:
        status = run_queued(args, client, input_name)
        client.close()
        return status
    images = np.load(args.images)["test_images"]
    status = 0
    for index in range(args.count):
        started = time.monotonic()
        try:
            prediction = client.predict({input_name: images[index : index + 1]}, deadline=args.deadline, request_class=RequestClass(args.request_class))
        except Rejected as error:
            print(f"image {index}: REFUSED {error}")
            status = 2
            continue
        except NotAnswered as error:
            print(f"image {index}: NOT ANSWERED {error}")
            status = status or 3
            continue
        print(f"image {index}: {describe(prediction)}, {1000 * (time.monotonic() - started):.0f} ms")
    client.close()
    return status


def describe(prediction: Prediction) -> str:
    name, values = next(iter(prediction.outputs.items()))
    labels = prediction.labels.get(name)
    top = int(values.argmax())
    shown = labels[top] if labels else f"value {top}"
    via = f"{prediction.node}, run by {prediction.served_by} (+{prediction.forward_ms} ms)" if prediction.forwarded else prediction.node
    return (
        f"{shown} ({float(values.flat[top]):.3f}) via {via} as {prediction.served_class} "
        f"after {prediction.attempts} attempt(s), release {prediction.release_id[:12]}"
    )


def run_queued(args: argparse.Namespace, client: InferenceClient, input_name: str) -> int:
    queue = DurableClient(
        client,
        args.queue / "queue.sqlite",
        on_alert=lambda ticket, request_class, reason: print(f"ALERT {request_class.value} request {ticket[:8]}: {reason}"),
        start=not args.submit_only,
    )
    labels: dict[str, str] = {}
    if not args.collect:
        folder = args.queue / "inputs"
        folder.mkdir(parents=True, exist_ok=True)
        images = np.load(args.images)["test_images"]
        for index in range(args.count):
            path = folder / f"image-{index}.npy"
            np.save(path, images[index : index + 1])
            ticket = queue.submit({input_name: path}, RequestClass(args.request_class))
            labels[ticket] = f"image {index}"
            print(f"{labels[ticket]}: accepted as {ticket[:8]}")
    if args.submit_only:
        queue.close()
        return 0
    tickets = list(labels) or queue.tickets()
    give_up = time.monotonic() + args.wait
    status = 0
    for ticket in tickets:
        name = labels.get(ticket, f"request {ticket[:8]}")
        try:
            prediction = queue.result(ticket, wait=max(0.0, give_up - time.monotonic()))
        except RequestFailed as error:
            print(f"{name}: FAILED {error.reason}")
            status = 2
            continue
        if prediction is None:
            print(f"{name}: STILL WAITING after {args.wait:.0f} s ({queue.status(ticket).attempts} attempt(s))")
            status = status or 3
            continue
        print(f"{name}: {describe(prediction)}, waited {prediction.queued_for:.1f} s")
    queue.close()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
