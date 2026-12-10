"""`python -m serving.client <release> --site inst-1 --node host:port [--node ...] --authority ca.crt --cert d.crt
--key d.key --images pathmnist.npz --count 5` classifies test images through the nodes and prints each answer,
the node that gave it and the time taken. Exit code 2 if a request was refused, 3 if none answered in time."""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from serving.artifacts import read_release
from serving.client.client import Credentials, InferenceClient, NotAnswered, Rejected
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
    parser.add_argument("--head")
    parser.add_argument("--tail")
    args = parser.parse_args(argv)
    manifest = read_release(args.release)
    head = args.head or next(card.name for card in manifest.heads if card.site_id == args.site)
    tail = args.tail or next(card.name for card in manifest.tails if card.site_id == args.site)
    client = InferenceClient(args.release, args.site, head, tail, args.node, Credentials(args.authority, args.cert, args.key))
    input_name = client.plugs.head_card.inputs[0].name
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
        name, values = next(iter(prediction.outputs.items()))
        labels = prediction.labels.get(name)
        top = int(values.argmax())
        shown = labels[top] if labels else f"value {top}"
        print(
            f"image {index}: {shown} ({float(values.flat[top]):.3f}) via {prediction.node} "
            f"as {prediction.served_class} after {prediction.attempts} attempt(s), {1000 * (time.monotonic() - started):.0f} ms, release {prediction.release_id[:12]}"
        )
    client.close()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
