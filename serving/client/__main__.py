"""`python -m serving.client <release> --site <site> --node host:port [--node ...] --authority ca.crt
--cert d.crt --key d.key --inputs-npz samples.npz` runs named model inputs through the nodes and prints
each answer, the node that gave it and the time taken. NPZ fields are Head input names; each field's first
dimension is the sample dimension. For one request, use repeatable `--input NAME=FILE.npy` options.

With `--queue FOLDER` the requests go through the durable queue instead: each input tensor is saved under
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
    InvalidOutput,
    NotAnswered,
    Prediction,
    Rejected,
)
from serving.client.distribution import install_latest_release
from serving.client.durable import DurableClient, RequestFailed
from serving.contract import RequestClass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.client")
    parser.add_argument("release", type=Path, nargs="?", help="installed release folder; omit to bootstrap from S3 using --model")
    parser.add_argument("--site", required=True)
    parser.add_argument("--node", action="append", required=True, help="host:port, in order of preference; repeatable")
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--inputs-npz", type=Path, help="NPZ fields named for the Head inputs; first dimension is samples")
    input_group.add_argument("--images", type=Path, help=argparse.SUPPRESS)  # legacy PathMNIST smoke input
    parser.add_argument("--input", action="append", default=[], metavar="NAME=FILE.npy", help="one named Head input; repeat for multi-input models")
    parser.add_argument("--count", type=int, help="maximum samples from --inputs-npz; defaults to all samples")
    parser.add_argument("--deadline", type=float, default=5.0)
    parser.add_argument("--class", dest="request_class", choices=[c.value for c in RequestClass], default="routine")
    parser.add_argument("--queue", type=Path, help="keep requests in this folder so they survive restarts and outages")
    parser.add_argument("--plug-store", type=Path, help="release-id directory of locally installed plug bundles; refresh queued work from Status")
    parser.add_argument("--submit-only", action="store_true", help="with --queue: accept the requests and exit")
    parser.add_argument("--collect", action="store_true", help="with --queue: deliver what is waiting, submit nothing new")
    parser.add_argument("--wait", type=float, default=60.0, help="with --queue: seconds to wait for answers")
    parser.add_argument("--head")
    parser.add_argument("--tail")
    parser.add_argument("--model", help="model name when bootstrapping the latest release from S3")
    parser.add_argument("--artifact-shared-bucket", help="this region's existing shared artifact bucket")
    parser.add_argument("--artifact-private-bucket", help="this hospital's existing private plug bucket")
    parser.add_argument("--artifact-prefix", default="medweave/inference")
    parser.add_argument("--aws-region", help="AWS region for S3 artifact retrieval")
    args = parser.parse_args(argv)
    credentials = Credentials(args.authority, args.cert, args.key)
    plug_store = args.plug_store or Path.home() / ".medweave" / "serving" / "plugs"
    shared_bucket = args.artifact_shared_bucket
    private_bucket = args.artifact_private_bucket
    if args.release is None:
        if not args.model or not shared_bucket or not private_bucket:
            parser.error("S3 bootstrap needs --model, --artifact-shared-bucket, and --artifact-private-bucket")
        args.release = install_latest_release(
            args.model,
            args.site,
            tuple(args.node),
            credentials,
            shared_bucket,
            plug_store,
            private_bucket=private_bucket,
            region=args.aws_region,
            prefix=args.artifact_prefix,
        )
    manifest = read_release(args.release)
    if args.model is not None and manifest.model.model_name != args.model:
        parser.error("--model does not match the selected release")
    head = args.head or next(card.name for card in manifest.heads if card.site_id == args.site)
    tail = args.tail or next(card.name for card in manifest.tails if card.site_id == args.site)
    client = InferenceClient(
        args.release,
        args.site,
        head,
        tail,
        args.node,
        credentials,
        artifact_bucket=shared_bucket,
        artifact_private_bucket=private_bucket,
        artifact_prefix=args.artifact_prefix,
        aws_region=args.aws_region,
    )
    args.plug_store = plug_store
    input_names = tuple(spec.name for spec in client.plugs.head_card.inputs)
    inputs = load_requests(args, input_names)
    if args.queue is not None:
        if not inputs and not args.collect:
            parser.error("provide --inputs-npz or one or more --input options when submitting to the queue")
        status = run_queued(args, client, inputs)
        client.close()
        return status
    if not inputs:
        parser.error("provide --inputs-npz or one or more --input options")
    status = 0
    for index, sample in enumerate(inputs):
        started = time.monotonic()
        try:
            prediction = client.predict(sample, deadline=args.deadline, request_class=RequestClass(args.request_class))
        except Rejected as error:
            print(f"request {index}: REFUSED {error}")
            status = 2
            continue
        except NotAnswered as error:
            print(f"request {index}: NOT ANSWERED {error}")
            status = status or 3
            continue
        except InvalidOutput:
            print(f"request {index}: FAILED invalid output")
            status = 2
            continue
        print(f"request {index}: {describe(prediction)}, {1000 * (time.monotonic() - started):.0f} ms")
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


def run_queued(args: argparse.Namespace, client: InferenceClient, inputs: list[dict[str, np.ndarray]]) -> int:
    queue = DurableClient(
        client,
        args.queue / "queue.sqlite",
        on_alert=lambda ticket, request_class, reason: print(f"ALERT {request_class.value} request {ticket[:8]}: {reason}"),
        start=not args.submit_only,
        plug_store=args.plug_store,
    )
    labels: dict[str, str] = {}
    if not args.collect:
        folder = args.queue / "inputs"
        folder.mkdir(parents=True, exist_ok=True)
        for index, sample in enumerate(inputs):
            references = {}
            for name, value in sample.items():
                path = folder / f"request-{index}-{name}.npy"
                np.save(path, value, allow_pickle=False)
                references[name] = path
            ticket = queue.submit(references, RequestClass(args.request_class))
            labels[ticket] = f"request {index}"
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


def load_requests(args: argparse.Namespace, input_names: tuple[str, ...]) -> list[dict[str, np.ndarray]]:
    """Load generic named tensors, with a compatibility path for the original PathMNIST demo CLI."""
    archive_path = args.inputs_npz or args.images
    if archive_path is not None:
        with np.load(archive_path, allow_pickle=False) as archive:
            if args.images is not None:
                arrays = {input_names[0]: archive["test_images"]}
            else:
                missing = set(input_names) - set(archive.files)
                if missing:
                    raise ValueError(f"NPZ is missing Head input fields: {sorted(missing)}")
                arrays = {name: archive[name] for name in input_names}
        lengths = {len(values) for values in arrays.values()}
        if len(lengths) != 1:
            raise ValueError("all input arrays must have the same sample count")
        total = next(iter(lengths), 0)
        count = total if args.count is None else min(args.count, total)
        if count < 1:
            raise ValueError("the selected input set must contain at least one sample")
        return [{name: values[index : index + 1] for name, values in arrays.items()} for index in range(count)]
    if args.input:
        values = {}
        for assignment in args.input:
            if "=" not in assignment:
                raise ValueError("--input must use NAME=FILE.npy")
            name, filename = assignment.split("=", 1)
            if not name or name in values:
                raise ValueError(f"duplicate or empty input name: {name!r}")
            values[name] = np.load(filename, allow_pickle=False)
        if set(values) != set(input_names):
            raise ValueError(f"--input names must match Head inputs: {', '.join(input_names)}")
        return [values]
    if args.collect:
        return []
    return []


if __name__ == "__main__":
    raise SystemExit(main())
