"""Flower ClientApp run by every institution's SuperNode.

Each SuperNode is started with `--node-config 'institution-id="inst-N"'`. In a
turn it is told to act as either the data owner or the compute peer. After each
round it evaluates its own Head and Tail with the latest Backbone on a public
held-out split, locally, and reports only the metrics.

The handlers here only translate: they read the institution id, run settings
and local paths from Flower's `Context` and the environment, call the matching
function in `coordinator.engine.handlers`, and put the result in a reply. What
each role does is documented there.

Local state goes to `$MEDWEAVE_STATE_DIR` (default `~/.medweave`), data comes from
`$MEDWEAVE_DATA_DIR`. For an https:// relay, MEDWEAVE_TLS_CA names the CA
certificate that signed the coordinator's certificate; the relay is verified
against it.
"""

import os
from pathlib import Path

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

from coordinator.engine.handlers import (
    Site,
    compute_as_peer,
    evaluate_held_out,
    pending_contributions,
    settle_contribution,
    train_as_owner,
)
from coordinator.engine.staging import ABORTED, OutcomeKind, committed
from coordinator.engine.turn import EvaluationRequest, RunSettings
from coordinator.flower_app import protocol
from coordinator.flower_app.protocol import TurnInfo
from coordinator.relay.transport import RelayClient, ca_from_env
from institution_data import default_data_dir

app = ClientApp()


def state_dir() -> Path:
    """Where this machine keeps its local state (Head/Tail checkpoints)."""
    return Path(os.environ.get("MEDWEAVE_STATE_DIR", Path.home() / ".medweave"))


def institution_id(context: Context) -> str:
    try:
        return str(context.node_config[protocol.INSTITUTION_ID])
    except KeyError:
        raise ValueError(f"SuperNode was started without --node-config '{protocol.INSTITUTION_ID}=...'") from None


def local_site(context: Context) -> Site:
    return Site(institution_id(context), state_dir(), default_data_dir())


def relay_for(turn: TurnInfo) -> RelayClient:
    return RelayClient(turn.relay_url, ca_from_env())


@app.query("register")
def register(msg: Message, context: Context) -> Message:
    info = ConfigRecord({protocol.INSTITUTION_ID: institution_id(context)})
    return Message(RecordDict({protocol.INFO: info}), reply_to=msg)


@app.train("peer")
def compute_for_peer(msg: Message, context: Context) -> Message:
    turn = TurnInfo.from_record(msg.content[protocol.TURN])
    update = compute_as_peer(
        local_site(context),
        turn,
        msg.content[protocol.BACKBONE].to_torch_state_dict(),
        RunSettings.from_mapping(context.run_config),
        relay_for(turn),
    )
    content = RecordDict(
        {
            protocol.BACKBONE: ArrayRecord(torch_state_dict=update.state_dict),
            protocol.UPDATE: ConfigRecord({"base_version": update.base_version, "num_batches": update.num_batches}),
        }
    )
    return Message(content, reply_to=msg)


@app.train("owner")
def train_own_data(msg: Message, context: Context) -> Message:
    turn = TurnInfo.from_record(msg.content[protocol.TURN])
    report = train_as_owner(local_site(context), turn, RunSettings.from_mapping(context.run_config), relay_for(turn))
    return Message(RecordDict({protocol.METRICS: MetricRecord(report.as_metrics())}), reply_to=msg)


@app.query("settle")
def settle_pending(msg: Message, context: Context) -> Message:
    """Promote (or discard) the staged Head and Tail of a contribution whose outcome the coordinator sends."""
    record = msg.content[protocol.SETTLEMENT]
    kind = OutcomeKind(str(record["outcome"]))
    if kind is OutcomeKind.UNKNOWN:
        raise ValueError("a settlement must carry a known outcome")
    outcome = committed(int(record["version"])) if kind is OutcomeKind.COMMITTED else ABORTED
    result = settle_contribution(local_site(context), str(record["contribution_id"]), outcome)
    return Message(RecordDict({protocol.SETTLEMENT: ConfigRecord({"result": str(result)})}), reply_to=msg)


@app.query("pending")
def report_pending(msg: Message, context: Context) -> Message:
    """List the staged contributions this institution has not settled, so the coordinator can settle them."""
    staged = pending_contributions(local_site(context))
    record = ConfigRecord(
        {
            "contribution_ids": [pending.contribution_id for pending in staged],
            "base_versions": [pending.base_version for pending in staged],
        }
    )
    return Message(RecordDict({protocol.PENDING: record}), reply_to=msg)


@app.evaluate("held_out")
def evaluate_locally(msg: Message, context: Context) -> Message:
    record = msg.content[protocol.EVALUATION]
    request = EvaluationRequest(str(record["backbone_version"]), str(record["split"]), int(record["batch_size"]))
    summary = evaluate_held_out(
        local_site(context),
        request,
        msg.content[protocol.BACKBONE].to_torch_state_dict(),
        RunSettings.from_mapping(context.run_config),
    )
    metrics = MetricRecord({"loss": summary.loss, "accuracy": summary.accuracy, "num_samples": summary.num_samples})
    return Message(RecordDict({protocol.METRICS: metrics}), reply_to=msg)
