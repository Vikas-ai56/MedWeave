"""What the coordinator and institutions say to each other through Flower.

Flower carries control only: registration, "start your turn" instructions,
the Backbone checkpoint in both directions, the end-of-round evaluation
request (Backbone out, each institution's held-out metrics back), and the
settlement that tells a data owner its staged Head and Tail were committed. Per-batch
tensors go through the relay instead (see `coordinator.relay`).

The values themselves are plain types from `coordinator.engine.turn`; this
module only names the messages and converts to and from Flower records.
"""

from dataclasses import asdict

from flwr.app import ConfigRecord, MessageType

from coordinator.engine.turn import DEFAULT_LEARNING_RATE, MODEL_CONFIG, TurnAssignment

__all__ = [
    "BACKBONE",
    "DEFAULT_LEARNING_RATE",
    "EVALUATE_HELD_OUT",
    "EVALUATION",
    "INFO",
    "INSTITUTION_ID",
    "LIST_PENDING",
    "METRICS",
    "MODEL_CONFIG",
    "PENDING",
    "REGISTER",
    "SETTLE",
    "SETTLEMENT",
    "TRAIN_AS_OWNER",
    "TRAIN_AS_PEER",
    "TURN",
    "UPDATE",
    "TurnInfo",
]

REGISTER = f"{MessageType.QUERY}.register"
TRAIN_AS_PEER = f"{MessageType.TRAIN}.peer"
TRAIN_AS_OWNER = f"{MessageType.TRAIN}.owner"
EVALUATE_HELD_OUT = f"{MessageType.EVALUATE}.held_out"
SETTLE = f"{MessageType.QUERY}.settle"
LIST_PENDING = f"{MessageType.QUERY}.pending"

# RecordDict keys
TURN = "turn"
BACKBONE = "backbone"
UPDATE = "update"
METRICS = "metrics"
EVALUATION = "evaluation"
INFO = "info"
SETTLEMENT = "settlement"
PENDING = "pending"
INSTITUTION_ID = "institution-id"


class TurnInfo(TurnAssignment):
    """A `TurnAssignment` as it travels in a ConfigRecord."""

    def to_record(self) -> ConfigRecord:
        return ConfigRecord({key: value for key, value in asdict(self).items() if value is not None})

    @classmethod
    def from_record(cls, record: ConfigRecord) -> "TurnInfo":
        return cls(
            round_number=int(record["round_number"]),
            owner_id=str(record["owner_id"]),
            peer_id=str(record["peer_id"]),
            backbone_version=str(record["backbone_version"]),
            relay_url=str(record["relay_url"]),
            num_batches=int(record["num_batches"]),
            timeout=float(record["timeout"]),
            learning_rate=float(record["learning_rate"]),
            sampler_cursor=int(record["sampler_cursor"]) if "sampler_cursor" in record else None,
            contribution_id=str(record["contribution_id"]) if "contribution_id" in record else None,
        )
