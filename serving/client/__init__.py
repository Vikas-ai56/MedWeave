"""The hospital PC's client."""

from serving.client.client import (
    Credentials,
    InferenceClient,
    InvalidOutput,
    MissingReleasePlugs,
    NotAnswered,
    Prediction,
    Rejected,
)
from serving.client.durable import (
    DurableClient,
    QueuePolicy,
    RequestFailed,
    TicketStatus,
    UnknownTicket,
)

__all__ = [
    "Credentials",
    "DurableClient",
    "InferenceClient",
    "InvalidOutput",
    "MissingReleasePlugs",
    "NotAnswered",
    "Prediction",
    "QueuePolicy",
    "Rejected",
    "RequestFailed",
    "TicketStatus",
    "UnknownTicket",
]
