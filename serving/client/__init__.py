"""The hospital PC's client."""

from serving.client.client import (
    Credentials,
    InferenceClient,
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
    "NotAnswered",
    "Prediction",
    "QueuePolicy",
    "Rejected",
    "RequestFailed",
    "TicketStatus",
    "UnknownTicket",
]
