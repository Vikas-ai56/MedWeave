"""The hospital PC's client."""

from serving.client.client import (
    Credentials,
    InferenceClient,
    NotAnswered,
    Prediction,
    Rejected,
)

__all__ = ["Credentials", "InferenceClient", "NotAnswered", "Prediction", "Rejected"]
