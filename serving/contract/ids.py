"""Content ids: SHA-256 of canonical JSON. A release id leaves out the release's own id and its time."""

import hashlib
import json
from typing import Any

from serving.contract.cards import (
    BackboneCard,
    CutContract,
    HeadCard,
    ModelCard,
    TailCard,
)


def content_id(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def contract_id(contract: CutContract) -> str:
    return content_id(contract.model_dump(mode="json"))


def release_id(
    model: ModelCard,
    contract: CutContract,
    backbone: BackboneCard,
    heads: tuple[HeadCard, ...],
    tails: tuple[TailCard, ...],
) -> str:
    parts = {
        "model": model.model_dump(mode="json"),
        "contract": contract.model_dump(mode="json"),
        "backbone": backbone.model_dump(mode="json"),
        "heads": [head.model_dump(mode="json") for head in heads],
        "tails": [tail.model_dump(mode="json") for tail in tails],
    }
    return content_id(parts)
