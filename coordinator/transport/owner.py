"""The data owner's training turn over the split-step client: `train_batches` with a remote Backbone.

Per batch, as in `split_learning.training.train_step`: Head forward, noise, Backbone forward at the
provider, Tail step, Backbone backward at the provider, Head backward. The noise is applied by
`AttemptClient.forward` exactly once per batch, also when the request has to be resent.
"""

from collections.abc import Iterable

from coordinator.transport.client import AttemptClient, Perturb
from split_learning.institution import Institution, StepMetrics
from split_learning.training import Batch, Summary, summarize


def run_owner_attempt(
    institution: Institution, batches: Iterable[Batch], steps: AttemptClient, perturb: Perturb | None = None
) -> Summary:
    """Train every batch through the provider; on any failure drop the pending batch and re-raise."""
    institution.train()
    results: list[StepMetrics] = []
    try:
        for sequence, (inputs, labels) in enumerate(batches):
            batch_id = f"{steps.assignment.contribution_id}/{sequence}"
            activations = institution.head_forward(batch_id, inputs)
            output = steps.forward(sequence, activations, perturb=perturb)
            tail = institution.tail_step(batch_id, output, labels)
            institution.head_backward(batch_id, steps.backward(sequence, tail.gradient))
            results.append(tail.metrics)
    except Exception:
        institution.discard_pending()
        raise
    return summarize(results)
