"""Reads a successor needs to recover a session (C5), written once for every backend.

A backend test module subclasses `RecoveryContract` and provides the same `backend` fixture as for
`ControlStoreContract`. `contract.py` itself is unchanged.
"""

import pytest
from contract import (
    MANIFEST,
    RUN,
    admitted,
    artifact,
    assignment,
    evidence,
    publication,
)

from coordinator.control.records import AdmittedContribution, Verdict


class RecoveryContract:
    @pytest.fixture
    def backend(self):
        raise NotImplementedError("a backend test module provides `backend`")

    def test_admitted_returns_the_contribution_and_its_evidence_to_any_connection(self, backend):
        leader = backend.connect()
        fence = leader.acquire_leadership("hospital-a")
        assert leader.open_run(fence, MANIFEST, artifact("v0")).verdict is Verdict.RECORDED
        made = admitted(leader, fence, "hospital-a")
        pending = assignment(fence, "hospital-b")
        leader.assign(fence, pending)

        successor = backend.connect()  # a new connection, as a successor leader would open
        assert successor.admitted(RUN, made.contribution_id) == AdmittedContribution(made, evidence(made))
        assert successor.admitted(RUN, pending.contribution_id) is None  # assigned, never admitted
        assert successor.admitted("no-such-run", made.contribution_id) is None

        assert leader.publish(fence, publication(0, [made])).verdict is Verdict.RECORDED
        assert successor.admitted(RUN, made.contribution_id) == AdmittedContribution(made, evidence(made))  # kept once consumed
