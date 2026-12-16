"""One hospital in a direct session: data owner for its own turns, compute provider for others.

A `Hospital` serves split steps on its own mutual-TLS port (`transport.server`) and trains its turns
through the provider's port (`transport.client`). Its private Head, Tail and optimizer state never
leave its state directory: an owner turn stages them under the contribution id
(`engine.staging`) and only `reconcile` promotes or discards them, from the control store's outcome.

The shared Backbone travels as C4 artifacts. A provider reads the parent Backbone by the digest the
control store's version record names, verified against its bytes, and returns its update as bytes
for the leader to replicate.

`up` stands for reachability. A lost hospital refuses every request with `SiteLost`; its port stops,
so an owner training through it gets `StepFailed`. `events(point, assignment, value)` is an optional
observer called at "provider-loaded" (Backbone fingerprint), "provider-step" (`time.monotonic()` after
each Forward or Backward the provider computes), "owner-loaded" (fingerprint of the private state the
owner starts from), "batches-started" / "batches-finished" (`time.monotonic()` when the owner's first
batch starts and its last step has returned) and "owner-staged" (the staged `Pending`). After "owner-staged"
the owner checks it is still up, so an observer can take it down between staging and reporting.

With `manifests` (the control store's `run`), every attempt trains the preset its run manifest pins
(T5.4): private layers, checkpoint loading, the provider's Backbone and the split-step schema of both
boundaries. An assignment naming another manifest is refused.
"""

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import grpc

from coordinator.artifacts.store import ArtifactStore
from coordinator.control.records import ArtifactManifest
from coordinator.engine.adapters import DEFAULT_ADAPTER, adapter_of
from coordinator.engine.fingerprint import (
    fingerprint,
    institution_checkpoint_state,
    institution_state,
)
from coordinator.engine.handlers import Site, load_institution, owner_batches
from coordinator.engine.manifest import Assignment, RunManifest
from coordinator.engine.staging import InstitutionCheckpoints, OutcomeSource, Settlement
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.session.payload import read_backbone, update_bytes
from coordinator.transport.client import RetryPolicy, SplitStepClient
from coordinator.transport.owner import run_owner_attempt
from coordinator.transport.server import SplitStepPeer, StepSchema, start_server
from coordinator.transport.tls import SiteTLS
from privacy import GaussianActivationNoise, derive_seed
from split_learning.compute_peer import ComputePeer
from split_learning.config import SplitModelConfig
from split_learning.training import Summary

Events = Callable[[str, Assignment, object], None]
Manifests = Callable[[str], RunManifest | None]  # run id -> its manifest (`ControlStore.run`)


class SiteLost(Exception):
    """A hospital stopped answering."""

    def __init__(self, site_id: str) -> None:
        super().__init__(f"{site_id} is unreachable")
        self.site_id = site_id


@dataclass(frozen=True)
class OwnerResult:
    """What an owner reports after staging: the staged state's digest and the work done."""

    assignment: Assignment
    private_digest: str
    summary: Summary


class Hospital:
    def __init__(
        self,
        site: Site,
        tls: SiteTLS,
        settings: RunSettings,
        artifacts: ArtifactStore,
        policy: RetryPolicy,
        events: Events | None = None,
        manifests: Manifests | None = None,
        listen: str = "127.0.0.1:0",
        advertise: str | None = None,
    ) -> None:
        """`listen` is the split-step port's bind address (`host:port`, port 0 for any); `advertise` is the
        host other sites dial, by default the bind host. Peers check the certificate's site id, not the address."""
        if tls.site_id != site.institution_id:
            raise ValueError(f"certificate is for {tls.site_id}, the site is {site.institution_id}")
        self.site, self.tls, self.settings, self.artifacts, self.policy = site, tls, settings, artifacts, policy
        self.events = events or (lambda point, assignment, value: None)
        self.manifests = manifests
        self.listen, self.advertise = listen, advertise or listen.rsplit(":", 1)[0]
        self._runs: dict[str, RunManifest] = {}
        self.schema = StepSchema(settings.batch_size, MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape)
        self.provider = SplitStepPeer(site_id=site.institution_id)
        self.checkpoints = InstitutionCheckpoints(site)
        self.up = False
        self._server: grpc.Server | None = None
        self.port: int | None = None
        self.restore()

    @property
    def site_id(self) -> str:
        return self.site.institution_id

    @property
    def address(self) -> str:
        return f"{self.advertise}:{self.port}"

    def restore(self) -> None:
        """Reachable again: serve split steps on a fresh port."""
        if self._server is None:
            self._server, self.port = start_server(self.provider, address=self.listen, tls=self.tls)
        self.up = True

    def lose(self) -> None:
        """Unreachable: refuse requests and close the split-step port. Local state stays on disk."""
        self.up = False
        if self._server is not None:
            self._server.stop(None)
            self._server = None

    # provider

    def provide(self, assignment: Assignment, parent: ArtifactManifest) -> None:
        """Load the parent Backbone from its verified artifact and open the attempt on this port."""
        self._check_up()
        model, schema = self.run_model(assignment)
        state = read_backbone(self.artifacts.read(parent.digest), assignment.run_id, int(assignment.base_version))
        peer = ComputePeer(model, self.settings.optimizer_at(assignment.learning_rate))
        peer.load_backbone(state, assignment.base_version)
        for name in ("forward", "backward"):
            step = getattr(peer, name)

            def timed(batch_id, tensor, version, _step=step):
                result = _step(batch_id, tensor, version)
                self.events("provider-step", assignment, time.monotonic())
                return result

            setattr(peer, name, timed)
        self.provider.open_attempt(assignment, peer, schema)
        self.events("provider-loaded", assignment, fingerprint(state))

    def deliver_update(self, assignment: Assignment) -> bytes:
        """The attempt's Backbone update as artifact bytes, once every step has run."""
        self._check_up()
        if self.provider.assignment != assignment:
            raise ValueError(f"{assignment.contribution_id} is not the attempt open on {self.site_id}")
        return update_bytes(assignment.contribution_id, self.provider.backbone_update())

    # owner

    def own(self, assignment: Assignment, provider_address: str, timeout: float = 30.0) -> OwnerResult:
        """Train the turn through the provider from the committed private state, then stage the result."""
        self._check_up()
        me = self.site_id
        if assignment.owner_id != me:
            raise ValueError(f"{me} cannot own {assignment.contribution_id}, assigned to {assignment.owner_id}")
        model, _ = self.run_model(assignment)
        institution = load_institution(self.site, self.settings, assignment.learning_rate, model)
        self.events("owner-loaded", assignment, fingerprint(institution_state(institution)))
        noise = GaussianActivationNoise(self.settings.noise_std, derive_seed(self.settings.noise_seed, me, assignment.round_number))
        batches = self._timed(assignment, owner_batches(self.site, self.settings, assignment.as_turn(timeout), institution))
        with SplitStepClient.connect_tls(provider_address, assignment.provider_id, self.tls, policy=self.policy) as client:
            summary = run_owner_attempt(institution, batches, client.attempt(assignment), noise)
        self.events("batches-finished", assignment, time.monotonic())
        pending = self.checkpoints.stage(assignment.contribution_id, assignment.base_version, institution)
        self.events("owner-staged", assignment, pending)
        self._check_up()
        return OwnerResult(assignment, fingerprint(institution_state(institution)), summary)

    def reconcile(self, outcomes: OutcomeSource) -> dict[str, Settlement]:
        """Settle every staged contribution from the authoritative outcomes."""
        self._check_up()
        return self.checkpoints.recover(outcomes)

    def staged_digest(self, contribution_id: str) -> str | None:
        """Fingerprint of the private state staged for `contribution_id`, as reported in `private_digest`."""
        self._check_up()
        pending = self.checkpoints.find(contribution_id)
        return None if pending is None else fingerprint(institution_checkpoint_state(pending.path))

    def committed_fingerprint(self) -> str | None:
        """Fingerprint of the committed private checkpoint, or None before the first promotion."""
        if not self.site.checkpoint.exists():
            return None
        return fingerprint(institution_checkpoint_state(self.site.checkpoint))

    def run_model(self, assignment: Assignment) -> tuple[SplitModelConfig, StepSchema]:
        """The run's preset and split-step schema, resolved from its manifest (`adapters.adapter_of`).

        Without a manifest source the hospital trains the default preset (v1). With one, an assignment
        that names another manifest than its run's is refused before any model is built.
        """
        if self.manifests is None:
            return DEFAULT_ADAPTER.config, self.schema
        manifest = self._runs.get(assignment.run_id) or self.manifests(assignment.run_id)
        if manifest is None:
            raise ValueError(f"run {assignment.run_id} is not open")
        self._runs[assignment.run_id] = manifest  # a run's manifest never changes
        if assignment.manifest_id != manifest.manifest_id:
            raise ValueError(f"{assignment.contribution_id} names manifest {assignment.manifest_id[:12]}, the run's is {manifest.manifest_id[:12]}")
        return adapter_of(manifest).config, StepSchema.from_manifest(manifest)

    def _timed(self, assignment: Assignment, batches: Iterable) -> Iterator:
        for index, batch in enumerate(batches):
            if index == 0:
                self.events("batches-started", assignment, time.monotonic())
            yield batch

    def _check_up(self) -> None:
        if not self.up:
            raise SiteLost(self.site_id)
