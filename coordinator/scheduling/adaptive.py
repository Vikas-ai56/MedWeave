"""Adaptive owner/provider placement for concurrent synchronous rounds.

The scheduler first maximizes the number of feasible owner/provider pairs. Among
maximum-size matchings it favors owners that have waited longer, then minimizes
the measured end-to-end time of the pairs. Before timing data exists, the task's
original deterministic provider is the tie-break preference.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Placement:
    pairs: tuple[tuple[str, str], ...]
    skipped_owners: tuple[str, ...]
    estimates: tuple[tuple[str, str, float], ...]


@dataclass
class _Edge:
    to: int
    reverse: int
    capacity: int
    cost: float


@dataclass
class AdaptiveScheduler:
    """In-memory placement history for one session/coordinator process."""

    history_alpha: float = 0.35
    owner_wait: dict[str, int] = field(default_factory=dict)
    pair_seconds: dict[tuple[str, str], float] = field(default_factory=dict)
    pair_failures: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))

    def observe(
        self,
        owner: str,
        provider: str,
        elapsed_seconds: float,
        succeeded: bool,
        progressed: bool | None = None,
    ) -> None:
        """Update pair timing and owner wait age after the window settles."""
        pair = (owner, provider)
        if succeeded and elapsed_seconds >= 0:
            previous = self.pair_seconds.get(pair)
            self.pair_seconds[pair] = elapsed_seconds if previous is None else (
                self.history_alpha * elapsed_seconds + (1 - self.history_alpha) * previous
            )
        else:
            self.pair_failures[pair] += 1
        if progressed is True:
            self.owner_wait[owner] = 0
        elif progressed is False:
            self.owner_wait[owner] = self.owner_wait.get(owner, 0) + 1

    def place(
        self,
        owners: Iterable[str],
        providers: Iterable[str],
        preferred_provider: dict[str, str],
        provider_probe_seconds: dict[str, float] | None = None,
        owner_probe_seconds: dict[str, float] | None = None,
    ) -> Placement:
        owner_ids = list(dict.fromkeys(owners))
        provider_ids = list(dict.fromkeys(providers))
        provider_probe_seconds = provider_probe_seconds or {}
        owner_probe_seconds = owner_probe_seconds or {}
        if not owner_ids or not provider_ids:
            for owner in owner_ids:
                self.owner_wait[owner] = self.owner_wait.get(owner, 0) + 1
            return Placement((), tuple(owner_ids), ())

        source = 0
        owner_start = 1
        provider_start = owner_start + len(owner_ids)
        sink = provider_start + len(provider_ids)
        graph: list[list[_Edge]] = [[] for _ in range(sink + 1)]

        def add_edge(start: int, end: int, capacity: int, cost: float) -> _Edge:
            forward = _Edge(end, len(graph[end]), capacity, cost)
            backward = _Edge(start, len(graph[start]), 0, -cost)
            graph[start].append(forward)
            graph[end].append(backward)
            return forward

        owner_node = {owner: owner_start + i for i, owner in enumerate(owner_ids)}
        provider_node = {provider: provider_start + i for i, provider in enumerate(provider_ids)}
        pair_costs: dict[tuple[str, str], float] = {}
        fallback = self._fallback_seconds()
        for owner in owner_ids:
            for provider in provider_ids:
                if owner == provider:
                    continue
                pair = (owner, provider)
                estimate = self.pair_seconds.get(pair, fallback)
                # A prior failed pair is deprioritized if it becomes reachable
                # again. Probe time is a small measured control-plane cost.
                estimate += self.pair_failures.get(pair, 0) * max(5.0, fallback * 2)
                estimate += owner_probe_seconds.get(owner, 0.0) + provider_probe_seconds.get(provider, 0.0)
                # Preserve the original schedule for otherwise equal estimates.
                if provider != preferred_provider.get(owner):
                    estimate += 1e-6
                pair_costs[pair] = estimate

        max_flow = min(len(owner_ids), len(provider_ids))
        age_weight = (max_flow + 1) * (max(pair_costs.values(), default=0.0) + 1.0)
        for owner in owner_ids:
            # Maximum flow decides cohort size first. This reward then makes a
            # one-round wait-age difference outweigh any possible pair-cost gain.
            age = self.owner_wait.get(owner, 0)
            add_edge(source, owner_node[owner], 1, -age * age_weight)
        for provider in provider_ids:
            add_edge(provider_node[provider], sink, 1, 0.0)

        pair_edges = {
            (owner, provider): add_edge(owner_node[owner], provider_node[provider], 1, cost)
            for (owner, provider), cost in pair_costs.items()
        }

        # Successive shortest augmenting paths yield a maximum-cardinality,
        # minimum-cost bipartite matching. Bellman-Ford handles reverse edges
        # and the owner-age preference without extra dependencies.
        while True:
            distance = [float("inf")] * len(graph)
            previous: list[tuple[int, int] | None] = [None] * len(graph)
            distance[source] = 0.0
            for _ in range(len(graph) - 1):
                changed = False
                for node, edges in enumerate(graph):
                    if distance[node] == float("inf"):
                        continue
                    for edge_index, edge in enumerate(edges):
                        candidate = distance[node] + edge.cost
                        if edge.capacity and candidate < distance[edge.to] - 1e-12:
                            distance[edge.to] = candidate
                            previous[edge.to] = (node, edge_index)
                            changed = True
                if not changed:
                    break
            if previous[sink] is None:
                break
            node = sink
            while node != source:
                prior, edge_index = previous[node]  # type: ignore[misc]
                edge = graph[prior][edge_index]
                edge.capacity -= 1
                graph[node][edge.reverse].capacity += 1
                node = prior

        pairs = tuple((owner, provider) for owner in owner_ids for provider in provider_ids
                      if (edge := pair_edges.get((owner, provider))) is not None and edge.capacity == 0)
        selected = {owner for owner, _ in pairs}
        skipped = tuple(owner for owner in owner_ids if owner not in selected)
        for owner in owner_ids:
            self.owner_wait[owner] = 0 if owner in selected else self.owner_wait.get(owner, 0) + 1
        estimates = tuple((owner, provider, self.estimated_seconds(owner, provider, owner_probe_seconds, provider_probe_seconds))
                          for owner, provider in pairs)
        return Placement(pairs, skipped, estimates)

    def estimated_seconds(
        self,
        owner: str,
        provider: str,
        owner_probe_seconds: dict[str, float] | None = None,
        provider_probe_seconds: dict[str, float] | None = None,
    ) -> float:
        fallback = self._fallback_seconds()
        pair = (owner, provider)
        return (
            self.pair_seconds.get(pair, fallback)
            + self.pair_failures.get(pair, 0) * max(5.0, fallback * 2)
            + (owner_probe_seconds or {}).get(owner, 0.0)
            + (provider_probe_seconds or {}).get(provider, 0.0)
        )

    def _fallback_seconds(self) -> float:
        if not self.pair_seconds:
            return 0.0
        return sum(self.pair_seconds.values()) / len(self.pair_seconds)
