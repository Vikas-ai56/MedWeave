from coordinator.scheduling.adaptive import AdaptiveScheduler


def test_equal_costs_preserve_the_full_preferred_ring() -> None:
    sites = ["inst-1", "inst-2", "inst-3", "inst-4"]
    ring = dict(zip(sites, sites[1:] + sites[:1]))

    placement = AdaptiveScheduler().place(sites, sites, ring)

    assert placement.pairs == tuple(ring.items())
    assert placement.skipped_owners == ()


def test_scarce_provider_goes_to_the_owner_that_waited() -> None:
    scheduler = AdaptiveScheduler()
    owners = ["a", "b"]
    preferred = {"a": "c", "b": "c"}

    first = scheduler.place(owners, ["c"], preferred)
    second = scheduler.place(owners, ["c"], preferred)

    assert len(first.pairs) == len(second.pairs) == 1
    assert second.pairs == ((first.skipped_owners[0], "c"),)
    assert second.skipped_owners == (first.pairs[0][0],)
