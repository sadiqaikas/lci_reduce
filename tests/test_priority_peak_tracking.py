"""Peak witnesses and near-tie counts must not depend on context order."""
from itertools import permutations

import pytest

from lca_flowkit import priority as flowkit
from lci_reduce import flow_priority as legacy
from lci_reduce.models import FlowInfo


@pytest.fixture(params=[legacy, flowkit], ids=["legacy", "flowkit"])
def backend(request):
    return request.param


def _aggregate(backend):
    if backend is legacy:
        flow = FlowInfo("f", "Flow", "ELEMENTARY_FLOW", "", True, {})
        return backend._FlowAggregate(flow)
    return backend._FlowAggregate("f", "Flow", "", "", "kg")


def _add(backend, aggregate, name, share, tolerance):
    backend._update_peak_exposure(
        aggregate,
        exposure=share,
        context_key=(name, "method", "category", "exact", "+"),
        context_names=(name, "Method", "Category", "exact", "exact", "+"),
        tol=tolerance,
    )


@pytest.mark.parametrize("values", [
    [("A", 0.5), ("Z", 0.5000000000005)],
    [("A", 0.5), ("B", 0.50000000000075), ("C", 0.5000000000015)],
    [("Z", 0.5), ("A", 0.5), ("B", 0.4999999999995)],
    [("A", 0.5), ("B", 0.5000000000005), ("C", 0.9), ("D", 0.8999999999995)],
    [("A", 1e-20), ("B", 2e-20)],
    [("A", 0.7)],
])
@pytest.mark.parametrize("tolerance", [0.0, 1e-12])
def test_peak_statistics_match_full_context_calculation(backend, values, tolerance):
    maximum = max(value for _, value in values)
    witness = min(name for name, value in values if value == maximum)
    outside = max((value for name, value in values if name != witness), default=0.0)
    ties = sum(maximum - value <= tolerance for _, value in values)
    for order in permutations(values):
        aggregate = _aggregate(backend)
        for name, value in order:
            _add(backend, aggregate, name, value, tolerance)
        # Strict equality deliberately catches errors hidden by pytest.approx.
        assert aggregate.exposure_max == maximum
        assert aggregate.peak_process_id == witness
        assert aggregate.peak_process_name == witness
        assert dict(values)[aggregate.peak_process_id] == aggregate.exposure_max
        assert aggregate.outside_peak_context_max == outside
        assert aggregate.peak_tie_count == ties
        assert 0 <= aggregate.outside_peak_context_max <= aggregate.exposure_max <= 1


def test_repeated_context_is_not_an_additional_tie(backend):
    aggregate = _aggregate(backend)
    for name, value in [("A", 0.5), ("A", 0.5), ("B", 0.5000000000005), ("B", 0.5000000000005)]:
        _add(backend, aggregate, name, value, 1e-12)
    assert aggregate.peak_tie_count == 2
    assert aggregate.peak_process_id == "B"
    assert aggregate.outside_peak_context_max == 0.5


def test_zero_share_leaves_witness_empty(backend):
    aggregate = _aggregate(backend)
    _add(backend, aggregate, "A", 0.0, 1e-12)
    assert aggregate.exposure_max == 0.0
    assert aggregate.outside_peak_context_max == 0.0
    assert aggregate.peak_tie_count == 0
    assert aggregate.peak_cf_context_id == ""
