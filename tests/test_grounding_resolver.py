"""Grounding requires distinct support from an injected, offline resolver."""
import pytest

from honest_confidence.grounding import is_grounded


@pytest.mark.parametrize("refs,min_endpoints,expected", [
    pytest.param(["source-alpha", "source-beta"], 2, True, id="two-resolved"),
    pytest.param(["source-alpha", "source-missing"], 2, False, id="one-unresolved"),
    pytest.param(["source-alpha", "source-alpha"], 2, False, id="duplicate"),
    pytest.param(["source-alpha", " SOURCE-ALPHA "], 2, False, id="normalized-duplicate"),
    pytest.param(["source-alpha", "source-beta", "source-alpha"], 3, False,
                 id="three-citations-two-distinct"),
    pytest.param(["source-alpha", "source-beta", "source-gamma"], 3, True,
                 id="three-resolved"),
])
def test_grounding_requires_distinct_resolved_support(refs, min_endpoints, expected):
    real_refs = {"source-alpha", " SOURCE-ALPHA ", "source-beta", "source-gamma"}

    grounded, _ = is_grounded(
        "A fictional claim.", refs, resolver=lambda ref: ref in real_refs,
        min_endpoints=min_endpoints,
    )

    assert grounded is expected


@pytest.mark.parametrize("blank", ["", " \t\n", None])
def test_blank_references_do_not_reach_resolver_or_count_as_support(blank):
    calls = []

    def resolver(ref):
        calls.append(ref)
        return True

    grounded, _ = is_grounded(
        "A fictional claim.", ["source-alpha", blank], resolver=resolver,
        min_endpoints=2,
    )

    assert grounded is False
    assert calls == ["source-alpha"]


@pytest.mark.parametrize("failure_first", [False, True])
def test_resolver_failure_does_not_count_as_support(failure_first):
    calls = []
    refs = ["source-alpha", "source-failure"]
    if failure_first:
        refs.reverse()

    def resolver(ref):
        calls.append(ref)
        if ref == "source-failure":
            raise RuntimeError("Fictional resolver failure")
        return ref == "source-alpha"

    grounded, reason = is_grounded(
        "A fictional claim.", refs, resolver=resolver, min_endpoints=2,
    )

    assert grounded is False
    assert calls == refs
    assert "only 1 distinct real endpoint" in reason


def test_resolver_failure_still_allows_two_distinct_real_supports():
    def resolver(ref):
        if ref == "source-failure":
            raise RuntimeError("Fictional resolver failure")
        return ref in {"source-alpha", "source-beta"}

    grounded, _ = is_grounded(
        "A fictional claim.", ["source-failure", "source-alpha", "source-beta"],
        resolver=resolver, min_endpoints=2,
    )

    assert grounded is True
