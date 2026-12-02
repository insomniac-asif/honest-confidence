"""Regression tests for one-shot evidence iterables passed to ``decide``."""

from honest_confidence import decision


def _clear_claim(_claim, endpoints):
    return {
        "spurious": False,
        "is_trivial": False,
        "is_coincidental": False,
        "reason": "synthetic references support the claim",
    }


def test_generator_evidence_reaches_judge_in_order_like_list_evidence():
    references = ["reference-alpha", "reference-beta"]
    received = []

    def recording_judge(claim, endpoints):
        received.append((claim, endpoints))
        return _clear_claim(claim, endpoints)

    for evidence in (references, iter(references)):
        verdict = decision.decide(
            "A bounded synthetic claim",
            0.8,
            evidence,
            0.7,
            judge_fn=recording_judge,
            answer="bounded answer",
        )
        assert verdict["abstain"] is False

    assert received == [
        ("A bounded synthetic claim", references),
        ("A bounded synthetic claim", references),
    ]


def test_one_source_generator_abstains_before_judge():
    judge_called = False

    def unexpected_judge(_claim, _endpoints):
        nonlocal judge_called
        judge_called = True
        return _clear_claim(_claim, _endpoints)

    verdict = decision.decide(
        "A bounded synthetic claim",
        0.8,
        iter(["reference-alpha"]),
        0.7,
        judge_fn=unexpected_judge,
        answer="bounded answer",
    )

    assert verdict["abstain"] is True
    assert verdict["answer"] is None
    assert verdict["reason"].startswith("ungrounded:")
    assert judge_called is False
