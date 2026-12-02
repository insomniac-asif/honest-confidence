"""A failed decision gate stops later stages and withholds the supplied answer."""
from unittest.mock import Mock, call

import pytest

from honest_confidence import decision


@pytest.fixture
def stages(monkeypatch):
    stages = Mock()
    stages.grounding.return_value = (True, "fictional supports resolved")
    stages.refutation.return_value = {
        "spurious": False, "quarantined": False, "reason": "fictional claim cleared",
    }
    stages.calibration.return_value = (0.42, "fictional calibration")
    monkeypatch.setattr(decision.grounding, "is_grounded", stages.grounding)
    monkeypatch.setattr(decision.refuter, "refute", stages.refutation)
    monkeypatch.setattr(decision.calibration, "calibrate_confidence", stages.calibration)
    return stages


@pytest.mark.parametrize("grounded,spurious,quarantined,expected_stages,reason", [
    pytest.param(False, False, False, ["grounding"],
                 "ungrounded: fictional rejection", id="ungrounded"),
    pytest.param(True, True, False, ["grounding", "refutation"],
                 "refuted: fictional rejection", id="refuted"),
    pytest.param(True, False, True, ["grounding", "refutation"],
                 "quarantined: fictional rejection", id="quarantined"),
])
def test_failed_gate_stops_later_stages(
    stages, grounded, spurious, quarantined, expected_stages, reason,
):
    stages.grounding.return_value = (grounded, "fictional rejection")
    stages.refutation.return_value = {
        "spurious": spurious, "quarantined": quarantined, "reason": "fictional rejection",
    }

    result = decision.decide(
        "The crystal engine recorded seven pulses.", raw_conf=0.9,
        evidence=["source-alpha", "source-beta"], measured_rate=0.6,
        answer="Seven pulses.",
    )

    assert [stage[0] for stage in stages.mock_calls] == expected_stages
    assert result["abstain"] is True
    assert result["answer"] is None
    assert result["calibrated_conf"] == 0.0
    assert result["reason"] == reason


def test_cleared_claim_runs_stages_in_order_and_preserves_answer(stages):
    claim = "The crystal engine recorded seven pulses."
    evidence = ["source-alpha", "source-beta"]
    answer = "  Seven pulses.\n"

    result = decision.decide(
        claim, raw_conf=0.9, evidence=evidence, measured_rate=0.6,
        graded=12, margin=0.07, answer=answer,
    )

    assert stages.mock_calls == [
        call.grounding(claim, evidence, resolver=None, min_endpoints=2),
        call.refutation(claim, evidence, judge_fn=None, rooms=None),
        call.calibration(0.9, 0.6, graded=12, margin=0.07),
    ]
    assert result["abstain"] is False
    assert result["answer"] is answer
    assert result["calibrated_conf"] == 0.42
    assert result["grounding"] == "fictional supports resolved"
    assert "fictional calibration" in result["reason"]
