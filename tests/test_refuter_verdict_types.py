"""Regression tests for strict boolean judge verdict flags."""

from unittest.mock import MagicMock

import pytest

from honest_confidence.refuter import refute


_FLAG_NAMES = ("spurious", "is_trivial", "is_coincidental")
_CLAIM = "The recorded measurement matches the reference measurement."


def _judge_with(**overrides):
    verdict = {name: False for name in _FLAG_NAMES}
    verdict.update(overrides)
    verdict["reason"] = "judge verdict explanation"
    return lambda _claim, _endpoints: verdict


@pytest.mark.parametrize("flag_name", _FLAG_NAMES)
@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param(0, id="integer-zero"),
        pytest.param("", id="empty-string"),
        pytest.param([], id="empty-list"),
        pytest.param({}, id="empty-dict"),
        pytest.param([False], id="nonempty-list"),
        pytest.param({"value": False}, id="nonempty-dict"),
    ],
)
def test_non_boolean_flag_defaults_to_drop(flag_name, invalid_value):
    verdict = refute(_CLAIM, [], judge_fn=_judge_with(**{flag_name: invalid_value}))

    assert verdict["spurious"] is True
    assert verdict["reason"] == "judge verdict explanation"


@pytest.mark.parametrize("flag_name", _FLAG_NAMES)
def test_bool_impersonator_defaults_to_drop(flag_name):
    invalid_value = MagicMock(spec=bool)
    invalid_value.__bool__.return_value = False

    verdict = refute(_CLAIM, [], judge_fn=_judge_with(**{flag_name: invalid_value}))

    assert verdict["spurious"] is True
    assert verdict["reason"] == "judge verdict explanation"


def test_actual_false_booleans_clear_concrete_claim():
    verdict = refute(_CLAIM, [], judge_fn=_judge_with())

    assert verdict["spurious"] is False
    assert verdict["is_trivial"] is False
    assert verdict["is_coincidental"] is False


@pytest.mark.parametrize("flag_name", _FLAG_NAMES)
def test_any_true_boolean_drops_claim(flag_name):
    verdict = refute(_CLAIM, [], judge_fn=_judge_with(**{flag_name: True}))

    assert verdict["spurious"] is True
    assert verdict["reason"] == "judge verdict explanation"
