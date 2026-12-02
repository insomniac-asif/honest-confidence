"""Offline checks for the confidence cap and hand-computed fixed-bin metrics."""
import math
from fractions import Fraction
from types import MappingProxyType

import numpy as np
import pytest

from eval.metrics import ece, reliability_bins
from honest_confidence.calibration import (
    COLD_START_PRIOR,
    calibrate_confidence,
    calibration_health,
    corroborated_cap,
    fit_measured_rate,
)


@pytest.mark.parametrize("raw, rate, expected", [
    (0.95, 0.37, 0.52),
    (0.40, 0.37, 0.40),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.15),
    (1.0, 1.0, 1.0),
])
def test_calibration_cap_and_probability_endpoints(raw, rate, expected):
    calibrated, note = calibrate_confidence(raw, rate)
    assert calibrated == pytest.approx(expected)
    assert 0.0 <= calibrated <= raw
    assert "measured" in note


@pytest.mark.parametrize("cap", [calibrate_confidence, corroborated_cap])
@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf), "0.9", b"0.9"])
def test_caps_refuse_invalid_raw_probabilities(cap, bad):
    calibrated, note = cap(bad, 1.0, 8)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("raw", [0.004, 0.006, 0.374, 0.376, 0.999])
def test_rounding_never_inflates_raw_confidence(raw):
    calibrated, _ = calibrate_confidence(raw, 1.0)
    assert 0.0 <= calibrated <= raw


@pytest.mark.parametrize("cap, kwargs", [
    (calibrate_confidence, {"margin": 1.0}),
    (corroborated_cap, {"n_endpoints": 2, "base_margin": 1.0,
                        "per_endpoint": 0.0, "max_margin": 1.0}),
])
@pytest.mark.parametrize("raw, expected", [
    pytest.param(Fraction(2**54 - 1, 2**54), math.nextafter(1.0, 0.0), id="below-one"),
    pytest.param(Fraction(2**54 - 1, 2**55), math.nextafter(0.5, 0.0), id="below-half"),
    pytest.param(Fraction(1, 10), math.nextafter(0.1, 0.0), id="one-tenth"),
    pytest.param(Fraction(1, 3), 0.33, id="rounded-down"),
    pytest.param(Fraction(1, 2**1075), 0.0, id="below-float-range"),
    pytest.param(Fraction(0), 0.0, id="zero"),
    pytest.param(Fraction(1, 2), 0.5, id="exact-half"),
    pytest.param(Fraction(1), 1.0, id="one"),
])
def test_caps_never_inflate_exact_real_raw_confidence(cap, kwargs, raw, expected):
    calibrated, note = cap(raw, 1.0, **kwargs)
    # Compare to the supplied value: float(raw) can already be an overestimate.
    assert 0.0 <= calibrated <= raw
    assert isinstance(calibrated, float)
    assert calibrated == expected
    assert "withheld" not in note
    assert "measured" in note


@pytest.mark.parametrize("cap", [calibrate_confidence, corroborated_cap])
@pytest.mark.parametrize("rate, margin, expected", [
    pytest.param(Fraction(3, 8), 0.0, 0.375, id="rounding-up"),
    pytest.param(Fraction(1, 3), Fraction(1, 24), 0.375, id="exact-sum"),
    pytest.param(Fraction(1, 10), 0.0, math.nextafter(0.1, 0.0), id="float-rounds-up"),
    pytest.param(Fraction(2**54 - 1, 2**54), 0.0,
                 math.nextafter(1.0, 0.0), id="below-one"),
    pytest.param(0.376, 0.0, 0.376, id="float-ceiling"),
    pytest.param(Fraction(1, 3), 0.0, 0.33, id="rounding-down"),
    pytest.param(Fraction(0), 0.0, 0.0, id="zero"),
])
def test_caps_respect_exact_measured_rate_plus_margin(cap, rate, margin, expected):
    if cap is calibrate_confidence:
        calibrated, note = cap(1.0, rate, margin=margin)
    else:
        calibrated, note = cap(1.0, rate, 2, base_margin=margin,
                               per_endpoint=0.0, max_margin=1.0)
    assert 0.0 <= calibrated <= Fraction(rate) + Fraction(margin)
    assert isinstance(calibrated, float)
    assert calibrated == expected
    assert "withheld" not in note
    assert "measured" in note


@pytest.mark.parametrize("prior, margin, expected", [
    (Fraction(3, 8), 0.0, 0.375),
    (Fraction(1, 10), Fraction(11, 40), 0.375),
    (Fraction(2**54 - 1, 2**54), 0.0, math.nextafter(1.0, 0.0)),
])
def test_cold_start_respects_exact_prior_plus_margin(prior, margin, expected):
    calibrated, note = calibrate_confidence(
        1.0, 1.0, graded=0, cold_start_prior=prior, margin=margin)
    assert 0.0 <= calibrated <= prior + Fraction(margin)
    assert calibrated == expected
    assert "thin history" in note
    assert "withheld" not in note


@pytest.mark.parametrize("graded, expected, thin", [
    (0, 0.45, True),
    (7, 0.45, True),
    (8, 0.75, False),
    (None, 0.75, False),
])
def test_cold_start_threshold(graded, expected, thin):
    calibrated, note = calibrate_confidence(0.95, 0.60, graded=graded)
    assert calibrated == pytest.approx(expected)
    assert ("thin history" in note) is thin
    if graded is not None:
        assert "n=%s" % graded in note


def test_cold_start_preserves_a_lower_rate_and_accepts_custom_parameters():
    assert calibrate_confidence(0.95, 0.10, graded=1)[0] == pytest.approx(0.25)
    calibrated, note = calibrate_confidence(
        0.95, 0.90, graded=2, min_graded=3, cold_start_prior=0.20, margin=0.10)
    assert calibrated == pytest.approx(0.30)
    assert "thin history" in note
    assert calibrate_confidence(0.95, 0.90, margin=0.0)[0] == pytest.approx(0.90)


@pytest.mark.parametrize("margin, prior, expected", [(0.0, 0.0, 0.0), (1.0, 1.0, 0.95)])
def test_calibration_accepts_tuning_probability_boundaries(margin, prior, expected):
    calibrated, note = calibrate_confidence(
        0.95, 0.80, graded=0, margin=margin, cold_start_prior=prior)
    assert calibrated == pytest.approx(expected)
    assert "thin history" in note


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf), True, False,
                                 np.bool_(True), np.bool_(False)])
def test_calibration_refuses_invalid_measured_rates(bad):
    calibrated, note = calibrate_confidence(0.95, bad, graded=8)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", ["raw_conf", "margin", "cold_start_prior"])
@pytest.mark.parametrize("bad", [True, False, np.bool_(True), np.bool_(False)])
def test_calibration_refuses_boolean_probabilities(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.40, graded=1)
    inputs[parameter] = bad
    calibrated, note = calibrate_confidence(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", ["margin", "cold_start_prior"])
@pytest.mark.parametrize("bad", [-1.0, math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf)])
def test_calibration_refuses_out_of_range_tuning_parameters(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.40, graded=1)
    inputs[parameter] = bad
    calibrated, note = calibrate_confidence(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", ["graded", "min_graded"])
@pytest.mark.parametrize("bad", [-1, 0.5, 8.0, True, False, np.bool_(True), np.bool_(False)])
def test_calibration_refuses_invalid_counts(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.80, graded=1)
    inputs[parameter] = bad
    calibrated, note = calibrate_confidence(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


def test_zero_minimum_graded_is_an_explicit_history_threshold():
    calibrated, note = calibrate_confidence(0.95, 0.80, graded=0, min_graded=0)
    assert calibrated == pytest.approx(0.95)
    assert "thin history" not in note
    health = calibration_health(0.80, 0, min_graded=0, margin=0.0)
    assert health["cold_start"] is False
    assert health["margin"] == 0.0


@pytest.mark.parametrize("graded, minimum, expected, thin", [
    pytest.param(10**400, 8, 0.95, False, id="large-history"),
    pytest.param(10**400, 10**400, 0.95, False, id="large-threshold-met"),
    pytest.param(10**400, 10**400 + 1, 0.45, True, id="large-threshold-not-met"),
    pytest.param(8, 10**400, 0.45, True, id="small-history-large-threshold"),
    pytest.param(None, 10**400, 0.95, False, id="unspecified-history-large-threshold"),
])
def test_calibration_accepts_counts_beyond_float_range(graded, minimum, expected, thin):
    calibrated, note = calibrate_confidence(0.95, 0.80, graded=graded, min_graded=minimum)
    assert calibrated == pytest.approx(expected)
    assert calibrated <= 0.95
    assert ("thin history" in note) is thin
    assert "withheld" not in note
    if graded is not None:
        assert "n=%s" % graded in note


@pytest.mark.parametrize("graded, minimum, cold", [
    pytest.param(10**400, 8, False, id="large-history"),
    pytest.param(10**400, 10**400, False, id="large-threshold-met"),
    pytest.param(10**400, 10**400 + 1, True, id="large-threshold-not-met"),
    pytest.param(8, 10**400, True, id="small-history-large-threshold"),
])
def test_health_preserves_counts_beyond_float_range(graded, minimum, cold):
    health = calibration_health(0.80, graded, min_graded=minimum, margin=0.10)
    assert health["graded"] == graded
    assert health["min_graded"] == minimum
    assert health["measured_rate"] == 0.80
    assert health["margin"] == 0.10
    assert health["cold_start"] is cold
    assert "n=%s" % graded in health["note"]
    assert "withheld" not in health["note"]


def test_calibration_accepts_counts_beyond_decimal_rendering_limit():
    for minimum, expected in [(8, 0.95), (10**5000 + 1, 0.45)]:
        calibrated, note = calibrate_confidence(0.95, 0.80, graded=10**5000, min_graded=minimum)
        assert calibrated == pytest.approx(expected)
        assert "n=" in note
        assert "withheld" not in note


def test_health_preserves_counts_beyond_decimal_rendering_limit():
    for minimum, cold in [(8, False), (10**5000 + 1, True)]:
        health = calibration_health(0.80, 10**5000, min_graded=minimum)
        assert health["graded"] == 10**5000
        assert health["min_graded"] == minimum
        assert health["cold_start"] is cold
        assert health["measured_rate"] == 0.80
        assert "n=" in health["note"]
        assert "withheld" not in health["note"]


@pytest.mark.parametrize("pairs, expected", [
    ([], (COLD_START_PRIOR, 0)),
    ([(0.0, False)], (0.0, 1)),
    ([(1.0, True)], (1.0, 1)),
    ([(0, False), (1, True)], (0.5, 2)),
    ([(Fraction(2**54 - 1, 2**54), True)], (1.0, 1)),
    ([(Fraction(1, 2**1075), False)], (0.0, 1)),
])
def test_fit_empty_and_singleton_validation_sets(pairs, expected):
    assert fit_measured_rate(pairs) == expected


def test_fit_counts_correct_labels_in_a_one_shot_iterable():
    pairs = iter([(0.0, True), (1.0, False), (0.25, True)])
    accuracy, count = fit_measured_rate(pairs)
    assert accuracy == pytest.approx(2 / 3)
    assert count == 3


@pytest.mark.parametrize("pair_factory", [tuple, list, iter])
def test_fit_accepts_ordered_pair_iterables(pair_factory):
    pairs = (pair_factory(pair) for pair in [(0.0, False), (1.0, True), (0.5, True)])
    accuracy, count = fit_measured_rate(pairs)
    assert accuracy == pytest.approx(2 / 3)
    assert count == 3


@pytest.mark.parametrize("bad", [
    pytest.param({0.5: False, True: False}, id="mapping"),
    pytest.param(MappingProxyType({0.5: False, True: False}), id="read-only-mapping"),
    pytest.param({0.5, True}, id="set"),
    pytest.param(frozenset((0.5, True)), id="frozenset"),
])
def test_fit_rejects_mapping_and_set_pairs(bad):
    # Unpacking mapping keys or set members can fabricate a True correctness label.
    with pytest.raises(ValueError, match="pair"):
        fit_measured_rate(iter([(0.0, False), bad]))


@pytest.mark.parametrize("scalar", [np.float32, np.float64, np.int64])
def test_calibration_functions_accept_numpy_real_scalars(scalar):
    zero, one = scalar(0), scalar(1)
    calibrated, note = calibrate_confidence(
        one, one, graded=np.int64(8), margin=zero, cold_start_prior=zero)
    assert calibrated == 1.0
    assert "measured" in note
    calibrated, note = corroborated_cap(
        one, one, np.int64(2), base_margin=zero, per_endpoint=zero, max_margin=zero)
    assert calibrated == 1.0
    assert "UNMEASURED" in note
    assert fit_measured_rate([(zero, False), (one, True)]) == (0.5, 2)
    health = calibration_health(one, 8, margin=zero)
    assert health["measured_rate"] == 1.0
    assert health["cold_start"] is False
    assert "measured" in health["note"]


@pytest.mark.parametrize("graded, cold", [(7, True), (8, False)])
def test_health_discloses_the_cold_start_boundary(graded, cold):
    health = calibration_health(0.6254, graded)
    assert health["measured_rate"] == pytest.approx(0.625)
    assert health["graded"] == graded
    assert health["cold_start"] is cold
    assert ("thin history" in health["note"]) is cold


@pytest.mark.parametrize("endpoints, expected", [
    (0, 0.55),
    (2, 0.55),
    (3, 0.58),
    (7, 0.70),
    (100, 0.70),
])
def test_corroborated_cap_arithmetic_and_experimental_disclosure(endpoints, expected):
    calibrated, note = corroborated_cap(0.95, 0.40, endpoints)
    assert calibrated == pytest.approx(expected)
    assert "experimental" in note
    assert "UNMEASURED" in note


def test_corroborated_cap_rounding_never_inflates_raw_confidence():
    assert corroborated_cap(0.376, 1.0, 3)[0] <= 0.376


@pytest.mark.parametrize("base, per_endpoint, maximum, expected", [
    (0.10, 0.02, 0.30, 0.56),
    (0.10, 0.02, 0.15, 0.55),
    (0.0, 0.0, 0.0, 0.40),
    (1.0, 1.0, 1.0, 0.95),
])
def test_corroborated_cap_accepts_valid_custom_margins(base, per_endpoint, maximum, expected):
    calibrated, note = corroborated_cap(
        0.95, 0.40, 5, base_margin=base, per_endpoint=per_endpoint, max_margin=maximum)
    assert calibrated == pytest.approx(expected)
    assert "UNMEASURED" in note


@pytest.mark.parametrize("endpoints, per_endpoint, expected", [
    pytest.param(10**400, 0.03, 0.70, id="saturated-margin"),
    pytest.param(10**400, 0.0, 0.55, id="zero-increment"),
    pytest.param(10**309, 1e-310, 0.65, id="small-unsaturated-increment"),
])
def test_corroborated_cap_accepts_counts_beyond_float_range(endpoints, per_endpoint, expected):
    calibrated, note = corroborated_cap(0.95, 0.40, endpoints, per_endpoint=per_endpoint)
    assert calibrated == pytest.approx(expected)
    assert calibrated <= 0.95
    assert "%d endpoints" % endpoints in note
    assert "UNMEASURED" in note
    assert "withheld" not in note


@pytest.mark.parametrize("extra_endpoints, expected", [
    pytest.param(0, 0.0, id="no-growth"),
    pytest.param(2**1074, 0.5, id="unsaturated-growth"),
    pytest.param(2**1075, 1.0, id="exact-saturation"),
    pytest.param(2**1076, 1.0, id="bounded-growth"),
])
def test_corroborated_cap_preserves_subfloat_exact_endpoint_increments(extra_endpoints, expected):
    increment = Fraction(1, 2**1075)
    assert float(increment) == 0.0
    calibrated, note = corroborated_cap(
        1.0, 0.0, extra_endpoints + 2, base_margin=0.0,
        per_endpoint=increment, max_margin=1.0)
    assert calibrated == expected
    assert 0.0 <= calibrated <= min(1, increment * extra_endpoints)
    assert "UNMEASURED" in note
    assert "withheld" not in note


def test_corroborated_cap_accepts_counts_beyond_decimal_rendering_limit():
    calibrated, note = corroborated_cap(0.95, 0.40, 10**5000)
    assert calibrated == pytest.approx(0.70)
    assert "endpoints" in note
    assert "UNMEASURED" in note
    assert "withheld" not in note


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf), True, False,
                                 np.bool_(True), np.bool_(False)])
def test_corroborated_cap_refuses_invalid_measured_rates(bad):
    calibrated, note = corroborated_cap(0.95, bad, 2)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", ["raw_conf", "base_margin", "per_endpoint", "max_margin"])
@pytest.mark.parametrize("bad", [True, False, np.bool_(True), np.bool_(False)])
def test_corroborated_cap_refuses_boolean_probabilities(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.40, n_endpoints=3)
    inputs[parameter] = bad
    calibrated, note = corroborated_cap(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", ["base_margin", "per_endpoint", "max_margin"])
@pytest.mark.parametrize("bad", [-1.0, math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf)])
def test_corroborated_cap_refuses_out_of_range_tuning_parameters(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.40, n_endpoints=3)
    inputs[parameter] = bad
    calibrated, note = corroborated_cap(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("bad", [-1, 0.5, 8.0, True, False, "3", np.bool_(True), np.bool_(False)])
def test_corroborated_cap_refuses_invalid_endpoint_counts(bad):
    calibrated, note = corroborated_cap(0.95, 0.40, bad)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("parameter", [
    "raw_conf", "measured_rate", "graded", "margin", "min_graded", "cold_start_prior",
])
def test_calibration_refuses_nonfinite_values(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.80, graded=1)
    inputs[parameter] = bad
    calibrated, note = calibrate_confidence(**inputs)
    assert calibrated == 0.0
    assert "non-finite" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", [
    "raw_conf", "measured_rate", "graded", "margin", "min_graded", "cold_start_prior",
])
@pytest.mark.parametrize("bad", ["bad", object()])
def test_calibration_refuses_malformed_values(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.80, graded=1)
    inputs[parameter] = bad
    calibrated, note = calibrate_confidence(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("inputs", [
    dict(measured_rate=None),
    dict(graded="1"),
    dict(margin="0.15"),
    dict(min_graded="8"),
    dict(cold_start_prior="0.30"),
])
def test_calibration_withholds_confidence_on_type_errors(inputs):
    parameters = dict(raw_conf=0.95, measured_rate=0.80, graded=1)
    parameters.update(inputs)
    calibrated, note = calibrate_confidence(**parameters)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("parameter", [
    "raw_conf", "measured_rate", "n_endpoints", "base_margin", "per_endpoint", "max_margin",
])
def test_corroborated_cap_refuses_nonfinite_values(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.80, n_endpoints=3)
    inputs[parameter] = bad
    calibrated, note = corroborated_cap(**inputs)
    assert calibrated == 0.0
    assert "non-finite" in note
    assert "withheld" in note


@pytest.mark.parametrize("parameter", [
    "raw_conf", "measured_rate", "n_endpoints", "base_margin", "per_endpoint", "max_margin",
])
@pytest.mark.parametrize("bad", ["bad", object()])
def test_corroborated_cap_refuses_malformed_values(parameter, bad):
    inputs = dict(raw_conf=0.95, measured_rate=0.80, n_endpoints=3)
    inputs[parameter] = bad
    calibrated, note = corroborated_cap(**inputs)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("inputs", [
    dict(measured_rate=None),
    dict(n_endpoints="3.0"),
    dict(base_margin="0.15"),
    dict(per_endpoint="0.03"),
    dict(max_margin="0.30"),
])
def test_corroborated_cap_withholds_confidence_on_type_errors(inputs):
    parameters = dict(raw_conf=0.95, measured_rate=0.80, n_endpoints=3)
    parameters.update(inputs)
    calibrated, note = corroborated_cap(**parameters)
    assert calibrated == 0.0
    assert "invalid" in note
    assert "withheld" in note


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", [0, 1])
def test_fit_rejects_nonfinite_validation_data(field, bad):
    invalid_pair = [0.5, True]
    invalid_pair[field] = bad
    with pytest.raises(ValueError, match="finite" if field == 0 else "boolean"):
        fit_measured_rate(iter([(0.5, True), invalid_pair]))


@pytest.mark.parametrize("bad", [math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf), -0.1, 1.1])
def test_fit_rejects_out_of_range_confidences(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_measured_rate(iter([(0.5, True), (bad, False)]))


@pytest.mark.parametrize("bad, rounded", [
    pytest.param(Fraction(2**54 + 1, 2**54), 1.0, id="above-one-rounds-to-one"),
    pytest.param(Fraction(-1, 2**1075), -0.0, id="below-zero-underflows"),
])
def test_fit_rejects_exact_out_of_range_confidences_despite_float_rounding(bad, rounded):
    assert not 0 <= bad <= 1
    assert float(bad) == rounded
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_measured_rate(iter([(0.5, True), (bad, False)]))


@pytest.mark.parametrize("bad", [None, "bad", object(), True, False, "0.9", b"0.9",
                                 np.bool_(True), np.bool_(False)])
def test_fit_rejects_malformed_confidences(bad):
    with pytest.raises(ValueError, match="confidence"):
        fit_measured_rate([(bad, True)])


@pytest.mark.parametrize("bad", [None, 0.5, True, (), {}, (0.5,), (0.5, True, False)])
def test_fit_rejects_malformed_pairs(bad):
    with pytest.raises(ValueError, match="pair"):
        fit_measured_rate(iter([(0.5, True), bad]))


@pytest.mark.parametrize("bad", [None, 0.5, True])
def test_fit_rejects_noniterable_validation_sets(bad):
    with pytest.raises(ValueError, match="iterable"):
        fit_measured_rate(bad)


@pytest.mark.parametrize("bad", [0, 1, -1, 2, 0.0, 1.0, 0.5, "False", "True", "0", "1",
                                 None, [], {}, object(), np.bool_(True), np.bool_(False)])
def test_fit_requires_boolean_correctness_labels(bad):
    with pytest.raises(ValueError, match="boolean"):
        fit_measured_rate(iter([(0.5, True), (0.5, bad)]))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_health_does_not_report_nonfinite_accuracy_as_full_accuracy(bad):
    health = calibration_health(bad, 8)
    assert health["measured_rate"] == 0.0
    assert health["cold_start"] is True
    assert "invalid" in health["note"]
    assert "withheld" in health["note"]


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nextafter(0.0, -math.inf),
                                 math.nextafter(1.0, math.inf), True, False,
                                 np.bool_(True), np.bool_(False)])
def test_health_diagnoses_invalid_measured_rates(bad):
    health = calibration_health(bad, 8)
    assert health["measured_rate"] == 0.0
    assert health["graded"] == 0
    assert health["cold_start"] is True
    assert "invalid" in health["note"]
    assert "withheld" in health["note"]


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), np.bool_(False)])
def test_health_diagnoses_boolean_margin(bad):
    health = calibration_health(0.80, 8, margin=bad)
    assert health["measured_rate"] == 0.0
    assert health["graded"] == 0
    assert health["cold_start"] is True
    assert "invalid" in health["note"]
    assert "withheld" in health["note"]


@pytest.mark.parametrize("parameter", ["graded", "min_graded"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1, 0.5, 8.0,
                                 True, False, "8", None, object(), np.bool_(True), np.bool_(False)])
def test_health_diagnoses_invalid_counts_as_thin_history(parameter, bad):
    inputs = dict(measured_rate=0.80, graded=8)
    inputs[parameter] = bad
    health = calibration_health(**inputs)
    assert health["measured_rate"] == 0.0
    assert health["graded"] == 0
    assert health["cold_start"] is True
    assert "invalid" in health["note"]
    assert "thin history" in health["note"]
    assert "withheld" in health["note"]
    assert all(math.isfinite(health[key]) for key in ("measured_rate", "graded", "min_graded", "margin"))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -0.1, 1.1, "0.15", None])
def test_health_diagnoses_invalid_margins(bad):
    health = calibration_health(0.80, 8, margin=bad)
    assert health["cold_start"] is True
    assert "invalid" in health["note"]
    assert "withheld" in health["note"]
    assert math.isfinite(health["margin"])


def test_fixed_bins_match_hand_computed_weighted_error():
    # [0, .25], (.25, .5], (.5, .75], (.75, 1]: boundary samples count once.
    confidences = [0.0, 0.25, 0.5, 0.625, 0.75, 1.0]
    correct = [False, True, False, True, True, False]
    bins = reliability_bins(confidences, correct, n_bins=4)
    expected = [(0.125, 0.5, 2), (0.5, 0.0, 1), (0.6875, 1.0, 2), (1.0, 0.0, 1)]
    assert len(bins) == 4
    for actual, wanted in zip(bins, expected):
        assert actual == pytest.approx(wanted)
    assert sum(count for _, _, count in bins) == len(confidences)
    # (2/6)(3/8) + (1/6)(1/2) + (2/6)(5/16) + (1/6)(1) = 23/48.
    assert ece(confidences, correct, n_bins=4) == pytest.approx(23 / 48)


@pytest.mark.parametrize("confidence, correct, index, error", [
    (0.0, False, 0, 0.0),
    (0.5, False, 1, 0.5),
    (0.625, True, 2, 0.375),
    (1.0, True, 3, 0.0),
])
def test_singleton_and_empty_bins(confidence, correct, index, error):
    bins = reliability_bins([confidence], [correct], n_bins=4)
    assert len(bins) == 4
    assert bins[index] == (confidence, float(correct), 1)
    for i, (mean, accuracy, count) in enumerate(bins):
        if i != index:
            assert count == 0
            assert math.isnan(mean)
            assert math.isnan(accuracy)
    assert ece([confidence], [correct], n_bins=4) == pytest.approx(error)


@pytest.mark.parametrize("confidences, correct", [
    ([], []),
    ([0.5], []),
    ([], [True]),
    ([0.25, 0.75], [True]),
])
def test_empty_or_mismatched_metrics_do_not_report_a_score(confidences, correct):
    assert math.isnan(ece(confidences, correct))
    assert reliability_bins(confidences, correct) == []
