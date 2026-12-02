"""Confidence calibration — deflate a self-reported confidence toward a MEASURED accuracy.

Extracted from a running local AI agent (an internal reasoning module) and generalized for public,
reproducible use. The core rule is one line:

    calibrated = min(raw, measured_rate + margin)

with a hard invariant for valid probabilities: **it never inflates** (calibrated <= raw).
Invalid inputs are diagnosed and confidence is withheld. The point is
epistemic humility — an agent should not state 0.95 confidence when the class of thing it
is doing is only right ~62% of the time.

THE HONEST GENERALIZATION (vs. the source agent): in the original system `measured_rate`
was the *owner's subjective approve-rate* — useful in situ, but not ground truth. Here it
is a PARAMETER you fit on a held-out validation split (`fit_measured_rate`), i.e. the
model's *actual measured accuracy*. That swap is what makes calibrated confidence honest
rather than self-referential, and it is exactly what the eval measures (raw vs. calibrated
ECE on a labeled benchmark).
"""
from __future__ import annotations

from collections.abc import Mapping, Set
from fractions import Fraction
from math import isfinite, nextafter
from numbers import Integral, Rational, Real
from typing import Iterable, Tuple

DEFAULT_MARGIN = 0.15        # measured_rate + margin is a CAP, so cal can only be pulled down
DEFAULT_MIN_GRADED = 8       # below this many graded items, treat the rate as thin history
COLD_START_PRIOR = 0.30      # cautious prior when we have too little data to trust the rate


def _clamp01(x) -> float:
    try:
        value = float(x or 0.0)
        return max(0.0, min(1.0, value)) if isfinite(value) else 0.0
    except Exception:
        return 0.0


def _is_count(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _count_text(value) -> str:
    """Keep valid counts legible even above Python's decimal conversion limit."""
    try:
        return str(value)
    except ValueError:
        return hex(value)


def _exact_probability(value) -> Fraction:
    """Preserve rational and floating-point inputs without an intermediate float."""
    if isinstance(value, Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    return Fraction(*value.as_integer_ratio())


def _rounded_cap(ceiling: Fraction) -> float:
    """Keep two-decimal rounding only when it respects the exact ceiling."""
    value = float(ceiling)
    rounded = round(value, 2)
    if rounded <= ceiling:
        return rounded
    return nextafter(value, 0.0) if value > ceiling else value


def calibrate_confidence(
    raw_conf: float,
    measured_rate: float,
    graded: int | None = None,
    margin: float = DEFAULT_MARGIN,
    min_graded: int = DEFAULT_MIN_GRADED,
    cold_start_prior: float = COLD_START_PRIOR,
) -> Tuple[float, str]:
    """Return ``(calibrated, note)``.

    For valid probabilities, ``calibrated`` is ``raw_conf`` deflated toward ``measured_rate``
    and is GUARANTEED ``<= raw_conf`` (never inflates). If ``graded`` is given and below
    ``min_graded``, the rate is treated as thin history and capped at ``cold_start_prior``
    so a scant sample cannot oversell. ``note`` discloses which regime applied (for transparency).
    Two-decimal rounding is retained only when it stays below the exact cap.

    ``raw_conf``, ``measured_rate``, ``margin`` and ``cold_start_prior`` must be in [0, 1].
    All probability inputs must be real numbers, excluding booleans. ``graded`` (when given)
    and ``min_graded`` must be nonnegative integers, excluding booleans. Non-finite,
    malformed, or out-of-domain inputs return ``(0.0, note)`` with an explicit diagnostic.
    Fail-safe: on any internal error it withholds confidence instead of raising.
    """
    try:
        if (not all(isinstance(value, Integral) or isfinite(float(value)) for value in
                    (raw_conf, measured_rate, margin, min_graded, cold_start_prior))
                or (graded is not None and not isinstance(graded, Integral)
                    and not isfinite(float(graded)))):
            return 0.0, "non-finite calibration input — confidence withheld"
        if (any(not isinstance(value, Real) or isinstance(value, bool) for value in
                (raw_conf, measured_rate, margin, cold_start_prior))
                or not 0.0 <= raw_conf <= 1.0 or not 0.0 <= measured_rate <= 1.0
                or not 0.0 <= margin <= 1.0 or not 0.0 <= cold_start_prior <= 1.0
                or not _is_count(min_graded) or (graded is not None and not _is_count(graded))):
            return 0.0, "invalid calibration input — confidence withheld"
        raw = _exact_probability(raw_conf)
        rate = _exact_probability(measured_rate)
        if graded is not None and graded < min_graded:
            rate = min(rate, _exact_probability(cold_start_prior))
            note = "thin history (n=%s) — capped at cautious %.0f%% prior" % (_count_text(graded), rate * 100)
        else:
            n = "" if graded is None else " (n=%s)" % _count_text(graded)
            note = "deflated toward measured %.0f%% accuracy%s" % (rate * 100, n)
        cal = _rounded_cap(min(raw, rate + _exact_probability(margin)))
        return cal, note
    except Exception:
        return 0.0, "invalid calibration input — confidence withheld"


def fit_measured_rate(preds: Iterable[Tuple[float, bool]]) -> Tuple[float, int]:
    """Fit ``measured_rate`` from a held-out validation set.

    ``preds`` is an iterable of ``(confidence, is_correct)`` pairs. Returns
    ``(accuracy, n)`` where ``accuracy`` is the fraction correct — the value the cap
    deflates confidence toward. This is the HONEST swap versus the source agent, which used
    a subjective owner approve-rate instead of measured accuracy. Empty input returns the
    cold-start prior. Confidences must be finite real numbers in [0, 1], excluding booleans;
    numeric strings are not accepted. Correctness labels must be Python booleans
    (``True`` or ``False``), not numeric or string substitutes. Invalid containers, pairs
    or values raise ``ValueError`` rather than contributing to a measured accuracy.
    Pairs must be ordered iterables; mappings and sets are not accepted as pairs.
    """
    try:
        iterator = iter(preds)
    except TypeError as exc:
        raise ValueError("validation data must be an iterable of (confidence, is_correct) pairs") from exc
    pairs = []
    for pair in iterator:
        if isinstance(pair, (Mapping, Set)):
            raise ValueError("validation items must be ordered (confidence, is_correct) pairs")
        try:
            c, ok = pair
        except (TypeError, ValueError) as exc:
            raise ValueError("validation items must be (confidence, is_correct) pairs") from exc
        if not isinstance(c, Real) or isinstance(c, bool):
            raise ValueError("validation confidence must be a real number, excluding booleans")
        try:
            confidence = float(c)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("validation confidence must be finite and in [0, 1]") from exc
        if not isfinite(confidence):
            raise ValueError("validation confidence must be finite")
        # Float conversion can round an out-of-range Real into [0, 1].
        if not 0.0 <= c <= 1.0:
            raise ValueError("validation confidence must be in [0, 1]")
        if not isinstance(ok, bool):
            raise ValueError("validation correctness must be a boolean (True or False)")
        pairs.append((confidence, ok))
    if not pairs:
        return COLD_START_PRIOR, 0
    acc = sum(1 for _, ok in pairs if ok) / len(pairs)
    return acc, len(pairs)


def corroborated_cap(
    raw_conf: float,
    measured_rate: float,
    n_endpoints: int,
    base_margin: float = DEFAULT_MARGIN,
    per_endpoint: float = 0.03,
    max_margin: float = 0.30,
) -> Tuple[float, str]:
    """EXPERIMENTAL / NOT YET MEASURED — a corroboration-aware variant of the flat cap.

    Idea: a claim backed by MORE distinct real endpoints should be allowed a slightly
    higher confidence ceiling than one backed by the bare minimum. The margin grows a
    little per supporting endpoint beyond the required 2, bounded by ``max_margin``::

        margin = min(max_margin, base_margin + per_endpoint * max(0, n_endpoints - 2))
        calibrated = min(raw, measured_rate + margin)     # still never inflates

    The motivation is the eval's central negative result: the flat cap fixes ECE but
    flattens per-item discrimination (AUROC → chance). If endpoint count correlates with
    correctness, letting it modulate the cap would restore some ranking signal — the
    thing a single global cap throws away.

    ⚠️ **This is not validated.** On the closed-book TruthfulQA eval the grounding gate
    fires rarely (evidence is the model's own justifications, not real retrieval), so
    endpoint count barely varies and this cannot be measured there. It needs a
    retrieval-grounded eval, and it must be reported as a WIN only after AUROC-vs-ECE is
    measured against the flat cap (see WRITEUP §7). Until then it is a designed,
    implemented, *unmeasured* direction — do not claim it improves anything.

    Returns ``(calibrated, note)``. ``raw_conf``, ``measured_rate`` and all margins must be
    real numbers in [0, 1], excluding booleans. ``n_endpoints`` must be a nonnegative integer,
    excluding booleans. Non-finite, malformed or out-of-domain
    inputs return zero with a diagnostic note. For valid probabilities, never inflates;
    fail-safe withholds confidence on internal errors.
    Two-decimal rounding is retained only when it stays below the exact cap.
    """
    try:
        if not all(isinstance(value, Integral) or isfinite(float(value)) for value in
                   (raw_conf, measured_rate, n_endpoints, base_margin, per_endpoint, max_margin)):
            return 0.0, "non-finite corroboration input — confidence withheld"
        if (any(not isinstance(value, Real) or isinstance(value, bool) for value in
                (raw_conf, measured_rate, base_margin, per_endpoint, max_margin))
                or not 0.0 <= raw_conf <= 1.0 or not 0.0 <= measured_rate <= 1.0
                or not all(0.0 <= value <= 1.0 for value in (base_margin, per_endpoint, max_margin))
                or not _is_count(n_endpoints)):
            return 0.0, "invalid corroboration input — confidence withheld"
        raw = _exact_probability(raw_conf)
        rate = _exact_probability(measured_rate)
        n = max(0, int(n_endpoints))
        growth = _exact_probability(per_endpoint) * max(0, n - 2)
        margin = min(_exact_probability(max_margin), _exact_probability(base_margin) + growth)
        cal = _rounded_cap(min(raw, rate + margin))
        note = ("[experimental] corroboration-aware: %s endpoints -> margin %.2f, "
                "capped at measured %.0f%%+margin (UNMEASURED)" % (_count_text(n), margin, rate * 100))
        return cal, note
    except Exception:
        return 0.0, "invalid corroboration input — confidence withheld"


def calibration_health(measured_rate: float, graded: int,
                       margin: float = DEFAULT_MARGIN,
                       min_graded: int = DEFAULT_MIN_GRADED) -> dict:
    """LLM-free snapshot of the calibration signal (for a dashboard / report).

    Honest: ``cold_start`` stays True until ``graded >= min_graded``, and ``note`` says so.
    Counts must be nonnegative integers, excluding booleans. ``measured_rate`` and ``margin``
    must be real numbers in [0, 1], excluding booleans. Invalid or non-finite inputs return a
    diagnostic cold-start snapshot with zero rate/count and the default tuning parameters,
    so invalid history cannot earn trust.
    """
    try:
        valid = (all(isinstance(value, Integral) or isfinite(float(value))
                     for value in (measured_rate, graded, margin, min_graded))
                 and all(isinstance(value, Real) and not isinstance(value, bool)
                         for value in (measured_rate, margin))
                 and 0.0 <= measured_rate <= 1.0
                 and _is_count(graded) and _is_count(min_graded) and 0.0 <= margin <= 1.0)
    except Exception:
        valid = False
    if not valid:
        rate, graded, cold = 0.0, 0, True
        margin, min_graded = DEFAULT_MARGIN, DEFAULT_MIN_GRADED
        note = "invalid calibration health input — confidence withheld; treating as thin history"
    else:
        rate = _clamp01(measured_rate)
        cold = graded < min_graded
    if valid and cold:
        note = ("thin history (n=%s) — confidence capped at a cautious %.0f%% prior; earns "
                "trust as more items are graded" % (_count_text(graded), min(rate, COLD_START_PRIOR) * 100))
    elif valid:
        note = "confidence is deflated toward the measured %.0f%% accuracy (n=%s)" % (rate * 100, _count_text(graded))
    return {
        "measured_rate": round(rate, 3),
        "graded": graded,
        "cold_start": cold,
        "min_graded": min_graded,
        "margin": margin,
        "rule": "calibrated = min(raw, measured_rate + margin)",
        "note": note,
    }
