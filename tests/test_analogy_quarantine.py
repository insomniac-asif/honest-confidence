"""Analogy quarantine requires resemblance language and distinct fictional rooms."""
import pytest

from honest_confidence.refuter import is_analogy_quarantined


@pytest.mark.parametrize("rooms", [
    ["room-beta", "room-alpha", "room-beta"],
    [{"room": "room-beta"}, {"room": "room-alpha"}, {"room": "room-beta"}],
])
def test_analogy_across_distinct_rooms_is_quarantined_deterministically(rooms):
    claim = "The crystal engine mirrors the lantern garden."

    quarantined, reason = is_analogy_quarantined(claim, rooms)

    assert quarantined is True
    assert "room-alpha <-> room-beta" in reason
    assert "'mirrors'" in reason
    assert is_analogy_quarantined(claim, list(reversed(rooms))) == (True, reason)


@pytest.mark.parametrize("rooms", [
    ["room-alpha", "room-alpha"],
    [{"room": "room-alpha"}, {"room": "room-alpha"}],
])
def test_analogy_with_one_deduplicated_room_is_not_quarantined(rooms):
    claim = "The crystal engine mirrors the lantern garden."

    assert is_analogy_quarantined(claim, rooms) == (False, "")


@pytest.mark.parametrize("rooms", [
    ["room-alpha", "room-beta"],
    [{"room": "room-alpha"}, {"room": "room-beta"}],
])
def test_concrete_claim_across_two_rooms_is_not_quarantined(rooms):
    claim = "The crystal engine and lantern garden each recorded seven pulses."

    assert is_analogy_quarantined(claim, rooms) == (False, "")
