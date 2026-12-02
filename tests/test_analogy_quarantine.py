"""Analogy quarantine requires resemblance language and distinct fictional rooms."""
import pytest

from honest_confidence.refuter import is_analogy_quarantined


@pytest.mark.parametrize("rooms", [
    ["room-beta", "room-alpha", "room-beta"],
    [{"room": "room-beta"}, {"room": "room-alpha"}, {"room": "room-beta"}],
    ["room-beta", {"room": "room-alpha"}, {"room": "room-beta"},
     {"source": "fictional-source"}, {"room": None}, {"room": ""}],
])
def test_analogy_across_distinct_rooms_is_quarantined_deterministically(rooms):
    claim = "The crystal engine mirrors the lantern garden."

    quarantined, reason = is_analogy_quarantined(claim, rooms)

    assert quarantined is True
    assert reason.startswith("cross-domain analogy (room-alpha <-> room-beta): 'mirrors'")
    assert is_analogy_quarantined(claim, list(reversed(rooms))) == (True, reason)


@pytest.mark.parametrize("rooms", [
    ["room-alpha", "room-alpha"],
    [{"room": "room-alpha"}, {"room": "room-alpha"}],
    ["room-alpha", {"room": "room-alpha"}],
])
def test_analogy_with_one_deduplicated_room_is_not_quarantined(rooms):
    claim = "The crystal engine mirrors the lantern garden."

    assert is_analogy_quarantined(claim, rooms) == (False, "")


@pytest.mark.parametrize("endpoint", [
    pytest.param({"source": "fictional-source"}, id="missing-room"),
    pytest.param({"room": None}, id="none-room"),
    pytest.param({"room": ""}, id="empty-room"),
    pytest.param({}, id="empty-endpoint"),
])
def test_endpoint_without_room_does_not_add_a_domain(endpoint):
    claim = "The crystal engine mirrors the lantern garden."
    rooms = [{"room": "room-alpha"}, endpoint]

    assert is_analogy_quarantined(claim, rooms) == (False, "")


@pytest.mark.parametrize("rooms", [
    ["room-alpha", "room-beta"],
    [{"room": "room-alpha"}, {"room": "room-beta"}],
])
def test_concrete_claim_across_two_rooms_is_not_quarantined(rooms):
    claim = "The crystal engine and lantern garden each recorded seven pulses."

    assert is_analogy_quarantined(claim, rooms) == (False, "")
