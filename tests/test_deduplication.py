import pytest

from visionfare.validation.deduplication import DuplicatePrevention


def test_first_event_for_a_track_is_always_allowed():
    dedup = DuplicatePrevention(cooldown_frames=30)
    assert dedup.allows("t1", 10) is True


def test_second_event_waits_for_the_full_cooldown():
    dedup = DuplicatePrevention(cooldown_frames=30)
    dedup.record("t1", 10)
    assert dedup.allows("t1", 39) is False
    assert dedup.allows("t1", 40) is True


def test_zero_cooldown_allows_consecutive_frames():
    dedup = DuplicatePrevention(cooldown_frames=0)
    dedup.record("t1", 10)
    assert dedup.allows("t1", 10) is True
    assert dedup.allows("t1", 11) is True


def test_tracks_are_independent():
    dedup = DuplicatePrevention(cooldown_frames=30)
    dedup.record("t1", 10)
    assert dedup.allows("t2", 11) is True
    assert dedup.allows("t1", 11) is False


def test_frames_going_backwards_are_rejected():
    dedup = DuplicatePrevention(cooldown_frames=30)
    dedup.record("t1", 10)
    with pytest.raises(ValueError, match="before"):
        dedup.record("t1", 9)


def test_negative_cooldown_is_rejected():
    with pytest.raises(ValueError, match="cooldown_frames"):
        DuplicatePrevention(cooldown_frames=-1)


def test_recording_the_same_event_again_does_not_extend_the_window():
    dedup = DuplicatePrevention(cooldown_frames=30)
    dedup.record("t1", 10)
    dedup.record("t1", 10)
    assert dedup.allows("t1", 40) is True
