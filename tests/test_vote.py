from pathlib import Path

from edge_camera.config import load_config
from edge_camera.schema import Box, Check, EventType
from edge_camera.vote import PersistenceVote

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "default.yaml")
CFG["vote"]["required_flags"] = 3  # the vote logic is tested at 3 of 5, whatever the node default
STEP = 1 / CFG["node"]["target_fps"]  # one processed frame
HELMET = EventType.NO_HELMET
SPOT = Box(100, 100, 200, 300)


def check(t, flagged=True, box=SPOT, kind=HELMET):
    return Check(event_type=kind, box=box, flagged=flagged, time=t)


def shifted(box, dx):
    return Box(box.x1 + dx, box.y1, box.x2 + dx, box.y2)


def run(vote, checks):
    return [vote.add(c) for c in checks]


def test_three_flags_at_one_place_confirm():
    out = run(PersistenceVote(CFG), [check(0), check(STEP), check(2 * STEP)])
    assert out[:2] == [None, None]
    assert out[2].event_type == HELMET
    assert out[2].box == SPOT
    assert out[2].first_seen == 0
    assert out[2].confirmed_at == 2 * STEP


def test_single_frame_error_does_not_confirm():
    flags = [False, True, False, False, False]
    out = run(PersistenceVote(CFG), [check(i * STEP, f) for i, f in enumerate(flags)])
    assert out == [None] * 5


def test_three_of_five_confirms_despite_clear_results():
    flags = [True, False, True, True]
    out = run(PersistenceVote(CFG), [check(i * STEP, f) for i, f in enumerate(flags)])
    assert out[-1] is not None


def test_only_the_last_five_checks_count():
    vote = PersistenceVote(CFG)
    flags = [True, True, False, False, False, True]  # window at the end: T F F F T
    assert run(vote, [check(i * STEP, f) for i, f in enumerate(flags)]) == [None] * 6


def test_cant_tell_gaps_add_no_vote():
    # Checks missing in between (hidden or can't tell) neither help nor hurt.
    out = run(PersistenceVote(CFG), [check(0), check(2 * STEP), check(5 * STEP)])
    assert out[-1] is not None
    assert out[-1].first_seen == 0


def test_flags_older_than_the_window_are_forgotten():
    late = CFG["vote"]["max_window_seconds"] + STEP
    out = run(PersistenceVote(CFG), [check(0), check(STEP), check(STEP + late)])
    assert out == [None, None, None]


def test_expire_forgets_places_between_frames():
    vote = PersistenceVote(CFG)
    run(vote, [check(0), check(STEP)])
    vote.expire(10.0)
    assert vote.add(check(10.0)) is None


def test_event_types_are_voted_apart():
    vote = PersistenceVote(CFG)
    out = run(vote, [check(0), check(STEP), check(2 * STEP, kind=EventType.NO_VEST)])
    assert out == [None, None, None]


def test_places_far_apart_are_voted_apart():
    other = shifted(SPOT, 500)
    vote = PersistenceVote(CFG)
    out = run(vote, [check(0), check(0, box=other), check(STEP), check(STEP, box=other)])
    assert out == [None] * 4
    assert vote.add(check(2 * STEP)).box == SPOT


def test_passing_worker_neither_confirms_nor_breaks_a_vote():
    vote = PersistenceVote(CFG)
    run(vote, [check(0), check(STEP)])  # worker at SPOT, no helmet, twice
    # Someone walks across in front, wearing a helmet. While they pass, the worker at
    # SPOT is hidden and gives no checks; the passer is checked where they are.
    passer = [check((2 + k) * STEP, False, shifted(SPOT, -100 + 120 * k)) for k in range(4)]
    assert run(vote, passer) == [None] * 4
    confirmed = vote.add(check(6 * STEP))  # visible again, still no helmet
    assert confirmed is not None
    assert confirmed.first_seen == 0


def test_worker_rushing_past_without_helmet_does_not_confirm():
    # 60 px per frame on a 100 px box: each check lands at a new place.
    walk = [check(k * STEP, box=shifted(SPOT, 60 * k)) for k in range(5)]
    assert run(PersistenceVote(CFG), walk) == [None] * 5


def test_slow_walker_stays_one_place():
    walk = [check(k * STEP, box=shifted(SPOT, 10 * k)) for k in range(3)]
    out = run(PersistenceVote(CFG), walk)
    assert out[-1] is not None
    assert out[-1].box == walk[-1].box


def test_overlapping_boxes_in_one_frame_give_one_check():
    beside = shifted(SPOT, 20)  # two workers close together: one place
    vote = PersistenceVote(CFG)
    out = run(vote, [check(0), check(0, box=beside), check(STEP), check(STEP, box=beside)])
    assert out == [None] * 4  # two frames, so two checks, not four
    assert vote.add(check(2 * STEP)) is not None


def test_flag_and_clear_in_one_frame_count_as_a_flag():
    beside = shifted(SPOT, 20)
    vote = PersistenceVote(CFG)
    # Frame 0: one worker flagged, the overlapping one clear. The clear result must not
    # overwrite the flag, or the third frame below would hold only two flags.
    assert run(vote, [check(0, box=beside), check(0, False)]) == [None, None]
    assert vote.add(check(STEP)) is None
    confirmed = vote.add(check(2 * STEP))
    assert confirmed is not None
    assert confirmed.first_seen == 0


def test_violation_that_goes_on_keeps_confirming():
    out = run(PersistenceVote(CFG), [check(i * STEP) for i in range(5)])
    assert out[:2] == [None, None]
    assert all(c is not None for c in out[2:])
