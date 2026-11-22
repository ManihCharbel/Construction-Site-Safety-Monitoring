"""Truth-side track fragment linking (protocol v1.3)."""

from eval.truth import link_fragments


def _raw(t: float, shot: str, *people: tuple[str, list[float]]) -> dict:
    return {"t": t, "shot": shot, "people": [{"token": k, "box": b} for k, b in people]}


def test_link_fragments_joins_a_broken_track_at_the_same_place():
    box = [100, 100, 150, 250]
    moved = [110, 105, 160, 255]
    far = [600, 100, 650, 250]
    other = [300, 100, 350, 250]
    samples = [
        _raw(0, "s1", ("A", box), ("C", far)),
        _raw(1, "s1", ("A", box), ("C", far)),
        _raw(3, "s1", ("B", moved)),  # A's fragment, 2 s later at the same place
        _raw(4, "s1", ("B", moved), ("D", other)),  # D starts away from C's end: a new worker
        _raw(9, "s1", ("E", box)),  # same place but 5 s after B: too late
    ]
    links = link_fragments(samples, gap=3.0, min_iou=0.3)
    assert links == [{"shot": "s1", "from": "B", "to": "A"}]
    assert [p["token"] for p in samples[3]["people"]] == ["A", "D"]
    assert samples[4]["people"][0]["token"] == "E"


def test_link_fragments_never_joins_tracks_seen_together_or_across_shots():
    box = [100, 100, 150, 250]
    samples = [
        _raw(0, "s1", ("A", box)),
        _raw(1, "s1", ("A", box), ("B", box)),  # seen together: two people
        _raw(2, "s1", ("B", box)),
        _raw(3, "s2", ("C", box)),  # new shot: never linked to s1
    ]
    assert link_fragments(samples, gap=3.0, min_iou=0.3) == []


def test_link_fragments_gives_each_fragment_one_successor_closest_in_time():
    box = [100, 100, 150, 250]
    samples = [
        _raw(0, "s1", ("A", box)),
        _raw(2, "s1", ("B", box)),
        _raw(3, "s1", ("B", box), ("C", box)),
        _raw(5, "s1", ("C", box)),
    ]
    # B (gap 2 s) wins A; C overlaps B in time, so C stays its own worker.
    links = link_fragments(samples, gap=3.0, min_iou=0.3)
    assert links == [{"shot": "s1", "from": "B", "to": "A"}]


def test_link_fragments_never_links_people_added_by_the_blind_check():
    box = [100, 100, 150, 250]
    samples = [
        _raw(0, "s1", ("A", box)),
        _raw(1, "s1", ("A", box)),
        _raw(2, "s1", ("ADJ_007", box)),  # an added person right after A, same place
    ]
    assert link_fragments(samples, gap=3.0, min_iou=0.3) == []
    assert samples[2]["people"][0]["token"] == "ADJ_007"
