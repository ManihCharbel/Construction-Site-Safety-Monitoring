import numpy as np
import pytest

from edge_camera.activity import MachineActivity
from edge_camera.schema import Box, Detection


def detected(label, box, frame=0):
    return Detection(frame, label, Box(*box), 0.9)


def test_frame_differencing_is_regional_and_expires():
    activity = MachineActivity(3, 0.02, 0.3)
    machine = detected("excavator", (15, 15, 40, 40))
    base = np.zeros((120, 120, 3), dtype=np.uint8)
    assert activity.update(base, 0, [machine]) == []
    outside = base.copy()
    outside[65:] = 255
    assert activity.update(outside, 0.2, [machine]) == []
    changed = outside.copy()
    changed[16:25, 16:30] = 120
    assert activity.update(changed, 0.4, [machine]) == [machine]
    assert activity.update(changed, 2, [machine]) == [machine]
    assert activity.update(changed, 3.3, [machine]) == []
    with pytest.raises(ValueError, match="strictly increasing"):
        activity.update(changed, 3.3, [machine])


def test_window_is_kept_by_time_even_when_frames_arrive_faster_than_expected():
    activity = MachineActivity(3, 0.02, 0.3)
    machine = detected("excavator", (15, 15, 40, 40))
    base = np.zeros((120, 120, 3), dtype=np.uint8)
    moved = base.copy()
    moved[16:25, 16:30] = 120
    activity.update(base, 0, [machine])
    for step in range(1, 30):
        assert activity.update(moved, step / 10, [machine]) == [machine]
    assert activity.update(moved, 3.1, [machine]) == []


def test_worker_walking_past_a_parked_machine_does_not_make_it_active():
    activity = MachineActivity(3, 0.02, 0.3)
    machine = detected("excavator", (20, 20, 100, 100))
    base = np.zeros((120, 120, 3), dtype=np.uint8)
    assert activity.update(base, 0, [machine]) == []
    passing = base.copy()
    passing[40:100, 30:45] = 200
    worker = detected("person", (30, 40, 45, 100))
    assert activity.update(passing, 0.2, [machine, worker]) == []
    elsewhere = base.copy()
    elsewhere[40:100, 70:85] = 200
    walked = detected("person", (70, 40, 85, 100))
    assert activity.update(elsewhere, 0.4, [machine, walked]) == []


def test_movement_in_a_previously_occluded_patch_is_masked_until_seen_twice():
    activity = MachineActivity(3, 0.02, 0.3)
    machine = detected("excavator", (20, 20, 100, 100))
    worker = detected("person", (20, 40, 50, 100))
    occluded = np.zeros((120, 120, 3), dtype=np.uint8)
    occluded[40:100, 20:50] = 200
    assert activity.update(occluded, 0, [machine, worker]) == []
    clear = np.zeros_like(occluded)
    assert activity.update(clear, 0.2, [machine]) == []
    moved = clear.copy()
    moved[40:100, 20:50] = 150
    assert activity.update(moved, 0.4, [machine]) == [machine]


def test_machine_moving_behind_a_worker_is_still_active():
    activity = MachineActivity(3, 0.02, 0.3)
    machine = detected("excavator", (20, 20, 100, 100))
    worker = detected("person", (30, 40, 45, 100))
    base = np.zeros((120, 120, 3), dtype=np.uint8)
    activity.update(base, 0, [machine, worker])
    swung = base.copy()
    swung[20:60, 50:100] = 150
    assert activity.update(swung, 0.2, [machine, worker]) == [machine]


def test_machine_hidden_by_people_is_not_judged():
    activity = MachineActivity(3, 0.02, 0.3)
    machine = detected("excavator", (20, 20, 100, 100))
    crowd = detected("person", (20, 20, 100, 90))
    base = np.zeros((120, 120, 3), dtype=np.uint8)
    activity.update(base, 0, [machine, crowd])
    changed = base.copy()
    changed[20:90, 20:100] = 200
    assert activity.update(changed, 0.2, [machine, crowd]) == []
