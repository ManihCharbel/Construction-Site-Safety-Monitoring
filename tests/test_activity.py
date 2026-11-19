import numpy as np
import pytest

from edge_camera.activity import MachineActivity
from edge_camera.schema import Box, Detection


def detected(label, box, frame=0):
    return Detection(frame, label, Box(*box), 0.9)


def test_frame_differencing_is_regional_and_expires():
    activity = MachineActivity(3, 0.02, 5)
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
