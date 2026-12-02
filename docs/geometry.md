# Camera calibration and geometry

<!-- reader-summary:start -->

## Summary

How to calibrate a camera and draw zones: click at least four ground points on a frame and enter their measured positions in metres, check distances against independent references, then draw restricted-zone polygons. If calibration is not accurate enough, zones can be drawn directly in the image instead, but distances in metres are then unavailable. It also explains how confirmed alerts come from recorded video.

## Definitions

| Term | Meaning |
| --- | --- |
| Geometry layer | The part of the system that maps people to the ground and checks restricted zones and danger zones. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Machine activity | Whether a machine is moving, judged by how much the pixels inside its box change over a few seconds (frame differencing). |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |

<!-- reader-summary:end -->

---














Geometry implements S3-1 through S3-4. It uses the shared Detection and
ZoneFact types. A zone fact describes one frame. The existing vote and eventual
event rules decide whether to issue an alert.

1. Pick a frame from a permitted tuning clip with a fixed camera view and visible
   ground references. Use a local environment with Tk for the click tools.
   Create a directory for your local camera configs before saving.
2. Use `python -m scripts.calibrate clip.mp4 data/cam1-calibration.yaml --frame 0`.
   Click at least four points distributed across the ground plane, such as the
   corners of a slab. No three of the four may lie on one line: points along a
   lane marking or a kerb fit many different maps, so the tool refuses them
   (`geometry.calibration_min_spread`). Record each matching ground coordinate
   in metres relative to a common origin. More points are useful when ground
   positions are independently known.
3. Check distances against independent ground references, especially near the
   intended zones. For a repeatable check, pass `--references pairs.yaml` with
   the following keys. Four points always fit exactly, so their RMSE is 0 and
   proves nothing; with four points the tool refuses to save until at least one
   independent distance check is given. With five or more, it also leaves each
   point out in turn and reports how far that point then lands from its
   measured position.

   ```yaml
   reference_pixels: [[20, 20], [80, 20], [100, 100], [0, 100]]
   reference_ground_m: [[0, 0], [10, 0], [10, 10], [0, 10]]
   distance_checks:
     - pixels: [[20, 50], [80, 50]]
       metres: 8
   ```

   To validate an interactive calibration, pass the independent check list in
   a separate YAML file with `--checks`.

   These coordinates are a format example. Use measured distances for the clip
   acceptance checks. The project plan calls for independent distance errors
   within one metre on three clips. Each check must use at least one point
   omitted from the fit. The tool refuses to save when a supplied check exceeds
   `geometry.calibration_max_distance_error_m` (one metre by default).
   If a clip fails, explicitly select image
   space for restricted zones with `geometry.use_image_space_zones: true` in its
   local run configuration and draw the polygon with `--image-space`.
   In fallback mode, metre-based machine danger
   results are unavailable.
4. Run `python -m scripts.draw_zones clip.mp4 data/cam1.yaml --camera data/cam1-calibration.yaml --name restricted`.
   Use the same camera view and resolution. Click vertices in perimeter order.
   Add further polygons by using the last file as input and naming a new output.
   Image-space-only configs can be created with `--image-space`. The tool also
   accepts a `--vertices` YAML file for repeatable runs.
5. Run the detector with the camera geometry enabled. It writes the active
   machines and zone facts alongside detections in `detections.jsonl`.

   ```bash
   python -m edge_camera.run --video clip.mp4 --output data/run \
     --camera-geometry data/cam1.yaml
   ```

   For a different detector export, use `--model path/to/model.onnx` and pass
   a local `--config` whose `detector.input_size` matches its manifest. The
   shared 640 px v2 export and the current 800 px S2 config differ.

   To change the calibration or the zones without rerunning the detector, replay
   the detections against the same original video.

   ```bash
   python -m scripts.replay_geometry --video clip.mp4 --detections data/run/detections.jsonl \
     --camera data/cam1.yaml --output data/zone-facts.jsonl
   ```

   The run configuration defaults to `configs/default.yaml`. Replay reports
   source frame, time, active boxes and zone facts. For live integrations,
   call MachineActivity.update and CameraGeometry.evaluate on each processed
   frame with its original detections and monotonically increasing time.

The ground point is the bottom centre of each box. A machine box cut off at
the bottom of the frame uses its lowest visible row, so the machine keeps its
danger zone; a person cut off there has no visible feet and is not placed.
Polygon boundaries count as occupied.

### Confirmed alerts from recorded video

Add `--geometry-events` to the recorded run with `--camera-geometry` to apply
the shared persistence vote and event rules to zone facts. The run writes
three highlighted photos and an H.264 clip per confirmed event, with encode
time and event IDs in `run.json`. The last-seen photo is the latest
confirming observation within the clip window. Only frames with an associated
confirmation are marked in the clip. For delivery, add `--upload` and provide
the recording's capture start time in ISO 8601 with a time zone via
`--start-at`. The existing local queue sends the photos first and then the
clip. Keep evidence inside the officer's private local storage. This recorded
mode evaluates geometry only.

A person is treated as a machine's operator, and skipped, when their box lies
inside the box of a machine with a danger radius by the configured fraction
and their feet are at least `geometry.operator_foot_band` of the machine's
height above its lowest edge, that is, up in the cab. Someone standing on the
ground in front of or beside a machine is still checked, and a tower crane
(no radius) never hides the people beneath it. A worker standing farther from
the camera than the machine, inside its box, can still be taken for an
operator.

Each active machine with a configured radius is evaluated separately. The
checker takes machine activity from recent grayscale pixel changes in the
current box at fixed image coordinates, over the last
`geometry.activity_window_seconds` by time. Pixels covered by a person box in
either frame are left out, so a worker walking past a parked machine does not
make it active; when people cover more than
`1 - geometry.activity_min_visible_fraction` of the box, that comparison is
skipped. This needs a stationary camera. Shadows, camera motion and other
motion in a box can still look like machine motion. No history is available
on the first frame.

Synthetic tests cover perspective mapping, invalid calibration, entry and
exit, operators, static and moving machines, and recorded-video replay.
Acceptance still requires the team's permitted tuning clips and ground
references. Review distance errors on three clips, machine activity on five,
and document the restricted-zone and active-machine scenarios in the plan.
The optional health task depends on the event rules (S4-1).

The first five tuning clips have been reviewed for activity, with findings
and remaining field acceptance checks recorded in [evaluation results](../eval/RESULTS.md).
