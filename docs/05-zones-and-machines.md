# Restricted zones and danger zones around machines

## Summary

- **Ground distances in metres from a single camera.** A per-camera homography maps each worker's
  feet and each machine to the ground. In 300 simulated trials (three 1920 × 1080 views, 100 each)
  with up to 5 px of error on the reference points, **the largest error on a 10 m distance was
  0.146 m**, against the 1 m the plan allows.
- **A calibration tool that refuses a bad calibration:** it rejects reference points that lie
  nearly on a line, refuses to save four points without an independent distance check, and refuses
  any check with an error over 1 m. If a camera cannot be calibrated, zones fall back to the image.
- **Restricted zones work on real footage.** On a real construction clip a worker walked into a
  trial zone and out again: the zone fact appeared at 34.8 s (worker inside at 35.0 s) and cleared
  at 37.2 s (outside at 37.5 s). Replaying the saved detections matched the live node's geometry on
  **all 259 frames**.
- **Danger zones only around machines that move.** Machine activity comes from pixel changes inside
  the machine's box, with people masked out so a worker walking past a parked machine does not wake
  it. A moving dump truck was flagged active on **all 38 samples** between 20.0 and 27.4 s.
- **The operator in the cab is not flagged:** a person up in a machine's box is skipped, while a
  worker standing beside it is still checked, and a tower crane never hides the people beneath it.

## How it works

1. **Calibrate** each camera once: click at least four ground points on a frame and enter their
   positions in metres (`scripts/calibrate.py`). The fit is a homography from image pixels to the
   ground plane (`edge_camera/geometry.py`).
2. **Draw zones** as polygons on the camera's view (`scripts/draw_zones.py`); a worker's foot point
   (bottom centre of the box) inside a polygon is in the zone. Boundaries count as inside.
3. **Machine activity** (`edge_camera/activity.py`): grey-level changes inside the current machine
   box over the last `geometry.activity_window_seconds`, with pixels under any person box left out.
4. **Danger zones** (`edge_camera/geometry.py`): a circle of the machine type's radius
   (`configs/default.yaml`) around each active machine; a worker whose foot point falls inside is
   flagged.
5. The **persistence vote and event rules** turn zone facts into one alert per violation.

A machine box cut by the bottom of the frame uses its lowest visible row, so it keeps its danger
zone; a person cut off there has no visible feet and is not placed. A person counts as the operator
when their box lies inside the box of a machine with a danger radius and their feet are at least
`geometry.operator_foot_band` of the machine's height above its bottom edge.

## Evidence

| Check | Result | Still needed |
| --- | --- | --- |
| Ground distance | Largest error 0.146 m over 300 simulated trials with 5 px jitter; synthetic tests of perspective mapping and invalid calibrations | Three fixed-camera clips with known ground distances held out of each fit |
| Restricted zone | Real worker crossing: fact from 34.8 s to 37.0 s, cleared at 37.2 s; recorded node and replay matched on 259 of 259 frames | Done for image-space zones |
| Machine activity | Moving dump truck active on 38 of 38 samples; 1,192 machine observations over 7 tuning clips, 1,185 flagged active | A fixed-view parked machine for specificity, and labelled moving intervals |
| Danger zone and operator | Synthetic recorded tests: active machine flagged, operator excluded, parked machine silent | Real footage with measured ground references |

Machine activity on the tuning clips, at 5 processed frames per second with the 640 px ONNX
detector (held-out clips excluded):

| Clip | Processed frames | Machine boxes | Active flags | Observation |
| --- | ---: | ---: | ---: | --- |
| `korea_4-4` | 49 | 59 | 58 | The excavator changes position; some frames also flag the yellow lifting gear |
| `korea_3-2` | 118 | 73 | 72 | The excavator moves around the trench; missed at about 2 s, called a grader at about 4 s |
| `korea_4-3` | 102 | 133 | 132 | Lifting motion; the suspended excavator is also flagged |
| `korea_6-5` | 107 | 13 | 13 | Few machine boxes; a crane flagged near 20 s |
| `korea_2-1` | 170 | 167 | 167 | Excavator motion near the slab; some views called a wheel loader |
| `ce1-1` | 255 | 584 | 582 | The dump truck crosses in front of the dozer; the view pans |
| `korea_1-1` | 259 | 163 | 161 | The excavator swings and digs while the viewpoint shifts |
| **Total** | **1,060** | **1,192** | **1,185** | |

These are observation counts without independent activity labels; every clip pans, cuts or shows
suspended equipment, so none is a clean parked-machine control.

**Failure cases found:**

- A hand-selected parked truck cab was flagged on all 34 samples from 5.0 to 11.6 s while the camera
  view shifted. Activity needs a stationary camera.
- The single real zone crossing produced two alerts: the box-overlap rule placed the worker at two
  places as they moved. The system deliberately keeps no worker identity.

## How to calibrate a camera and draw zones

1. Pick a frame from a permitted clip with a fixed view and visible ground references, then run
   `python -m scripts.calibrate clip.mp4 data/cam1-calibration.yaml --frame 0`. Click at least four
   points spread over the ground, such as the corners of a slab; no three on one line. Enter each
   point's position in metres from a common origin.
2. Check distances against independent references. Four points always fit exactly, so the tool
   refuses to save four points without at least one independent check; with five or more it also
   leaves each point out in turn. For a repeatable check, pass `--references pairs.yaml`:

   ```yaml
   reference_pixels: [[20, 20], [80, 20], [100, 100], [0, 100]]
   reference_ground_m: [[0, 0], [10, 0], [10, 10], [0, 10]]
   distance_checks:
     - pixels: [[20, 50], [80, 50]]
       metres: 8
   ```

   Or pass an independent check list with `--checks`. These coordinates are a format example; use
   measured distances. A check over `geometry.calibration_max_distance_error_m` (1 m) is refused.
   If a camera fails, set `geometry.use_image_space_zones: true` and draw zones with
   `--image-space`; metre-based danger zones are then unavailable.
3. Draw zones: `python -m scripts.draw_zones clip.mp4 data/cam1.yaml --camera data/cam1-calibration.yaml --name restricted`.
   Click vertices in perimeter order; add more polygons by feeding the last file back in.
   `--vertices` takes a YAML file for repeatable runs.
4. Run the detector with geometry:

   ```bash
   python -m edge_camera.run --video clip.mp4 --output data/run --camera-geometry data/cam1.yaml
   ```

   To change the calibration or zones without rerunning the detector:

   ```bash
   python -m scripts.replay_geometry --video clip.mp4 --detections data/run/detections.jsonl \
     --camera data/cam1.yaml --output data/zone-facts.jsonl
   ```

   Add `--geometry-events` to apply the persistence vote and event rules: each confirmed event gets
   three highlighted photos and an H.264 clip. Add `--upload --start-at <capture time with time zone>`
   to send them to the hub. For a different detector export, pass `--model` and a `--config` whose
   `detector.input_size` matches its manifest.
