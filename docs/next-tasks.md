# Work available while PPE is developed

<!-- reader-summary:start -->

## Summary

A short list, written while the PPE module was still being built, of the work that could go ahead without it: geometry, the evaluation harness, officer review, the dashboard, detector export checks and Pi verification. It also records what the foundation adds and which unmerged branches to review before writing new code.

## Definitions

| Term | Meaning |
| --- | --- |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Geometry layer | The part of the system that maps people to the ground and checks restricted zones and danger zones. |
| Machine activity | Whether a machine is moving, judged by how much the pixels inside its box change over a few seconds (frame differencing). |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Wilson interval | A 95% confidence range for a proportion such as recall, so a small test set is not over-trusted. |
| False alarm | An alert about a violation that is not there. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Rules engine | Turns confirmed violations into events: one alert per violation at a place, a cooldown (30 seconds) before the same one can alert again, a severity level and an escalation if it continues. |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| Branch | A separate line of work in git. Each task has its own branch, and finished work is merged into main. |
| Pi bring-up | Setting up a new Raspberry Pi and measuring that the software runs on it: camera, speed, memory and temperature. |
| Task IDs | Labels such as S2-3 in the plan: S is a stage (0 to 5) and the number after the dash is the task in that stage. |

<!-- reader-summary:end -->

---














The foundation supplies detector output, a marked evidence demonstration and the
offline hub path. It does not yet decide that a real worker has violated a rule.
The PPE owner keeps model selection, crop quality checks, helmet/vest inference
and tri-state PPE decisions. The shared types remain the integration contract.

These tasks already appear in PLAN.md and can progress without implementing PPE.

| Priority | Task and plan reference | Deliverable and acceptance check |
|---|---|---|
| 1 | Calibration and restricted zones (S3-1, S3-2) | Ground calibration and polygon tools. A person's foot point entering a zone produces the existing ZoneFact. Test inside/outside/boundary cases and record calibration error on tuning footage. |
| 2 | Machine activity and danger zones (S3-3, S3-4) | Frame-difference activity and configured radii. Parked machines produce no danger alert; operators in cabs are excluded. Record errors on tuning clips. |
| 3 | Event evaluation harness (S5-1) | Match by camera, type and time. Report recall with a Wilson interval, false alarms/hour, median/p95 alert delay and coverage. Test duplicate predictions and missed events on synthetic data first. |
| 4 | Officer review and history (S4-3) | Confirm/False alarm actions persisted in SQLite; camera/type/day/status filters. Feedback survives page refresh and hub restart. The current evidence page is only the Stage 0 viewer. |
| 5 | Reuse voting; implement event rules (S2-4, S4-1) | Review/reuse the existing persistence-vote branch, then implement cooldown, duplicate merging, severity and escalation with synthetic ZoneFact/PPEResult inputs. No tracker or worker IDs. Hidden/can't-tell observations cast no vote. This consumes the friend's outputs rather than implementing PPE. |
| 6 | Dashboard (S4-4) | Counts by camera, type and day plus a defined trend rule. Separate demo events from real alerts; show node health as unavailable until a real status source exists. |
| 7 | Detector/export verification (S1-2, S1-6, S1-10 remainder) | Review v2 labels, export the actual checkpoint, run 20-image parity and existing machine/video checks. Report the exact inference head and runtime. |
| 8 | Pi and network verification (S1-7, Stage 0 acceptance) | Camera bring-up, detector benchmark, H.264 encoding and Android notification with internet off. Verify Wi-Fi outage recovery. Full live deployment and the integrated one-hour run follow later. |
| 9 | Footage and annotation (S0-3, S5-2) | Complete source URLs/permissions and annotate violation intervals. Zone-event annotation can begin now. Held-out clips stay reserved for final evaluation. |

The best independent development pair is geometry plus the evaluation harness.
Officer review/history is another useful workstream that relies on the hub.
Follow PLAN.md prerequisites, use one task branch per PR, and obtain independent
approval before merging.

## What the foundation adds

- CPU-only NCNN/ONNX detection with checksums and the trained label map, returning
  full-resolution Detection objects from one full-frame inference pass.
- Recorded-video processing and JSON logs. An explicit, visibly marked stand-in
  demo exercises evidence delivery without claiming to run PPE.
- Three photos and software H.264/yuv420p MP4 with faststart for the phone page.
- Photos-first event API, delayed clips, immutable evidence and SQLite metadata.
- Persistent upload retries, a single-uploader lock and a local ntfy outbox.
- Hub/ntfy Docker configuration, CI, export/parity checks and Pi benchmark tools.

The audit fixes JSON serialization of detector coordinates, the phone-video
codec, demo labeling, invalid runtime configuration, last-photo timestamps,
unnecessary frame buffering, corrupt queue entries, concurrent upload attempts
and misleading success when a clip is still pending.

Real checkpoint parity, Docker execution, Android delivery and Pi performance
need their actual acceptance checks. Synthetic tests and publishing a branch do
not complete those measurements.

## Existing branches to review first

The remote already contains unmerged laptop-pipeline, minimum-hub, quality-gate
and persistence-vote proposals. The earlier main-only review missed them. Do not
schedule the gate or vote as new implementations: review and integrate the
existing work. The laptop runner/hub alternatives overlap this foundation and
need a deliberate choice during review; neither remote proposal is overwritten.
