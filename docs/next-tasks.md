# Work available while PPE is developed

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
| 9 | Footage and annotation (S0-3, S5-2) | Complete source URLs/permissions and annotate violation intervals with a second-person check. Zone-event annotation can begin now. Held-out clips stay reserved for final evaluation. |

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
