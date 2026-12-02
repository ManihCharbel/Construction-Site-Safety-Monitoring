# Prerequisites for the geometry review

<!-- reader-summary:start -->

## Summary

A short note on what had to be in place before the geometry work (calibration, zones, machine activity and danger zones) could be reviewed: which branches were combined, which detector the main branch selects, and which tasks depend on which. It is a review aid for the team rather than a description of the system.

## Definitions

| Term | Meaning |
| --- | --- |
| Geometry layer | The part of the system that maps people to the ground and checks restricted zones and danger zones. |
| Branch | A separate line of work in git. Each task has its own branch, and finished work is merged into main. |
| Pull request (PR) | A proposed change to the code that a second team member reviews before it is merged into the main branch. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Task IDs | Labels such as S2-3 in the plan: S is a stage (0 to 5) and the number after the dash is the task in that stage. |

<!-- reader-summary:end -->

---














The integration branch brings the latest main, the reviewed foundation, the
team's gate and persistence vote, and the latest detector export fix together.
Main selects the fine-tuned YOLOE-26n. The geometry tools consume full-resolution
Detection objects and return ZoneFact objects, so the event JSON stays compatible.

The earlier laptop and hub branches are alternate implementations. The review
uses the already tested foundation runner and compatible hub upload protocol.
Those alternate branches remain available for comparison. Review the integration
before merging the stacked geometry tasks.

The required S0-2 schema and configuration code is in this branch. S3-1 and
S3-3 can proceed in software. S3-2 uses S3-1, and S3-4 uses S3-1 and S3-3.
S3-5 is optional and follows the S4-1 event rules.

Open project work also includes the real export parity and Pi measurements,
the offline Android check, the PPE workstream, event rules and officer review,
and evaluation on agreed footage. See PLAN.md for owners and acceptance checks.
