# Prerequisites for the geometry review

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
