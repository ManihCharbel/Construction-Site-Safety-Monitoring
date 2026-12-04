# Responsible ML

Six topics, each tied to evidence in this repository, each with who could be harmed. The worst
risk, a worker wrongly disciplined after a false alarm, is checked with numbers and a test in
[section 2](#the-worst-risk-a-worker-disciplined-after-a-false-alarm).

## 1. Privacy by design

**Who could be harmed:** workers on camera, if their images leave the site, are seen by people
other than the officer, or are used to watch or rate them.

- **No tracking and no identity.** The system has no tracker, no worker ID, no face recognition, no
  appearance embedding and no per-worker history (D5, D10; `AGENTS.md` rule 3). The persistence
  vote only asks whether a flagged box sits where one was flagged a moment ago
  (`edge_camera/vote.py`).
- **Nothing leaves the site.** The node, hub and push server run on the local Wi-Fi with no cloud
  service and no internet at run time ([offline edge deployment](06-offline-edge-deployment.md)). Evidence is
  never uploaded to the cloud or shared publicly by default.
- **Evidence for the officer only.** Only the safety officer and supervisor see events. The LAN
  services have no individual accounts, so they must stay on the isolated site network and never be
  exposed through port forwarding.
- **Only what is needed is kept.** Full frames and highlighted media are kept only for officer review
  and permitted evaluation. Footage and evidence are deleted at the end of the course, including the
  node, hub, demo and backup copies and the Docker named volumes.
- **Faces are blurred** before any real footage or evidence appears in a report, slides or demo.
  Names, phone numbers and site addresses never enter the repository, file names or logs.

## 2. A human decides

**Who could be harmed:** a worker blamed for a false alarm; a worker left unprotected by a missed
violation; the officer, if false alarms are so frequent that real ones get ignored.

- Only "not wearing" can raise an alarm; can't tell raises nothing ([helmet and vest check](03-ppe-check.md)).
- A violation must persist at the same place in 4 of the last 5 checks before it becomes an event.
- The officer confirms or dismisses every event from the photos and clip. The software imposes no
  automatic sanction (`AGENTS.md` rule 7).

### The worst risk: a worker disciplined after a false alarm

A false alarm names no one, but the photos show a worker, and a supervisor could act on them.

| Check | Result |
| --- | --- |
| How often S2 calls a worn item missing, image benchmark | 121 of 2,520 worn items = 4.8% (4.0 to 5.7) ([system against baselines](04-system-vs-baselines.md)) |
| False alarms on the held-out test videos | S2, the node's configuration: 26 in 0.136 h = 191 per camera-hour (125 to 280); S: 110 (62 to 182); against the 6 of the [definition of success](../README.md#definition-of-success). 99 of S's 111 false alarms were on workers wearing the item ([test videos](04-system-vs-baselines.md#on-the-test-videos)) |
| Can the software turn an alert into a confirmed violation without the officer? | No. `tests/test_foundation_hub.py::test_only_the_officer_turns_an_alert_into_a_confirmed_violation`: a node's message that carries a review status is refused (422); every event arrives as "Awaiting review"; opening the review link (a tap on a notification) does nothing (405); only the officer's decision in the officer app changes it, and a node resending the event does not undo it. `test_officer_review_persists_and_history_filters`: a review from another site is refused (403) |

At 191 false alarms per camera-hour, the officer will see far more false alarms than the 6 per hour
the design accepts. The software cannot stop an officer from confirming a false alarm; the three
photos and the clip are the evidence the officer checks before any action, and this edition has no
link from an event to any sanction.

## 3. Where accuracy differs

**Who could be harmed:** workers in the groups the system judges worse (far, small or hidden
workers, other sites and image sources), who get less protection and, where false alarms are
higher, more wrong alerts.

| Group | Evidence | Result |
| --- | --- | --- |
| Image source | [system against baselines](04-system-vs-baselines.md), S2 | 88.9% caught on the 200 author photos, 78.3% on the 1,646 GDUT-HWD images; false alarms 1.1% and 4.9% |
| Image source | Same, S | 91.4% against 71.5% caught; false alarms 0.0% and 4.1% |
| Small and distant workers | [detector](02-detector.md), Peru Construction | Workers about 12 px tall at 640 px: 3.6% of people found. The quality gate leaves workers under 40 px (S2) unjudged instead of guessing |
| Hidden workers | [detector](02-detector.md), tune frames | 92% of fully visible people found, 88% of all people |
| Machine type | [detector](02-detector.md), CS_Detection, fine-tuned YOLO26n | Recall from 0.820 (tower crane) to 0.984 (grader) per class |
| Helmets over head coverings | Not tested | No labelled example was available |

## 4. Known failure cases

**Who could be harmed:** workers near machines, if a missed or misnamed machine hides a real
danger; workers near a parked machine, by false danger-zone alerts; the officer, by duplicate
alerts.

| Failure | Count or example | Source |
| --- | --- | --- |
| Missing helmet not flagged on development stills | 32 of 50: 8 workers not detected, 8 failed the gate, 8 bare-head boxes below the rule's confidence, 8 with no bare-head box | [helmet and vest check](03-ppe-check.md#missed-helmets-and-vests-by-cause) |
| Missing helmet or vest not flagged by S2, image benchmark | 299 on judged workers (178 helmets, 121 vests): 222 left as can't tell, 77 read as worn; 443 more on workers not detected or dropped by the gate | [helmet and vest check](03-ppe-check.md#missed-helmets-and-vests-by-cause) |
| Machine named with the wrong type | Excavators seen from the front or back named `cement_truck`, `backhoe_loader` or `wheel_loader` in about ten frames | [detector](02-detector.md) |
| Parked machine flagged active | A truck cab flagged on 34 of 34 samples while the camera view shifted | [zones and machines](05-zones-and-machines.md) |
| One crossing, two alerts | The box-overlap rule placed one worker at two places | [zones and machines](05-zones-and-machines.md) |
| False `mobile_crane` boxes on tower cranes | 120 of 197 false `mobile_crane` boxes on Peru at 1280 px | [detector](02-detector.md) |

Geometry needs a stable camera view and a measured ground calibration; camera movement, small
workers, occlusion and misclassification cause missed violations and false alarms.

## 5. Data provenance and licences

**Who could be harmed:** people filmed in internet footage who never agreed to be in a test set,
and dataset authors whose licences are not respected.

- Every dataset is recorded with its licence: CS_Detection and Construction_workers CC BY 4.0,
  Construction-PPE AGPL-3.0, Peru Construction CC BY 4.0, the PPE image set CC BY 4.0 with GDUT-HWD
  Apache-2.0 ([training data](01-training-data.md), [`training/README.md`](../training/README.md)).
- 13 CS_Detection photos named after stock-photo sites were removed as a licence risk and are never
  shown. Every kept and removed photo is listed so the cleaning can be checked.
- Test images are labelled by hand, never by a model (rule 6), and the held-out clips are never used
  for tuning.
- Internet video is used only with a reuse licence or the owner's written permission, recorded in
  [`eval/footage_index.csv`](../eval/footage_index.csv): each clip's URL, Drive path, site, `use`
  (`tune` or `heldout`) and `licence` (for example `CC BY 4.0`, `Pexels`, or `permission` with
  where the permission is kept). No video is stored in git.

### Permission record template

Store a filled record next to the footage in the restricted Drive folder, never in the repository:

| Field | Record |
|---|---|
| Footage index ID | |
| Original source URL | |
| Licence or written permission reference | |
| Permitted activities: testing, evaluation, report excerpts | |
| Restrictions and required attribution | |
| Storage and deletion agreement | |
| Permission evidence file location | |

Team agreement on these rules is task S0-7 in [the plan](PLAN.md); the collaboration rules are in
[`CONTRIBUTING.md`](../CONTRIBUTING.md).

## 6. When not to use it

**Who could be harmed:** workers on a site that drops its manual inspections and relies on the
system alone.

- As the only safety control: about 1 in 5 missing helmets and vests is missed (80% caught).
- To identify, track or rate individual workers.
- With cameras far above the site (workers under 40 px are not judged), or with moving cameras.
- For danger zones in metres without a measured ground calibration.
- For equipment other than helmets and vests, or on a network open to the internet.

The full list with its evidence is in the [README](../README.md#when-not-to-use-it).
