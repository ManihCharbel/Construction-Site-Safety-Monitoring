# Footage and evidence privacy

<!-- reader-summary:start -->

## Summary

The rules for handling footage and evidence: use internet video only with a reuse licence or written permission, keep everything outside git in restricted storage, show evidence only to the safety officer and supervisor, never identify or follow workers, blur faces before showing anything in a report, delete all copies at the end of the course, and keep names, phone numbers and site addresses out of the repository. It ends with a template for recording a permission.

## Definitions

| Term | Meaning |
| --- | --- |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| Tracker and worker ID | A tracker follows each person through the video and gives them an ID. The project deliberately has none, to protect privacy. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| Offline | Nothing needs the internet while the system runs. Alerts travel over the site's own Wi-Fi. |

<!-- reader-summary:end -->

---














These implementation rules apply the privacy section of CONTRIBUTING.md and
the architecture's no-tracking and human-review decisions. Team agreement is
still required under S0-7; this document does not claim it has been obtained.

## Collection and access

Use internet footage only with a licence permitting reuse or written permission.
Record the source URL, permitted use and permission location in the footage
index before use. Keep permissions in the shared Drive folder, not this repo.
Held-out footage is reserved for final evaluation and never used for tuning.

Run the system on the isolated site network. Evidence is visible only to the
safety officer and supervisor; restrict access to the Wi-Fi, hub and shared
Drive accordingly. The foundation LAN services have no individual accounts and
must not be published to the internet. Do not upload evidence to cloud services
automatically or add public sharing links.

Keep full frames and highlighted media only as needed for officer review and
the project's permitted evaluation. There are no worker IDs, face recognition,
appearance embeddings or per-worker histories. Do not infer worker identities
from detector outputs. An officer reviews each event; software imposes no
automatic sanction.

## Retention and sharing

Keep development footage, model outputs and evidence outside Git in the agreed
Drive locations. Evidence queues retain files through network outages; successful
delivery removes only queue state. The officer or supervisor manages retention
of both node and hub copies. Delete footage and evidence from shared Drive at
the end of the course, as CONTRIBUTING.md requires, and delete associated node,
hub, exported demo and backup copies at the same time. Clearing a container does
not clear its named volume; include persistent volumes in deletion checks.

Blur faces before including any real footage or evidence in a report, slides or
demo. Credit sources where required, and do not redistribute source footage
beyond its permission. Keep names, phone numbers and site addresses out of
repository files, filenames and logs.

## Permission record template

Store a filled record next to the footage in the restricted Drive folder:

| Field | Record |
|---|---|
| Footage index ID | |
| Original source URL | |
| Licence or written permission reference | |
| Permitted activities: testing, evaluation, report excerpts | |
| Restrictions and required attribution | |
| Storage and deletion agreement | |
| Permission evidence file location | |

Do not fill this template with personal information inside the repository.
