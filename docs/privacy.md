# Footage and evidence privacy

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
