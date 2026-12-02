# Contributing

<!-- reader-summary:start -->

## Summary

How the three team members work together: nothing is pushed straight to the main branch, every task from the plan is one branch and one pull request, each needs a second person's approval and passing automatic checks, and commit messages follow one format. It also says where datasets, weights and footage live (the shared Drive, never git), how internet footage may be used, how privacy is protected, how decisions are logged and what to do when someone is blocked.

## Definitions

| Term | Meaning |
| --- | --- |
| Pull request (PR) | A proposed change to the code that a second team member reviews before it is merged into the main branch. |
| Branch | A separate line of work in git. Each task has its own branch, and finished work is merged into main. |
| CI | Continuous integration: automatic tests and style checks that run on every proposed change before it is accepted. |
| Commit and git | git records every change to the files as a numbered 'commit', so the history of the project can be traced. |
| Task IDs | Labels such as S2-3 in the plan: S is a stage (0 to 5) and the number after the dash is the task in that stage. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in docs/decisions.md. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |

<!-- reader-summary:end -->

---














How the three of us work in this repo. Short.

## The rules

1. Never push to `main`. Every change goes through a pull request (PR).
2. One task from `docs/PLAN.md` = one branch = one PR.
3. Every PR needs one approval from someone other than the author, and green CI, before it is merged.
4. Never commit datasets, weights, footage, photos or clips. They go in the shared Drive folder.
5. Never hard-code thresholds or sizes. They go in `configs/default.yaml`.
6. Never put names, phone numbers, site addresses or the deadline in the repo.
7. Never reopen a decision from the architecture doc (D1 to D24) in code. Raise it with the team first.
8. If you are blocked for more than half a day, say so in the team chat the same day.

The sections below explain how to follow each rule.

## Tasks

- The task list is `docs/PLAN.md`. Each task has an ID (`S2-2`), an owner, a "Done when" check and the tasks it needs.
- Start a task only when the tasks in its "Needs" column are merged.
- Progress is shown by the PR itself:

| PR state | Meaning |
|---|---|
| No branch yet | Not started |
| Draft PR | In progress |
| Open PR, ready for review | Waiting for review |
| Merged | Done |

- Work you find that is not in the plan: tell the team in the chat. If it is needed, it is added to `docs/PLAN.md` in a `docs(plan): ...` PR with an owner and an ID. Do not grow your current PR to include it.

## Branches and pull requests

Branch name: the task ID and a short name, lower case.

```
s2-2-quality-gate
s4-1-rules-engine
fix-upload-retry        (bug fix with no task)
docs-plan-week3         (docs only)
```

Steps for every task:

```bash
git checkout main
git pull
git checkout -b s2-2-quality-gate
# work and commit
git push -u origin s2-2-quality-gate
gh pr create --draft --title "feat(edge_camera): quality gate (S2-2)"
```

- Open the PR as a draft on your first push, so the others see you started.
- Mark it "Ready for review" when the "Done when" check passes.
- Merge with **Squash and merge**. The PR title becomes the commit on `main`.
- Delete the branch after merging.

## Reviews

| Area | Usually written by | Reviewed by |
|---|---|---|
| `training/`, model exports | A | B |
| `edge_camera/` pipeline, geometry, Pi | B | C |
| `site_server/`, Docker, `eval/` | C | A |
| `configs/`, `edge_camera/schema.py`, `docs/event-message.md` | anyone | both other members |
| `docs/` only | anyone | anyone |

The reviewer:

- Reviews within one day. If that is not possible, says so in the PR, and the author asks the third member.
- Runs the tests locally (`pytest`), not only reads the diff.
- Checks the "Done when" evidence is in the PR description.
- Approves, or requests changes with a clear reason.

The author:

- Fixes requested changes, or explains in the PR why not.
- Merges after approval. The reviewer does not merge someone else's PR.

## Commit messages

Format: `type(scope): what changed`, in lower case, no full stop.

```
feat(edge_camera): quality gate with per-worker occlusion
fix(site_server): retry upload after Wi-Fi drop
docs(plan): move camera health to optional
test(eval): wilson interval edge cases
chore(ci): pin ruff version
```

- Types: `feat` (new behaviour), `fix` (bug), `docs`, `test`, `refactor` (no behaviour change), `chore` (tooling), `perf` (speed).
- Scopes: `edge_camera`, `site_server`, `training`, `eval`, `configs`, `docs`, `ci`.
- PR titles use the same format with the task ID at the end: `feat(edge_camera): quality gate (S2-2)`.

## Definition of done

A task is done only when all of these are true:

1. The "Done when" check from `docs/PLAN.md` is shown in the PR (test output, screenshot, results file or demo link).
2. New logic has tests, and CI is green (`pytest`, `ruff`).
3. No thresholds or sizes are hard-coded; they are in `configs/default.yaml`.
4. Any new number (speed, accuracy, metric) is written in the doc it belongs to (`docs/01-training-data.md` to `docs/07-responsible-ml.md`).
5. Any new dataset or model is recorded in `docs/decisions.md`.
6. The diff has no data, weights, footage, photos or clips.
7. The PR is approved and squash-merged.

## Data, weights and footage

Nothing heavy goes in git. It all lives in the shared Google Drive folder. The link is in the team chat, not in the repo.

```
datasets/raw/<name>/        downloaded as-is, with its LICENSE file
datasets/labels/            pseudo-labels and reviewed labels
datasets/test/              detector test sets (CS_Detection test split; Peru Construction, reported only); SPLIT.md says which folders never enter training
weights/detector/           fine-tuned detector: .pt, .onnx, .param/.bin, with a RESULTS.md per run
weights/ppe/                downloaded PPE candidate weights with their licence files
footage/internet/           test videos from the internet; licence or permission listed in eval/footage_index.csv
evidence-samples/           photos and clips from test runs, for the report
```

- Name weights with the week and task: `yolo26n_cs_w2_S1-5.pt`. Never overwrite a file; add a new one.
- Download with the Drive desktop app or `gdown`. In Colab, mount the Drive folder.
- The only images allowed in git are tiny synthetic test fixtures in `tests/fixtures/`.
- Models that results depend on are published as files of a GitHub release (never committed),
  listed in `scripts/fetch_release.py` with their checksums in the release's `SHA256SUMS.txt`.
  Only files whose licence allows it are released; footage and evidence never are.

### Footage: consent and privacy

| Footage | Allowed use | Rules |
|---|---|---|
| Internet videos | Testing, tuning and evaluation; never training | Use a clip only if its licence allows reuse (for example Creative Commons, Pexels or Pixabay) or its owner gave written permission. Record the URL and the licence or permission in `eval/footage_index.csv` before using it. Copies stay in Drive `footage/internet/`, never in the repo, and are not re-shared |
| Evidence from test runs (photos, clips, crops) | Report and demo | Stays in Drive `evidence-samples/`. Blur faces before using it in any slide, report or video |

- Keep a copy of each permission (email or message screenshot) in Drive next to the clip.
- If a licence requires attribution, credit the clip in the report and the demo video.
- All copies of footage and evidence are deleted from Drive at the end of the course.
- No names, phone numbers or site addresses in the repo or in file names.

## Decisions

- The architecture doc owns the decisions (D1 to D24) and open questions (O1 to O8).

- Write new decisions in `docs/decisions.md` using its template, in a `docs(decisions): ...` PR. The doc owner copies them into the doc later.
- Closing an open question (for example O8, the PPE model) also goes in `docs/decisions.md`.
- To change D1 to D24: raise it in the team chat or the weekly call first. No code until the team agrees and the decision is written down.

## Blockers

If something stops you for more than half a day:

1. Post in the team chat: which task is blocked, what you tried, what you need, and from whom.
2. If you have a PR open, add the same note as a PR comment.
3. The person asked replies within one day, even if only to say when they can help.
4. If a blocker puts a weekly milestone in `docs/PLAN.md` at risk, raise it in the weekly call so tasks can be moved.

## Weekly call

One short call a week. Each person says what they merged, what is blocked, and what they will finish next week. If owners or hours change, update `docs/PLAN.md` in a `docs(plan): ...` PR.
