<!-- reader-summary:start -->
<!--
## Summary

The checklist that appears in every pull request: which plan task the change belongs to, what changed, the evidence that the task's 'done when' check passes, and four ticks (tests and CI, no hard-coded thresholds, no data or weights in the change, results recorded in the right document). This file is a template, so the summary and definitions are hidden in this comment and do not appear in pull requests.

## Definitions

| Term | Meaning |
| --- | --- |
| Pull request (PR) | A proposed change to the code that a second team member reviews before it is merged into the main branch. |
| CI | Continuous integration: automatic tests and style checks that run on every proposed change before it is accepted. |
| Task IDs | Labels such as S2-3 in the plan: S is a stage (0 to 5) and the number after the dash is the task in that stage. |
-->
<!-- reader-summary:end -->

**Task:** S0-0 (from `docs/PLAN.md`)

**What changed:**

**Done-when evidence:** (test output, screenshot, results file or demo link)

**Checklist**
- [ ] Tests added or updated; CI green
- [ ] Thresholds and sizes in `configs/`, not in code
- [ ] No data, weights, footage or evidence in the diff
- [ ] Results or decisions recorded (`docs/benchmarks.md`, `training/RESULTS.md`, `eval/RESULTS.md`, `docs/decisions.md`) if any
