# M5.3.6 human approval log

`approval_events.jsonl` does not exist until a person records a decision. It is an
append-only, hash-chained log. Editing, reordering, or deleting a line invalidates the whole
log, and the analysis then refuses to use any approval.

## Recommended: one consolidated review, one confirmation

```bash
# Read-only: the consolidated summary of all 40 items and any recorded events
python experiments/milestone_5_3_6/run_adjudication.py approval-summary
# Interactive (terminal only): review, correct individual items, then confirm once
python experiments/milestone_5_3_6/run_adjudication.py approve-set
```

`approve-set` works like this:

1. It shows all 40 selected labels in one table. Originally disputed items are flagged `D`,
   the three interpretation-sensitive card items are flagged `C`, and each explanation is
   marked `AI` (AI-drafted) or `R2` (Reviewer 2).
2. It lists any decisions already recorded. Those items are never re-decided or duplicated.
3. You choose once whether to adopt the AI drafts for the disputed items. Adopted drafts are
   recorded as AI-drafted, never as your own writing. You also choose once how the frozen card
   wording applies: confirm FALSE, revise to TRUE, defer as a rubric ambiguity, or decide each
   card item individually.
4. You can open any item by number and correct it (revise, mark unresolved, defer, exclude, or
   write your own rationale) without restarting.
5. Nothing is recorded until you type `I ATTEST` and then the exact phrase
   `APPROVE <n> ITEMS`. Anything else leaves every label provisional.

The single recorded event lists every approved item ID, its label, its evidence fingerprint, a
fingerprint of the summary you reviewed, your identifier, and the actual confirmation time.

## Other commands

```bash
python experiments/milestone_5_3_6/run_adjudication.py approve      # item-by-item revisions
python experiments/milestone_5_3_6/run_adjudication.py attest-reviewer reviewer_2
python experiments/milestone_5_3_6/run_adjudication.py analyze-approved
```

`attest-reviewer` must be run by the reviewer named. `analyze-approved` writes to
`results/milestone_5_3_6/approved_adjudication_v1/` and refuses to run unless a gold ledger
built from genuine events validates. Reviewer 1 has no rationales. The ledger contract needs one
per submission, so Reviewer 1's judgments cannot be cited, and the ledger reports that
two-reviewer support is absent.

Do not look at model outputs while adjudicating. Use
`results/milestone_5_3_6/provisional_adjudication_v1/adjudicator_packet/` only.
