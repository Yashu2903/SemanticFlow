# Adjudicator packet (no model outputs)

`approval_worklist.csv` lists every review item with the frozen v3 predicate wording, the source text, both reviewers' judgments, the presented label, and its provenance. Disputed items carry an AI-drafted rationale that is **not human-authored** and has not been approved.

Everything else in the parent directory reveals model decisions. Do not open it while adjudicating.

Record decisions only through the interactive workflow:

```bash
python experiments/milestone_5_3_6/run_adjudication.py approve
```
