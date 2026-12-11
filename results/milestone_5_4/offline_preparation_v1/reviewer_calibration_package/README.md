# M5.4 reviewer calibration package (rubric v4 draft)

`reviewer_distribution/` is the only part to give reviewers. It contains the blinded
calibration sheet, the import template, and the v4 draft rubric. No model or policy
output appears anywhere in it.

Each reviewer works alone and fills `calibration_import_template.csv` with their own
identifier, the actual submission time (UTC), a judgment, and a rationale for every
item, then sets `state` to `SUBMITTED`. Check submissions with
`m54_rubric.validate_calibration_submission`
and `calibration_agreement` to check submissions and gates.

Calibration records are disjoint from the evaluation holdout and are never reused
for evaluation. The rubric is frozen only by a recorded human decision after
calibration disagreements are adjudicated.
