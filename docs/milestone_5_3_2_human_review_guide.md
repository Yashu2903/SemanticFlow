# Milestone 5.3.2 — Human Review Guide

Review each JSON package in `results/milestone_5_3_2/offline_analysis/human_review_packages/` without opening `operator_reveal_after_review` first.

1. Read the complete input, semantic query, and every predicate instruction.
2. Judge each predicate as `TRUE`, `FALSE`, or `AMBIGUOUS` from the rubric alone.
3. Judge the complete conjunction independently.
4. Record a grounded explanation, confidence, rubric sufficiency, reviewer ID, and timestamp in the decision ledger.
5. Only then reveal operator identities and classify the execution difference.

Valid states are `PENDING_REVIEW`, `REVIEWED`, `NEEDS_ADJUDICATION`, and `INSUFFICIENT_CONTEXT`. A `REVIEWED` entry must cover the exact predicate group and contain all required provenance. Do not copy Jev outputs into the human judgment. Multiple reviewers should submit independent entries; agreement is not fabricated when only one reviewer is available.

Derived outcomes are: separate correct/batch incorrect, batch correct/separate incorrect, both incorrect, both acceptable under ambiguity, insufficient evidence, or unresolved. Pending cases are never counted as errors or correct answers.
