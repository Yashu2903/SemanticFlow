# Milestone 5.3.2 — Execution Guide

## Offline regeneration

```powershell
.venv\Scripts\python.exe -m experiments.milestone_5_3_2.run_offline
```

This command reads committed evidence, creates review and planning artifacts, and makes zero provider calls.

## Repeatability dry run

```powershell
.venv\Scripts\python.exe -m experiments.milestone_5_3_2.run_repeatability --output results/milestone_5_3_2/repeatability_session_01
```

Dry run is the default and does not import the Jev adapter or read credentials.

## Proposed separately authorized live command

Do not run until the user explicitly authorizes this exact M5.3.2 scope:

```powershell
.venv\Scripts\python.exe -m experiments.milestone_5_3_2.run_repeatability --authorize-paid --output results/milestone_5_3_2/repeatability_session_01 --hard-request-limit 357 --hard-attempt-limit 1071 --hard-dollar-limit 0.008402607
```

Authorization must name experiment `semanticflow-m5.3.2-repeatability-v1`, model `jev-1.14.0`, configuration `055476d8ae133d557d0a41f03bd03f0753d9d28d023de96554b89e51f7c9918f`, and action universe `b25707eed1a005f1450f38420c52140e5ef57f897e2af325e24e7bd53a888d6e`. M5.3.1 authorization is invalid for this scope. Ambiguous requests fail closed and are not automatically resent.

## Human review import

Fill a copy of `human_review_decision_template.json` and pass it to the offline importer in a subsequent analysis run. Operator identities should remain hidden until the initial judgment is recorded.
