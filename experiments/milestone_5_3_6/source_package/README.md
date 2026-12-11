# SemanticFlow M5.3.6 — Human review and adjudication intake

This package preserves **unchanged source files** for repository-native intake. Copy it into a new, versioned input directory; do not replace frozen M5.3.2–M5.3.5 evidence.

- `inputs/reviewer_1_original.csv` — Original human reviewer-1 sheet with 40 choices. It is not a formal approved ledger and lacks required submission metadata.
- `inputs/reviewer_2_original.xlsx` — Second reviewer’s 40 choices and rationales, including its original blank Import Template.
- `inputs/adjudication_selections_ai_draft_reasons.xlsx` — 14 adjudication choices entered by the user; accompanying rationales were AI-drafted and **must not be represented as human-written or approved**. Adjudicator ID and actual event timestamps are missing. Three card-related FALSE labels require explicit human confirmation against the broad predicate definition.
- `reference/` — Frozen v3 blinded source, import template, and rubric for integrity checks.
- `source_manifest.json` — Byte hashes and sizes of every bundled source. Hashes describe this package; they do not attest human approval.

**Safe code path:** verify source hashes and item identities, keep the two reviews and adjudication decisions distinct, derive a provisional 40-item consensus table (26 agreements + 14 selected decisions), report unresolved/ambiguous coverage, and run offline diagnostic comparisons only.

**Approval gate:** human adjudicator must review and accept each final decision and its explanation, and provide genuine identity, sign-off and actual timestamps before the existing approved-gold workflow can be used. Do not invent or backdate metadata. Do not treat AI-drafted reasons as human-authored. Preserve `AMBIGUOUS` outcomes and disputed interpretations. No new Jev calls or policy changes.
