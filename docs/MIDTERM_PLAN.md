# Midterm plan

Owners below are proposed starting assignments. Each item is a reviewable deliverable.

| Done | Deliverable / next action | Owner | Acceptance |
|---|---|---|---|
| [ ] | 1. Inventory owned hardware and fill test matrix | Lenny Yanza | Actual chip, RAM/VRAM, bandwidth source, availability recorded |
| [ ] | 2. Pin llama.cpp revision and run first GGUF sweep | Lenny Yanza | Raw commands/logs, corpus hash, five repetitions, validated CSV |
| [ ] | 3. Review benchmark database and external provenance | Lenny Yanza | Reproducible runs, no estimated values stored as measurements |
| [ ] | 1. Define comparable quality tasks and feature protocol | Robert Savely | Fixed corpus/tokenizer/task versions; matched FP16 reference plan |
| [ ] | 2. Train first predictor after two hardware groups exist | Robert Savely | Saved artifact, hardware-held-out MAE/MAPE against baseline |
| [ ] | 3. Analyze errors and sparse hardware coverage | Robert Savely | Comparison table, failure cases, limitations in notebook/report |
| [ ] | 1. Configure LLM endpoint and review 25 extraction fixtures | Xiangxi Wang | Secrets in env; expected facts and unknowns checked |
| [ ] | 2. Evaluate live hardware extraction | Xiangxi Wang | Field accuracy, null handling and clarification failures reported |
| [ ] | 3. Build CLI chat demonstration connecting parser to predictions | Xiangxi Wang | Measured/estimated labels, unknowns and alternatives demonstrated |

Integration gate: all three midterm deliverables reviewed by a teammate; ruff and pytest pass.
A trained predictor requires actual data collection; scaffold tests use synthetic fixtures only.
