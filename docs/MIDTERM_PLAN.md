# Midterm plan

Assignments are proposed owners. Completed means implemented and checked locally; real-world
accuracy and live inference are separate deliverables. No benchmark observations are fabricated.

| Done | Deliverable / action | Owner | Acceptance / current state |
|---|---|---|---|
| [x] | Validated benchmark CSV/SQLite schema, llama.cpp wrapper and tests | Lenny Yanza | Existing scaffold preserved; CSV remains header-only |
| [x] | Four-model curated Hub catalog with real GGUF/MLX/AWQ/GPTQ sizes | Lenny Yanza | Metadata-only cache, revision-pinned links, offline startup |
| [x] | Cited hardware reference table and capacity/KV estimator | Lenny Yanza | Null/TODO where bandwidth/variants unverified; unified RAM counted once |
| [ ] | 1. Inventory owned hardware and complete remaining spec-sheet TODOs | Lenny Yanza | Physical config IDs, RAM/VRAM, bandwidth sources, available machines |
| [ ] | 2. Collect first real GGUF benchmark sweep | Lenny Yanza | Pinned backend, warmup/repetitions, context-depth protocol, raw logs |
| [ ] | 3. Measure memory peaks and partial offload behavior | Lenny Yanza | Compare observed peaks/decode to estimator; review external provenance |
| [x] | Baseline and goal-aware recommendation ranking | Robert Savely | Existing bandwidth formula reused; naive comparison with honest ties |
| [x] | Hardware-held-out gradient boosting and automatic artifact refresh | Robert Savely | Readiness/domain/freshness/MAE gates; offline synthetic-fixture tests |
| [ ] | 1. Define matched quality tasks and collect FP16/quant comparisons | Robert Savely | Corpus/tokenizer/revision fixed; quality-retention claims need measurements |
| [ ] | 2. Train first real predictor and review held-out errors | Robert Savely | Actual data across hardware groups; MAE/MAPE table and failure analysis |
| [ ] | 3. Compare to llmfit and naive largest-model Q4_K_M | Robert Savely | Same prompts, hardware, candidates/context; fit/speed/task-quality outcomes |
| [x] | HF extraction, existing provider option and offline rule fallback | Xiangxi Wang | Parser identity visible; no-token/API-error paths work; mocked API tests |
| [x] | Gradio Advisor / Benchmark data / How it works tabs | Xiangxi Wang | Editable specs, follow-up questions, labeled metrics/tooltips, filtered CSV |
| [x] | Local demo integration for gaming GPU, Mac and weak laptop | Xiangxi Wang | Running HTTP/API flows verified without credentials; no weights downloaded |
| [x] | Simplified Taste-guided advisor UI and onboarding | Xiangxi Wang | One-click setups, optional controls, focused followups, sourced export and runtime guidance |
| [x] | Safe local hardware detection and diverse shortlist | Lenny Yanza | OS-reported hardware provenance; hosted detection disabled; unknown GPUs stay unknown |
| [ ] | 1. Validate HF extraction live with a configured token | Xiangxi Wang | Default Qwen3-4B-Instruct-2507; provider/account support verified live |
| [ ] | 2. Score extraction fixtures and finish manual keyboard/device QA | Xiangxi Wang | Desktop/mobile Taste screenshots reviewed; live field accuracy and manual keyboard pass remain |
| [ ] | 3. Deploy reviewed app to HF Space after owner's approval | Xiangxi Wang | Explicit approval first; add HF_TOKEN as Space secret; verify offline fallback |

Integration gate: teammate review, ruff and pytest pass, real measurements distinguished from
external metadata and estimates. Windows visual automation was unavailable during implementation;
local HTTP/Gradio API verification covers the three demo flows. The UX redesign additionally used
Taste's headless browser for desktop/mobile screenshots and responsive/performance checks.
The full landing-page gate remains nonpassing; see UI_REVIEW.md for findings and limits.
No Space was created or pushed.
