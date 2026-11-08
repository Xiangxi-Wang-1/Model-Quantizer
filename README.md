# Model Quantizer: Your AI Quantization Advisor

CPE 595 course project by **Lenny Yanza, Robert Savely, Xiangxi Wang**.
Helps hobbyists choose open-weight LLMs and quantization options for their own hardware.

**Describe -> Understand -> Predict -> Recommend**

1. Describe hardware and goals in plain language.
2. Understand explicit facts using validated structured LLM output; ask about unknowns.
3. Predict decode speed, memory and quality using benchmark observations and gradient boosting.
4. Recommend a top pick and alternatives (post-midterm implementation).

Every displayed performance number must carry `measured` or `estimated`. Schema `source`
records observation provenance (`measured` or `external`); external observations must retain
citations and be displayed as `measured (external)` only when their source describes a measurement.
Predictions and the physics baseline carry `estimated`. Missing values stay unknown.
No benchmark data, trained artifact, or quality-retained percentage is fabricated here.

## Setup (Python 3.11+)

```powershell
py -3.13 -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env
python -m pytest
python -m ruff check .
```

No models are downloaded by setup or tests. See [benchmark instructions](benchmarks/README.md).
The extraction transport uses any compatible `/chat/completions` endpoint; alternative providers
can supply a callable returning JSON to `extract_specs(description, transport=...)`.
API keys come from environment variables, never version control. Backend JSON-schema support varies.

## Predictor

```powershell
python -m predictor.train --csv data/benchmarks.csv --output data/predictor.pkl
python -m predictor.evaluate --csv data/benchmarks.csv
```

The initial CSV contains only its header. Training intentionally fails with an actionable message
until labeled data spans at least two distinct hardware names. Hardware names must uniquely identify
physical configurations (including memory/accelerator configuration). Preprocessing is fit inside each
leave-one-hardware-out fold. Decode is compared against bandwidth/weight-size; memory and quality
against training-fold means. MAPE excludes zero ground truths and reports the contributing count.
Quality task names must encode dataset/version/protocol; scores are normalized to [0,1].
Perplexity experiments must use the same corpus, tokenizer/model family and protocol; filter the CSV
to comparable experiments before training. Perplexity is not a quality-retained percentage.
Only load trusted local pickle artifacts. The baseline ignores compute, KV cache, offload and overhead;
it is an ideal estimate, not a hardware guarantee. Sparse datasets cannot establish generalization.

## Roadmap

- Midterm: reproducible benchmark database, first trained predictor, hardware parsing prototype.
- After midterm: quality retention relative to matched FP16 runs, memory feasibility checks,
  recommendation ranking and chat UI; deployment follows validation.
- Scope: 3-5 models, 4-6 quantization methods, approximately five owned hardware tiers.

See [midterm owners](docs/MIDTERM_PLAN.md), [test matrix](docs/TEST_MATRIX.md), and
[contribution workflow](CONTRIBUTING.md). Installed skills and vetting: [SKILLS.md](docs/SKILLS.md).
