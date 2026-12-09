---
title: Model Quantizer
emoji: "⚙️"
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
python_version: "3.11"
pinned: false
short_description: Evidence-labeled local LLM quantization advice
---

# Model Quantizer: Your AI Quantization Advisor

CPE 595 project by **Lenny Yanza, Robert Savely, Xiangxi Wang**.
Describe your hardware and goal, correct the extracted specs, and get a model/quantization
recommendation plus alternatives with inspectable **measured / external / estimated** labels.

**Describe -> Understand -> Predict -> Recommend**

## Run locally (Windows PowerShell)

The existing `.venv` uses Python 3.13. A fresh checkout needs Python 3.11+:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python app.py
```

Open **http://127.0.0.1:7860**. No token or model download is required for the offline demo.
The bundled metadata cache contains real Hub file sizes and pinned download links; it contains
no weights. Startup makes no Hub catalog request. Clicking a download link is a separate action.

Start with a hardware description, click a setup preset, or choose **Use this PC** in the local
app. The main action is **Find my model**; technical fields are optional. Open **Preferences**
to change speed/precision/memory priorities and conversation length; results recalculate.
The top recommendation includes three alternatives, source details, runtime instructions and
a **Save recommendation** report. A short follow-up such as `16GB` answers the pending memory
question. Full conversation history stays out of the way once the necessary details are known.

Shareable demo links: [Gaming PC](http://127.0.0.1:7860/?setup=gaming),
[MacBook](http://127.0.0.1:7860/?setup=macbook),
[Basic laptop](http://127.0.0.1:7860/?setup=laptop).
On a deployed app, the same `?setup=` query works on that app's URL.

Automatic format selection uses GGUF on desktops, with MLX also available on Apple Silicon.
Choose other formats under Advanced options. Use this PC never reads hardware on a hosted Space;
it is local-only. Windows detection uses OS memory information and nvidia-smi when available.
An unsupported GPU remains unknown, so the app can ask for it rather than assuming CPU-only.
OS-reported RAM/VRAM are labeled measured hardware values, not model benchmark observations.

Try these inputs (use **Start a new conversation** between machines):

- `RTX 3060 12GB, 32GB RAM, coding and chat, prioritize quality`
- `M2 MacBook Air 16GB unified memory, chat and writing`
- `CPU-only laptop, 8GB RAM, want fast chat, context 2048`

Tabs: **Advisor** (chat, editable specs, recommendation table with hover sources),
**Benchmark data** (filtered CSV, observation counts), **How it works** (formulas, validation status).
Unknown values prompt follow-up questions. Enter GPU bandwidth manually when the hardware table
has a null value; those entries deliberately avoid guessing unverified spec-sheet numbers.
AMD GGUF use requires a compatible ROCm/Vulkan llama.cpp build; recommendations do not install runtimes.

The UI follows the requested [Taste skill](https://www.tasteskill.dev/) palette/type guidance,
adapted to the existing Gradio app. Geist is bundled locally with its open font license.
See [UX decisions](docs/UX_PLAN.md) for the simplified flow and design-tool adaptation.
The [UI review](docs/UI_REVIEW.md) records screenshots, functional checks and the nonpassing
landing-page gate; it does not claim complete design or accessibility certification.

## Optional LLM extraction

```powershell
Copy-Item .env.example .env
```

Set `HF_TOKEN` and optionally `HF_EXTRACT_MODEL` in `.env`. The default is
[`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
which was listed live with an inference provider when checked during implementation.
Availability, JSON-schema support and provider billing depend on your account/provider.
`huggingface_hub.InferenceClient` requests structured JSON; Pydantic validates it.
With `SPEC_PROVIDER=auto`, HF is preferred, then the existing OpenAI-compatible endpoint
(`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`). `SPEC_PROVIDER=offline` guarantees no inference call.
Missing credentials, API errors and invalid output fall back to regex + cited hardware lookup.
The UI reports the parser used. Hardware descriptions are sent to the selected provider only
when API extraction is configured. Do not put keys in Git or the browser UI.

## Refresh real model metadata

```powershell
.venv\Scripts\python -m advisor.refresh_catalog
```

Curated repositories live in `data/models.yaml`. HfApi lists actual quant files with byte sizes;
only small `config.json` metadata is fetched to calculate KV cache. GGUF shards and safetensors
shards are summed. URLs are pinned to the observed revision. Failures retain previous metadata
and are recorded in the cache. `data/catalog_cache.json` is committed for offline use.
Each option includes its actual fetch time, source URL and config source.

The four base models are Qwen2.5 1.5B Instruct, Qwen2.5 Coder 3B Instruct,
Qwen2.5 Coder 7B Instruct, and Llama 3.2 3B Instruct. Curated GGUF, MLX, AWQ and GPTQ
options are included where metadata is available. Check repository licenses before use.
The app advises; it does not download or run model weights.

## Benchmarks and learning

`data/benchmarks.csv` remains header-only until actual observations are collected.
Follow [benchmark instructions](benchmarks/README.md); never add synthetic demo results.
Benchmark counts of estimated rows remain zero: predictions are not observations.

```powershell
.venv\Scripts\python -m predictor.train --csv data/benchmarks.csv --output predictor/artifacts/model.pkl
.venv\Scripts\python -m predictor.evaluate --csv data/benchmarks.csv
```

The original training pipeline still uses leave-one-hardware-out validation and compares decode
MAE/MAPE to the bandwidth baseline. With no data, the command exits with an actionable message.
The web app rereads CSV data per request and automatically retrains a local artifact after changes
once at least 12 decode observations span three hardware configurations. Those are demo readiness
thresholds, not evidence of statistical sufficiency. It uses learned speed only if validation MAE
beats baseline, the artifact matches the current CSV, and the input lies within supported ranges.
Partial offload stays on the baseline. Exact observations require explicit physical configuration,
model revision, quantization and protocol matches; see [advisor protocol](docs/ADVISOR.md).
Artifacts are local trusted pickle files, gitignored; never load third-party pickles.
On a free Space the training artifact/cache changes are ephemeral unless committed separately.
No trained accuracy claim exists until real runs have been collected and validated.

## What is estimated today?

- Memory/KV size and runtime overhead; the fit policy and GPU/host allocation.
- Decode speed (ideal bandwidth bound), host bandwidth defaults, and offload behavior.
- Ordinal quant quality, model-size capability proxy, use-case fit and ranking utility.
- User-reported/extracted hardware fields (unverified) and requested/default context length.
- Learned predictions remain estimates once enabled; validation error is held-out estimated error.

Hub file sizes/configs and cited hardware lookup specs are **external**, not our measurements.
No quality-retained percentage is invented. The top pick maximizes an explicit heuristic over the
naive largest-model Q4_K_M choice; ties and infeasible naive picks are reported honestly.
Real quality/speed superiority and the llmfit comparison are still unmeasured.

## Validation

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```

Tests mock network calls and LLM responses. See [midterm plan](docs/MIDTERM_PLAN.md),
[test matrix](docs/TEST_MATRIX.md), [contributing](CONTRIBUTING.md), and [skills](docs/SKILLS.md).

## Hugging Face Spaces

This repository includes Gradio Spaces metadata and `requirements.txt`.
Run and review locally first. Deployment requires the project owner's explicit approval.
No Space has been created by this implementation. Once approved, deploy the app source and cache,
and add `HF_TOKEN` under **Space settings -> Secrets**, never as a public variable or tracked file.
Offline mode remains available without the secret. Spaces sets `SPACE_ID`, enabling the public
container binding `0.0.0.0`; local runs bind only to `127.0.0.1`.
