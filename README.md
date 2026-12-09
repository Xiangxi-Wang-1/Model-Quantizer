# Model Quantizer

AAI 595 Applied Machine Learning · Lenny Yanza, Robert Savely, and Xiangxi Wang

Model Quantizer is a local web app that recommends and creates quantized language models for the computer you already own. It reads a full-precision GGUF's metadata and checks which formats fit in your memory. Two trained ridge regressions estimate speed and quality where benchmark coverage allows. The app then converts and benchmarks candidates on your machine with llama.cpp. Every number it shows is labeled **estimated**, **measured** or **unknown**.

**Headline result.** On a CPU-only laptop (Intel Core i9-13900H, 16 GB RAM), the app turned Qwen2.5-3B-Instruct F16 (5.75 GiB) into Q4_K_M (1.80 GiB, 69% smaller). In LM Studio, the same prompt ran at about 21 tok/s instead of about 9 tok/s, roughly 2.3x faster, and the answers were still correct. See [DEMO.md](DEMO.md).

## Quick start

```powershell
# 1. Install Node.js 22+ and download a llama.cpp release (CPU build is fine)
# 2. Point the workbench at the llama.cpp programs
$llamaDir = 'C:\path\to\llama.cpp'
$env:MQ_QUANTIZER  = Join-Path $llamaDir 'llama-quantize.exe'
$env:MQ_BENCH      = Join-Path $llamaDir 'llama-bench.exe'
$env:MQ_PERPLEXITY = Join-Path $llamaDir 'llama-perplexity.exe'
$env:MQ_EVAL_TEXT  = 'C:\path\to\wikitext-2-test.txt'   # optional, enables quality comparison
# 3. Start the server (no npm install needed)
node serve.mjs
```

Open <http://127.0.0.1:4173>. On Windows, you can instead edit the `LLAMA` path in `start-local.cmd` and double-click it.

## Dependencies

| Dependency | Version | Required? | Used for |
|---|---|---|---|
| [Node.js](https://nodejs.org/) | 22 or newer (verified on 24) | Yes | Web server, GGUF reader, planner, predictors. Uses only Node built-ins, so there is no `package.json` or `npm install`. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) | Verified with [b11658](https://github.com/ggml-org/llama.cpp/releases/tag/b11658) | Yes, for conversion | `llama-quantize` (convert), `llama-bench` (speed), `llama-perplexity` (quality) |
| [LM Studio](https://lmstudio.ai/) | Recent release, local server enabled | Optional | Chat that fills in your hardware details, and testing the quantized model (`add-to-lmstudio.cmd`) |
| Evaluation text, e.g. [WikiText-2 test](https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt) | n/a | Optional | Paired perplexity comparison for **Quality** and **Balanced** trials |
| Python | 3.11+ | Only for the secondary Python advisor and tests | See [requirements.txt](requirements.txt) and [pyproject.toml](pyproject.toml) |

Python dependencies (`pip install -r requirements.txt`): gradio, pydantic, pandas, scikit-learn, numpy, python-dotenv, huggingface_hub, PyYAML, pytest and ruff.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `MQ_QUANTIZER` | `llama-quantize` on PATH | Path to `llama-quantize` |
| `MQ_BENCH` | `llama-bench` on PATH | Path to `llama-bench` |
| `MQ_PERPLEXITY` | `llama-perplexity` on PATH | Path to `llama-perplexity` |
| `MQ_EVAL_TEXT` | unset | Text file for paired perplexity. Required for a measured quality or balanced winner. |
| `MQ_MODEL_DIR` | `models/` | Folder of preloaded source GGUFs shown in the **Source GGUF** list |
| `MQ_OUTPUT_DIR` | `quantized/` | Output and import folder (`job-<id>/`, `imported-models/`) |
| `MQ_IMATRIX` | unset | Importance matrix for the selected model. Enables IQ formats. |
| `MQ_CHAT_MODEL` | unset | LM Studio model key. Turns on the hardware-setup chat. |
| `LM_PORT`, `LM_API_TOKEN` | `1234`, unset | LM Studio local server port and optional token |
| `MQ_PORT` | `4173` | Workbench port |

## Usage guide

The example below is the Qwen2.5-3B walkthrough from the demo. The full live script, timings and troubleshooting are in [DEMO.md](DEMO.md).

1. **Prepare a source model.** Use one FP16, BF16 or FP32 `.gguf` file with the weights embedded, for example [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) exported to a single F16 GGUF or the small [SmolLM2-135M-Instruct F16](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF). Put it in `models/` to have it appear in the **Source GGUF** list, or use **Browse GGUF file**. Hugging Face `.safetensors` checkpoints must first be exported with llama.cpp's [`convert_hf_to_gguf.py`](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py). Renaming the file does not convert it. Sharded or already-quantized GGUFs are rejected.
2. **Describe your hardware.** Enter the usable RAM or VRAM, context length, backend, CPU threads and a **Speed / Balanced / Quality** priority. If `MQ_CHAT_MODEL` is set, you can type a sentence such as "i9 laptop, 16 GB RAM, no GPU" and the LM Studio model fills in the fields. Demo values: CPU, 7 GiB, context 4096, 6 threads, Balanced.
3. **Score conversion formats.** The app reads the GGUF header, detects which formats your llama.cpp build supports, filters out formats that won't fit in memory, and ranks the rest. Any value the trained predictors can't support is shown as **Unknown**.
4. **Convert, or convert and compare.** **Convert provisional candidate** makes one GGUF (72 s for Qwen2.5-3B in rehearsal). **Convert and compare two formats** also runs `llama-bench` (3 runs) and paired perplexity against the original, then picks a measured winner (3 min 13 s in rehearsal).
5. **Use the result.** Output goes to `quantized/job-<id>/<FORMAT>.gguf`, along with a ready-to-run `llama-cli` command. On Windows, `add-to-lmstudio.cmd` hard-links the newest output into LM Studio, so it uses no extra disk space. The original file is never modified.

Temporary imported copies live in `quantized/imported-models/`. Delete them when you're done. Model weights and generated GGUFs are git-ignored.

**Offline Advisor.** <http://127.0.0.1:4173/advisor> separately recommends pre-quantized Qwen2.5-Instruct downloads (3B to 32B). [QUANTIZATION.md](QUANTIZATION.md) has more on workbench settings.

## How it works

1. **GGUF header parsing** (`gguf.mjs`) reads at most 32 MiB: architecture, layers, attention heads and tensor shapes. It never loads the weights.
2. **Memory screen** (`planning.mjs`): estimated memory = quantized weights + FP16 KV cache for the chosen context + runtime reserve (2 GiB for CPU or Metal, 1 GiB for GPUs).
3. **Learned estimates** (`predictor.mjs`): two ridge regressions in log space, trained by `benchmarks/train.mjs`.
   - Speed: 613 CUDA runs, 12 GPUs.
   - Quality: 338 paired perplexity observations from the Gemma, Llama and Qwen families.
   - Ranges come from grouped held-out error. Outside the training coverage, the predictor abstains.
4. **Measure when uncertain** (`planning.mjs`, `quantize.mjs`): if the top candidates' ranges overlap or a value is unknown, the app converts two formats and measures them. Each output is checked for the right format and architecture before it is kept.
5. **Local-only server** (`serve.mjs`) listens on 127.0.0.1 only, checks the Host and Origin headers, and runs one job at a time with RAM and disk checks.

Validation (see [benchmarks/README.md](benchmarks/README.md)):

| Evaluation | Error |
|---|---|
| Speed, held-out GPU | 39.2% MAPE |
| Speed, held-out model family | 49.9% MAPE |
| Quality, held-out family | 5.05-point MAE |

The speed predictor did not beat always choosing Q4_K_M on held-out GPUs. That is why the app measures on your machine.

## AI tools used

| Tool | Role in the project |
|---|---|
| **[Claude Code](https://claude.com/claude-code)** (Anthropic) | Main development assistant. Wrote and refactored the Node workbench and Python advisor, ran the llama.cpp benchmarks and checks, and drafted the documentation, report and slides. |
| **[LM Studio](https://lmstudio.ai/)** | Local LLM runtime. Its OpenAI-compatible `/v1/chat/completions` endpoint with strict JSON-schema output powers the optional hardware-setup chat (`serve.mjs`). Its `/api/v1` REST API drives the LM Studio benchmark harness (`benchmark.mjs`). It was also used to compare the original and quantized Qwen2.5-3B in the demo. |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)** | Quantization engine and measurement tools: `llama-quantize`, `llama-bench`, `llama-perplexity` and `llama-cli`. |
| **Qwen2.5-3B-Instruct, SmolLM2-135M-Instruct** | Open-weight models that were quantized and tested. |
| **[Hugging Face Hub](https://huggingface.co/)** (`huggingface_hub`) | Source of models and benchmark data. Training data came from the [Local LLM Advisor benchmarks](https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks) (CC BY 4.0) and [ThomasBaruzier perplexity tables](https://huggingface.co/ThomasBaruzier). The Python advisor reads model file metadata from the Hub. |
| **Chrome built-in AI** (`LanguageModel` Prompt API) | Optional in-browser extraction of hardware details in the Offline Advisor when LM Studio is not configured. |
| **[rederive](https://github.com/EricJujianZou/rederive)** (Claude Code skill) | Mapped the project's key design decisions (header-only parsing, memory model, ridge with abstention, uncertainty-triggered measurement) for the report and team Q&A practice. |

## Tests

```text
node check.mjs              # Offline Advisor engine checks
node quantize-check.mjs     # planner, predictors, job lifecycle, output verification
node harness-check.mjs      # LM Studio benchmark harness, with a test double
node benchmarks/train.mjs   # retrain predictors and print held-out validation
python -m pytest            # Python advisor (58 tests)
```

## Project structure

| Path | Contents |
|---|---|
| `serve.mjs` | Local HTTP server and API |
| `gguf.mjs` | GGUF header reader |
| `formats.mjs` | Quantization format table |
| `planning.mjs` | Memory model, ranking, trial selection |
| `predictor.mjs` | Ridge regression, validation |
| `quantize.mjs` | Conversion and benchmark jobs |
| `model-upload.mjs` | Streamed GGUF import |
| `dist/` | Browser UI: workbench and Offline Advisor |
| `benchmarks/` | Training data, trained `predictors.json`, validation, recorded laptop run |
| `benchmark.mjs`, `curate.mjs` | LM Studio benchmark harness |
| `app.py`, `advisor/`, `predictor/`, `chat/`, `data/`, `tests/` | Python/Gradio quantization advisor (see [docs/ADVISOR_README.md](docs/ADVISOR_README.md)) |
| `DEMO.md`, `QUANTIZATION.md` | Demo script and workbench settings |

## Limitations

- Speed estimates cover CUDA GPUs only. CPU, Metal and other backends are measured locally.
- Perplexity on a short WikiText-2 sample is a proxy for quality, not a task benchmark.
- The Qwen2.5-3B demo is one model on one laptop. There has been no formal usability study yet.
- Supported architectures depend on the installed llama.cpp build.
