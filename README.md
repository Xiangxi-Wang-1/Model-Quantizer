# Model Quantizer

AAI 595 Applied Machine Learning · Lenny Yanza, Robert Savely, and Xiangxi Wang

Model Quantizer is a local web app that recommends and creates quantized language models. It reads your model’s GGUF metadata, screens formats for memory fit, and uses learned estimates and local measurements to compare speed and quality.

## Set up the workbench

1. Install [Node.js 22 or newer](https://nodejs.org/) and download a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) for your operating system and hardware backend. A CPU build is sufficient for the demo. The Windows demo was verified with build [b11658](https://github.com/ggml-org/llama.cpp/releases/tag/b11658).
2. Clone this repository or download its ZIP. Open a terminal in the project directory. Put the llama.cpp binaries on your PATH or set the executable paths explicitly.
3. Run `node serve.mjs` and open [http://127.0.0.1:4173](http://127.0.0.1:4173). No npm install is required.

PowerShell example:

```powershell
$llamaDir = 'C:\path\to\llama.cpp'
$env:MQ_QUANTIZER = Join-Path $llamaDir 'llama-quantize.exe'
$env:MQ_BENCH = Join-Path $llamaDir 'llama-bench.exe'
$env:MQ_PERPLEXITY = Join-Path $llamaDir 'llama-perplexity.exe'
# Optional. Required for a measured quality or balanced comparison.
$env:MQ_EVAL_TEXT = 'C:\path\to\evaluation.txt'
node serve.mjs
```

## Save and use your own GGUF

1. **Prepare the source.** Save your model as one FP16, BF16, or FP32 `.gguf` file with the weights embedded. Keep it in any folder you can browse to. If your model is a Hugging Face checkpoint containing `.safetensors` plus configuration and tokenizer files, export it first with llama.cpp’s [Hugging Face to GGUF converter](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) if the architecture is supported. Keep the whole checkpoint folder together for the export. Changing the filename extension does not convert it. Sharded GGUFs and already-quantized GGUFs cannot be used as source files.
2. **Select the model.** Click **Browse GGUF file** and choose the file. The interface changes from **No file chosen** to the filename. A small example source is the F16 file from [SmolLM2-135M-Instruct GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF).
3. **Score formats.** Enter your available RAM or VRAM, context length, backend, CPU threads, and speed, quality, or balanced priority. Click **Score conversion formats**. The app imports a local copy and displays estimated memory and performance where evidence is available.
4. **Convert and save.** Click the conversion button or choose **Convert and compare** to benchmark the shortlisted candidates. The result shows the generated `.gguf` path and a launch command. Find the file under `quantized/job-<id>/`, copy it to your own models folder, and rename it if desired, for example `my-model-Q5_K_S.gguf`. The original source remains intact. If you move or rename the output, update the path in the launch command.

By default, temporary source copies are kept under `quantized/imported-models/`. Remove copies you no longer need after the corresponding jobs finish. The Git repository contains the software and benchmark data. Model weights, local runtimes, and generated GGUFs stay on your computer.

## Recommendations and benchmarks

- The workbench detects supported formats from the installed converter and estimates memory from weights, the key–value cache, and runtime overhead.
- Two ridge regressions estimate speed and perplexity change. Training used 613 CUDA benchmark runs and 338 paired quality observations. The app labels unavailable estimates as **Unknown**. CPU throughput can be benchmarked locally.
- The held-out GPU speed predictor did not outperform fixed Q4_K_M. In the i7-1255U demo, Q5_K_S was selected for the balanced objective because it had lower perplexity than Q4_K_M at nearly the same measured speed.
- [Offline Advisor](http://127.0.0.1:4173/advisor) separately recommends pre-quantized Qwen2.5 Instruct downloads. [Workbench settings](QUANTIZATION.md) describe optional LM Studio chat, executable paths, and benchmark configuration.

See [benchmark data and validation](benchmarks/README.md) for sources, methodology, and the recorded laptop run.

```text
node quantize-check.mjs
node check.mjs
node harness-check.mjs
node benchmarks/train.mjs
```

## Python quantization advisor

This repository also contains the Python/Gradio quantization advisor and benchmark predictor (`app.py`, `advisor/`, `predictor/`, `chat/`, `data/`, `tests/`). See [docs/ADVISOR_README.md](docs/ADVISOR_README.md) for setup and usage, and [benchmarks/PYTHON_BENCHMARKS.md](benchmarks/PYTHON_BENCHMARKS.md) for its llama.cpp benchmark harness.
