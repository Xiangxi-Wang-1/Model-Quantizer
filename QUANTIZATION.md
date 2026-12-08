# Run the quantization workbench

Use Node.js 22 or newer and a recent llama.cpp build for your operating system and backend. The verified Windows CPU build was [b11658](https://github.com/ggml-org/llama.cpp/releases/tag/b11658).

1. Extract the project ZIP and have a single-file FP16, BF16, or FP32 GGUF available. The verified example used [SmolLM2-135M-Instruct F16](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF).
2. Put the llama.cpp programs on your PATH or point the workbench at the files in the extracted llama.cpp folder.
3. Start the server and open <http://127.0.0.1:4173>. Click **Browse GGUF file** to see and select your model directly. Enter your memory, context, backend, and priority, then click **Score conversion formats**.
4. Choose **Convert and compare** to run local trials when the estimates are inconclusive. The results include the generated files, measurements, and a runnable llama-cli command for the selected file.

```powershell
$llamaDir = "C:\path\to\extracted\llama-cpp"
$env:MQ_QUANTIZER = Join-Path $llamaDir "llama-quantize.exe"
$env:MQ_BENCH = Join-Path $llamaDir "llama-bench.exe"
$env:MQ_PERPLEXITY = Join-Path $llamaDir "llama-perplexity.exe"
$env:MQ_EVAL_TEXT = "C:\path\to\your-evaluation-text.txt"
node serve.mjs
```

The evaluation text variable is optional. With no evaluation text, speed-based trials can recommend from measured throughput. Quality and balanced trials can still convert and benchmark candidates, but require paired perplexity measurements to choose a measured winner. Perplexity describes next-token prediction on the selected corpus and is a proxy for model quality. Choose text representative of your workload.

The app copies only the selected GGUF to `quantized/imported-models/` on the same computer. It reuses that copy while the page is open. You can remove imported copies after their jobs finish. `MQ_MODEL_DIR` optionally supplies preloaded models. `MQ_OUTPUT_DIR` overrides the output and import folder. Results go in `quantized/job-<id>/` by default. `MQ_IMATRIX` can point to a calibrated importance matrix for the selected model. Use one workbench session per compatible matrix. GPU tests use the locally installed backend and assume full offload. CPU uses system RAM, GPU runs use VRAM, and Metal uses unified memory. A local result describes this host. An estimate describes the target specs entered in the form.

## How decisions are made

- The GGUF supplies architecture, parameter count, and attention dimensions. Format support comes from the installed converter. Estimated model weights and FP16 context cache size provide a memory screen.
- Two ridge-regression models learn from measured generation speeds and paired full-precision and quantized perplexities. The app applies the trained coefficients to candidate features and ranks eligible formats against the chosen priority.
- If relevant evidence is missing or estimated ranges overlap, the app can convert and test up to two formats. It times generation at the requested context depth and can pair each variant's perplexity with the original. The decision compares measured results and labels the evidence.
- The optional LM Studio chat extracts hardware and goals from prose and can ask for missing details. To enable it, start the LM Studio local server, set `MQ_CHAT_MODEL` to an installed chat model key, and restart the workbench. A chat model is optional because both the predictors and the workflow accept structured fields directly.

Hybrid and recurrent architectures may need a local run to verify memory fit. The installed llama.cpp build must support the architecture, and the converter can still reject a particular model or format. The app uses one request sequence at a time and one runtime backend. For large models, benchmark jobs may need several minutes.

See [benchmark data and evaluation](benchmarks/README.md) for training sources, validation, and the measured Windows run.
