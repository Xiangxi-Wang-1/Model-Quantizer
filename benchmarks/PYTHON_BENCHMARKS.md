# Benchmark your own machine

Install/build llama.cpp separately and record its commit/build flags. Supply an existing local GGUF
and a local fixed evaluation corpus; this tool never downloads weights. Confirm binary flags with
`llama-bench --help` and `llama-perplexity --help` for your pinned revision.

Create `metadata.json` with these inputs (replace example hardware facts with verified values):

```json
{"model_name":"local-model-revision", "model_family":"qwen", "params_b":3,
 "quant_method":"GGUF:Q4_K_M", "bits_per_weight":4.8,
 "hardware_name":"unique-physical-config", "hardware_tier":"H1", "device_type":"cpu",
 "vram_gb":null, "ram_gb":16, "mem_bandwidth_gbs":50, "context_length":512,
 "notes":"Example only: replace facts; include backend revision, bandwidth source and protocol"}
```

```powershell
python -m benchmarks.run_llamacpp --model C:/models/model.gguf --metadata metadata.json --corpus corpus.txt --gpu-layers 0 --threads 4
```

For verified GPU builds set the appropriate GPU layer count and device metadata. Run on an idle
machine. Five repetitions are averaged by llama-bench; per-repetition results and stderr are kept
under `data/raw/<run_id>/`. The runner records separate prompt-only and decode-only throughput;
decode begins with empty context, so `context_length` describes the prompt/PPL protocol rather
than steady-state decode cache occupancy. Keep this convention fixed or extend the schema before
collecting a context-depth sweep. The JSON output parser rejects unexpected benchmark grids.

PPL requires a final estimate; parser failures preserve logs and do not write a partial CSV row.
Task scores, peak memory and KL are left null. Add these only from separately measured protocols.
Raw logs and commands are gitignored; archive them separately when sharing CSV results.
Units: decimal GB and GB/s, tokens/second, timezone-aware timestamps; task_score in [0,1].
CSV helpers validate schema/header; SQLite helpers store validated JSON payloads transactionally.
The CSV is intended for a single writer; merge separate team CSVs after review.

Upstream references: [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
and [perplexity](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity).
