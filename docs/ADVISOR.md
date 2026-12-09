# Advisor contracts and current limitations

## Provenance

Each performance value is an Evidence object: value, label, source, optional method.
UI labels have `title` tooltips. `external` means Hub metadata or a cited hardware reference,
not measured on this team's machine. `estimated (baseline)` and `estimated (learned)` never
enter the benchmark CSV. User-entered memory/bandwidth are labeled estimated/unverified;
a spec-sheet lookup is external. All internal sizes use decimal GB; treating advertised
memory as decimal is conservative. KV uses batch one, FP16 K and V and the cached base config.
Nominal GGUF bit labels are quality heuristics, not measured effective bits per weight.

Default context is 4096 (estimated assumption). Unknown RAM is not invented: GPU-only fits
can be suggested if VRAM is known, with host RAM explicitly unverified. CPU-only/partial fits
require stated RAM. Unified Apple RAM is counted once. Dedicated-GPU/CPU capacity may be added
only for GGUF partial offload, with KV/runtime overhead on GPU and host weights in RAM.
AWQ/GPTQ require full CUDA GPU capacity; MLX requires Apple Silicon and unified RAM.
Backend installation and device/OS support must be checked before running downloaded models.
The same generic overhead model across runtimes is an approximation to measure first.

## Memory and speed formulas

- KV GB = 2 (K and V) * layers * KV heads * head dimension * context tokens * 2 bytes / 1e9.
- Runtime overhead GB = 0.5 + 0.10 * weight GB (estimated heuristic).
- Total = weights + KV + overhead; reserve 20% GPU and 25% host/unified capacity.
- Weight placement uses GPU capacity after KV/overhead; remaining weights are assigned to host.
- Decode read time = (GPU weights + GPU KV reads) / GPU bandwidth +
  (host weights + host KV reads) / host bandwidth.
- Speed is the existing bandwidth/bytes baseline with that effective bandwidth. It is an
  ideal upper bound, not an empirical throughput forecast. CPU compute, transfer latency,
  quant kernel efficiency and memory allocator behavior remain unmodeled.
- Generic host bandwidth default = 25 GB/s, estimated; unknown GPU bandwidth stays unknown.

`quality.py` returns only an ordinal heuristic unless an exact observation supplies PPL/KL.
Never compare PPL across mismatched tokenizers, corpora, model revisions or protocols.
`quality_reference.yaml` has no published numerical quality values; every future entry needs
its citation URL and must be displayed external. Quality retained relative to FP16 is pending.

## Exact observation matching

The original CSV schema is preserved. Use `model_name` equal to the catalog base `model_id`,
`quant_method` equal to `FORMAT:quant`, `file_size_gb` equal to the actual catalog size,
and the exact physical `hardware_name`, RAM, VRAM, backend and context. In `notes`, include:

```text
catalog_id=<repo>@<revision>:<quant>; advisor_protocol=<your-protocol-id>;
```

Copy the actual `id` from `data/catalog_cache.json`. Define the protocol in your benchmark
report: backend commit/build flags, thread count, cache precision, batch, placement/offload,
context depth, generation length and thermal/power conditions. In the UI's **Exact benchmark
matching** accordion, enter the same protocol ID. Do not use a GPU model name as proof of an
exact machine match. Among exact observations, measured is preferred to external, then newest.

The existing llama-bench wrapper starts decode at empty context. Do not tag its results as
full-context decode measurements. Collect a matching context-depth protocol before claiming
an exact contextual speed match. Without protocol tags the app still learns from validated
rows but will not falsely display a loosely matched result as an exact measurement.

The web app retrains when the CSV hash changes after 12 decode rows across three hardware
names exist. It reuses the existing train.py pipeline. Artifact metadata records data hash,
row/group counts, validation errors and supported context/bandwidth/file-size/model-family/
quant domains. Learned speed is enabled only for supported full-GPU queries and improved
held-out MAE. Repeated samples still need independent hardware coverage and error review.

## Transparent ranking and naive comparator

Utility is a heuristic, not a quality score. Inputs: log model-size proxy, quant bit fraction,
responsiveness `tok_s / (tok_s + 30)`, curated use-case match and partial-offload penalty.
Weights in recommend.py vary with quality/speed/memory priority. Candidate deduplication uses
repository downloads; those are not per-file downloads and do not establish Q4_K_M popularity.
The requested naive comparator assumes Q4_K_M and chooses the largest model. If infeasible,
report a capacity advantage. Otherwise show improved or tied utility under the same rule.
A measured performance/quality win is not asserted. Real llmfit/user-task comparison remains.

The default priority is balanced. The UI requests all eligible rankings before selecting a
shortlist: keep the top pick, then show different base models before repeating quantizations.
Desktop automatic mode uses GGUF for a consistent beginner runtime; Apple Silicon can use MLX
too. Advanced format selection retains the full catalog. Source and benchmark semantics are
unchanged. Local OS hardware detection is separate from benchmark measurement and refuses to
run on a hosted Space.

## Validate / demo

PowerShell:

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
.venv\Scripts\python app.py
```

Use a new conversation for each machine, follow up with missing RAM/VRAM, then edit context or
priority and apply corrections. Changing a chip/VRAM clears inherited bandwidth unless explicitly
changed too, so stale reference-variant bandwidth is not reused. Unknown GPU bandwidth can be
entered manually with an explicit source in the experiment report.

Only metadata is fetched by catalog refresh. Failed fetches retain existing entries and their
fetch timestamps; refresh errors remain in cache. Inference calls require configured credentials;
errors/invalid JSON fall back without showing provider exception details or secrets.
