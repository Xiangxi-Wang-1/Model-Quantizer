# Owned-hardware test matrix

Inventory first: no hardware ownership is assumed. Replace H1-H5 with actual configurations,
owner and availability; collapse tiers we do not own. Candidate model versions/licenses must be
confirmed by the team before downloading. No downloads occur in this scaffold.

| Tier | Actual hardware | Owner | RAM / VRAM | Bandwidth + source | Available |
|---|---|---|---|---|---|
| H1 CPU | TBD | TBD | TBD | TBD | TBD |
| H2 laptop GPU | TBD | TBD | TBD | TBD | TBD |
| H3 desktop GPU | TBD | TBD | TBD | TBD | TBD |
| H4 Apple unified | TBD | TBD | TBD | TBD | TBD |
| H5 high memory | TBD | TBD | TBD | TBD | TBD |

Each cell lists owned tier IDs tested, or N/A with reason. Blank means untested.
GGUF is a format: record its exact quant variant and effective bits/weight in every row.
The advisor catalog includes GGUF, MLX, AWQ and GPTQ metadata. Benchmark adapters for
non-GGUF runtimes remain to be implemented; llama.cpp runner supports GGUF only.
EXL2 and bitsandbytes are future scope, not currently recommended by the web app.

| Candidate model | GGUF / llama.cpp | AWQ | GPTQ | EXL2 | MLX | bitsandbytes |
|---|---|---|---|---|---|---|
| Qwen2.5 1.5B Instruct | | | | | | |
| Qwen2.5 Coder 3B Instruct | | | | | | |
| Llama 3.2 3B | | | | | | |
| Qwen2.5 Coder 7B Instruct | | | | | | |

Record exact revision, quant configuration, licensing/access, context, thread/batch/offload settings,
warmup, repetitions, power mode and thermal conditions. Use identical corpus/protocol within quality
comparisons. Peak memory requires a separately validated monitor. Never treat file size as peak RAM.
