"""Run installed llama.cpp binaries against an existing local GGUF; no downloads."""

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from benchmarks.schema import BenchmarkRow, write_csv


def parse_bench(text):
    records = json.loads(text)
    prompt = [r["avg_ts"] for r in records if r["n_prompt"] > 0 and r["n_gen"] == 0]
    generation = [r["avg_ts"] for r in records if r["n_gen"] > 0 and r["n_prompt"] == 0]
    if len(prompt) != 1 or len(generation) != 1:
        raise ValueError("Expected one prompt and one generation benchmark")
    return {"prompt_tok_s": prompt[0], "gen_tok_s": generation[0]}


def parse_perplexity(text):
    matches = re.findall(r"Final estimate:.*?PPL\s*=\s*([0-9.eE+-]+)", text)
    if not matches:
        raise ValueError("No final perplexity estimate found; inspect raw output")
    return float(matches[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="JSON with schema hardware/model inputs; omit run outputs",
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--bench-bin", default="llama-bench")
    parser.add_argument("--ppl-bin", default="llama-perplexity")
    parser.add_argument("--csv", default="data/benchmarks.csv")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if not args.model.is_file() or not args.corpus.is_file():
        parser.error("model and corpus must already exist locally")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    context = int(metadata["context_length"])
    if context < 128 or args.repetitions < 1 or args.threads < 1:
        parser.error("context >=128, repetitions >=1, threads >=1 required")
    run_id = str(uuid4())
    raw = args.raw_dir / run_id
    raw.mkdir(parents=True)
    common = [
        "-m",
        str(args.model.resolve()),
        "-ngl",
        str(args.gpu_layers),
        "-t",
        str(args.threads),
    ]
    commands = [
        [
            args.bench_bin,
            *common,
            "-p",
            str(context),
            "-n",
            "128",
            "-r",
            str(args.repetitions),
            "-o",
            "json",
        ],
        [args.ppl_bin, *common, "-c", str(context), "-f", str(args.corpus.resolve())],
    ]
    outputs = []
    for name, command in zip(["bench", "perplexity"], commands):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        (raw / f"{name}.stdout").write_text(result.stdout, encoding="utf-8")
        (raw / f"{name}.stderr").write_text(result.stderr, encoding="utf-8")
        (raw / f"{name}.command.json").write_text(json.dumps(command), encoding="utf-8")
        result.check_returncode()
        outputs.append(result.stdout if name == "bench" else result.stdout + result.stderr)
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    metadata.update(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc),
        source="measured",
        file_size_gb=args.model.stat().st_size / 1e9,
        **parse_bench(outputs[0]),
        perplexity=parse_perplexity(outputs[1]),
    )
    # These metrics are not measured by these binaries; never inherit them from metadata.
    for key in ["peak_mem_gb", "kl_divergence_vs_fp16", "task_score", "task_name"]:
        metadata[key] = None
    metadata["notes"] = (
        metadata.get("notes", "") + f"; raw={raw}; corpus_sha256={digest}; "
        "prompt length equals context_length; decode starts at empty context; "
        "peak memory/task/KL unmeasured; record llama.cpp revision in metadata notes"
    )
    write_csv(args.csv, [BenchmarkRow.model_validate(metadata)], append=True)
    print(f"Saved measured observation {run_id}")


if __name__ == "__main__":
    main()
