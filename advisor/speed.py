"""Exact observations > validated learned artifact > bandwidth baseline."""

import hashlib
import pickle
from datetime import datetime, timezone

from advisor.paths import ARTIFACT, DATA
from advisor.types import Evidence
from benchmarks.schema import BenchmarkRow, read_csv
from predictor.baseline import decode_tok_s
from predictor.features import build_features

MIN_ROWS = 12
MIN_GROUPS = 3


def observations(path=DATA / "benchmarks.csv"):
    return read_csv(path) if path.exists() else []


def exact_rows(option, spec, context, rows):
    """Exact physical identity + runtime/revision/placement, never just a GPU substring."""
    if not spec.hardware_name or not spec.benchmark_protocol:
        return []
    identity = option["id"]
    protocol = f"advisor_protocol={spec.benchmark_protocol}"
    return [
        r
        for r in rows
        if r.model_name == option["model_id"]
        and r.quant_method == option["quant_method"]
        and r.hardware_name.casefold() == spec.hardware_name.casefold()
        and r.device_type == spec.device_type
        and r.context_length == context
        and r.ram_gb == spec.ram_gb
        and r.vram_gb == spec.vram_gb
        and abs(r.file_size_gb - option["file_size_gb"]) < 1e-6
        and f"catalog_id={identity};" in r.notes
        and protocol + ";" in r.notes
    ]


def load_artifact(path=ARTIFACT):
    if not path.exists():
        return None
    # Only a locally trained artifact is loaded, never a path supplied by a web user.
    try:
        with path.open("rb") as stream:
            artifact = pickle.load(stream)
        if (
            artifact.get("n_speed_rows", 0) < MIN_ROWS
            or artifact.get("n_speed_hardware", 0) < MIN_GROUPS
        ):
            return None
        return artifact
    except (OSError, ValueError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
        return None


def predictor_status(path=ARTIFACT, csv_path=DATA / "benchmarks.csv"):
    artifact = load_artifact(path)
    if not artifact:
        return {
            "mode": "baseline",
            "message": "Bandwidth baseline active. Learned mode requires 12 decode rows, "
            "three hardware "
            "groups and held-out MAE improvement over baseline.",
            "validation": [],
        }
    report = artifact.get("validation", [])
    learned = next(
        (r for r in report if r["target"] == "gen_tok_s" and r["method"] == "gradient_boosting"),
        None,
    )
    baseline = next(
        (r for r in report if r["target"] == "gen_tok_s" and r["method"] == "bandwidth"), None
    )
    improved = bool(learned and baseline and learned["MAE"] < baseline["MAE"])
    fresh = (
        csv_path.exists()
        and artifact.get("data_sha256") == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    )
    return {
        "mode": "learned" if improved and fresh else "baseline",
        "validation": report,
        "message": "Validated learned predictor active."
        if improved and fresh
        else "Artifact is stale or did not beat bandwidth MAE; baseline active.",
    }


def predict_speed(
    option, spec, context, memory, rows=(), artifact_path=ARTIFACT, csv_path=DATA / "benchmarks.csv"
):
    exact = sorted(
        [r for r in exact_rows(option, spec, context, rows) if r.gen_tok_s],
        key=lambda r: (r.source == "measured", r.timestamp),
        reverse=True,
    )
    if exact:
        row = exact[0]
        return Evidence(row.gen_tok_s, row.source, f"run {row.run_id}: {row.notes}", "observation")
    status = predictor_status(artifact_path, csv_path)
    if (
        status["mode"] == "learned"
        and spec.device_type != "rocm"
        and spec.ram_gb
        and spec.mem_bandwidth_gbs
        and memory.fit == "full GPU"
    ):
        artifact = load_artifact(artifact_path)
        # Avoid extrapolation beyond observed ranges/model families/quant methods.
        domain = artifact.get("domain", {})
        if (
            option["model_family"] in domain.get("model_families", [])
            and option["quant_method"] in domain.get("quant_methods", [])
            and domain.get("min_context", 0) <= context <= domain.get("max_context", 0)
            and domain.get("min_bandwidth", 0)
            <= spec.mem_bandwidth_gbs
            <= domain.get("max_bandwidth", 0)
            and domain.get("min_size", 0) <= option["file_size_gb"] <= domain.get("max_size", 0)
        ):
            row = BenchmarkRow(
                run_id="prediction-input",
                timestamp=datetime.now(timezone.utc),
                model_name=option["model_id"],
                model_family=option["model_family"],
                params_b=option["params_b"],
                quant_method=option["quant_method"],
                bits_per_weight=option["bits_per_weight"],
                file_size_gb=option["file_size_gb"],
                hardware_name=spec.hardware_name or "user",
                hardware_tier=spec.hardware_tier,
                device_type=spec.device_type,
                vram_gb=spec.vram_gb,
                ram_gb=spec.ram_gb,
                mem_bandwidth_gbs=spec.mem_bandwidth_gbs,
                context_length=context,
                source="measured",
            )
            value = float(artifact["models"]["gen_tok_s"].predict(build_features([row]))[0])
            if value > 0:
                return Evidence(
                    value, "estimated", status["message"] + str(status["validation"]), "learned"
                )
    cpu_bw = spec.cpu_mem_bandwidth_gbs or 25.0
    fraction = memory.gpu_fraction
    gpu_bw = spec.mem_bandwidth_gbs
    if fraction and not gpu_bw:
        return Evidence(
            None, "estimated", "GPU/unified memory bandwidth unknown; enter it.", "baseline"
        )
    if memory.fit == "won't fit":
        return Evidence(None, "estimated", "Not feasible under memory policy.", "baseline")
    if spec.device_type == "cpu":
        cpu_bw = spec.mem_bandwidth_gbs or cpu_bw
    # Sequential weight reads: time = GPU bytes/GPU BW + host bytes/host BW.
    weight = option["file_size_gb"]
    kv = memory.kv.value
    read_seconds = (fraction * weight + (kv if fraction else 0)) / (gpu_bw or cpu_bw) + (
        (1 - fraction) * weight + (0 if fraction else kv)
    ) / cpu_bw
    effective = (weight + kv) / read_seconds
    # Reuse the existing ideal baseline; weights + KV reads, batch one.
    value = decode_tok_s(effective, option["file_size_gb"] + memory.kv.value)
    source = (
        "Ideal bandwidth bound, not measured end-to-end decode: bandwidth / "
        "(weights + KV read per token). Partial offload uses harmonic host/GPU BW. "
        "Ignores compute, PCIe latency, dequantization and sampling; may overestimate. "
    )
    if (
        fraction < 1
        and not spec.cpu_mem_bandwidth_gbs
        and not (spec.device_type == "cpu" and spec.mem_bandwidth_gbs)
    ):
        source += "Host bandwidth assumed 25 GB/s; edit it for your machine. "
    source += spec.evidence.get("mem_bandwidth_gbs", "Bandwidth entered by user.")
    return Evidence(value, "estimated", source, "baseline")
