"""Batch-one FP16 KV cache and conservative, configurable capacity policy."""

from dataclasses import dataclass

from advisor.types import Evidence


@dataclass(frozen=True)
class MemoryResult:
    total: Evidence
    kv: Evidence
    fit: str
    gpu_fraction: float
    detail: str


def estimate_memory(option, spec, context):
    if context < 1:
        raise ValueError("Context must be positive")
    config = option["config"]
    # Both K and V, every layer, every cached token; fp16 cache, batch size one.
    kv = (
        2
        * config["num_hidden_layers"]
        * config["num_key_value_heads"]
        * config["head_dim"]
        * context
        * 2
        / 1e9
    )
    size = option["file_size_gb"]
    overhead = 0.5 + size * 0.10
    total = size + kv + overhead
    source = (
        "Weights: Hub metadata; KV=2(K,V) * layers * KV heads * head dim * "
        f"context({context}) * 2 bytes / 1e9; overhead=0.5 GB + 10% weights. "
        "Batch one, FP16 KV, no speculative decoding; backend allocations vary."
    )
    gpu = (spec.vram_gb or 0) * 0.8
    ram = (spec.ram_gb or 0) * 0.75
    if spec.device_type == "metal" and spec.unified_memory:
        fit, fraction = ("full GPU", 1.0) if total <= ram else ("won't fit", 0.0)
        detail = "Unified RAM counted once; 25% reserved for OS/apps."
    elif spec.device_type in ("cuda", "rocm") and total <= gpu:
        fit, fraction = "full GPU", 1.0
        detail = "20% VRAM reserved; host RAM still needs verification."
    elif spec.device_type in ("cuda", "rocm") and gpu > kv + overhead and total <= gpu + ram:
        fit, fraction = "partial offload", min(1.0, (gpu - kv - overhead) / size)
        detail = "KV/overhead on GPU; remaining weights in RAM. PCIe overhead unmodeled."
    elif total <= ram and spec.device_type != "metal":
        fit, fraction = "CPU only", 0.0
        detail = "25% system RAM reserved for OS/apps."
    else:
        fit, fraction = "won't fit", 0.0
        detail = "Exceeds capacity policy, or required RAM/VRAM is unknown."
    return MemoryResult(
        Evidence(total, "estimated", source),
        Evidence(kv, "estimated", source),
        fit,
        fraction,
        detail,
    )
