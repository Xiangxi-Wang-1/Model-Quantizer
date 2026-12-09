"""Ideal bandwidth-limited decode estimate; excludes KV/cache/compute overhead."""

import math


def decode_tok_s(mem_bandwidth_gbs: float, file_size_gb: float) -> float:
    if not all(math.isfinite(v) and v > 0 for v in (mem_bandwidth_gbs, file_size_gb)):
        raise ValueError("Bandwidth and size must be finite and positive")
    return mem_bandwidth_gbs / file_size_gb


def estimate(mem_bandwidth_gbs: float, file_size_gb: float) -> dict:
    return {"gen_tok_s": decode_tok_s(mem_bandwidth_gbs, file_size_gb), "label": "estimated"}
