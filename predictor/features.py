"""Only pre-run inputs: never use measured outcomes or hardware identity."""

import pandas as pd

from benchmarks.schema import BenchmarkRow

NUMERIC = [
    "params_b",
    "bits_per_weight",
    "file_size_gb",
    "vram_gb",
    "ram_gb",
    "mem_bandwidth_gbs",
    "context_length",
]
CATEGORICAL = ["model_family", "quant_method", "device_type", "hardware_tier"]


def build_features(rows: list[BenchmarkRow]) -> pd.DataFrame:
    return pd.DataFrame(
        [{key: getattr(row, key) for key in NUMERIC + CATEGORICAL} for row in rows],
        columns=NUMERIC + CATEGORICAL,
    ).fillna({key: float("nan") for key in NUMERIC})
