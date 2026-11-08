"""Validated observations. GB always means decimal GB, not GiB."""

import csv
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class BenchmarkRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(min_length=1)
    timestamp: datetime
    model_name: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    params_b: Positive
    quant_method: str = Field(min_length=1)
    bits_per_weight: Positive
    file_size_gb: Positive
    hardware_name: str = Field(min_length=1)
    hardware_tier: str = Field(min_length=1)
    device_type: Literal["cuda", "metal", "cpu"]
    vram_gb: Nonnegative | None = None
    ram_gb: Positive
    mem_bandwidth_gbs: Positive
    context_length: int = Field(gt=0)
    prompt_tok_s: Positive | None = None
    gen_tok_s: Positive | None = None
    peak_mem_gb: Positive | None = None
    perplexity: Positive | None = None
    kl_divergence_vs_fp16: Nonnegative | None = None
    task_score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    task_name: str | None = None
    source: Literal["measured", "external"]
    notes: str = ""

    @model_validator(mode="after")
    def validate_metadata(self):
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        if self.task_score is not None and not self.task_name:
            raise ValueError("task_score requires task_name and protocol in notes")
        if self.source == "external" and not self.notes.strip():
            raise ValueError("external observations require citation/protocol in notes")
        return self


COLUMNS = list(BenchmarkRow.model_fields)


def write_csv(path: str | Path, rows: list[BenchmarkRow], *, append: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = append and path.exists() and path.stat().st_size > 0
    if existing:
        with path.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream)) != COLUMNS:
                raise ValueError("CSV header does not match benchmark schema")
    with path.open("a" if existing else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        if not existing:
            writer.writeheader()
        writer.writerows(row.model_dump(mode="json") for row in rows)


def read_csv(path: str | Path) -> list[BenchmarkRow]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("CSV header does not match benchmark schema")
        return [
            BenchmarkRow.model_validate(
                {k: v if v != "" else None for k, v in row.items() if k != "notes"}
                | {"notes": row["notes"]}
            )
            for row in reader
        ]


def write_sqlite(path: str | Path, rows: list[BenchmarkRow]):
    """Transactional inserts; duplicate run IDs are rejected."""
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS benchmarks (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        db.executemany(
            "INSERT INTO benchmarks VALUES (?, ?)",
            [(row.run_id, row.model_dump_json()) for row in rows],
        )


def read_sqlite(path: str | Path) -> list[BenchmarkRow]:
    with sqlite3.connect(path) as db:
        return [
            BenchmarkRow.model_validate_json(row[0])
            for row in db.execute("SELECT payload FROM benchmarks ORDER BY run_id")
        ]
