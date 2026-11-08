import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from benchmarks.run_llamacpp import parse_bench, parse_perplexity
from benchmarks.schema import BenchmarkRow, read_csv, read_sqlite, write_csv, write_sqlite
from chat.extract_specs import extract_specs
from chat.specs import HardwareSpec
from predictor.baseline import decode_tok_s, estimate
from predictor.evaluate import metrics
from predictor.features import build_features
from predictor.train import train


@pytest.fixture
def row():
    return BenchmarkRow(
        run_id="synthetic",
        timestamp=datetime.now(timezone.utc),
        model_name="test",
        model_family="test",
        params_b=3,
        quant_method="GGUF:Q4",
        bits_per_weight=4,
        file_size_gb=2,
        hardware_name="fixture-a",
        hardware_tier="fixture",
        device_type="cpu",
        ram_gb=16,
        mem_bandwidth_gbs=100,
        context_length=512,
        gen_tok_s=40,
        task_score=0.8,
        task_name="fixture-v1",
        source="measured",
    )


def test_roundtrip(tmp_path, row):
    path = tmp_path / "rows.csv"
    write_csv(path, [row])
    write_csv(path, [row], append=True)
    assert read_csv(path) == [row, row]
    db = tmp_path / "rows.sqlite"
    write_sqlite(db, [row])
    assert read_sqlite(db) == [row]


@pytest.mark.parametrize(
    "change",
    [
        {"file_size_gb": 0},
        {"gen_tok_s": -1},
        {"mem_bandwidth_gbs": float("nan")},
        {"source": "estimated"},
        {"timestamp": "2026-01-01T00:00:00"},
        {"task_score": 2},
        {"source": "external", "notes": ""},
    ],
)
def test_invalid_row(row, change):
    with pytest.raises(ValidationError):
        BenchmarkRow.model_validate(row.model_dump() | change)


def test_baseline():
    assert decode_tok_s(100, 2) == 50
    assert estimate(100, 2)["label"] == "estimated"
    for size in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            decode_tok_s(100, size)


def test_features(row):
    frame = build_features([row])
    assert "gen_tok_s" not in frame and "task_score" not in frame
    assert "hardware_name" not in frame
    assert frame.iloc[0]["file_size_gb"] == 2
    assert frame.equals(build_features([row.model_copy(update={"gen_tok_s": 900})]))


def test_training(row):
    rows = [
        row.model_copy(
            update={
                "run_id": str(i),
                "hardware_name": f"fixture-{i // 2}",
                "mem_bandwidth_gbs": 50 + i * 10,
                "gen_tok_s": 20 + i * 3,
            }
        )
        for i in range(6)
    ]
    artifact, report = train(rows)
    assert artifact["label"] == "estimated"
    assert "task_score:fixture-v1" in artifact["models"]
    assert len(report) == 4
    assert all(item["n"] == 6 for item in report)
    with pytest.raises(ValueError, match="two distinct"):
        train([row])


def test_metrics():
    result = metrics([0, 2], [1, 1])
    assert result["MAE"] == 1 and result["MAPE_pct"] == 50
    assert result["mape_n"] == 1
    assert metrics([0], [1])["MAPE_pct"] is None


def test_spec_mock():
    transport = Mock(
        return_value=json.dumps({"chip": "RTX 3060", "vram_gb": 12, "goal": {"use_case": "coding"}})
    )
    result = extract_specs("RTX 3060 12GB, want a coding model", transport)
    assert result.vram_gb == 12 and result.ram_gb is None
    assert result.goal.use_case == "coding"
    assert transport.call_args.args[0][1]["role"] == "user"
    with pytest.raises(ValidationError):
        extract_specs("unknown", Mock(return_value='{"ram_gb": -1}'))
    with pytest.raises(ValidationError):
        extract_specs("unknown", Mock(return_value="not json"))
    with pytest.raises(ValueError):
        extract_specs(" ", transport)


def test_eval_fixtures():
    prompts = [
        json.loads(line) for line in Path("chat/eval_prompts.jsonl").read_text().splitlines()
    ]
    assert len(prompts) == 25
    for prompt in prompts:
        HardwareSpec.model_validate(prompt["expected_specs"])


def test_parsers():
    assert parse_bench(
        json.dumps(
            [
                {"n_prompt": 512, "n_gen": 0, "avg_ts": 100},
                {"n_prompt": 0, "n_gen": 128, "avg_ts": 30},
            ]
        )
    ) == {"prompt_tok_s": 100, "gen_tok_s": 30}
    assert parse_perplexity("Final estimate: PPL = 6.25 +/- 0.1") == 6.25
    with pytest.raises(ValueError):
        parse_perplexity("failed")
    with pytest.raises(ValueError):
        parse_bench("[]")
