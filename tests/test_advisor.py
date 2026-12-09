import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml

from advisor.catalog import load_catalog, refresh_catalog, repo_options
from advisor.memory import estimate_memory
from advisor.quality import quality_indicator
from advisor.recommend import recommend
from advisor.service import auto_train, merge_specs
from advisor.speed import predict_speed, predictor_status
from benchmarks.schema import BenchmarkRow, write_csv
from chat.extract_specs import extract_with_info
from chat.fallback import parse_fallback
from chat.specs import HardwareSpec, UserGoal


@pytest.fixture
def option():
    return {
        "id": "fixture@revision:Q4_K_M",
        "repo_id": "fixture/model",
        "revision": "rev",
        "name": "Fixture",
        "model_id": "fixture/base",
        "model_family": "fixture",
        "format": "GGUF",
        "quant": "Q4_K_M",
        "quant_method": "GGUF:Q4_K_M",
        "params_b": 3,
        "bits_per_weight": 4,
        "file_size_gb": 2,
        "use_cases": ["chat"],
        "downloads": 100,
        "config": {
            "num_hidden_layers": 20,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 32768,
        },
        "source": "https://example.test",
    }


def test_memory_kv_and_reserve(option):
    spec = HardwareSpec(device_type="cuda", vram_gb=8, ram_gb=16)
    memory = estimate_memory(option, spec, 4096)
    assert memory.kv.value == pytest.approx(2 * 20 * 4 * 64 * 4096 * 2 / 1e9)
    assert memory.total.value == pytest.approx(2 + memory.kv.value + 0.7)
    assert memory.fit == "full GPU"
    assert estimate_memory(option, spec, 8192).kv.value == memory.kv.value * 2
    assert memory.total.label == "estimated"


def test_memory_partial_cpu_and_reject(option):
    partial = estimate_memory(option, HardwareSpec(device_type="cuda", vram_gb=2, ram_gb=8), 512)
    assert partial.fit == "partial offload" and 0 < partial.gpu_fraction < 1
    assert estimate_memory(option, HardwareSpec(device_type="cpu", ram_gb=8), 512).fit == "CPU only"
    assert (
        estimate_memory(option, HardwareSpec(device_type="cpu", ram_gb=1), 512).fit == "won't fit"
    )
    assert estimate_memory(option, HardwareSpec(device_type="cuda"), 512).fit == "won't fit"


def test_unified_never_double_counted(option):
    spec = HardwareSpec(device_type="metal", ram_gb=4, vram_gb=99, unified_memory=True)
    assert estimate_memory(option, spec, 32768).fit == "won't fit"
    assert estimate_memory(option, spec, 512).fit == "full GPU"


def test_speed_baseline_and_offload(option, tmp_path):
    spec = HardwareSpec(device_type="cuda", vram_gb=8, ram_gb=16, mem_bandwidth_gbs=100)
    memory = estimate_memory(option, spec, 4096)
    result = predict_speed(option, spec, 4096, memory, artifact_path=tmp_path / "none")
    assert result.value == pytest.approx(100 / (2 + memory.kv.value))
    assert result.label == "estimated" and result.method == "baseline"
    spec.vram_gb = 2
    slower = predict_speed(
        option, spec, 4096, estimate_memory(option, spec, 4096), artifact_path=tmp_path / "none"
    )
    assert slower.value < result.value and "25 GB/s" in slower.source
    spec.mem_bandwidth_gbs = None
    assert predict_speed(option, spec, 4096, memory).value is None


def measured(option, spec):
    return BenchmarkRow(
        run_id="test-run",
        timestamp=datetime.now(timezone.utc),
        model_name=option["model_id"],
        model_family="fixture",
        params_b=3,
        quant_method=option["quant_method"],
        bits_per_weight=4,
        file_size_gb=2,
        hardware_name=spec.hardware_name,
        hardware_tier="user",
        device_type="cuda",
        ram_gb=16,
        vram_gb=8,
        mem_bandwidth_gbs=100,
        context_length=4096,
        gen_tok_s=17,
        perplexity=6.2,
        source="measured",
        notes=f"catalog_id={option['id']}; advisor_protocol=pinned-v1;",
    )


def test_exact_observation_not_gpu_substring(option):
    spec = HardwareSpec(
        hardware_name="physical-desktop-a",
        device_type="cuda",
        vram_gb=8,
        ram_gb=16,
        mem_bandwidth_gbs=100,
        benchmark_protocol="pinned-v1",
    )
    row = measured(option, spec)
    memory = estimate_memory(option, spec, 4096)
    speed = predict_speed(option, spec, 4096, memory, [row])
    assert speed.value == 17 and speed.label == "measured"
    assert quality_indicator(option, spec, 4096, [row]).label == "measured"
    spec.hardware_name = "other-desktop"
    assert predict_speed(option, spec, 4096, memory, [row]).label == "estimated"
    spec.hardware_name = row.hardware_name
    spec.benchmark_protocol = None
    assert predict_speed(option, spec, 4096, memory, [row]).label == "estimated"


def test_recommend_feasibility_priority_and_naive(option):
    spec = HardwareSpec(
        device_type="cuda",
        vram_gb=12,
        ram_gb=16,
        mem_bandwidth_gbs=360,
        goal=UserGoal(use_case="chat", priority="quality"),
    )
    high = option | {"id": "high", "quant": "Q8_0", "bits_per_weight": 8, "file_size_gb": 3.5}
    large = option | {
        "id": "large",
        "name": "Large",
        "model_id": "fixture/large",
        "params_b": 7,
        "file_size_gb": 20,
    }
    result = recommend(spec, [option, high, large])
    assert result["recommendations"][0].option["id"] == "high"
    assert "fails our estimated memory" in result["comparison"]
    assert "improves on" in recommend(spec, [option, high])["comparison"]
    assert all(r.memory.fit != "won't fit" for r in result["recommendations"])
    assert result["recommendations"][0].utility >= result["naive"].utility
    assert result["rejected"]
    spec.goal.priority = "speed"
    spec.mem_bandwidth_gbs = 40
    assert recommend(spec, [option, high])["recommendations"][0].option["id"] == option["id"]
    assert "ties" in recommend(spec, [option])["comparison"]


def test_backend_and_context(option):
    spec = HardwareSpec(device_type="cpu", ram_gb=16, goal=UserGoal(context_length=512))
    assert not recommend(spec, [option | {"format": "MLX"}])["recommendations"]
    assert not recommend(spec, [option | {"format": "AWQ"}])["recommendations"]
    spec.goal.context_length = 999999
    assert not recommend(spec, [option])["recommendations"]


@pytest.mark.parametrize(
    "text,values",
    [
        ("RTX 3060 12GB, 32GB RAM, coding", {"vram_gb": 12, "ram_gb": 32, "device_type": "cuda"}),
        ("M2 MacBook Air 16GB", {"ram_gb": 16, "unified_memory": True, "vram_gb": None}),
        ("CPU-only laptop 8GB RAM, chat context 2048", {"ram_gb": 8, "device_type": "cpu"}),
        ("my gaming laptop", {"vram_gb": None, "ram_gb": None, "device_type": None}),
        ("RTX 3060 laptop", {"vram_gb": None, "mem_bandwidth_gbs": None}),
        ("M3 Max 36GB unified memory", {"ram_gb": 36, "mem_bandwidth_gbs": None}),
        ("two GPUs each 12GB VRAM", {"vram_gb": None}),
    ],
)
def test_offline_parser(text, values):
    spec = parse_fallback(text)
    for key, value in values.items():
        assert getattr(spec, key) == value


def test_bandwidth_not_ram_and_followups():
    spec = parse_fallback("CPU-only 50 GB/s bandwidth, 8GB RAM, chat context 2048")
    assert spec.ram_gb == 8 and spec.mem_bandwidth_gbs == 50
    assert spec.goal.context_length == 2048
    assert parse_fallback("my gaming laptop").clarification_questions
    previous = parse_fallback("RTX 3060 12GB coding")
    merged = merge_specs(previous.model_dump(), parse_fallback("32GB RAM"))
    assert merged.ram_gb == 32 and merged.vram_gb == 12 and merged.goal.use_case == "coding"


def test_api_failover_and_hf_selection(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-not-a-real-token")
    monkeypatch.setenv("SPEC_PROVIDER", "auto")
    with patch("chat.extract_specs.hf_transport", side_effect=RuntimeError("private detail")):
        result = extract_with_info("M2 MacBook Air 16GB")
    assert "offline" in result.parser and "private detail" not in result.notice
    assert result.spec.ram_gb == 16
    with patch("chat.extract_specs.hf_transport", return_value='{"ram_gb": 16}') as transport:
        assert extract_with_info("16GB RAM").parser == "HF Inference Providers"
        transport.assert_called_once()
    monkeypatch.setenv("SPEC_PROVIDER", "offline")
    with patch("chat.extract_specs.hf_transport") as transport:
        extract_with_info("CPU-only laptop 8GB RAM")
        transport.assert_not_called()


def test_catalog_metadata_and_shards(option):
    files = [
        SimpleNamespace(rfilename=f"test-Q4_K_M-{i:05d}-of-00002.gguf", size=1000) for i in (1, 2)
    ]
    files += [SimpleNamespace(rfilename="mmproj-Q4_K_M.gguf", size=999)]
    api = Mock()
    api.model_info.return_value = SimpleNamespace(sha="pinned", siblings=files, downloads=10)
    model = {
        "id": "fixture/base",
        "name": "test",
        "params_b": 3,
        "model_family": "fixture",
        "use_cases": ["chat"],
    }
    options = repo_options(api, model, {"id": "fixture/repo", "format": "GGUF"}, option["config"])
    assert len(options) == 1 and options[0]["size_bytes"] == 2000
    assert all("/resolve/pinned/" in f["url"] for f in options[0]["files"])
    assert options[0]["label"] == "external"
    assert api.model_info.call_args.kwargs["files_metadata"]


def test_catalog_offline_retains_real_cache(tmp_path, option):
    models = tmp_path / "models.yaml"
    cache = tmp_path / "cache.json"
    model = {"id": option["model_id"], "repos": [{"id": option["repo_id"], "format": "GGUF"}]}
    models.write_text(yaml.safe_dump({"models": [model]}))
    cache.write_text(json.dumps({"version": 1, "options": [option]}))
    api = Mock()
    api.model_info.side_effect = OSError("offline")
    result = refresh_catalog(models, cache, api)
    assert result["options"] == [option] and result["errors"]
    with patch("advisor.catalog.HfApi", side_effect=AssertionError("network forbidden")):
        assert load_catalog(cache)["options"] == [option]


def test_automatic_training_and_validation_gate(tmp_path, option):
    spec = HardwareSpec(
        hardware_name="h", device_type="cuda", ram_gb=16, vram_gb=8, mem_bandwidth_gbs=100
    )
    spec.mem_bandwidth_gbs = 100
    base = measured(option, spec)
    rows = [
        base.model_copy(
            update={"run_id": str(i), "hardware_name": f"h{i // 4}", "gen_tok_s": 10 + i}
        )
        for i in range(12)
    ]
    csv, artifact = tmp_path / "data.csv", tmp_path / "model.pkl"
    write_csv(csv, rows)
    auto_train(rows, csv, artifact)
    assert artifact.exists()
    status = predictor_status(artifact, csv)
    assert status["validation"] and status["mode"] == "learned"
    speed = predict_speed(
        option,
        spec,
        4096,
        estimate_memory(option, spec, 4096),
        artifact_path=artifact,
        csv_path=csv,
    )
    assert speed.method == "learned" and speed.label == "estimated"
    # Data changes immediately invalidate a previously trained artifact.
    csv.write_text(csv.read_text() + "\n")
    assert predictor_status(artifact, csv)["mode"] == "baseline"


def test_real_cache_has_no_weights_or_fake_sizes():
    catalog = load_catalog()
    assert catalog["options"]
    assert {o["format"] for o in catalog["options"]} == {"GGUF", "AWQ", "GPTQ", "MLX"}
    for option in catalog["options"]:
        assert option["size_bytes"] == sum(f["size_bytes"] for f in option["files"])
        assert len(option["revision"]) == 40


def test_correction_clears_variant_bandwidth():
    from advisor.service import correct_specs

    old = parse_fallback("RTX 3060 12GB, 32GB RAM, coding")
    fields = old.model_dump() | {
        "vram_gb": 8,
        "context": 4096,
        "use_case": "coding",
        "priority": "quality",
    }
    for key in ["goal", "evidence", "clarification_questions"]:
        fields.pop(key, None)
    corrected = correct_specs(old.model_dump(), fields)
    assert corrected.vram_gb == 8 and corrected.mem_bandwidth_gbs is None
    assert "corrected by user" in corrected.evidence["vram_gb"]


def test_hf_client_structured_request(monkeypatch):
    from chat.extract_specs import hf_transport

    monkeypatch.setenv("HF_TOKEN", "fake-test-token")
    with patch("huggingface_hub.InferenceClient") as client:
        client.return_value.chat_completion.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ram_gb":16}'))]
        )
        assert hf_transport([], HardwareSpec.model_json_schema()) == '{"ram_gb":16}'
        kwargs = client.return_value.chat_completion.call_args.kwargs
        assert kwargs["response_format"]["type"] == "json_schema"
        assert kwargs["model"] == "Qwen/Qwen3-4B-Instruct-2507"
