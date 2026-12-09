"""Offline behavior and regression checks for the simplified advisor flow."""

import subprocess
from unittest.mock import Mock, patch

import pytest

from advisor import service
from advisor.catalog import load_catalog
from advisor.detect import detect_local
from advisor.experience import first_question, format_options, resolve_short_reply, shortlist
from advisor.views import hardware_summary, recommendation_html, report_markdown, setup_instructions
from chat.fallback import parse_fallback
from chat.specs import HardwareSpec


@pytest.mark.parametrize(
    "description,reply,key,value",
    [
        ("RTX3060 laptop", "12GB", "vram_gb", 12),
        ("M2 MacBook Air", "16GB", "ram_gb", 16),
        ("CPU only", "8", "ram_gb", 8),
    ],
)
def test_bare_memory_replies(description, reply, key, value):
    old = parse_fallback(description)
    fresh = resolve_short_reply(reply, old.model_dump(), parse_fallback(reply))
    spec = service.merge_specs(old.model_dump(), fresh)
    assert getattr(spec, key) == value
    assert "user-reported" in spec.evidence[key]


def test_unknown_computer_does_not_guess_memory_destination():
    fresh = resolve_short_reply("16GB", HardwareSpec().model_dump(), parse_fallback("16GB"))
    assert fresh.ram_gb is None and fresh.vram_gb is None


def test_clarifying_computer_type_keeps_known_ram():
    old = parse_fallback("my laptop has 8GB RAM")
    clarified = service.merge_specs(old.model_dump(), parse_fallback("CPU"))
    assert clarified.ram_gb == 8 and clarified.device_type == "cpu"


def test_unknown_mac_asks_chip_question_without_guessing():
    spec = parse_fallback("MacBook with 16GB RAM")
    assert "Apple M-series" in first_question(spec)
    assert spec.device_type is None and spec.ram_gb == 16


def test_compact_gpu_lookup_and_reference_variant_safety():
    spec = parse_fallback("RTX3060 12GB, 32GB RAM, coding")
    assert spec.chip == "RTX 3060" and spec.mem_bandwidth_gbs == 360
    laptop = parse_fallback("RTX3060 laptop")
    assert laptop.mem_bandwidth_gbs is None and laptop.vram_gb is None
    wrong_variant = parse_fallback("RTX3060 8GB")
    assert wrong_variant.mem_bandwidth_gbs is None


@pytest.mark.parametrize("text", ["RTX3060 8GB and 16GB RAM", "RTX 3060 8GB, 16GB RAM"])
def test_adjacent_ram_label_does_not_overwrite_explicit_gpu_memory(text):
    spec = parse_fallback(text)
    assert spec.vram_gb == 8 and spec.ram_gb == 16
    assert spec.mem_bandwidth_gbs is None
    assert spec.evidence["vram_gb"].startswith("estimated:")


def test_backend_switch_clears_stale_gpu_bandwidth():
    old = parse_fallback("RTX 3060 12GB, 32GB RAM")
    spec = service.merge_specs(old.model_dump(), parse_fallback("no dedicated GPU, 8GB RAM"))
    assert spec.device_type == "cpu" and spec.mem_bandwidth_gbs is None
    assert spec.ram_gb == 8


def test_manual_chip_correction_can_fill_cited_specs():
    old = HardwareSpec(device_type="cuda", ram_gb=16)
    fields = old.model_dump() | {
        "chip": "RTX 3060",
        "context": 4096,
        "use_case": "chat",
        "priority": "balanced",
    }
    for key in ["goal", "evidence", "clarification_questions"]:
        fields.pop(key)
    corrected = service.correct_specs(old.model_dump(), fields)
    assert corrected.vram_gb == 12 and corrected.mem_bandwidth_gbs == 360
    assert corrected.evidence["vram_gb"].startswith("external:")


def test_manual_cpu_correction_does_not_reuse_gpu_chip_or_bandwidth():
    old = parse_fallback("RTX 3060 12GB, 32GB RAM")
    fields = old.model_dump() | {
        "device_type": "cpu",
        "vram_gb": 0,
        "context": 4096,
        "use_case": "chat",
        "priority": "balanced",
    }
    for key in ["goal", "evidence", "clarification_questions"]:
        fields.pop(key)
    corrected = service.correct_specs(old.model_dump(), fields)
    assert corrected.chip is None and corrected.mem_bandwidth_gbs is None


def test_one_focused_followup():
    spec = parse_fallback("my gaming laptop")
    assert len(spec.clarification_questions) >= 2
    assert first_question(spec) == spec.clarification_questions[0]
    assert "NVIDIA/AMD" in first_question(spec)


def test_detection_never_reads_hosted_space_hardware():
    runner = Mock(side_effect=AssertionError("Hosted hardware must not be detected"))
    result = detect_local(runner=runner, system="Windows", hosted=True)
    runner.assert_not_called()
    assert result.spec.ram_gb is None and "hosted" in result.message


def test_local_detection_uses_measured_os_values_and_cited_bandwidth():
    def runner(command):
        if command[0] == "powershell.exe":
            return "17179869184\n"
        return "NVIDIA GeForce RTX 3060, 12288\n"

    result = detect_local(runner=runner, system="Windows", hosted=False)
    assert result.spec.ram_gb == pytest.approx(17.179869184)
    assert result.spec.vram_gb == pytest.approx(12.884901888)
    assert result.spec.mem_bandwidth_gbs == 360
    assert result.spec.evidence["ram_gb"].startswith("measured:")
    assert result.spec.evidence["mem_bandwidth_gbs"].startswith("external:")


def test_detection_failure_is_recoverable_without_guessing_cpu():
    result = detect_local(
        runner=Mock(side_effect=subprocess.TimeoutExpired("test", 8)),
        system="Windows",
        hosted=False,
    )
    assert result.spec.device_type is None and result.spec.ram_gb is None
    assert result.spec.clarification_questions and "unavailable" in result.message


def test_format_defaults_keep_desktop_simple():
    assert format_options(HardwareSpec(device_type="cuda")) == {"GGUF"}
    assert format_options(HardwareSpec(device_type="metal")) == {"GGUF", "MLX"}
    assert format_options(HardwareSpec(), "All formats") is None


def test_shortlist_prioritizes_different_models():
    def rec(identity, model):
        return Mock(option={"id": identity, "model_id": model})

    a, a2, b, c = rec("a", "A"), rec("a2", "A"), rec("b", "B"), rec("c", "C")
    assert shortlist([a, a2, b, c], 3) == [a, b, c]
    assert shortlist([a, a2], 4) == [a, a2]


def demo_result():
    spec = parse_fallback("RTX 3060 12GB, 32GB RAM, coding, balanced")
    with patch("advisor.service.observations", return_value=[]):
        return spec, service.advise(spec)


def test_beginner_result_has_sources_run_instructions_and_export():
    spec, result = demo_result()
    assert len(result["recommendations"]) == 4
    assert all(r.option["format"] == "GGUF" for r in result["recommendations"])
    rendered = recommendation_html(spec, result)
    assert "Recommended for you" in rendered
    assert "Sources & assumptions" in rendered
    assert "comparison-table" in rendered and "external" in rendered and "estimated" in rendered
    assert "Discover" in setup_instructions(result)
    report = report_markdown(spec, result)
    assert "estimated" in report and "Source:" in report and "Download:" in report
    assert all(
        "resolve/" in r.option["download_url"] or "tree/" in r.option["download_url"]
        for r in result["recommendations"]
    )


def test_html_escapes_user_hardware_and_model_names():
    assert "<script>" not in hardware_summary(HardwareSpec(chip="<script>x</script>", ram_gb=16))
    spec, result = demo_result()
    result["recommendations"][0].option = result["recommendations"][0].option | {
        "name": "<script>alert(1)</script>"
    }
    assert "<script>" not in recommendation_html(spec, result)


def test_catalog_still_uses_only_metadata():
    assert len(load_catalog()["options"]) >= 4
