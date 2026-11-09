"""Spec-sheet lookups, never laptop specifications inferred from desktop names."""

import math
import re

import yaml

from advisor.paths import DATA


def load_hardware(path=DATA / "hardware.yaml"):
    return yaml.safe_load(path.read_text(encoding="utf-8"))["hardware"]


def lookup_hardware(text, entries=None):
    normalized = re.sub(r"[ _-]+", " ", text.lower())
    normalized = re.sub(r"\b(rtx|gtx|rx)\s*(\d)", r"\1 \2", normalized)
    for entry in sorted(entries or load_hardware(), key=lambda x: len(x["name"]), reverse=True):
        names = [entry["name"], *entry.get("aliases", [])]
        if any(
            re.search(r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)", normalized)
            for name in names
        ):
            return entry
    return None


def enrich(spec, text=""):
    entry = lookup_hardware(spec.chip or text)
    if not entry:
        return spec
    if spec.device_type and spec.device_type != entry["device_type"]:
        return spec
    values = spec.model_dump()
    evidence = dict(spec.evidence)
    # Desktop Ti/Super and laptop variants must not inherit reference desktop specs.
    desktop_ambiguous = bool(re.search(r"laptop|mobile|notebook|\bti\b|\bsuper\b", text, re.I))
    for key in ["device_type", "unified_memory", "vram_gb", "mem_bandwidth_gbs"]:
        value = entry.get(key)
        if desktop_ambiguous and entry["device_type"] in ("cuda", "rocm"):
            if key in ("vram_gb", "mem_bandwidth_gbs"):
                continue
        if key == "mem_bandwidth_gbs" and spec.vram_gb and entry.get("vram_gb"):
            if not math.isclose(spec.vram_gb, entry["vram_gb"], rel_tol=0.08):
                continue
        if values.get(key) is None and value is not None:
            values[key] = value
            evidence[key] = "external: " + entry["source"] + "; reference variant: " + entry["name"]
    values["hardware_name"] = spec.hardware_name or entry["name"]
    values["chip"] = spec.chip or entry["name"]
    values["evidence"] = evidence
    return type(spec).model_validate(values)
