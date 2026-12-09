"""Beginner-facing defaults, follow-up replies and actionable recovery advice."""

import re

from chat.specs import HardwareSpec

PRESETS = {
    "Gaming PC": "RTX 3060 12GB, 32GB RAM, coding and chat",
    "MacBook": "M2 MacBook Air 16GB unified memory, chat and writing",
    "Basic laptop": "CPU-only laptop, 8GB RAM, fast chat, context 2048",
}
GOALS = {
    "Chat & everyday use": "chat",
    "Coding": "coding",
    "Writing": "writing",
    "Summarize documents": "summarization",
}
PRIORITIES = {
    "Balanced": "balanced",
    "Faster answers": "speed",
    "Higher precision": "quality",
    "Use less memory": "memory",
}
CONTEXTS = {"Everyday conversations": 4096, "Short conversations": 2048, "Long documents": 8192}
DEVICES = {
    "NVIDIA GPU": "cuda",
    "Apple Silicon Mac": "metal",
    "AMD GPU": "rocm",
    "CPU / integrated graphics": "cpu",
}


def resolve_short_reply(text, previous, fresh):
    """A bare memory answer belongs to the one missing-memory question just asked."""
    if not previous or fresh.ram_gb is not None or fresh.vram_gb is not None:
        return fresh
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:gb|gib)?\s*", text, re.I)
    if not match or float(match[1]) <= 0:
        return fresh
    old = HardwareSpec.model_validate(previous)
    key = None
    if old.device_type in {"cuda", "rocm"} and old.vram_gb is None:
        key = "vram_gb"
    elif old.device_type is not None and old.ram_gb is None:
        key = "ram_gb"
    if key:
        setattr(fresh, key, float(match[1]))
        fresh.evidence[key] = "estimated: user-reported answer to the memory follow-up."
    return fresh


def first_question(spec):
    return spec.clarification_questions[0] if spec.clarification_questions else None


def format_options(spec, preference="Automatic"):
    if preference == "All formats":
        return None
    if preference != "Automatic":
        return {preference}
    # Desktop beginners can open GGUF in a GUI. MLX is Apple-only.
    return {"GGUF", "MLX"} if spec.device_type == "metal" else {"GGUF"}


def shortlist(recommendations, count=4):
    """Keep the top pick, then compare other models before repeating its quants."""
    if not recommendations:
        return []
    chosen = [recommendations[0]]
    models = {chosen[0].option["model_id"]}
    for rec in recommendations[1:]:
        if rec.option["model_id"] not in models:
            chosen.append(rec)
            models.add(rec.option["model_id"])
        if len(chosen) == count:
            return chosen
    for rec in recommendations[1:]:
        if all(rec.option["id"] != item.option["id"] for item in chosen):
            chosen.append(rec)
        if len(chosen) == count:
            break
    return chosen


def recovery_message(spec, result):
    if result["recommendations"]:
        return ""
    if spec.clarification_questions:
        return first_question(spec)
    if not result["catalog_status"]["options"]:
        return "The model catalog is unavailable. Refresh its metadata, then try again."
    if any("context" in item.get("reason", "").lower() for item in result["rejected"]):
        return "Try Short conversations. The requested context exceeds these models' limits."
    return (
        "Try Short conversations or a smaller model format. None of the cached options "
        "fits the memory you entered with room reserved for your other apps."
    )
