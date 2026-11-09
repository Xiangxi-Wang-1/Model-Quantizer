"""Offline extraction of explicit text plus cited reference-hardware facts."""

import re

from advisor.hardware_db import enrich, lookup_hardware
from chat.specs import HardwareSpec, UserGoal

MEMORY = r"(\d+(?:\.\d+)?)\s*(?:gb|gib)\b(?!\s*/\s*s)"


def followups(spec):
    questions = []
    if spec.device_type is None:
        if (spec.hardware_name or "").startswith("Mac (chip unknown)"):
            questions.append("Does your Mac have an Apple M-series chip or an Intel processor?")
        else:
            questions.append("Do you have an NVIDIA/AMD GPU, an Apple Silicon Mac, or CPU only?")
    if spec.device_type in ("cuda", "rocm") and spec.vram_gb is None:
        questions.append(
            "How much dedicated GPU VRAM is installed, and is this a desktop or laptop?"
        )
    if spec.ram_gb is None:
        questions.append("How much system RAM (or unified memory on a Mac) do you have?")
    if spec.device_type == "metal" and spec.unified_memory is None:
        questions.append("Is this an Apple Silicon Mac with unified memory?")
    if not spec.goal.use_case:
        questions.append("Will you use it for coding, chat, writing, or summarization?")
    return questions


def parse_fallback(text):
    if not text.strip():
        raise ValueError("Description cannot be empty")
    entry = lookup_hardware(text)
    spec = HardwareSpec(
        chip=entry["name"] if entry else None,
        device_type=entry.get("device_type") if entry else None,
        unified_memory=entry.get("unified_memory") if entry else None,
    )
    lower = text.lower()
    if re.search(r"cpu[ -]?only|no (?:dedicated )?gpu|integrated (?:graphics|gpu)", lower) or (
        re.fullmatch(r"\s*cpu\s*", lower)
    ):
        spec.device_type, spec.vram_gb = "cpu", 0
    elif re.search(r"\bcuda\b|\brtx\b|\bgtx\b|nvidia", lower):
        spec.device_type = "cuda"
    elif re.search(r"\brocm\b|\bradeon\b|\brx\s*\d{4}|\bamd\s+gpu\b", lower):
        spec.device_type = "rocm"
    elif re.search(r"\bm[1-4]\b|apple silicon", lower):
        spec.device_type, spec.unified_memory = "metal", True
    elif re.search(r"\bmac(?:book)?\b", lower) and spec.device_type is None:
        spec.hardware_name = "Mac (chip unknown)"
    multi_gpu = bool(
        re.search(r"two gpus|dual gpu|\d+\s*[x\u00d7]\s*(?:rtx|gpu)|each.*vram", lower)
    )
    for match in re.finditer(MEMORY, lower):
        amount = float(match[1])
        before = lower[max(0, match.start() - 25) : match.start()]
        after = lower[match.end() : match.end() + 24]
        # A label on the next quantity must not label this one ("8GB and 16GB RAM").
        after = re.split(r"[,;]|\band\b|\d+(?:\.\d+)?\s*(?:gb|gib)\b", after, maxsplit=1)[0]
        if amount <= 0:
            continue
        if re.search(r"vram|gpu memory", after[:15]) or re.search(r"vram[: =]*$", before):
            if not multi_gpu:
                spec.vram_gb = amount
        elif re.search(r"ram|unified|system memory", after[:18]) or re.search(
            r"(?:ram|unified memory)[: =]*$", before
        ):
            spec.ram_gb = amount
        elif spec.unified_memory:
            spec.ram_gb = amount
        elif spec.device_type in ("cuda", "rocm") and not multi_gpu:
            spec.vram_gb = amount
        elif spec.device_type == "cpu":
            spec.ram_gb = amount
    bandwidth = re.search(r"(\d+(?:\.\d+)?)\s*gb\s*/\s*s", lower)
    if bandwidth and float(bandwidth[1]) > 0:
        spec.mem_bandwidth_gbs = float(bandwidth[1])
    context = re.search(
        r"(?:context(?: length)?[: =]*(?:of )?|)(\d+)\s*(k)?\s*(?:token|context)", lower
    ) or re.search(r"context(?: length)?[: =]+(\d+)\s*(k)?", lower)
    goal = UserGoal()
    if context:
        number = int(context[1]) * (1024 if context[2] else 1)
        if number > 0:
            goal.context_length = number
    goal.use_case = next(
        (
            name
            for name, pattern in [
                ("coding", r"cod(?:e|ing)|programming"),
                ("summarization", r"summari"),
                ("writing", r"writ|creative"),
                ("chat", r"chat|assistant"),
            ]
            if re.search(pattern, lower)
        ),
        None,
    )
    goal.priority = next(
        (
            name
            for name, pattern in [
                ("balanced", r"\bbalanced?\b"),
                ("speed", r"prioriti[sz]e speed|fast|quick|speed"),
                ("quality", r"prioriti[sz]e quality|best quality|quality first"),
                ("memory", r"prioriti[sz]e memory|low memory|smallest"),
            ]
            if re.search(pattern, lower)
        ),
        None,
    )
    spec.goal = goal
    spec.evidence = {
        key: "estimated: user-reported text, not independently measured."
        for key in ("vram_gb", "ram_gb", "mem_bandwidth_gbs")
        if getattr(spec, key) is not None
    }
    spec = enrich(spec, text)
    if multi_gpu:
        spec.vram_gb = None
        spec.clarification_questions.append(
            "Multiple GPUs detected. This demo supports one GPU; enter one device's VRAM."
        )
    spec.clarification_questions += followups(spec)
    return spec
