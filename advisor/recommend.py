"""Goal-aware transparent heuristic ranking; no unsupported superiority claim."""

import math
from dataclasses import dataclass

from advisor.memory import estimate_memory
from advisor.quality import quality_indicator
from advisor.speed import predict_speed
from advisor.types import Evidence


@dataclass
class Recommendation:
    option: dict
    memory: object
    speed: Evidence
    quality: Evidence
    utility: float
    explanation: str


def compatible(option, spec):
    return (
        option["format"] == "GGUF"
        or option["format"] == "MLX"
        and spec.device_type == "metal"
        or option["format"] in {"AWQ", "GPTQ"}
        and spec.device_type == "cuda"
    )


def utility(option, memory, speed, spec):
    # Unitless heuristic, not a measured model-quality score. Same rule for naive baseline.
    bits = min(option["bits_per_weight"], 8) / 8
    size = math.log1p(option["params_b"]) / math.log(9)
    tok_s = float(speed.value or 0)
    responsiveness = tok_s / (tok_s + 30)
    relevance = float(spec.goal.use_case in option["use_cases"])
    priority = spec.goal.priority or "balanced"
    if priority == "speed":
        score = 0.60 * responsiveness + 0.15 * size + 0.10 * bits + 0.15 * relevance
    elif priority == "memory":
        score = 0.55 / (1 + memory.total.value) + 0.15 * size + 0.15 * bits + 0.15 * relevance
    elif priority == "quality":
        score = 0.35 * size + 0.30 * bits + 0.15 * responsiveness + 0.20 * relevance
    else:
        score = 0.30 * size + 0.20 * bits + 0.30 * responsiveness + 0.20 * relevance
    if memory.fit == "partial offload":
        score -= 0.12
    return score


def recommend(spec, options, rows=(), limit=5, **speed_kwargs):
    context = spec.goal.context_length or 4096
    considered, rejected = [], []
    seen = set()
    # Deduplicate model/format/quant by repo downloads; downloads are not quality evidence.
    for option in sorted(options, key=lambda o: o.get("downloads", 0), reverse=True):
        if not compatible(option, spec):
            continue
        key = (option["model_id"], option["format"], option["quant"])
        if key in seen:
            continue
        seen.add(key)
        memory = estimate_memory(option, spec, context)
        if context > option["config"]["max_position_embeddings"]:
            rejected.append({"name": option["name"], "reason": "Requested context exceeds config."})
            continue
        if memory.fit == "won't fit" or (
            option["format"] in {"AWQ", "GPTQ", "MLX"} and memory.fit != "full GPU"
        ):
            rejected.append(
                {
                    "name": option["name"],
                    "quant": option["quant"],
                    "fit": "won't fit",
                    "memory": memory.total.to_dict(),
                    "reason": memory.detail,
                }
            )
            continue
        speed = predict_speed(option, spec, context, memory, rows, **speed_kwargs)
        quality = quality_indicator(option, spec, context, rows)
        score = utility(option, memory, speed, spec)
        use = (
            "suited to " + spec.goal.use_case
            if spec.goal.use_case in option["use_cases"]
            else "general instruction model"
        )
        explanation = (
            f"{memory.fit}; {use}; balances {spec.goal.priority or 'balanced'} with capacity."
        )
        considered.append(Recommendation(option, memory, speed, quality, score, explanation))
    considered.sort(key=lambda r: (-r.utility, r.memory.total.value, r.option["id"]))
    # The requested naive rule is an assumption, not a per-file download statistic.
    naive_pool = [r for r in considered if r.option["quant"] == "Q4_K_M"]
    naive = max(
        naive_pool, key=lambda r: (r.option["params_b"], r.option.get("downloads", 0)), default=None
    )
    raw_naive = max(
        (o for o in options if o["format"] == "GGUF" and o["quant"] == "Q4_K_M"),
        key=lambda o: (o["params_b"], o.get("downloads", 0)),
        default=None,
    )
    raw_memory = estimate_memory(raw_naive, spec, context) if raw_naive else None
    comparison = "No largest-model Q4_K_M baseline available."
    naive_unfit = raw_naive and (
        raw_memory.fit == "won't fit" or context > raw_naive["config"]["max_position_embeddings"]
    )
    if naive_unfit and considered:
        comparison = (
            f"The naive largest-model Q4_K_M choice ({raw_naive['name']}) "
            "fails our estimated memory/context policy; the top pick is feasible. "
            "This is a capacity comparison, not measured quality superiority. "
            "Q4_K_M popularity is assumed; Hub downloads are repository-level only."
        )
    if naive and considered and not naive_unfit:
        top = considered[0]
        verdict = "ties" if abs(top.utility - naive.utility) < 1e-9 else "improves on"
        comparison = (
            f"Top pick {verdict} the naive feasible largest-model Q4_K_M choice "
            f"({naive.option['name']}) under our estimated utility rule. "
            "This is not measured superiority; llmfit/real-task comparison is pending. "
            "Q4_K_M popularity is assumed; Hub downloads are repository-level only."
        )
    return {
        "recommendations": considered[: max(1, min(limit, 100))],
        "rejected": rejected,
        "comparison": comparison,
        "naive": naive,
        "context": context,
        "context_evidence": Evidence(
            context,
            "estimated",
            "User-requested context."
            if spec.goal.context_length
            else "Default context assumption; change the editable field.",
        ),
    }
