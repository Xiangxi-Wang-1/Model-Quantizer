"""Ordinal quantization heuristic; no invented quality-retained percentage."""

from advisor.speed import exact_rows
from advisor.types import Evidence


def quality_indicator(option, spec, context, rows=()):
    exact = sorted(exact_rows(option, spec, context, rows), key=lambda r: r.timestamp, reverse=True)
    for row in exact:
        values = []
        if row.perplexity is not None:
            values.append(f"PPL {row.perplexity:.3f}")
        if row.kl_divergence_vs_fp16 is not None:
            values.append(f"KL {row.kl_divergence_vs_fp16:.4f}")
        if values:
            return Evidence(
                " / ".join(values),
                row.source,
                f"run {row.run_id}; compare only matched corpus/tokenizer. {row.notes}",
            )
    bits = option["bits_per_weight"]
    tier = (
        "near-lossless"
        if bits >= 7
        else "good"
        if bits >= 4
        else "noticeable loss"
        if bits >= 3
        else "heavy loss"
    )
    return Evidence(
        tier,
        "estimated",
        "Ordinal heuristic from nominal quant bits; not a measured "
        "quality score or a comparison of different base models. Mixed tensors vary.",
    )
