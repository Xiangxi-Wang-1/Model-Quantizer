"""Accessible HTML presentation shared by the Gradio UI and offline tests."""

from html import escape

from advisor.experience import first_question
from advisor.types import Evidence


def esc(value):
    return escape(str(value), quote=True)


def evidence(value, unit="", decimals=1):
    shown = (
        f"{value.value:.{decimals}f} {unit}"
        if isinstance(value.value, (float, int))
        else (str(value.value) if value.value is not None else "Not available")
    )
    method = f" · {value.method}" if value.method else ""
    return (
        f'<span class="evidence" title="{esc(value.source)}">'
        f'<span class="metric-value">{esc(shown)}</span>'
        f'<span class="source-label">{esc(value.label + method)}</span></span>'
    )


def file_evidence(option):
    return Evidence(
        option["file_size_gb"],
        "external",
        option["source"]
        + "; actual Hub file bytes / 1e9. Fetched "
        + option.get("fetched_at", "at refresh"),
    )


def fit_text(rec, spec):
    return {
        "full GPU": "Runs on Apple Silicon" if spec.device_type == "metal" else "Fits your GPU",
        "partial offload": "Uses GPU + system RAM",
        "CPU only": "Runs on your CPU",
        "won't fit": "Needs more memory",
    }[rec.memory.fit]


def hardware_summary(spec):
    if not spec.device_type and not spec.ram_gb:
        return '<div class="hardware-summary muted">Your hardware details will appear here.</div>'
    names = {
        "cpu": "CPU / integrated graphics",
        "cuda": "NVIDIA GPU",
        "rocm": "AMD GPU",
        "metal": "Apple Silicon",
    }
    parts = [f"<strong>{esc(spec.chip or names.get(spec.device_type, 'Your computer'))}</strong>"]
    for key, label in [
        ("vram_gb", "GPU memory"),
        ("ram_gb", "unified memory" if spec.unified_memory else "system RAM"),
    ]:
        value = getattr(spec, key)
        if value is None or (key == "vram_gb" and spec.device_type in {"cpu", "metal"}):
            continue
        source = spec.evidence.get(key, "estimated: user-reported hardware; unverified.")
        provenance = source.split(":", 1)[0]
        if provenance not in {"measured", "external", "estimated"}:
            provenance = "estimated"
        shown = f"{value:g}" if float(value).is_integer() else f"{value:.1f}"
        parts.append(
            f'<span title="{esc(source)}">{shown} GB {label} <small>({provenance})</small></span>'
        )
    if spec.device_type in {"cuda", "rocm"} and spec.ram_gb is None:
        parts.append('<span class="muted">System RAM not confirmed</span>')
    return '<div class="hardware-summary">' + "".join(parts) + "</div>"


def empty_result(message=None):
    title = "A model that fits your computer"
    body = message or "Describe your hardware or try a setup. Your shortlist will appear here."
    return (
        f'<div class="empty-result"><span class="empty-mark" aria-hidden="true">mq</span>'
        f'<h2>{title}</h2><p>{esc(body)}</p><div class="empty-checks">'
        "<span>Memory fit</span><span>Speed estimate</span><span>Quality tradeoffs</span>"
        "</div></div>"
    )


def recommendation_html(spec, result):
    recs = result["recommendations"]
    if not recs:
        return empty_result(result.get("recovery") or first_question(spec))
    top = recs[0]
    option = top.option
    fit = fit_text(top, spec)
    name = esc(option["name"])
    quant = esc(f"{option['format']} · {option['quant']}")
    purpose = (
        "coding and conversation" if "coding" in option["use_cases"] else "everyday conversation"
    )
    reason = (
        f"A model for {purpose}, selected for your memory and "
        f"{spec.goal.priority or 'balanced'} preference."
    )
    context = result["context_evidence"]
    caveat = ('<p class="metric-caveat">Baseline speed is an upper bound; '
              'actual generation can be slower.</p>') if top.speed.method == "baseline" else ""
    top_html = (
        '<article class="recommendation" aria-label="Top recommendation">'
        '<div class="result-heading"><span class="result-kicker" '
        'title="Highest estimated ranking utility">'
        "Recommended for you · estimated</span>"
        f'<span class="fit-status" title="{esc(top.memory.detail)}">'
        f"{esc(fit)} · estimated</span></div>"
        f'<h2>{name}</h2><div class="model-meta" title="Model and file identity from Hugging Face">'
        f'{quant} <span class="source-label">external metadata</span></div>'
        f'<p class="result-reason">{esc(reason)}</p><div class="result-metrics">'
        '<div><span class="metric-name">Memory needed</span>'
        f"{evidence(top.memory.total, 'GB')}</div>"
        f'<div><span class="metric-name">Decode speed</span>{evidence(top.speed, "tok/s")}</div>'
        '<div><span class="metric-name">Model files</span>'
        f"{evidence(file_evidence(option), 'GB', 2)}</div>"
        f'</div>{caveat}<div class="quality-row"><span>Quantization quality</span>'
        f"{evidence(top.quality)}</div>"
        f'<a class="download-link" href="{esc(option["download_url"])}" target="_blank" '
        'rel="noopener noreferrer">Download model <span aria-hidden="true">↗</span></a>'
        '<details class="source-details"><summary>Sources & assumptions</summary><ul>'
        f'<li><strong>Files — external:</strong> <a href="{esc(option["source"])}" '
        'target="_blank" rel="noopener noreferrer">Pinned Hugging Face repository</a>.</li>'
        f"<li><strong>Memory — estimated:</strong> {esc(top.memory.total.source)}</li>"
        f"<li><strong>Speed — {esc(top.speed.label)}:</strong> {esc(top.speed.source)}</li>"
        f"<li><strong>Quality — {esc(top.quality.label)}:</strong> {esc(top.quality.source)}</li>"
        f"<li><strong>Context — estimated:</strong> {int(context.value)} tokens. "
        f"{esc(context.source)}</li>"
        f"<li>{esc(result['comparison'])}</li></ul></details></article>"
    )
    alternatives = []
    for rec in recs[1:]:
        item = rec.option
        if rec.memory.total.value < top.memory.total.value:
            tradeoff = "Lower estimated memory use."
        elif item["bits_per_weight"] > option["bits_per_weight"]:
            tradeoff = "Higher nominal precision, larger files."
        else:
            tradeoff = "Another model for comparison."
        alternatives.append(
            '<tr><td data-label="Model"><strong>' + esc(item["name"]) + "</strong>"
            '<span class="alt-quant" title="External Hub metadata">'
            + esc(f"{item['format']} · {item['quant']}")
            + " · external</span>"
            '<span class="alt-fit" title="'
            + esc(rec.memory.detail)
            + '">'
            + esc(fit_text(rec, spec))
            + " · estimated</span>"
            f'<span class="alt-fit" title="Estimated comparison">{tradeoff}</span></td>'
            f'<td data-label="Memory">{evidence(rec.memory.total, "GB")}</td>'
            f'<td data-label="Speed">{evidence(rec.speed, "tok/s")}</td>'
            f'<td data-label="Quality">{evidence(rec.quality)}</td>'
            f'<td data-label="Files">{evidence(file_evidence(item), "GB", 2)}'
            f'<a class="table-download" href="{esc(item["download_url"])}" target="_blank" '
            'rel="noopener noreferrer">Download model</a></td></tr>'
        )
    comparison = (
        (
            '<div class="alternatives"><h3>Other options that fit</h3><p>'
            'Compare a different model or a smaller file.</p><table class="comparison-table">'
            '<thead><tr><th scope="col">Model</th><th scope="col">Memory</th>'
            '<th scope="col">Speed</th><th scope="col">Quality</th>'
            '<th scope="col">Files</th></tr></thead><tbody>'
            + "".join(alternatives)
            + "</tbody></table></div>"
        )
        if alternatives
        else ""
    )
    return top_html + comparison


def setup_instructions(result):
    if not result["recommendations"]:
        return ""
    rec = result["recommendations"][0]
    option = rec.option
    repo = option["repo_id"]
    if option["format"] == "GGUF":
        return (
            "### Run your model\n\n"
            "1. Open [LM Studio](https://lmstudio.ai/) on your computer.\n"
            f"2. In **Discover**, search for `{repo}`.\n"
            f"3. Choose **{option['quant']}**, download it, then load it in a chat.\n\n"
            f"Use a context of **{result['context']} tokens (estimated request)** to match "
            "this advice. Speed and memory can vary by runtime and settings.\n\n"
            "[LM Studio download guide](https://lmstudio.ai/docs/app/basics/download-model)"
        )
    return (
        f"### Run your model\n\nThis is an **{option['format']}** option. Use the runtime "
        f"instructions in the [model card](https://huggingface.co/{repo}). "
        "Choose Automatic under Advanced options for an easier GGUF setup."
    )


def report_markdown(spec, result):
    lines = [
        "# Model Quantizer recommendation",
        "",
        "## Hardware",
        "",
        f"- Chip: {spec.chip or spec.hardware_name or 'not supplied'}",
        f"- Backend: {spec.device_type or 'not supplied'}",
    ]
    for key in ["ram_gb", "vram_gb", "mem_bandwidth_gbs"]:
        if getattr(spec, key) is not None:
            lines.append(
                f"- {key}: {getattr(spec, key):g}; "
                + spec.evidence.get(key, "estimated: user-reported, unverified")
            )
    lines += ["", f"Context: {result['context']} tokens (estimated request).", ""]
    for i, rec in enumerate(result["recommendations"]):
        lines += [
            f"## {'Top pick' if i == 0 else 'Alternative'}: {rec.option['name']}",
            f"{rec.option['format']} {rec.option['quant']} (external metadata)",
            "",
        ]
        for title, value, unit in [
            ("File size", file_evidence(rec.option), "GB"),
            ("Memory", rec.memory.total, "GB"),
            ("Decode", rec.speed, "tok/s"),
            ("Quant quality", rec.quality, ""),
        ]:
            lines += [
                f"- {title}: {value.value} {unit} ({value.label}; {value.method or 'evidence'})",
                f"  Source: {value.source}",
            ]
        lines += [
            f"- Fit: {rec.memory.fit} (estimated). {rec.memory.detail}",
            f"- Download: {rec.option['download_url']}",
            "",
        ]
    lines += [result["comparison"], "", "These estimates are not hardware benchmark guarantees."]
    return "\n".join(lines)
