"""Gradio presentation only; extraction/prediction/ranking live in advisor/."""

import html
import os

import gradio as gr
from dotenv import load_dotenv

from advisor import service
from advisor.paths import ROOT
from chat.specs import HardwareSpec

load_dotenv(ROOT / ".env")

CSS = """
.gradio-container { max-width: 1560px !important; }
.hero {padding: 28px 30px; background: #102c31; color: #f0faf6; border-radius: 16px;
 margin-bottom: 20px; border-bottom: 5px solid #71dab3;}
.hero h1 {color: #f0faf6; margin: 8px 0 !important; font-size: 32px;}
.hero p {color: #c5e2db; margin: 0;}
.eyebrow {font: 12px monospace; letter-spacing: 2px; color: #80e2be;}
.rec-wrap {overflow-x: auto; border: 1px solid #cbd9d3; border-radius: 12px;}
.rec-table {width: 100%; border-collapse: collapse; font-size: 13px; min-width: 850px;}
.rec-table th {text-align: left; background: #edf4ef; padding: 12px; color: #193d34;}
.rec-table td {padding: 13px 12px; vertical-align: top; border-top: 1px solid #dde6e0;}
.rec-table tr.top-pick {background: #effbf4;}
.badge {font: 10px monospace; border: 1px solid #bed2c8; padding: 2px 5px;
 border-radius: 5px; display: inline-block; margin-top: 4px; cursor: help;}
.metric {white-space: nowrap;}
.source-grid {display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0;}
.source-grid span {border: 1px solid #cadbd2; border-radius: 6px; padding: 6px; font-size: 12px;}
.small-note {font-size: 12px; color: #52665e; margin: 8px 0;}
"""


def esc(value):
    return html.escape(str(value), quote=True)


def metric(evidence, unit=""):
    value = evidence.value
    shown = f"{value:.2f} {unit}" if isinstance(value, (float, int)) else str(value or "unknown")
    method = f" ({evidence.method})" if evidence.method else ""
    return (
        f'<span class="metric" title="{esc(evidence.source)}">{esc(shown)}<br>'
        f'<span class="badge">{esc(evidence.label + method)}</span></span>'
    )


def recommendation_html(result):
    from advisor.types import Evidence

    rows = []
    for i, rec in enumerate(result["recommendations"]):
        option = rec.option
        size = Evidence(
            option["file_size_gb"],
            "external",
            option["source"]
            + "; exact Hub file bytes / 1e9; config/tokenizer files excluded; fetched "
            + option.get("fetched_at", "at catalog refresh"),
        )
        quant = f"{option['format']} | {option['quant']}"
        title = "TOP PICK" if i == 0 else "ALTERNATIVE"
        fit = f'<span title="{esc(rec.memory.detail)}">{esc(rec.memory.fit)} (estimated)</span>'
        link = (
            f'<a href="{esc(option["download_url"])}" target="_blank" '
            'rel="noopener noreferrer">Download</a>'
        )
        rows.append(
            f'<tr class="{"top-pick" if i == 0 else ""}"><td>'
            f"<small>{title}</small><br><strong>{esc(option['name'])}</strong><br>"
            f'{esc(quant)}<br><span class="badge" title="Hub model/file identity">'
            "external metadata</span></td>"
            f"<td>{metric(size, 'GB')}</td><td>{metric(rec.memory.total, 'GB')}</td>"
            f"<td>{fit}</td><td>{metric(rec.speed, 'tok/s')}</td>"
            f"<td>{metric(rec.quality)}</td><td>{esc(rec.explanation)}<br>{link}</td></tr>"
        )
    if not rows:
        return (
            "<p>No verified fits yet. Enter RAM/VRAM and device type, reduce context, "
            "or refresh the catalog if it is empty.</p>"
        )
    return (
        '<div class="rec-wrap"><table class="rec-table"><thead><tr>'
        "<th>Model + quantization</th><th>Files</th><th>Memory</th><th>Fit</th>"
        "<th>Decode speed</th><th>Quality indicator</th><th>Why / download</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def provenance_html(spec):
    cells = []
    for key in ("ram_gb", "vram_gb", "mem_bandwidth_gbs", "cpu_mem_bandwidth_gbs"):
        value = getattr(spec, key)
        if value is None:
            continue
        source = spec.evidence.get(key, "estimated: user-reported editable input; not measured.")
        label = "external" if source.startswith("external:") else "estimated"
        cells.append(f'<span title="{esc(source)}">{esc(key)}: {value:g} <b>{label}</b></span>')
    return '<div class="source-grid">' + "".join(cells) + "</div>"


def values(spec):
    return [
        spec.hardware_name or spec.chip or "",
        spec.chip or "",
        spec.device_type,
        spec.vram_gb,
        spec.ram_gb,
        spec.unified_memory or False,
        spec.mem_bandwidth_gbs,
        spec.cpu_mem_bandwidth_gbs,
        spec.goal.context_length or 4096,
        spec.goal.use_case or "chat",
        spec.goal.priority or "quality",
        spec.hardware_tier,
        spec.benchmark_protocol or "",
    ]


def summary(result):
    status = result["status"]["message"]
    return (
        f"**{status}**\n\n{result['comparison']}\n\n"
        "Hover over labels for sources. Baseline speed is an ideal bandwidth bound; "
        "actual decode can be slower. Fit is an estimate, not an allocation guarantee.\n\n"
        f"Catalog metadata refreshed: {result['catalog_status']['refreshed_at']} (external). "
        + " ".join(result["notices"])
    )


def respond(message, history, state):
    history = list(history or [])
    if not message.strip():
        raise gr.Error("Describe your hardware first.")
    try:
        spec, extraction, result = service.describe(message, state)
    except (ValueError, OSError) as error:
        raise gr.Error(f"Please check the inputs/data: {type(error).__name__}") from error
    questions = spec.clarification_questions
    picks = result["recommendations"]
    answer = (
        f"My current top pick is **{picks[0].option['name']} "
        f"{picks[0].option['quant']}**. See the estimates and sources on the right."
        if picks
        else "I need a little more hardware detail before I can confirm a fit."
    )
    if questions:
        answer += "\n\n" + "\n\n".join(questions)
    answer += f"\n\nParser: {extraction.parser}. {extraction.notice}"
    history += [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
    return [
        "",
        history,
        spec.model_dump(),
        f"Parser: **{extraction.parser}**. {extraction.notice}",
        recommendation_html(result),
        summary(result),
        provenance_html(spec),
        result["rejected"],
        *values(spec),
    ]


def correct(state, *fields):
    keys = [
        "hardware_name",
        "chip",
        "device_type",
        "vram_gb",
        "ram_gb",
        "unified_memory",
        "mem_bandwidth_gbs",
        "cpu_mem_bandwidth_gbs",
        "context",
        "use_case",
        "priority",
        "hardware_tier",
        "benchmark_protocol",
    ]
    try:
        spec = service.correct_specs(state, dict(zip(keys, fields)))
        result = service.advise(spec)
    except (ValueError, OSError) as error:
        raise gr.Error(
            "Check memory/bandwidth/context values; positive finite values required."
        ) from error
    return (
        spec.model_dump(),
        recommendation_html(result),
        summary(result),
        provenance_html(spec),
        result["rejected"],
    )


def benchmark_view(model="All", hardware="All", source="All"):
    frame, counts, rows = service.benchmark_data(model, hardware, source)
    text = " | ".join(f"**{k}: {v}**" for k, v in counts.items())
    text += " | CSV observation counts; estimated rows are never inserted into this database."
    return (
        frame,
        text,
        gr.update(choices=["All"] + sorted({r.model_name for r in rows}), value=model),
        gr.update(choices=["All"] + sorted({r.hardware_name for r in rows}), value=hardware),
    )


def status_view():
    status = service.how_it_works()
    return status["message"], status["validation"]


def build_app():
    with gr.Blocks(title="Model Quantizer") as demo:
        gr.HTML(
            '<div class="hero"><div class="eyebrow">CPE 595 | MIDTERM LAB</div>'
            "<h1>Model Quantizer</h1><p>Your hardware. A model that fits. "
            "Recommendations with evidence you can inspect.</p></div>"
        )
        state = gr.State({})
        with gr.Tab("Advisor"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.Markdown("### Tell us what you are running")
                    chat = gr.Chatbot(height=440, label="Quantization advisor")
                    message = gr.Textbox(
                        label="Hardware + goal",
                        lines=3,
                        placeholder="RTX 3060 12GB, 32GB RAM, want a coding model I can chat with",
                    )
                    send = gr.Button("Find my model", variant="primary")
                    parser = gr.Markdown("Offline-ready | no token required")
                    gr.Examples(
                        [
                            "RTX 3060 12GB, 32GB RAM, coding and chat, prioritize quality",
                            "M2 MacBook Air 16GB unified memory, chat and writing",
                            "CPU-only laptop, 8GB RAM, want fast chat, context 2048",
                        ],
                        message,
                    )
                    reset = gr.Button("Start a new conversation")
                with gr.Column(scale=7):
                    gr.Markdown(
                        "### Hardware & goals\nCorrect any field, then apply. "
                        "User-entered specs are unverified; lookup values are external."
                    )
                    with gr.Row():
                        hardware_name = gr.Textbox(label="Physical configuration name")
                        chip = gr.Textbox(label="Chip / GPU")
                        device = gr.Dropdown(["cuda", "metal", "rocm", "cpu"], label="Backend")
                    with gr.Row():
                        vram = gr.Number(label="VRAM GB", minimum=0)
                        ram = gr.Number(label="System / unified RAM GB", minimum=0)
                        unified = gr.Checkbox(label="Unified memory (Apple Silicon)")
                    with gr.Row():
                        bandwidth = gr.Number(label="GPU / unified / CPU bandwidth GB/s", minimum=0)
                        host_bw = gr.Number(label="Host RAM bandwidth GB/s (offload)", minimum=0)
                        context = gr.Number(
                            label="Context tokens (estimated request)",
                            value=4096,
                            precision=0,
                            minimum=1,
                        )
                    with gr.Row():
                        use = gr.Dropdown(
                            ["coding", "chat", "writing", "summarization"],
                            value="chat",
                            label="Use case",
                            allow_custom_value=True,
                        )
                        priority = gr.Dropdown(
                            ["quality", "speed", "memory"], value="quality", label="Priority"
                        )
                    with gr.Accordion("Exact benchmark matching", open=False):
                        gr.Markdown(
                            "Enter the physical config name above exactly as in the CSV. "
                            "The protocol identifies backend/version, offload and settings. "
                            "Copy catalog_id and advisor_protocol tags into benchmark notes; "
                            "see docs/ADVISOR.md. No match is inferred from a GPU name alone."
                        )
                        tier = gr.Textbox(label="Training hardware tier", value="user")
                        protocol = gr.Textbox(label="Benchmark protocol ID (optional)")
                    apply = gr.Button("Apply corrections & recommend")
                    provenance = gr.HTML()
                    gr.Markdown("### Recommended for you")
                    recommendations = gr.HTML(
                        "Describe your hardware to see a top pick and alternatives."
                    )
                    notes = gr.Markdown("Every performance value carries a source label.")
                    with gr.Accordion("Options excluded by fit / context", open=False):
                        rejected = gr.JSON(value=[])
            fields = [
                hardware_name,
                chip,
                device,
                vram,
                ram,
                unified,
                bandwidth,
                host_bw,
                context,
                use,
                priority,
                tier,
                protocol,
            ]
            outputs = [
                message,
                chat,
                state,
                parser,
                recommendations,
                notes,
                provenance,
                rejected,
                *fields,
            ]
            send.click(respond, [message, chat, state], outputs, api_name="advise")
            message.submit(respond, [message, chat, state], outputs, api_name="chat")
            apply.click(
                correct,
                [state, *fields],
                [state, recommendations, notes, provenance, rejected],
                api_name="correct",
            )
            reset.click(
                lambda: [
                    "",
                    [],
                    {},
                    "Offline-ready | no token required",
                    "Describe your hardware to see a top pick and alternatives.",
                    "Every performance value carries a source label.",
                    "",
                    [],
                    *values(HardwareSpec()),
                ],
                outputs=outputs,
            )
        with gr.Tab("Benchmark data"):
            gr.Markdown(
                "### Evidence ledger\nReal benchmark observations only. "
                "Refresh after adding rows to the CSV."
            )
            with gr.Row():
                model_filter = gr.Dropdown(["All"], value="All", label="Model")
                hardware_filter = gr.Dropdown(["All"], value="All", label="Hardware")
                source_filter = gr.Dropdown(
                    ["All", "measured", "external", "estimated"], value="All", label="Source"
                )
            counts = gr.Markdown()
            ledger = gr.Dataframe(interactive=False)
            refresh = gr.Button("Reload benchmark CSV")
            for trigger in [
                refresh.click,
                model_filter.change,
                hardware_filter.change,
                source_filter.change,
            ]:
                trigger(
                    benchmark_view,
                    [model_filter, hardware_filter, source_filter],
                    [ledger, counts, model_filter, hardware_filter],
                )
            demo.load(benchmark_view, outputs=[ledger, counts, model_filter, hardware_filter])
        with gr.Tab("How it works"):
            gr.Markdown("""### Describe -> Understand -> Predict -> Recommend
Describe hardware and goals. Understand them with HF Inference Providers or offline rules.
Predict memory/speed, filter compatible formats and capacity, then rank with your priority.

**File size | external:** actual Hub file bytes, cached with pinned revisions. No weights fetched.

**Memory | estimated:** weights + `2 * layers * KV heads * head dim * context * 2 bytes`
(FP16 K and V, batch one) + runtime overhead (`0.5 GB + 10% of weights`).
Reserve `20%` VRAM and `25%` system/unified RAM; Mac unified memory is counted once.

**Decode | estimated baseline:** bandwidth / (weight GB + KV read GB per token).
Partial offload uses `1 / (GPU fraction / GPU BW + host fraction / host BW)`.
Unknown host bandwidth uses an explicit `25 GB/s` estimated assumption. This ideal bound
ignores compute, dequantization, sampling and PCIe overhead. Unknown GPU bandwidth stays unknown.

**Decode | estimated learned:** existing gradient boosting, trained automatically once at least
`12` decode observations span `3` hardware groups. Activated only if hardware-held-out MAE beats
baseline and input model/quant/context is supported. An exact protocol-matched observation
supersedes estimates and retains its measured/external provenance.

**Quality | estimated ordinal:** near-lossless / good / noticeable loss / heavy loss based on
nominal bits per weight. This is not a retained-quality percentage. Exact measured PPL/KL can
replace the tier; compare only matched model/tokenizer/corpus protocols.

**Ranking | estimated heuristic:** weighted model-size proxy, nominal quant precision,
responsiveness and use-case match; partial offload is penalized. The top pick maximizes this
same rule versus the naive largest-model Q4_K_M choice. Ties and infeasible picks are reported.
No measured superiority claim; llmfit comparison and real task evaluations remain pending.

**Team:** Lenny Yanza | Robert Savely | Xiangxi Wang
""")
            status = gr.Markdown()
            validation = gr.JSON(label="Hardware-held-out validation error (estimated; MAE / MAPE)")
            gr.Button("Refresh predictor status").click(status_view, outputs=[status, validation])
            demo.load(status_view, outputs=[status, validation])
    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name=os.getenv(
            "GRADIO_SERVER_NAME", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"
        ),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        css=CSS,
        theme=gr.themes.Soft(primary_hue="emerald"),
    )
