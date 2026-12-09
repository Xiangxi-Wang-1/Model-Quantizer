"""Gradio interface. Hardware and recommendation helpers live in advisor/."""

import hashlib
import os
import re
import tempfile
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from advisor import service
from advisor.detect import detect_local
from advisor.experience import CONTEXTS, DEVICES, GOALS, PRESETS, PRIORITIES, first_question
from advisor.paths import ROOT
from advisor.views import (
    empty_result,
    hardware_summary,
    recommendation_html,
    report_markdown,
    setup_instructions,
)
from chat.fallback import followups
from chat.specs import HardwareSpec

load_dotenv(ROOT / ".env")
STATIC = ROOT / "static"
CSS = (
    (STATIC / "app.css")
    .read_text(encoding="utf-8")
    .replace("__FONT_URL__", "/gradio_api/file=" + (STATIC / "fonts/geist-latin.ttf").as_posix())
)
CSS = CSS.replace(
    "__MONO_FONT_URL__", "/gradio_api/file=" + (STATIC / "fonts/geist-mono-latin.ttf").as_posix()
)
HEAD = (
    """<meta name="page-type" content="software">
<meta name="site-kind" content="software">
<meta name="description" content="Choose a local AI model with memory fits and sourced estimates.">
<meta name="theme-color" content="#ffffff">"""
    + "<style>"
    + CSS
    + "</style>"
)
OUTPUT_COUNT = 21


def context_value(choice):
    if choice in CONTEXTS:
        return CONTEXTS[choice]
    match = re.fullmatch(r"\s*(\d+)\s*(?:tokens)?\s*", str(choice))
    if not match or int(match[1]) < 1:
        raise ValueError("Choose a conversation length, or enter a positive token count.")
    return int(match[1])


def choices(spec):
    def label(mapping, value, default):
        return next((key for key, item in mapping.items() if item == value), default)

    context = spec.goal.context_length or 4096
    return [
        label(GOALS, spec.goal.use_case, "Chat & everyday use"),
        label(PRIORITIES, spec.goal.priority, "Balanced"),
        label(CONTEXTS, context, f"{context} tokens"),
        label(DEVICES, spec.device_type, None),
        spec.vram_gb,
        spec.ram_gb,
        spec.chip or "",
        spec.mem_bandwidth_gbs,
        spec.cpu_mem_bandwidth_gbs,
        spec.hardware_name or "",
        spec.hardware_tier,
        spec.benchmark_protocol or "",
    ]


def preferences(spec, use, priority, context):
    spec.goal.use_case = GOALS.get(use, spec.goal.use_case or "chat")
    spec.goal.priority = PRIORITIES.get(priority, "balanced")
    spec.goal.context_length = context_value(context)
    spec.clarification_questions = [
        q for q in spec.clarification_questions if "Multiple GPUs" in q
    ] + followups(spec)
    return spec


def report_file(spec, result):
    text = report_markdown(spec, result)
    directory = (
        Path(tempfile.gettempdir())
        / "model-quantizer-reports"
        / hashlib.sha256(text.encode()).hexdigest()[:24]
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model-quantizer-report.md"
    path.write_text(text, encoding="utf-8")
    return str(path)


def view(spec, result, history, status):
    has_results = bool(result["recommendations"])
    needs_reply = bool(first_question(spec))
    return [
        "",
        gr.update(value=history, visible=needs_reply),
        spec.model_dump(),
        status,
        hardware_summary(spec),
        recommendation_html(spec, result),
        gr.update(value=setup_instructions(result), visible=has_results),
        gr.update(value=report_file(spec, result) if has_results else None, visible=has_results),
        *choices(spec),
        gr.update(visible=needs_reply),
    ]


def respond(message, history, state, use, priority, context, format_preference):
    if not message.strip():
        raise gr.Error("Describe your computer, choose a setup, or use this PC.")
    try:
        spec, extraction = service.understand(message, state)
        explicit = extraction.spec.goal
        selected = choices(spec)
        spec = preferences(
            spec,
            selected[0] if explicit.use_case else use,
            selected[1] if explicit.priority else priority,
            selected[2] if explicit.context_length else context,
        )
        result = service.advise(spec, format_preference)
    except (ValueError, OSError) as error:
        raise gr.Error(
            "Check the hardware details and try again. Leave unknown values blank."
        ) from error
    question = first_question(spec)
    if question:
        answer = question
        if result["recommendations"]:
            answer = "You can already compare the options on the right. " + question
    elif result["recommendations"]:
        answer = (
            "Your shortlist is ready. Change what matters most to compare speed, "
            "precision, and memory use. Open Run your model for the next steps."
        )
    else:
        answer = result["recovery"]
    history = list(history or [])[-8:] + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    status = (
        "Offline parser · works without a token"
        if "offline" in extraction.parser
        else extraction.parser
    )
    if extraction.notice.startswith("Inference unavailable"):
        status += " · API unavailable, using offline rules"
    return view(spec, result, history, status)


def recalculate(state, use, priority, context, format_preference, history):
    if not state:
        return [gr.skip()] * OUTPUT_COUNT
    try:
        spec = preferences(HardwareSpec.model_validate(state), use, priority, context)
        result = service.advise(spec, format_preference)
    except (ValueError, OSError) as error:
        raise gr.Error("Choose a conversation length or enter a positive token count.") from error
    return view(spec, result, list(history or []), "Updated for your preferences")


def correct(
    state,
    use,
    priority,
    context,
    device,
    vram,
    ram,
    chip,
    bandwidth,
    host_bw,
    hardware_name,
    tier,
    protocol,
    format_preference,
    history,
):
    try:
        tokens = context_value(context)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    backend = DEVICES.get(device)
    fields = {
        "hardware_name": hardware_name,
        "chip": chip,
        "device_type": backend,
        "vram_gb": None if backend == "metal" else 0 if backend == "cpu" else vram,
        "ram_gb": ram,
        "unified_memory": backend == "metal",
        "mem_bandwidth_gbs": bandwidth,
        "cpu_mem_bandwidth_gbs": host_bw,
        "context": tokens,
        "use_case": GOALS.get(use, "chat"),
        "priority": PRIORITIES.get(priority, "balanced"),
        "hardware_tier": tier,
        "benchmark_protocol": protocol,
    }
    try:
        spec = service.correct_specs(state, fields)
        result = service.advise(spec, format_preference)
    except (ValueError, OSError) as error:
        raise gr.Error(
            "RAM and bandwidth must be positive. Clear a field if you do not know it."
        ) from error
    return view(spec, result, list(history or []), "Updated from your hardware details")


def detect(use, priority, context, format_preference):
    detected = detect_local()
    spec = preferences(detected.spec, use, priority, context)
    result = service.advise(spec, format_preference)
    question = first_question(spec)
    answer = detected.message + ("\n\n" + question if question else " Your shortlist is ready.")
    return view(
        spec,
        result,
        [{"role": "assistant", "content": answer}],
        "Local hardware detection · OS-reported values",
    )


def reset_view():
    return [
        "",
        gr.update(value=[], visible=False),
        {},
        "Ready · no token required",
        hardware_summary(HardwareSpec()),
        empty_result(),
        gr.update(value="", visible=False),
        gr.update(value=None, visible=False),
        *choices(HardwareSpec()),
        gr.update(visible=False),
    ]


def benchmark_view(model="All", hardware="All", source="All"):
    frame, counts, rows = service.benchmark_data(model, hardware, source)
    text = " · ".join(f"**{key}: {value}**" for key, value in counts.items())
    if not rows:
        text += (
            "\n\nNo benchmark runs yet. Advisor recommendations use external file metadata "
            "and labeled estimates."
        )
    return (
        frame,
        text,
        gr.update(choices=["All"] + sorted({r.model_name for r in rows}), value=model),
        gr.update(choices=["All"] + sorted({r.hardware_name for r in rows}), value=hardware),
    )


def status_view():
    result = service.how_it_works()
    return result["message"], result["validation"]


def load_preset(request: gr.Request):
    key = request.query_params.get("setup") if request else None
    name = {"gaming": "Gaming PC", "macbook": "MacBook", "laptop": "Basic laptop"}.get(key)
    if not name:
        return [gr.skip()] * OUTPUT_COUNT
    return respond(
        PRESETS[name],
        [],
        {},
        "Chat & everyday use",
        "Balanced",
        "Everyday conversations",
        "Automatic",
    )


def build_app():
    gr.set_static_paths(paths=[STATIC])
    with gr.Blocks(title="Model Quantizer · Find a model for your computer") as demo:
        gr.HTML(
            '<a class="skip-link" href="#workspace">Skip to advisor</a>'
            '<header class="app-header"><div class="wordmark">'
            '<span class="brand-mark" aria-hidden="true">mq</span>Model Quantizer</div>'
            '<span class="header-meta">CPE 595 · AI quantization advisor</span></header>'
            '<div class="app-intro"><h1>Local AI, matched to your computer.</h1>'
            "<p>Describe your setup. Get a model that fits, with speed estimates "
            "and the tradeoffs explained.</p></div>",
            padding=False,
        )
        state = gr.State({})
        with gr.Tab("Advisor"):
            with gr.Row(elem_id="workspace", elem_classes=["app-frame"]):
                with gr.Column(scale=4, min_width=300, elem_id="input-panel"):
                    gr.Markdown(
                        "## Your setup\nA GPU name or a Mac model is a good start.",
                        elem_id="input-title",
                    )
                    message = gr.Textbox(
                        label="Describe your hardware or answer a question",
                        lines=3,
                        placeholder="RTX 3060 12GB, 32GB RAM. I want a coding model for chat.",
                    )
                    with gr.Row(elem_id="preset-row"):
                        preset_buttons = [gr.Button(label, size="sm") for label in PRESETS]
                    send = gr.Button("Find my model", variant="primary", elem_id="find-model")
                    parser = gr.Markdown("Ready - no token required", elem_id="parser-status")
                    with gr.Row(elem_id="detect-row"):
                        detect_button = gr.Button(
                            "Use this PC", visible=not bool(os.getenv("SPACE_ID"))
                        )
                        reset = gr.Button("Start over", size="sm")
                    chat = gr.Chatbot(label="Follow-up", height=180, visible=False)
                    follow_hint = gr.Markdown(
                        "Answer in the description box above, then press Enter.", visible=False
                    )
                    hardware = gr.HTML(hardware_summary(HardwareSpec()), padding=False)
                    with gr.Accordion("Preferences - balanced by default", open=False):
                        use = gr.Dropdown(
                            list(GOALS),
                            value="Chat & everyday use",
                            label="What will you use it for?",
                        )
                        priority = gr.Radio(
                            list(PRIORITIES),
                            value="Balanced",
                            label="What matters most?",
                            elem_id="priority-controls",
                        )
                        context = gr.Dropdown(
                            list(CONTEXTS),
                            value="Everyday conversations",
                            label="Conversation length",
                            allow_custom_value=True,
                            info="Context is estimated; short conversations use less memory.",
                        )
                    with gr.Accordion("Hardware details · optional", open=False):
                        device = gr.Dropdown(list(DEVICES), label="Computer type")
                        with gr.Row():
                            vram = gr.Number(
                                label="GPU memory (GB)",
                                minimum=0,
                                info="Leave blank for a Mac or CPU-only computer.",
                            )
                            ram = gr.Number(label="System / unified memory (GB)", minimum=0)
                        chip = gr.Textbox(label="GPU or Apple chip", placeholder="RTX 3060 or M2")
                        update_hardware = gr.Button("Update hardware")
                        gr.Markdown(
                            "**Find these values:** On Windows, open Task Manager → Performance. "
                            "Check Memory and your GPU's dedicated memory. On a Mac, open "
                            "Apple menu → About This Mac."
                        )
                    with gr.Accordion("Advanced options", open=False):
                        format_preference = gr.Dropdown(
                            ["Automatic", "GGUF", "MLX", "AWQ", "GPTQ", "All formats"],
                            value="Automatic",
                            label="Model format",
                            info="Automatic uses GGUF; Macs can also use MLX.",
                        )
                        bandwidth = gr.Number(
                            label="GPU / unified / CPU bandwidth (GB/s)", minimum=0
                        )
                        host_bw = gr.Number(
                            label="Host RAM bandwidth for offload (GB/s)", minimum=0
                        )
                        hardware_name = gr.Textbox(label="Physical benchmark configuration name")
                        tier = gr.Textbox(label="Benchmark hardware tier", value="user")
                        protocol = gr.Textbox(label="Exact benchmark protocol ID")
                        update_advanced = gr.Button("Update estimates")
                        gr.Markdown(
                            "Exact observations require matching configuration, model revision "
                            "and protocol tags in the CSV. These fields are optional."
                        )
                with gr.Column(scale=7, min_width=300, elem_id="result-panel"):
                    results = gr.HTML(empty_result(), padding=False)
                    steps = gr.Markdown(visible=False, elem_id="run-instructions")
                    report = gr.DownloadButton("Save recommendation", visible=False)
            fields = [
                use,
                priority,
                context,
                device,
                vram,
                ram,
                chip,
                bandwidth,
                host_bw,
                hardware_name,
                tier,
                protocol,
            ]
            outputs = [
                message,
                chat,
                state,
                parser,
                hardware,
                results,
                steps,
                report,
                *fields,
                follow_hint,
            ]
            assert len(outputs) == OUTPUT_COUNT
            demo.load(load_preset, outputs=outputs, api_name=False)
            send_inputs = [message, chat, state, use, priority, context, format_preference]
            send.click(respond, send_inputs, outputs, api_name="advise")
            message.submit(respond, send_inputs, outputs, api_name="chat")
            for label, button in zip(PRESETS, preset_buttons):

                def preset_action(name=label):
                    return respond(
                        PRESETS[name],
                        [],
                        {},
                        "Chat & everyday use",
                        "Balanced",
                        "Everyday conversations",
                        "Automatic",
                    )

                button.click(preset_action, outputs=outputs, api_name=False)
            detect_button.click(
                detect, [use, priority, context, format_preference], outputs, api_name=False
            )
            for control in [use, priority, context, format_preference]:
                control.input(
                    recalculate,
                    [state, use, priority, context, format_preference, chat],
                    outputs,
                    trigger_mode="always_last",
                    api_name=False,
                )
            correction_inputs = [state, *fields, format_preference, chat]
            update_hardware.click(correct, correction_inputs, outputs, api_name="correct")
            update_advanced.click(correct, correction_inputs, outputs, api_name=False)
            reset.click(reset_view, outputs=outputs, api_name=False)
        with gr.Tab("Benchmark data"):
            gr.Markdown(
                "## Benchmark evidence\nFilter the team's actual runs. "
                "Predictions are never added as observations."
            )
            with gr.Row():
                model_filter = gr.Dropdown(["All"], value="All", label="Model")
                hardware_filter = gr.Dropdown(["All"], value="All", label="Hardware")
                source_filter = gr.Dropdown(
                    ["All", "measured", "external", "estimated"], value="All", label="Source"
                )
            counts = gr.Markdown()
            ledger = gr.Dataframe(interactive=False)
            refresh = gr.Button("Reload benchmark data")
            for trigger in [
                refresh.click,
                model_filter.input,
                hardware_filter.input,
                source_filter.input,
            ]:
                trigger(
                    benchmark_view,
                    [model_filter, hardware_filter, source_filter],
                    [ledger, counts, model_filter, hardware_filter],
                    api_name=False,
                )
            demo.load(benchmark_view, outputs=[ledger, counts, model_filter, hardware_filter])
        with gr.Tab("How it works"):
            gr.Markdown("""## From your hardware to a shortlist
**Describe → Understand → Predict → Recommend**

Describe your computer. We extract the details, check memory, then rank compatible models
for your goal. Offline parsing works without an API token.

### What the labels mean
**Measured:** a matching benchmark observation, or OS-reported local hardware.
**External:** cited manufacturer specifications or real Hugging Face file metadata.
**Estimated:** a formula, heuristic or prediction. User-reported specs are unverified.
Hover over a label, or open Sources & assumptions below the top recommendation.

### Memory and speed
Memory = model files + KV cache + runtime overhead.
FP16 KV = `2 × layers × KV heads × head dimension × context × 2 bytes`.
Runtime overhead is estimated as `0.5 GB + 10% of weights`; capacity reserves are
`20%` of GPU memory and `25%` of system/unified memory. Mac memory is counted once.

Baseline decode is an ideal bandwidth bound: bandwidth ÷ bytes read per token.
GPU and host read times are added for offload. Unknown host bandwidth uses a labeled
`25 GB/s` assumption. Actual speed can be lower because compute and runtime overhead matter.

### Quality and ranking
Quantization quality is an estimated ordinal tier, not an invented retained-quality percentage.
Exact PPL/KL observations replace the tier when available. Balanced, speed, precision and memory
preferences use different ranking weights. Alternatives prioritize different base models.
The largest-model Q4_K_M comparison is a heuristic comparison; measured superiority is unproven.

### Predictor status
The app rereads new CSV rows and retrains after `12` decode rows across `3` hardware groups.
Learned estimates activate only if held-out MAE beats baseline and the query is supported.
""")
            status = gr.Markdown()
            validation = gr.JSON(label="Validation errors · estimated (MAE / MAPE)")
            gr.Button("Refresh predictor status").click(status_view, outputs=[status, validation])
            demo.load(status_view, outputs=[status, validation])
        gr.HTML(
            '<footer class="app-footer"><span>Model Quantizer · CPE 595</span>'
            "<span>Lenny Yanza · Robert Savely · Xiangxi Wang</span></footer>",
            padding=False,
        )
    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name=os.getenv(
            "GRADIO_SERVER_NAME", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"
        ),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        footer_links=[],
        head=HEAD,
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
        ).set(
            body_background_fill="#f7f8fa",
            body_background_fill_dark="#f7f8fa",
            body_text_color="#111111",
            body_text_color_dark="#111111",
            background_fill_primary_dark="white",
            background_fill_secondary_dark="#f4f4f4",
            color_accent_soft_dark="#edf2ff",
            panel_background_fill_dark="white",
            code_background_fill_dark="#eef1f6",
            block_background_fill="white",
            block_background_fill_dark="white",
            block_border_color="#dfe2e8",
            block_border_color_dark="#dfe2e8",
            block_label_text_color_dark="#515864",
            block_title_text_color_dark="#111111",
            body_text_color_subdued_dark="#61666f",
            button_secondary_text_color_dark="#263247",
            button_secondary_background_fill_dark="white",
            input_background_fill="white",
            input_background_fill_dark="white",
            input_border_color="#ccd2dc",
            input_border_color_dark="#ccd2dc",
            button_primary_background_fill="#1a4be0",
            button_primary_text_color="white",
        ),
    )
