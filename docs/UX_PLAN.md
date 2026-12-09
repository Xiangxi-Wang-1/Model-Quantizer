# Simpler advisor experience

Kind: software, existing Gradio application for hobbyists choosing a local LLM.

Taste deal: white-link-blue palette, Geist type, sharp controls. A neutral work surface with
one blue primary action puts attention on the hardware description and recommendation.
The linked skill is https://www.tasteskill.dev/ (Leonxlnx/taste-skill).

Voice: plain technical guidance for a first-time local-model user; short labels, concrete next
steps and a source next to every figure. Existing Model Quantizer identity and team retained.

## Main task

1. Describe hardware, choose a one-click setup, or read hardware from the local computer.
2. Get one top recommendation with three alternatives, prioritizing different base models.
3. Ask one focused question when hardware is missing. A bare reply such as `16GB` answers the
   pending memory question without requiring the user to repeat the whole setup.
4. Open optional preferences or hardware details only when a correction is needed.
5. Open the model's real download link, follow runtime instructions, or save a sourced report.

Preference changes recalculate immediately after a setup exists. Typed goals take precedence
over the previous control value. Automatic format selection uses GGUF on desktops, adding MLX
on Apple Silicon; advanced users can choose AWQ/GPTQ or all compatible formats.

## App layout

Compact brand header and category introduction. Input panel at left, live result at right;
single column on tablets/phones. The first screen reaches the main action without preferences.
The top pick has memory, speed and file size, plus fit and quantization-quality provenance.
Sources expand with native keyboard-accessible details. Alternatives become cards on phones.

The benchmark tab is an evidence ledger with an explicit empty state. How it works retains
formulas and current validation status. The beginner advisor view does not expose benchmark
protocol IDs or bandwidth fields until Advanced options is opened.

## Design-tool adaptation

The skill dealt a triptych marketing hero and marquee moment. The user's request prioritizes an
easier working app, so full-screen marketing sections, a collage, shaders and automatic marquee
motion are omitted. Actual input and results are the product UI. No stock photos or mock results.
Typography, palette, equal edges, focus/hover feedback and responsive screenshot checks apply.
One brief result entrance respects reduced-motion settings. The original stack is preserved.

Local Geist and Geist Mono fonts are under the SIL Open Font License; source: Google Fonts'
`ofl/geist` and `ofl/geistmono`. Licenses and source links are bundled under static/fonts/.
The custom typography works offline. Gradio also ships its own local fallback fonts.

## Detection and data integrity

Use this PC is local-only and hidden on Spaces. The backend also refuses detection on a Space,
so a visitor never receives the server's hardware as their own. OS RAM and nvidia-smi VRAM are
reported as measured hardware values, distinct from measured model benchmarks. Unsupported
GPU detection remains unknown and prompts a correction; missing NVIDIA tools do not imply CPU-only.
Multiple detected GPUs are not pooled. Detection failures remain recoverable.

The benchmark CSV remains unchanged and header-only. No trained accuracy or measured speed is
invented. Baseline speed is an ideal bandwidth bound. Download reports retain evidence labels,
sources and runtime caveats. Reports are generated in the OS temp directory, outside Git.

Shareable setup URLs: `?setup=gaming`, `?setup=macbook`, `?setup=laptop`. Each starts a fresh
predefined demonstration, without inserting results into the benchmark database.
