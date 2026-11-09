GATE: FAIL 25 (round 1 of 3; cached by the Taste gate)

# UI/UX review

The requested Taste skill was applied to the existing Gradio app. The full landing-page gate did not pass; no pass is claimed. Three manual gate invocations were made. The third reused an earlier report because the skill fingerprints conventional frontend source directories, not this Python/static layout. The kit was not edited and no waivers were added.

## Independent verification

- 58 offline pytest tests passed; Ruff is clean.
- Live Gradio API verified gaming GPU, Mac and weak-laptop recommendations, corrections, report generation, bare memory replies, and preserving RAM during clarification.
- Use this PC was verified locally on the RTX 4060 Laptop GPU. Hosted detection is refused in the backend and its button is hidden on Spaces.
- Desktop screenshots at 1440 pixels and phone screenshots at 390 pixels were inspected. The main action is visible on the phone first screen; alternatives stack as cards.
- A fresh standalone Taste consistency run checked 1440 and 390 pixels plus its narrow 320-pixel sweep. This bypassed the gate cache; it did not alter the kit or the gate result.

Final standalone check results (before the last alignment/focus refinements):

- off-viewport: PASS
- spill: PASS
- collide: PASS
- tap-size: PASS
- contrast: PASS
- text-contrast: PASS
- font-load: PASS
- a11y-name: PASS
- field-label: PASS
- heading-order: PASS
- lang: PASS

## Remaining automated findings

The fresh standalone run reported 26 FAILs and 14 WARNs. These are not all waived or declared false. It flagged the following check families:

- centre-axis
- container-edges
- copy-actions
- focus-ring
- focus-visible
- hero-screen
- no-visual
- off-grid
- one-heading
- one-section
- row-lines
- stagger

The full-screen hero, single-heading/section, visual/moment and two-action rules target marketing pages. This app intentionally retains a live form, three presets, optional hardware detection and reset rather than adding marketing sections or mock data. Form fields and a dynamic result region also have different intrinsic heights.

The gate statically flags focus-outline removal in bundled Gradio CSS. Custom visible focus outlines are supplied. The fresh dynamic check additionally caught a clipped skip link and a fading button ring; the final CSS moves the focused skip link to a visible fixed position and disables transitions on focus. The HTML wrappers were also aligned by removing native padding. These last refinements have not received another full automated gate pass; a manual keyboard pass remains useful.

No images, invented reviews, benchmark figures or marketing statistics were added. No photo stand-ins, shader effects, contact forms, canonical domain, external deployment or name invention were needed.

## Design record

- Kind: existing software app, not a separate landing page.
- Deal: white-link-blue; Geist + Geist Mono; sharp controls. Neutral surfaces keep attention on the hardware and recommendation.
- Voice: plain technical guidance, short labels, sourced numbers and actionable next steps.
- Dealt marketing triptych and marquee moment omitted because the user asked for an easier working app.
- One brief result entrance; reduced-motion styles disable it. Native details provide keyboard/touch access to sources.
- All copy-lint WARNs from the broader gate remain in its local report; no full copy-lint PASS is claimed.
- Browser profiles, raw screenshots and reports stay local under .taste-skill; no changes to the skill kit.

## Runtime notes

Taste performance check: **0 FAIL, 8 WARN** across 1440 px and 390 px. Transfer was about
822 KiB per fresh load, with no broken requests, long tasks or blocking time in the local
CPU-browser runs. Warnings concern Gradio's request/JavaScript count and bundled font assets;
these are retained-stack limits, not a deployed-performance guarantee.

Geist and Geist Mono are bundled locally under their SIL Open Font Licenses. Only fonts were fetched during this redesign; model weights were not downloaded. Reports are temporary Markdown files with friendly filenames and evidence sources. The benchmark CSV remains header-only. No GitHub or Hugging Face push was performed for this redesign.
