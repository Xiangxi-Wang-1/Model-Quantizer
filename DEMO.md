# Demo script

**The story:** "Here's a model running slowly on my laptop. Our app shrinks it to fit my hardware, and now it answers the same question faster."

## Before people arrive
1. Plug in the laptop. Close Brave and other heavy apps. You need at least **6.75 GiB of free RAM** to convert.
2. Double-click `start-local.cmd` and keep its window open. Skip this if http://127.0.0.1:4173 already loads.
3. Open http://127.0.0.1:4173 in one Edge tab.
4. Open LM Studio. In its runtime settings, check that the GGUF engine is **CPU llama.cpp**, not CUDA or Vulkan. From PowerShell, run `& "$env:USERPROFILE\.lmstudio\bin\lms.exe" runtime ls`: the tick should be next to a name without `nvidia` or `vulkan`.

## Live
**1. Show the slow model (LM Studio)**
- Load `qwen2.5-3b-instruct-original` with context length **4096**.
- Start a new chat, set temperature to **0**, and paste:
  > A train travels 60 miles in 1.5 hours. What is its average speed? Show your steps.
- Point at the tok/s under the answer. Rehearsal: **9.2**.

**2. Eject the model.** Don't skip this, or there won't be enough RAM to convert.

**3. Quantize it (Model Quantizer)**

| Field | Value |
|---|---|
| Source GGUF | Qwen2.5-3B-Instruct-f16.gguf |
| Target hardware name | Intel Core i9-13900H |
| Runtime backend | CPU |
| Usable RAM or VRAM | 7 |
| Context | 4096 |
| CPU threads | 6 |
| Priority | **Balanced** (Speed would pick the very lossy Q2_K) |

- Choose the file from the **Source GGUF** list. **Browse** would make another 6 GB copy.
- Click **Score conversion formats**. It suggests Q4_K_M. Speed and quality say "Unknown" because the trained speed model only covers CUDA GPUs, and there's no validated quality estimate for this type of conversion.
- Click **Convert provisional candidate**. It took **72 seconds** in rehearsal, so explain quantization while it runs.
- Skip **Convert and compare two formats** live unless you have time. It took 3 min 13 s in rehearsal.

**4. Add it to LM Studio:** double-click `add-to-lmstudio.cmd`. It adds the newest converted model. There's nothing to download because the file is already on this PC.

**5. Show the fast model (LM Studio)**
- Load the new `quantized-...` model (the name ends in today's date and time) with context **4096**.
- Start a new chat with temperature **0** and paste the same prompt. Rehearsal: **21.4 tok/s**.

## Rehearsal results (8 Dec 2026)
LM Studio, CPU only, context 4096, temperature 0, seed 42. One run per prompt on this laptop (i9-13900H, 16 GB RAM).

| | Original F16 | Quantized Q4_K_M |
|---|---|---|
| File size | 5.75 GiB | 1.80 GiB (69% smaller) |
| Capital of Australia | 9.1 tok/s | 20.9 tok/s |
| Train problem | 9.2 tok/s | 21.4 tok/s |
| Explain machine learning | 9.2 tok/s | 21.5 tok/s |

**About 2.3x faster.**

**Did the answers match?**
- Capital of Australia: identical ("The capital of Australia is Canberra.").
- Train problem: both correct (40 mph), slightly different wording.
- Explain machine learning: both reasonable, but different. The original used a toy-sorting example. The quantized one compared it to a toy that remembers, and was shorter (114 vs 188 tokens).

Say "same facts, much faster", not "identical answers".

**Live path timing (scripted, without your clicking):** score 0.3 s, convert 72 s, reopen LM Studio 5 s (not needed live), import 0.5 s, load 3 s, train answer 12 s (27 s on the original).

## App benchmark
**Convert and compare** took 3 min 13 s and selected **Q4_K_M** for the Balanced priority. CPU generation, context 2048, 6 threads, 3 runs per format. Quality is perplexity compared with the original on a short WikiText-2 sample (4 chunks); 100% would match the original.

| Format | Size | Median speed (range) | Perplexity ratio |
|---|---|---|---|
| **Q4_K_M (selected)** | 1.80 GiB | 19.3 tok/s (19.0–20.6) | 95.8% |
| Q5_K_S | 2.02 GiB | 17.1 tok/s (16.5–18.4) | 98.3% |

Q4_K_M is faster; Q5_K_S stays closer to the original. These speeds differ from the LM Studio numbers because the test settings differ.

## If something goes wrong
- **Conversion fails or is slow:** load `quantized-1208-1638` in LM Studio. It's the version the app made in rehearsal.
- **"Free system RAM is low":** eject the model in LM Studio, then close browsers.
- **App page won't load:** double-click `start-local.cmd` again.
- **New model not in LM Studio:** wait a few seconds, then restart LM Studio.
- **Original isn't slow:** LM Studio is using the GPU. Switch to the CPU engine.
- **LM Studio won't work at all:** show the results table above.

## Likely questions
- **Did you write the quantization algorithm?** No, llama.cpp does the conversion. Our app reads the model, checks what fits, recommends a format, runs the conversion and measures the result.
- **Is everything 4-bit?** No. Q4_K_M is a mix: mostly about 4 bits, with some sensitive weights kept at higher precision.
- **Does your predictor beat always choosing Q4_K_M?** Not in our held-out GPU speed tests. That's why the app can also measure on your own machine.
- **Why not use the GPU?** We're showing a laptop without one. Both versions ran on the same CPU, so the comparison is fair.

## After the demo
To use your GPU in LM Studio again, pick the CUDA engine in its runtime settings.
