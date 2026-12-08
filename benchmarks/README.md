# Benchmark data and validation

## Training

`speed.json` contains 613 measured single-GPU CUDA llama-bench generation results, covering 12 GPU models and 14 model names. Rows are from the [Local LLM Advisor public benchmark dataset](https://huggingface.co/datasets/LocalLLMAdvisor/local-llm-advisor-benchmarks), CC BY 4.0. The normalized records include measured throughput and source URLs and link to the hardware bandwidth references where available. The source table supports learned speed estimates for Q4_K_M, Q6_K, and Q8_0. Other formats can be measured locally.

`quality.json` contains 338 paired observations across 14 model identities in the Gemma, Llama, and Qwen families. Most are importance-matrix runs from [ThomasBaruzier's model cards](https://huggingface.co/ThomasBaruzier) and plain observations come from the [llama.cpp perplexity example](https://github.com/ggml-org/llama.cpp/tree/master/examples/perplexity). Each normalized row identifies its original source. The quality target is 100 multiplied by the ratio of reference perplexity to quantized perplexity, capped at 100 for fitting and held-out evaluation. Local measurements report the uncapped ratio. Perplexity and model accuracy are distinct metrics.

Run `node benchmarks/train.mjs` from the project root to retrain both ridge models and regenerate `predictors.json` and its validation results. Inputs include model size and quantization characteristics, with memory bandwidth, weight size, context depth, thread count, and Flash Attention for speed. Quality also uses the quantization recipe. Benchmark formats and corpus coverage vary across sources.

## Held-out validation

| Evaluation | Predictions | Error |
| --- | ---: | ---: |
| Throughput, leave one GPU model out | 604 of 613 | 39.2% MAPE |
| Throughput, leave one model family out | 452 of 613 | 49.9% MAPE |
| Perplexity ratio, leave one model family out | 286 of 338 | 5.05 percentage points MAE |

The throughput intervals use a factor of about 2.41 either side of the prediction, derived from the 90th percentile factor error across the two splits. Quality intervals for importance-matrix recipes use 15.66 percentage points of observed held-out error. These are empirical error summaries. For plain quality, the family split yielded zero comparable predictions, so the app displays unknown until locally measured. CPU and other non-CUDA backends also use local throughput measurement. CUDA estimates require memory bandwidth and coverage of the selected runtime settings.

Against fixed Q4_K_M, the speed-ranked choice was within 2% in 165 of 189 comparable groups on held-out GPUs, slower in 24, and faster in zero. Mean change was -0.72%. On held-out model families, the choice tied the baseline in all 115 comparable groups. A comparable group contains an observed Q4_K_M result and another observed format at the same hardware, model, and context depth, with predictions for both. These comparisons concern throughput. They support using prediction as a starting point for local tests.

## Verified local run

The workbench read a SmolLM2-135M-Instruct F16 GGUF, detected 16 available conversion formats in its llama.cpp build, and converted Q4_K_M and Q5_K_S. The Intel Core i7-1255U ran three 64-token generations per format at 512-token context depth with four CPU threads. Both formats used the same [WikiText-2 text](https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt) for four evaluation chunks. Reference perplexity was 14.1546.

| Format | Median generation | Perplexity | File size |
| --- | ---: | ---: | ---: |
| Q4_K_M | 95.89 tok/s | 14.8180 | 0.098 GiB |
| Q5_K_S | 95.60 tok/s | 14.6506 | 0.102 GiB |

The balanced criterion selected Q5_K_S. The three-run throughput ranges overlap, and the result applies to this model, corpus, host and run settings. See `verified-laptop-run.json` for raw reported metrics and run provenance. The local test was separate from training.
