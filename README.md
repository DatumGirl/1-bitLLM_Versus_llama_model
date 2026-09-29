# 1-bit LLM vs. Llama: a metrics experiment

Measures and explains how a **1-bit (ternary, 1.58-bit) LLM**, [BitNet b1.58 2B-4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), compares with a standard **bf16 Llama**, [Llama 3.2 3B](https://huggingface.co/unsloth/Llama-3.2-3B), on six metrics:

| # | Metric | What it tells you |
|---|---|---|
| 1 | Model size: theoretical / on disk / in memory / bf16-equivalent | What 1.58-bit weights save, and where (embeddings stay bf16) |
| 2 | Weight distribution | Proof the layers are ternary, and how sparse (share of zeros) |
| 3 | Perplexity & bits-per-byte (WikiText-2) | The raw language-modelling cost of 1-bit weights |
| 4 | Zero-shot accuracy (HellaSwag, ARC-Easy) ± std. error | Whether that cost shows up on real tasks |
| 5 | Time-to-first-token, decode tok/s, weight bytes per token | Speed as measured, plus the bandwidth-bound ceiling |
| 6 | Quality vs. size | Efficiency: bits-per-byte per GB of checkpoint |

Both models use the same Llama-3 tokenizer, so their perplexities are directly comparable.

## Layout

```
config/experiment.toml     all tunable values (models, datasets, sample sizes, bit widths)
config/smoke.toml          same experiment with tiny samples - runs in a few minutes
run_experiment.py          entry point: measures everything, writes results/results.json
llm_compare/
  config.py                typed config loading + validation
  eval_data.py             dataset download (HF Hub) and parsing
  measurement.py           torch-facing raw measurements (NLL, choice log-probs, timings, sizes)
  metrics.py               pure metric math (perplexity, bpb, accuracy, std. error, ...)
  plots.py                 matplotlib figures used by the notebook
notebooks/bitnet_vs_llama_metrics.ipynb   the explained results
tests/                     unit tests for metrics, config and data parsing
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest                                          # unit tests, no network or models
python run_experiment.py --config config/smoke.toml      # quick end-to-end check
python run_experiment.py --config config/experiment.toml # full run (~20-30 min on Apple silicon)
```

Then open `notebooks/bitnet_vs_llama_metrics.ipynb`. It walks through the experiment in 10 steps (config → data → load models → size → weights → perplexity → tasks → speed → save → summary), explaining each metric next to the code that measures it. By default it replays the saved `results/results.json` and finishes in seconds. Set `RUN_MEASUREMENTS = True` in Step 0 to re-measure live.

Notes:
- `unsloth/Llama-3.2-3B` is an ungated mirror of `meta-llama/Llama-3.2-3B`. If you have Meta access and an `HF_TOKEN`, you can point `hf_id` at the official repo instead.
- `accelerate` is required: `transformers` refuses to load BitNet's packed weights without it.
- `device = "auto"` picks CUDA, then Apple MPS, then CPU.

## The caveat that matters

`transformers` has no ternary kernels. It **unpacks BitNet's 2-bit weights to bf16** at load time. Quality metrics (perplexity, accuracy) are therefore exact, but **speed and memory are measured under bf16 emulation**. To see the real 1-bit efficiency gains, run BitNet with [`bitnet.cpp`](https://github.com/microsoft/BitNet). The notebook also reports the runtime-independent quantity: weight bytes read per decoded token.
