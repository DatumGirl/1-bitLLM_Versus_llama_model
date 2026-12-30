# SmolLM2 inference lab

How much speed do four-bit weights buy on a CPU, and which answers change? This project serves the same 135M-parameter instruction model in FP16 and Q4_0 with llama.cpp. A Python client measures the time a user waits for the first text, total request latency, and output throughput with one and four simultaneous clients.

## Reference run

On a shared AMD EPYC 9V74 Linux runner, Q4_0 reduced the model file by **71.4%**. Across both rounds, single-client output throughput rose from **11.82 to 18.62 tokens/s**. At four concurrent clients, aggregate output throughput was nearly equal. The smaller model returned the first text sooner at both load levels in the pooled sample.

| Metric | FP16 | Q4_0 |
|---|---:|---:|
| Model file | 258.34 MiB | 73.98 MiB |
| Output tokens/s, 1 client | 11.82 | 18.62 |
| Output tokens/s, 4 clients together | 36.21 | 36.46 |
| Median time to first text, 1 client | 142 ms | 89 ms |
| Median time to first text, 4 clients | 510 ms | 223 ms |
| Strict exact matches | 1/16 | 1/16 |
| Correct answer clearly stated, by review | 10/16 | 8/16 |

**What the averages hide.** The single-client throughput winner changed between rounds. CPU scheduling and differences between the FP16 and Q4_0 kernels can affect wall time. The benchmark measures their combined effect. More repetitions on a quiet machine would be needed to establish a repeatable speed advantage. Lower precision can also change which token the model selects. For example, FP16 copied the supplied ticket ID `INC-482`, while Q4_0 answered `123`. Both responses failed the strict formatting check. [Per-round measurements](results/benchmark.md#throughput-in-execution-order) · [Answer review and rubric](results/quality-review.md)

Open the [benchmark report](results/benchmark.md) for latency percentiles and all 16 paired answers. The [raw measurements](results/benchmark.json) include every timed request, the model hashes, runtime build, hardware, settings, and prompt-set hash.

## Run it on your machine

Use Python 3.11 or newer. The benchmark and its tests use the standard library. Download the llama.cpp archive for your system and keep its binaries and shared libraries together. The reference uses the CPU build of [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368).

On Linux x86-64, run these commands from this project directory.

```bash
mkdir -p .runtime
curl -fL --retry 3 -o .runtime/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-x64.tar.gz
echo '20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83  .runtime/llama.tar.gz' | sha256sum -c -
tar -xzf .runtime/llama.tar.gz -C .runtime
export LLAMA_BIN="$PWD/.runtime/llama-b13368"
```

On macOS, set `LLAMA_BIN` to the extracted directory containing `llama-server` and `llama-quantize`. On Windows, pass that directory directly to `--bin-dir`. You can also put the two executables on your PATH and omit `--bin-dir`.

```bash
python prepare_models.py --bin-dir "$LLAMA_BIN"
python bench.py --bin-dir "$LLAMA_BIN" --out runs/my-first-run
python report.py runs/my-first-run/benchmark.json
python -m unittest discover -s tests -v
```

The first command downloads about 271 MB, verifies the pinned FP16 checkpoint, and quantizes it locally. Both GGUF files together occupy about 333 MiB. Each benchmark gets a fresh output directory. For a quick check, use `--rounds 1 --requests 4 --tokens 8 --out runs/smoke`.

## How the comparison works

1. **Hold the model constant.** Both variants share the tokenizer, architecture, and original weights. The quantizer packs the 211 weight matrices as Q4_0. The 61 one-dimensional tensors retain FP32. Each group of 32 quantized weights also stores a scale, which helps explain the measured file sizes. [GGUF source checkpoint](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/b57b6475ae6f5f2b1b51c43a1190a64cab325ef4/SmolLM2-135M-Instruct-f16.gguf) · [Tensor format](https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes)
2. **Control the serving conditions.** Each pass launches a fresh loopback server with four CPU inference threads, four prompt-processing threads, four slots, 512 tokens per slot, and continuous batching. Each load level gets a warm-up. Model loading and warm-up finish before timing starts. Prefix caching is disabled, and the client rejects a timed response reporting reused prompt tokens.
3. **Time a fixed amount of work.** Each performance request generates exactly 24 tokens. Greedy decoding, identical prompts, and a fixed token count keep work comparable. The client records arrival of the first nonempty text and the final stream event. Each virtual client sends a new request when its previous one finishes.
4. **Reverse the order.** The default two rounds run FP16 then Q4_0, followed by Q4_0 then FP16. Round two also reverses the load levels. There are 32 measured requests per load level in each round, or 64 observations per precision and client count.
5. **Test answers separately.** Each variant answers the same 16 questions once using the model's chat template, natural stopping, and a 24-token cap. The exact-match check normalizes case, spacing, wrappers, and trailing sentence punctuation. Extra explanations fail a requested short-answer format. The saved outputs let you inspect factual correctness independently.

| Metric | Calculation |
|---|---|
| Aggregate output tokens/s | Total generated tokens across both rounds divided by the sum of the measured wall times for that condition |
| Per-request decode tokens/s | llama.cpp's generation rate for an individual request, summarized by its median |
| Time to first text | Client wall time from starting the HTTP request to receiving the first nonempty text fragment |
| P95 completion latency | Nearest-rank 95th percentile from starting the request to its final stream event |
| GGUF size | Model file length in bytes, converted to MiB. Runtime memory also includes the KV cache and compute buffers. |

## Try the service

Start a local server with the prepared 4-bit model. It serves concurrent requests and exposes Prometheus metrics.

```bash
"$LLAMA_BIN/llama-server" -m models/q4_0.gguf -ngl 0 -t 4 -tb 4 -np 4 -c 2048 \
  --cont-batching --metrics --host 127.0.0.1 --port 8080
```

In a second terminal, send a request or inspect the counters.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Which planet is called the Red Planet?"}],"temperature":0,"max_tokens":24}'
curl -sS http://127.0.0.1:8080/metrics
```

## Explore the trade-off

Change one variable and keep the prompt set fixed. For example, run `python bench.py --bin-dir "$LLAMA_BIN" --clients 1 2 4 8 --requests 32 --out runs/concurrency-sweep`. Compare aggregate throughput and P95 first-text latency as load increases. The driver sets the slot count to the largest client count in that experiment. Keep the client list identical when comparing runs across machines or thread counts.

For the background behind this exercise, read Philip Kiely's [Inference Engineering](https://www.baseten.co/inference-engineering/book/) and explore the vLLM team's [Fast & Efficient LLM Inference course](https://vllm.ai/blog/2026-06-03-deeplearning-ai-vllm-course).
