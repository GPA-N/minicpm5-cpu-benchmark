# MiniCPM5-1B CPU inference benchmark

[Hugging Face benchmark mirror](https://huggingface.co/datasets/ewin-reg/minicpm5-cpu-benchmark)

This is an independent benchmark of **OpenBMB MiniCPM5-1B Q4_K_M** on a two-thread Google Colab CPU runtime (Intel(R) Xeon(R) CPU @ 2.20GHz). It does not contain model weights.

**Recommendation:** Keep stock ik_llama.cpp runtime repacking (`-rtr`) as the general default. Four-token n-gram drafting is useful for repetitive continuations, but showed no benefit on the everyday prompts here.

## Baselines: upstream llama.cpp and Transformers

| Engine | Weights and precision | Median decode (tok/s) | Median request time (s) | Peak process RSS (MiB) |
|---|---|---:|---:|---:|
| Transformers / PyTorch | FP32 (original checkpoint) | 2.92 | 17.79 | 6661 |
| Upstream llama.cpp | Q4_K_M GGUF | 11.59 | 5.21 | 1070 |
| ik_llama.cpp with runtime repacking | Q4_K_M GGUF | 15.57 | 4.47 | 768 |

This follow-up reruns the eight everyday prompts from the same chat-template token IDs on the same two-thread Colab CPU. Two requests per prompt per engine, greedy decoding, EOS enabled, up to 48 new tokens, and prompt caching disabled on the native servers. Transformers loads the original OpenBMB checkpoint cast to FP32 for this CPU, not Q4_K_M. Peak RSS includes each engine's runtime. Transformers is timed in process; the native API is timed over loopback. The earlier optimized-variant sweep below was separate.

The checkpoint is pinned to [this OpenBMB revision](https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af). Engine versions, tokenized inputs, and per-request results are in [baseline results](results/baselines.json). Reproduce with [the baseline script](scripts/benchmark_baselines.py) using the same binaries:

    python scripts/benchmark_baselines.py --llama /path/to/upstream/llama-server --ik /path/to/ik/llama-server --gguf /path/to/model.gguf --revision ac83f813ba7da263c51a9f3ec37c2072597e54af --prompts results/everyday-prompts.json --output baseline-output

## Everyday requests

Eight benchmark-written chat prompts covering email, planning, summarization, explanations, rewriting, and short code. Two fresh server launches per configuration, up to 48 generated tokens with EOS enabled, greedy decoding, 512-token context, two threads, CPU only, and prompt caching disabled. Time is measured by the local client. Per-prompt medians are summarized across the eight prompts; this is a small descriptive test, not a quality evaluation.

| Configuration | Median decode (tok/s) | Median request time (s) | Text matches stock | Requests with speculative proposals |
|---|---:|---:|---:|---:|
| Stock runtime repacking | 13.78 | 4.33 | 16/16 | N/A |
| Four-token n-gram drafts | 13.71 | 4.84 | 16/16 | 0/16 |
| Native QKV merge | 13.39 | 4.71 | 16/16 | N/A |

A request counts as a speculative proposal when the n-gram matcher proposes at least one token. Zero means no proposals were made; N/A means drafting was disabled.

One Indonesian prompt stopped after two tokens in both configurations, so that case is not evidence of Indonesian answer quality. Text matching is not token-ID parity or task correctness. Colab CPU timing varied across runs.

## Where drafting helped

On two first-seen structured continuations (JSONL and logs), four-token n-gram drafting measured **27.48 vs 13.30 tok/s** and matched stock's text on both. On six other first-seen prose, explanation, and code prompts, two completions differed. Repeating the exact same request can favor suffix drafting because its history is warm; those runs are provided separately. No separate draft model was used.

The original lookup-table hybrid used about **133 MiB more peak resident memory** than stock. Split accumulators tied stock decode speed. The RAM and startup tests used a separate 4K-context setup. No energy counters were available.

## Reproduce

- Engine: [ik_llama.cpp revision `7718388`](https://github.com/ikawrakow/ik_llama.cpp/tree/7718388), [AVX2 build](https://github.com/Thireus/ik_llama.cpp/releases/tag/main-b5849-7718388).
- Model: [OpenBMB MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B). Use the matching Q4_K_M GGUF. SHA-256 of the benchmark file: `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa`.
- Run `python scripts/benchmark_everyday.py --binary /path/to/llama-server --model /path/to/model.gguf`. The binary's shared libraries must be beside it.
- Drafting option: `--spec-type ngram-simple:n_max=4,n_min=1,ngram_size_n=4,ngram_size_m=4`. See the [upstream verifier documentation](https://github.com/ikawrakow/ik_llama.cpp/blob/7718388/docs/speculative.md#L20-L30).

`results/` contains the benchmark prompts and aggregate JSON results. Results from different workload suites or context sizes should not be combined as if they were one matched comparison.
