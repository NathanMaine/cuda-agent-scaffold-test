# Qwen 3.8 on DGX Spark — local test rig

Goal: serve **Qwen3.8-27B** on a single NVIDIA DGX Spark (GB10, 128 GB unified
memory) and measure how well it actually runs: throughput, latency, memory,
and KV-cache behavior.

## The stack

| Layer | Choice | Why |
|---|---|---|
| Weights | [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) (22.6 GB) | NVFP4 is native to Blackwell; FP8 KV cache scheme is calibrated into the checkpoint |
| Server | vLLM (Docker: `vllm/vllm-openai:nightly-aarch64`) via the vendored [MiaAI-Lab recipe](https://github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-RTX-6000) (MIT) | Already debugged on real Spark hardware: `triton_attn` for FP8 KV on SM121, `CUTE_DSL_ARCH=sm_121a`, `--gpu-memory-utilization 0.84`, MTP speculative decoding, YaRN 1M context |
| Bench harness | `scripts/bench_throughput.py` + memory sampler (this repo) | The vendor repo measures memory/KV capacity only — no tokens/sec. That gap is the point of this repo |

Vendor repo audited 2026-08-14: 4 shell scripts, no suspicious commands,
MIT-licensed. Their measured numbers on 1× Spark: 2,295,133 KV tokens with FP8
KV, ~2.3× concurrency at 1M context. They do **not** publish decode speed —
that's what we measure.

## Layout

```
config.env                    # host, model name, benchmark matrix (edit me)
scripts/
  fetch_vendor.sh             # clone MiaAI-Lab recipe into vendor/
  push_to_spark.sh            # rsync this repo to dgx-spark
  spark_preflight.sh          # READ-ONLY checks on the Spark (docker/hf/disk/token)
  spark_start.sh              # download weights + start vLLM (on Spark)
  spark_stop.sh               # stop vLLM (on Spark)
  bench_throughput.py         # stdlib-only OpenAI streaming client (TTFT, tok/s)
  sample_memory.sh            # background RAM/GPU-memory sampler -> CSV
  run_benchmark.sh            # orchestrator (on Spark): sampler + sweep + results
  pull_results.sh             # rsync results/ back to this Mac
tests/
  stub_server.py              # tiny fake OpenAI server to validate the client
results/                      # gitignored; created on the Spark
vendor/                       # gitignored; MiaAI-Lab recipe (fetch_vendor.sh)
```

## Quickstart

From this Mac (SSH alias `dgx-spark` is expected in `~/.ssh/config`):

```bash
./scripts/fetch_vendor.sh                       # 1. vendor the serving recipe
./scripts/push_to_spark.sh                      # 2. ship everything to the Spark
ssh dgx-spark '~/qwen3.8localtest/scripts/spark_preflight.sh'   # 3. read-only checks
ssh dgx-spark '~/qwen3.8localtest/scripts/spark_start.sh'       # 4. ~23 GB download, then serve
ssh dgx-spark '~/qwen3.8localtest/scripts/run_benchmark.sh'     # 5. benchmark sweep
./scripts/pull_results.sh                       # 6. results/ back here
```

Manual smoke test once the server is up:

```bash
curl http://<spark-lan-ip>:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen38-27b-unsloth-nvfp4",
       "messages": [{"role": "user", "content": "Explain YaRN in two sentences."}],
       "chat_template_kwargs": {"thinking": false}}'
```

## What the benchmark measures

For each (prompt_tokens × max_tokens) cell in `config.env`, repeated
`REPEATS` times with `temperature=0`:

- **TTFT** (time to first content token)
- **decode tok/s** (completion tokens ÷ generation window)
- **end-to-end tok/s**, and approximate prefill tok/s
- exact `prompt_tokens` / `completion_tokens` from the server's `usage` report
- `kv_cache_usage_perc` sampled from vLLM `/metrics` around each cell
- system RAM every 5 s (`sample_memory.sh`; on GB10 unified memory,
  `nvidia-smi` memory reads N/A, so the RAM columns are the real signal)

Benchmark requests disable thinking mode (`chat_template_kwargs.thinking=false`)
so throughput numbers reflect raw decode, not reasoning-token generation.
Pass `--thinking` to `bench_throughput.py` to measure thinking mode instead.

Results land in `results/<timestamp>/{summary.csv,runs.jsonl,memory.csv,run_info.txt}`.

## Caveats and risks

- **Nightly image, unpinned.** The vendor recipe uses `vllm/vllm-openai:nightly-aarch64`;
  their numbers were taken on `v0.27.2rc1.dev77`. A fresh pull may behave
  differently. `run_info.txt` records what was running; pin the image digest if
  you need reproducibility.
- **`--privileged` containers.** The vendor `start.sh` runs Docker privileged
  (common in Spark recipes for device access). It's your box, but know it's there.
- **Static YaRN may slightly degrade short-context quality** (per the Qwen model
  card, echoed in the vendor README). Fine for throughput measurement; keep it in
  mind if you later run quality evals through this server.
- **HF_TOKEN required** in `~/.bashrc` on the Spark (the vendor download script
  greps it there). Preflight checks for it.
- **~23 GB download** on first run; `download.sh` retries/resumes.
- These scripts are syntax-checked and the bench client is validated against
  `tests/stub_server.py`, but the full path has not yet run against the live
  Spark server — first run is the integration test.

## Follow-up experiments

1. A/B MTP speculative decoding on/off (edit `--speculative-config` in
   `vendor/.../start.sh`) — vendor notes "faster decode, somewhat lower peak
   throughput" without numbers.
2. 262K-context probe: bump `PROMPT_TOKENS` in `config.env` and watch KV usage
   + memory (hybrid DeltaNet architecture should keep KV small: only 16 of 64
   layers carry a KV cache).
3. llama.cpp GGUF comparison (Q4_K_M ≈ 16 GB) as the lightweight alternative.

## Credits

Serving recipe: [MiaAI-Lab/Qwen3.8-27B-DGX-Spark-RTX-6000](https://github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-RTX-6000), MIT license.
Model: Qwen3.8-27B (Apache-2.0), NVFP4 quant by unsloth.
