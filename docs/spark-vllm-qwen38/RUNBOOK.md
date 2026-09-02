# RUNBOOK: Qwen3.8-27B-NVFP4 vLLM serving stack on the DGX Spark

Snapshot date: 2026-08-31. This directory backs up the serving stack that Phase 2
uses as the local driver endpoint, so it can be restarted or rebuilt from nothing.
Every file here was copied verbatim from the Spark (~/qwen3.8localtest) on
2026-08-31; container-spec-20260831.json is a fresh `docker inspect` dump of the
live container taken the same day.

## Current state (verified 2026-08-31, ~19:00 local)
- Container `qwen3.8-27b-nvfp4` running since 2026-08-27T18:39Z, restart policy
  `unless-stopped`, so it survives Spark reboots by itself.
- Endpoint: http://<spark-lan-ip>:8000/v1 (host network). Verified reachable from this
  Mac; /v1/models lists the served model.
- Served model name: `qwen38-27b-unsloth-nvfp4`.

## Identity (use these in the Phase 2 reproducibility disclosure)

| Item | Value |
|---|---|
| Host | <spark-host>, DGX Spark GB10 (sm_121, aarch64), driver 595.84, host torch 2.11.0+cu130 |
| Container | qwen3.8-27b-nvfp4, created 2026-08-27T18:39:29Z |
| Image | vllm/vllm-openai:nightly-aarch64 |
| Image digest (the pin) | sha256:677afd5bf3b4bb9881f91e107af7098f8410726b4c05b25cb4a815900b398204 |
| Image ID | sha256:c3f199e54a26d2d7a9a41115cd07ce9d90a6488c5a4e75b17129e1006ce533fd |
| vLLM inside container | 0.27.2rc1.dev77+gac7509e2b (build commit ac7509e2b1db40fec2f03dde1ed4e9dfdc2338c9) |
| Model | unsloth/Qwen3.8-27B-NVFP4 (Qwen3.8-27B, NVFP4 quant by unsloth) |
| Model revision | 9e3d73c76eddb75f795cc24ccfbc5affe41c66bd (snapshot 16b6615af3548b88e2d8e382457bc705b00479cf), ~22 GB |
| Serving config | max-model-len 262144, kv-cache capped at 20 GiB, max-num-seqs 4, thinking OFF by default |

## Layout on the Spark
- `~/qwen3.8localtest/` is the test rig. This directory is a backup of its key files.
  - `start-qwen38.sh` is the authoritative launcher (docker run, full flags).
  - `config.env` is from the benchmark-rig era; see the port note below.
  - `vendor/Qwen3.8-27B-DGX-Spark-RTX-6000/` is the vendored MiaAI-Lab recipe
    (MIT, fetched via scripts/fetch_vendor.sh). Its start/stop/download scripts are
    backed up here too.
  - Weights live at `vendor/.../.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4`
    and are bind-mounted into the container at /root/.cache/huggingface.
  - Triton cache lives at `vendor/.../.cache/triton`, bind-mounted at /root/.triton.
- A systemd unit `vllm-coder.service` exists on the Spark but is disabled and
  inactive, and it serves a DIFFERENT model (Qwen3-Coder-Next int4). It does not
  manage this endpoint. The live container was started by start-qwen38.sh.

## Restart (normal case)
```bash
ssh <user>@<spark-lan-ip>
docker start qwen3.8-27b-nvfp4        # only needed if it was stopped manually
docker logs -f qwen3.8-27b-nvfp4      # wait for "Application startup complete"
curl -s http://<spark-lan-ip>:8000/v1/models   # must list qwen38-27b-unsloth-nvfp4
```

## Rebuild from nothing
1. Docker on the Spark (the container needs `--privileged --gpus all --network host
   --ipc host`, as in start-qwen38.sh).
2. Pull the image. The tag is `nightly`, so pin the digest:
   `docker pull vllm/vllm-openai@sha256:677afd5bf3b4bb9881f91e107af7098f8410726b4c05b25cb4a815900b398204`
   then `docker tag` it back to `vllm/vllm-openai:nightly-aarch64`, because
   start-qwen38.sh references the tag. If the digest is no longer pullable, pull the
   tag fresh and record the new vLLM version string in the Phase 2 results file.
3. Weights, ~22 GB: needs HF_TOKEN (the vendor download.sh greps it from ~/.bashrc
   on the Spark). Either run `vendor/.../download.sh` on the Spark, or
   `huggingface-cli download unsloth/Qwen3.8-27B-NVFP4` with HF_HOME pointed at the
   vendor .cache/huggingface path above.
4. Copy `start-qwen38.sh` from this directory back to `~/qwen3.8localtest/` on the
   Spark and run it. It does `docker rm -f` then `docker run`. Startup takes
   minutes (weight load + cudagraph capture).
5. Verify as in the Restart section.

## Why the flags look the way they do (from start-qwen38.sh comments + tuning history)
- `--kv-cache-memory=21474836480` (20 GiB): on GB10, `--gpu-memory-utilization`
  does NOT bound the KV allocation; 0.65 sized 53.28 GiB of KV. Observed peak over
  21 h / 3,170 samples was ~12.4%, so 20 GiB (~574k tokens) is ~3x peak and hands
  ~33 GiB back to the box.
- `--default-chat-template-kwargs '{"enable_thinking": false}'`: thinking OFF by
  default, decision 2026-08-26, because adaptive thinking burned the 8192-token
  batch budget on long tasks and the Unsloth app has no off-switch. Clients that
  want thinking pass chat_template_kwargs explicitly.
- `--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'` and
  `--compilation-config '{"cudagraph_mode": "PIECEWISE"}'` were tuned in on
  2026-08-21 and kept.
- `--attention-backend triton_attn` + `CUTE_DSL_ARCH=sm_121a` come from the
  MiaAI-Lab vendor recipe: FP8 KV on sm_121 needs triton_attn.
- The two `start-qwen38.sh.bak-*` files preserve the launcher before each of those
  tuning steps.

## Port note
config.env (SERVER_URL) and qwen3.8localtest-README.md both say port 8888. That was
the vendor default on 2026-08-14. The live container listens on 8000 per
start-qwen38.sh, verified 2026-08-31. For this project, start-qwen38.sh and this
runbook are authoritative: port 8000.

## Phase 2 caveats (testbed-specific)
- The serving stack shares the GB10 with the compile/verify/profile benchmark runs.
  Phase 2 results must record whether the endpoint was up during any timing.
- On GB10 unified memory, nvidia-smi memory reads say "Not Supported". Use host RAM
  sampling if memory behavior matters.
- Drivers talk to http://<spark-lan-ip>:8000/v1 with model name
  `qwen38-27b-unsloth-nvfp4`. Thinking is off unless a request opts in.
- Reproducibility disclosure for Phase 2 results files: model repo + revision,
  quant (NVFP4), vLLM version string, image digest. All in the table above.

## Files in this directory
```
RUNBOOK.md                                    this file
start-qwen38.sh                               authoritative launcher (2026-08-27)
start-qwen38.sh.bak-pre-piecewise-20260821*   launcher before PIECEWISE cudagraphs
start-qwen38.sh.bak-pre-nothink-20260826      launcher before thinking-off default
config.env                                    benchmark-rig config (port 8888 era)
qwen3.8localtest-README.md                    the rig's own README (2026-08-14)
container-spec-20260831.json                  fresh docker inspect of live container
container-spec-backup-20260817.json           earlier spec backup kept on the Spark
scripts/fetch_vendor.sh                       re-clones the MiaAI-Lab vendor recipe
vendor/Qwen3.8-27B-DGX-Spark-RTX-6000/        vendored recipe: README, download.sh,
                                              start.sh, stop.sh
```
