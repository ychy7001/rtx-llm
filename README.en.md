# RTX-LLM

[中文](README.md) · Apache-2.0 for repository code. Weights and upstream images have their own terms.

This repository tracks reproducible NVIDIA consumer GPU inference baselines, patches and acceptance checks. It does not manage production hosts, application prompts, gateway policies or credentials. It is independent of NVIDIA, Qwen and vLLM.

## Qwen4 on RTX 3090 24 GiB

The [0.1.0-rc0 build](docs/rc0.md) uses the [source replay](docs/engine-replay.md) and [SM86 patches](reports/qwen4-sm86-map.md). It is a research candidate, not a qualified release.

See the [SM86 research review](reports/qwen4-sm86-drift.md) and [isolated experiment protocol](experimental/drift/README.md). The diagnostic hooks are not part of the default build.

The [registry](deploy/variants/qwen4.json) records HyperQwen Qwen4-35B-A3B as a **baseline**, not a qualified release. There is currently no default. Both profiles share the same pinned image, model and vision assembly.

| Profile | Context limit | Sequences | Shared KV bytes |
|---|---:|---:|---:|
| rtx3090-long | 180224 | 8 | 2140000000 |
| rtx3090-concurrent | 32768 | 16 | 1600000000 |

Slots are not simultaneous full-length contexts. On Linux with Python 3.10+:

```sh
python3 -B tools/check_delivery.py
python3 -B tools/check_delivery.py --plan qwen4-hq-5db33c8 rtx3090-long
python3 -B -m unittest discover -s tests
python3 -B scripts/test_engine_compare.py
```

Add `--local-image` to inspect an existing Podman image; `--require-default` intentionally fails until qualification. Verify staged artifacts with `python3 -B tools/verify_model.py STAGING --vision ASSEMBLED`. See the [delivery guide](docs/delivery.md) for the layout, assembly recipe, and acceptance requirements.

[Agent evaluation](docs/agent.md) consumes an external synthetic request, never executes tools, and defaults to offline validation. [Experimental results](reports/qwen4-boundaries.md) are not release evidence. [Qwen3.8 records](docs/qwen38-history.md) cover historical 3090 tuning and 4090 DP4 experiments; their destructive deployment scripts are not current setup instructions.
