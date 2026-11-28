# Serving environment

Recorded by `scripts/run_load_sweep.sh` on 2026-11-28T03:11:51Z.

- Repo commit: 1c9a806c0e0399a8bf2d101e7cc578aeafb592e4
- Model: `mistralai/Mistral-7B-v0.1` @ `27d67f1b5f57dc0953326b2601d68371d40ea8da`
- vllm: 0.34.0
- torch: 2.14.0+cu130
- Python: Python 3.11.18
- Server args: --dtype float16 --max-model-len 4096
- Client: vllm bench serve, --request-rate inf, --max-concurrency {1 4 16 64}, --num-prompts 128, output 128 tokens (--ignore-eos), 4 warmups, 3 repeats

```
name, driver_version, memory.total [MiB]
NVIDIA A100-SXM4-40GB, 620.70.06, 40960 MiB
```
