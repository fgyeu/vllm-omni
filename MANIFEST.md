# Evidence Packet — `indexed_modulation.py` Tiled Kernel on Ascend 910B4

This orphan branch holds raw operator-level verification artifacts for enabling `_indexed_gate_rms_norm_scale_shift_npu_kernel` on `Ascend910B4` (follow-up to `#11857`) without polluting the PR diff.

## Pinned Revisions & Environment

| Field | Value |
| --- | --- |
| Base commit (`origin/main`) | `8575b0158a789d5f4274d8b087633fef764eb475` |
| Head commit (`perf/ascend910b4-indexed-modulation`) | `ba8b3656d783765a4f92bdd6f8adbc680bfa9831` |
| Hardware | `1x Ascend 910B4` (`29.49 GiB` HBM, `torch.npu.get_device_name(0) == "Ascend910B4"`) |
| Software stack | `CANN 9.3.0.P253`, Python `3.12.13`, `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1`, `vllm 0.34.0` |

## Artifacts

- `results/idxmod_base_8575b015.json`: Raw Base (`8575b015`, `gate_verified=False`) 18-shape SHA-256 output hashes + 7-round timings + peak NPU memory.
- `results/idxmod_head_ba8b3656.json`: Raw Head (`ba8b3656`, `gate_verified=True`) 18-shape SHA-256 output hashes + 7-round timings + peak NPU memory.
- `scripts/bench_idxmod_final_910b4.py`: Operator-level SHA-256 parity & 7-round benchmark script.
- `scripts/run_idxmod_final_910b4.sh`: Runner script (`mypy-3.10`, `pytest`, Base vs Head benchmark & SHA-256 check).

## Summary

- **Bitwise parity:** 18/18 shapes × table dtypes (`rows ∈ {1, 17, 777, 3000, 6144, 15120, 24576, 37760, 69888}`, `hidden_size = 5376`, `table_dtype ∈ {bfloat16, float32}`) produce identical raw-byte SHA-256 hashes for both `residual_out` and `modulated_out`.
- **Operator latency (`Ascend910B4`, median over 7 rounds):** `-22.8%` to `-31.6%` (`1.30x` to `1.46x`), identical peak NPU memory.
