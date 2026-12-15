# Evidence Packet — IndexTTS-2.5 S2Mel DiT RoPE on Ascend 910B4 (`#12251`)

This orphan branch holds raw verification artifacts for the `vllm-project/vllm-omni` PR fixing `#12251` so reviewers can inspect audio outputs, raw timing records, and reproduction scripts without polluting the PR diff.

## Pinned Revisions & Environment

| Field | Value |
| --- | --- |
| Base commit (`origin/main`) | `bc9b635c6ea2b838a25d97603bac504d54c3bc4b` |
| Head commit (`perf/indextts2-s2mel-fused-rope`) | `3a28c69d64e22c9d75477f6457f9db877e7d5a52` |
| Hardware | `1x Ascend 910B4` (`29.49 GiB` HBM reported by `torch.npu.get_device_properties(0)`) |
| Software stack | `CANN 9.3.0.P253`, Python `3.12.13`, `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1`, `vllm 0.34.0` |
| Checkpoints | `IndexTeam/IndexTTS-2.5` (`s2mel.pth` 293 params + `EnhancedCodec` `codec.pth`) + `BigVGAN` (`nv-community/bigvgan_v2_22khz_80band_256x`) |
| Workload | Deterministic synthetic Stage-1 inputs (`seed=42`, `n_codes=180`, 3.0 s `ref_voice.wav`), `619` target mel frames + `258` ref mel frames (`T=877`), `25` Euler CFM steps, `CFG=0.7`, `s2mel_dit_bf16=True`, outputting `7.187 s` (`158,464` samples @ `22,050 Hz`) mono WAV per item |

## Artifacts & SHA-256 Checksums

| File | Description | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `stage1/v4_stage1_base_bc9b635.wav` | Base (`bc9b635c`) Stage-1 `B=1` 22.05 kHz WAV | 316,972 | `046e5609018c2c0fbf06d3e39807aecc019fd03bcd8cbea756054aec606388d8` |
| `stage1/v4_stage1_head_3a28c69.wav` | Head (`3a28c69d`) Stage-1 `B=1` 22.05 kHz WAV | 316,972 | `046e5609018c2c0fbf06d3e39807aecc019fd03bcd8cbea756054aec606388d8` |
| `stage1/v4_stage1_base_bc9b635_b8.wav` | Base (`bc9b635c`) Stage-1 `B=8` (item 0) 22.05 kHz WAV | 316,972 | `7f1b8ba20922b6a4b1287ee15b94c33365ca547f90ec92815b6aa12e803cb3ab` |
| `stage1/v4_stage1_head_3a28c69_b8.wav` | Head (`3a28c69d`) Stage-1 `B=8` (item 0) 22.05 kHz WAV | 316,972 | `7f1b8ba20922b6a4b1287ee15b94c33365ca547f90ec92815b6aa12e803cb3ab` |
| `stage1/v4_stage1_base.json` | Raw Base (`bc9b635c`) Stage-1 `B=1` & `B=8` timing + memory + SHA-256 record | 2,122 | `b79d3825166ec409140242089a6815f37851af692f077686afa32027983dac59` |
| `stage1/v4_stage1_head.json` | Raw Head (`3a28c69d`) Stage-1 `B=1` & `B=8` timing + memory + SHA-256 record | 2,115 | `8035dde5ee4a344ea0f8ea06ca278c4d13b2ffe9e3d59c0768032e40148d9690` |
| `scripts/real_stage1_bench_v3.py` | Stage-1 real checkpoint benchmark & WAV/JSON exporter | 9,601 | `cd23eea690b6fc3ca621a15e86b32ded9b8da98d31a496575c0b1b84176b9434` |
| `scripts/component_bench_v3.py` | 13-layer S2Mel DiT latency, op-count, and 26x RoPE microbenchmark | — | See git blob |
| `scripts/run_v4_final_910b.sh` | End-to-end runner (`mypy`, `pytest`, Base vs Head Stage-1 + component A/B + parity) | 7,716 | `58c9a9f80bd04a180a632affb4a5785be8e55c93391d084c529365b37c588fbc` |

## Parity Summary

- `B=1`: Base and Head 22.05 kHz WAV outputs are **byte-for-byte identical** (`exact_bytes=True`, `cosine_sim=1.000000`, `max_abs=0`, identical SHA-256 `046e5609...`).
- `B=8`: Base and Head 22.05 kHz WAV outputs are **byte-for-byte identical** (`exact_bytes=True`, `cosine_sim=1.000000`, `max_abs=0`, identical SHA-256 `7f1b8ba2...`).
- Component 13-layer S2Mel DiT (`bf16` and `fp32` across `B=2/16, T=480/1230`): all 6/6 configurations bit-for-bit identical (`exact=True, max_abs=0`).
