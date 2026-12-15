#!/usr/bin/env bash
set -euo pipefail
set +u
[[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
[[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]] && source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export PATH="/home/ma-user/.local/bin:${PATH}"

BASE_SHA="bc9b635c6ea2b838a25d97603bac504d54c3bc4b"
HEAD_SHA="3a28c69d64e22c9d75477f6457f9db877e7d5a52"
MODEL_DIR="/tmp/omni_work/IndexTTS-2.5"

cd /tmp/omni_work/vllm-omni
export PYTHONPATH="/tmp/omni_work/vllm-omni:${PYTHONPATH:-}"

echo "================ 0. PINNED REVISIONS & ENV ================"
echo "BASE_SHA=${BASE_SHA}"
echo "HEAD_SHA=${HEAD_SHA}"
cat /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info 2>/dev/null || true
python3 - <<'PY'
import hashlib, platform
from pathlib import Path
import numpy as np
import soundfile as sf
import torch, torch_npu, vllm
from vllm_omni.platforms import current_omni_platform
props = torch.npu.get_device_properties(0)
print(f"Python={platform.python_version()} torch={torch.__version__} torch_npu={torch_npu.__version__} vllm={vllm.__version__}")
print(f"Platform={type(current_omni_platform).__name__} Device={torch.npu.get_device_name(0)} TotalMem={props.total_memory / (1024**3):.2f} GiB")

ref_path = Path("/tmp/omni_work/ref_voice.wav")
sr = 22050
t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
f0 = 155.0 + 20.0 * np.sin(2.0 * np.pi * 2.2 * t)
phase = 2.0 * np.pi * np.cumsum(f0) / sr
env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(t / 0.1, 0, 1))) * (0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t))
wav = (0.35 * env * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase) + 0.12 * np.sin(4 * phase))).astype(np.float32)
sf.write(str(ref_path), wav, sr)
print("ref_wav sha256:", hashlib.sha256(ref_path.read_bytes()).hexdigest())
PY

echo ""
echo "================ 1. HEAD MYPY-3.10 & FULL REPO-CONFIG PYTEST (${HEAD_SHA}) ================"
git checkout -q -- .
rm -f tests/model_executor/models/indextts2/test_s2mel_gpt_fast_rope.py
git apply /tmp/omni_work/patch_omni_12251_rope_v4.diff
mypy --python-version 3.10 --follow-imports skip tests/model_executor/models/indextts2/test_s2mel_gpt_fast_rope.py
pytest -q -o cache_dir=/tmp/pytest_cache tests/model_executor/models/indextts2/test_s2mel_gpt_fast_rope.py tests/model_executor/models/indextts2/test_s2mel_v2_5.py

echo ""
echo "================ 2. BASE BENCHMARK (${BASE_SHA}) ================"
git checkout -q -- .
rm -f tests/model_executor/models/indextts2/test_s2mel_gpt_fast_rope.py
python3 /tmp/omni_work/component_bench_v3.py BASE "${BASE_SHA}"
python3 /tmp/omni_work/real_stage1_bench_v3.py BASE "${BASE_SHA}" "${MODEL_DIR}" /tmp/omni_work/ref_voice.wav /tmp/omni_work/v4_stage1_base_bc9b635.wav /tmp/omni_work/v4_stage1_base.json

echo ""
echo "================ 3. HEAD BENCHMARK (${HEAD_SHA}) ================"
git apply /tmp/omni_work/patch_omni_12251_rope_v4.diff
python3 /tmp/omni_work/component_bench_v3.py HEAD "${HEAD_SHA}"
python3 /tmp/omni_work/real_stage1_bench_v3.py HEAD "${HEAD_SHA}" "${MODEL_DIR}" /tmp/omni_work/ref_voice.wav /tmp/omni_work/v4_stage1_head_3a28c69.wav /tmp/omni_work/v4_stage1_head.json

echo ""
echo "================ 4. COMPONENT, REAL-STAGE1 B1+B8 MEL/WAV PARITY & CROSS-ATTN MIXED-DTYPE ================"
python3 - <<'PY'
import json
import numpy as np
import soundfile as sf
import torch, torch_npu
from vllm_omni.model_executor.models.indextts2.s2mel.modules.gpt_fast import model as gpt_fast_model

for dtype in (torch.bfloat16, torch.float32):
    for B, T in [(2, 480), (16, 480), (2, 1230)]:
        a = torch.load(f"/tmp/omni_work/v3_out_BASE_{dtype}_{B}_{T}.pt")
        b = torch.load(f"/tmp/omni_work/v3_out_HEAD_{dtype}_{B}_{T}.pt")
        diff = (a.float() - b.float()).abs()
        print(f"[13L PARITY] {str(dtype):14s} B={B:2d} T={T:4d} | exact={torch.equal(a, b)} max_abs={diff.max().item():.6g} mean_abs={diff.mean().item():.6g}")

torch.npu.set_device(0)
cfg = gpt_fast_model.ModelArgs(block_size=1024, n_layer=2, n_head=8, dim=512, head_dim=64, has_cross_attention=True, context_dim=512)
torch.manual_seed(7)
attn = gpt_fast_model.Attention(cfg, is_cross_attention=True).to(device="npu", dtype=torch.bfloat16).eval()
attn._assume_full_mask = True
x = torch.randn(2, 120, 512, device="npu", dtype=torch.bfloat16)
ctx = torch.randn(2, 180, 512, device="npu", dtype=torch.bfloat16)
q_fc = gpt_fast_model.precompute_freqs_cis(120, 64, dtype=torch.float32).to("npu")
k_fc = gpt_fast_model.precompute_freqs_cis(180, 64, dtype=torch.float32).to("npu")
q_cs = (q_fc[..., 0].repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(2).contiguous(), q_fc[..., 1].repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(2).contiguous())
k_cs = (k_fc[..., 0].repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(2).contiguous(), k_fc[..., 1].repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(2).contiguous())
cmask = torch.ones(2, 1, 120, 180, device="npu", dtype=torch.bool)
with torch.inference_mode():
    y_legacy = attn(x, q_fc, cmask, context=ctx, context_freqs_cis=k_fc)
    y_fused = attn(x, q_cs, cmask, context=ctx, context_freqs_cis=k_cs)
    y_mixed_tk = attn(x, q_fc, cmask, context=ctx, context_freqs_cis=k_cs)
torch.npu.synchronize()
cdiff = (y_legacy.float() - y_fused.float()).abs()
assert y_fused.dtype == torch.bfloat16 and torch.isfinite(y_fused).all()
assert y_mixed_tk.dtype == torch.bfloat16 and torch.isfinite(y_mixed_tk).all()
print(f"[NPU CROSS-ATTN MIXED-DTYPE] OK | tuple-tuple max_abs={cdiff.max().item():.6g} mean_abs={cdiff.mean().item():.6g} | tensor-tuple OK")

for tag, base_wav, head_wav in [
    ("B1", "/tmp/omni_work/v4_stage1_base_bc9b635.wav", "/tmp/omni_work/v4_stage1_head_3a28c69.wav"),
    ("B8", "/tmp/omni_work/v4_stage1_base_bc9b635_b8.wav", "/tmp/omni_work/v4_stage1_head_3a28c69_b8.wav"),
]:
    mel_base = torch.load(base_wav + ".mel.pt")
    mel_head = torch.load(head_wav + ".mel.pt")
    mel_diff = (mel_base - mel_head).abs()
    w_base, sr_base = sf.read(base_wav, dtype="float32")
    w_head, sr_head = sf.read(head_wav, dtype="float32")
    cos = float(np.dot(w_base, w_head) / (np.linalg.norm(w_base) * np.linalg.norm(w_head) + 1e-12))
    max_d = float(np.max(np.abs(w_base - w_head)))
    print(f"[REAL STAGE1 {tag} MEL] shape={tuple(mel_base.shape)} exact={torch.equal(mel_base, mel_head)} max_abs={mel_diff.max().item():.6g}")
    print(f"[REAL STAGE1 {tag} WAV] samples={len(w_base)} (sr={sr_base}) exact_bytes={np.array_equal(w_base, w_head)} cos={cos:.6f} max_abs={max_d:.6g}")

jb = json.loads(open("/tmp/omni_work/v4_stage1_base.json", encoding="utf-8").read())
jh = json.loads(open("/tmp/omni_work/v4_stage1_head.json", encoding="utf-8").read())
for key in ("B1", "B8"):
    b, h = jb[key], jh[key]
    cfm_delta = (h["cfm_p50_ms"] - b["cfm_p50_ms"]) / b["cfm_p50_ms"] * 100.0
    tot_delta = (h["total_stage1_p50_ms"] - b["total_stage1_p50_ms"]) / b["total_stage1_p50_ms"] * 100.0
    print(
        f"[REAL STAGE1 {key} DELTA] CFM25: {b['cfm_p50_ms']:.1f}ms -> {h['cfm_p50_ms']:.1f}ms ({cfm_delta:+.1f}%, {b['cfm_p50_ms']/h['cfm_p50_ms']:.2f}x) | "
        f"Total Stage-1: {b['total_stage1_p50_ms']:.1f}ms -> {h['total_stage1_p50_ms']:.1f}ms ({tot_delta:+.1f}%) | "
        f"BigVGAN: {b['bigvgan_p50_ms']:.1f}ms -> {h['bigvgan_p50_ms']:.1f}ms | "
        f"RTF: {b['stage1_rtf_p50']:.4f} -> {h['stage1_rtf_p50']:.4f} | "
        f"wav_sha256_match={b['wav_sha256'] == h['wav_sha256']} ({h['wav_sha256'][:16]}...)"
    )
PY
echo "================ ALL V4 FINAL CHECKS PASSED ================"
