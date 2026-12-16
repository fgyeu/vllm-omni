#!/usr/bin/env bash
set -euo pipefail
set +u
[[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]] && source /usr/local/Ascend/ascend-toolkit/set_env.sh
[[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]] && source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PATH="/home/ma-user/.local/bin:${PATH}"

BASE_SHA="8575b0158a789d5f4274d8b087633fef764eb475"
HEAD_SHA="ba8b3656d783765a4f92bdd6f8adbc680bfa9831"

cd /tmp/omni_work/vllm-omni
export PYTHONPATH="/tmp/omni_work/vllm-omni:${PYTHONPATH:-}"

echo "================ 1. CLEAN BASE BENCHMARK (${BASE_SHA}) ================"
git checkout -q -- .
tar -xzf /tmp/omni_work/idxmod_tests.tar.gz
python3 /tmp/omni_work/bench_idxmod_final_910b4.py BASE "${BASE_SHA}" /tmp/omni_work/idxmod_base_8575b015.json /tmp/omni_work/idxmod_dumps

echo ""
echo "================ 2. APPLY FINAL COMMIT DIFF (${HEAD_SHA}) ================"
git apply /tmp/omni_work/patch_omni_910b4_idxmod.diff

echo ""
echo "================ 3. MYPY-3.10 & PYTEST ON FINAL COMMIT ================"
mypy --python-version 3.10 --follow-imports skip tests/diffusion/layers/test_indexed_modulation_part_gate.py tests/diffusion/layers/test_indexed_modulation_npu.py
pytest -v -o cache_dir=/tmp/pytest_cache tests/diffusion/layers/test_indexed_modulation_part_gate.py -m 'core_model and cpu'
pytest -v -o cache_dir=/tmp/pytest_cache tests/diffusion/layers/test_indexed_modulation_npu.py -m 'core_model and npu and A3'
pytest -v -o cache_dir=/tmp/pytest_cache tests/diffusion/models/minimax_h3/test_minimax_h3_modulation.py

echo ""
echo "================ 4. CPU-ONLY COLLECTION CHECK (BLOCKING torch_npu) ================"
python3 - <<'PY'
import sys, pytest
sys.modules["torch_npu"] = None
rc = pytest.main(["-v", "-o", "cache_dir=/tmp/pytest_cache", "tests/diffusion/layers/test_indexed_modulation_part_gate.py", "-m", "core_model and cpu"])
assert rc == 0, f"no-torch_npu pytest failed with rc={rc}"
print("NO_TORCH_NPU_CPU_GATE_OK")
PY

echo ""
echo "================ 5. FINAL HEAD BENCHMARK (${HEAD_SHA}) ================"
python3 /tmp/omni_work/bench_idxmod_final_910b4.py HEAD "${HEAD_SHA}" /tmp/omni_work/idxmod_head_ba8b3656.json /tmp/omni_work/idxmod_dumps

echo ""
echo "================ 6. BASE vs HEAD BIT-EXACT SHA-256 & SPEEDUP SUMMARY ================"
python3 - <<'PY'
import json
b = json.loads(open("/tmp/omni_work/idxmod_base_8575b015.json", encoding="utf-8").read())
h = json.loads(open("/tmp/omni_work/idxmod_head_ba8b3656.json", encoding="utf-8").read())
assert b["gate_verified"] is False and h["gate_verified"] is True
assert len(b["parity_hashes"]) == len(h["parity_hashes"]) == 18
for bp, hp in zip(b["parity_hashes"], h["parity_hashes"], strict=True):
    assert bp["case"] == hp["case"]
    assert bp["res_sha256"] == hp["res_sha256"], f"res mismatch {bp['case']}"
    assert bp["mod_sha256"] == hp["mod_sha256"], f"mod mismatch {bp['case']}"
print("ALL 18/18 BASE-vs-HEAD OUTPUT TENSORS BITWISE SHA-256 IDENTICAL!")
for br, hr in zip(b["benchmark"], h["benchmark"], strict=True):
    delta = (hr["median_ms"] - br["median_ms"]) / br["median_ms"] * 100.0
    sp = br["median_ms"] / hr["median_ms"]
    print(f"  [{br['rows']:5d}, {br['hidden']}] {br['table_dtype']:8s}: {br['median_ms']:.3f} ms -> {hr['median_ms']:.3f} ms ({delta:+.1f}%, {sp:.2f}x)")
PY
echo "FINAL_910B4_IDXMOD_ALL_OK"
