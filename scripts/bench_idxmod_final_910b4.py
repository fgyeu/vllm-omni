import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu
import vllm
from vllm_omni.diffusion.layers import indexed_modulation as im

LABEL = sys.argv[1]
SHA = sys.argv[2]
OUT_JSON = sys.argv[3]
DUMP_DIR = Path(sys.argv[4])
DUMP_DIR.mkdir(parents=True, exist_ok=True)

torch.npu.set_device(0)
device = torch.device("npu:0")
dev_name = torch.npu.get_device_name(0)
HIDDEN = 3 * im._NPU_TILED_BLOCK
EPS = 1e-5


def make_inputs(rows, table_dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    residual = torch.randn(rows, HIDDEN, device="npu", dtype=torch.bfloat16)
    branch = torch.randn(rows, HIDDEN, device="npu", dtype=torch.bfloat16)
    tables = (0.3 * torch.randn(12, 3 * HIDDEN, device="npu")).to(table_dtype)
    gate, shift, scale = tables[:, :HIDDEN], tables[:, HIDDEN : 2 * HIDDEN], tables[:, 2 * HIDDEN :]
    weight = (1 + 0.1 * torch.randn(HIDDEN, device="npu")).to(torch.bfloat16)
    indices = torch.randint(0, 12, (rows,), device="npu")
    return residual, gate, branch, weight, shift, scale, indices


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


im._NPU_TILED_SOC_VERIFIED.clear()
gate_verified = im._npu_tiled_soc_verified(device)
print(f"[{LABEL} {SHA[:8]}] device={dev_name} gate_verified={gate_verified} prefixes={im._NPU_TILED_VERIFIED_SOC_PREFIXES}")

parity_hashes = []
for table_dtype in (torch.bfloat16, torch.float32):
    dt_name = str(table_dtype).split(".")[-1]
    for rows in (1, 17, 777, 3000, 6144, 15120, 24576, 37760, 69888):
        inp = make_inputs(rows, table_dtype=table_dtype, seed=rows % 100)
        res, mod = im.indexed_gate_rms_norm_scale_shift(*inp, EPS)
        torch_npu.npu.synchronize()
        parity_hashes.append(
            {
                "case": f"rows={rows}_table={dt_name}",
                "rows": rows,
                "hidden": HIDDEN,
                "table_dtype": dt_name,
                "res_sha256": tensor_sha256(res),
                "mod_sha256": tensor_sha256(mod),
            }
        )

bench_records = []
shapes = [
    (6144, torch.bfloat16, 50),
    (15120, torch.bfloat16, 50),
    (24576, torch.bfloat16, 50),
    (37760, torch.bfloat16, 50),
    (69888, torch.bfloat16, 20),
    (15120, torch.float32, 50),
]

for rows, table_dtype, iters in shapes:
    dt_name = str(table_dtype).split(".")[-1]
    inp = make_inputs(rows, table_dtype=table_dtype, seed=42)
    for _ in range(5):
        im.indexed_gate_rms_norm_scale_shift(*inp, EPS)
    torch_npu.npu.synchronize()

    torch.npu.reset_peak_memory_stats()
    rounds_ms = []
    for _ in range(7):
        torch_npu.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            im.indexed_gate_rms_norm_scale_shift(*inp, EPS)
        torch_npu.npu.synchronize()
        rounds_ms.append((time.perf_counter() - t0) * 1000.0 / iters)
    peak_mb = torch.npu.max_memory_allocated() / (1024**2)

    rec = {
        "rows": rows,
        "hidden": HIDDEN,
        "table_dtype": dt_name,
        "warmup": 5,
        "rounds": 7,
        "iters_per_round": iters,
        "rounds_ms": [round(v, 4) for v in rounds_ms],
        "median_ms": round(statistics.median(rounds_ms), 4),
        "mean_ms": round(statistics.mean(rounds_ms), 4),
        "std_ms": round(statistics.stdev(rounds_ms), 4),
        "p100_ms": round(max(rounds_ms), 4),
        "peak_npu_mem_mb": round(peak_mb, 2),
    }
    bench_records.append(rec)
    print(
        f"[{LABEL:4s} {SHA[:8]}] [{rows:5d}, {HIDDEN}] table={dt_name:8s} | "
        f"median={rec['median_ms']:.3f}ms mean={rec['mean_ms']:.3f}+/-{rec['std_ms']:.3f}ms p100={rec['p100_ms']:.3f}ms | peak={rec['peak_npu_mem_mb']:.1f}MB"
    )

payload = {
    "label": LABEL,
    "sha": SHA,
    "device": dev_name,
    "total_mem_gib": round(torch.npu.get_device_properties(0).total_memory / (1024**3), 2),
    "torch": torch.__version__,
    "torch_npu": torch_npu.__version__,
    "vllm": vllm.__version__,
    "gate_verified": gate_verified,
    "verified_soc_prefixes": list(im._NPU_TILED_VERIFIED_SOC_PREFIXES),
    "parity_hashes": parity_hashes,
    "benchmark": bench_records,
}
Path(OUT_JSON).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Wrote {OUT_JSON}")
