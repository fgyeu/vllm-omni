import statistics
import sys
import time
import torch
import torch_npu
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.model_executor.models.indextts2.s2mel.modules.gpt_fast import model as gpt_fast_model

label = sys.argv[1]
sha = sys.argv[2]
torch.npu.set_device(0)

cfg = gpt_fast_model.ModelArgs(
    block_size=16384,
    n_layer=13,
    n_head=8,
    dim=512,
    head_dim=64,
    uvit_skip_connection=True,
    time_as_token=False,
)

for dtype in (torch.bfloat16, torch.float32):
    torch.manual_seed(42)
    tr = gpt_fast_model.Transformer(cfg).to(device="npu", dtype=dtype).eval()
    tr.setup_caches(max_batch_size=16, max_seq_length=2048, use_kv_cache=False)
    for layer in tr.layers:
        layer.attention._assume_full_mask = True

    with torch.inference_mode():
        for B, T in [(2, 480), (16, 480), (2, 1230)]:
            torch.manual_seed(1234 + B + T)
            x = torch.randn(B, T, cfg.dim, device="npu", dtype=dtype)
            c = torch.randn(B, 1, cfg.dim, device="npu", dtype=dtype)
            input_pos = torch.arange(T, device="npu")
            mask = torch.ones(B, 1, T, T, device="npu", dtype=torch.bool)

            for _ in range(5):
                out = tr(x, c, input_pos, mask)
            torch.npu.synchronize()

            torch.npu.reset_peak_memory_stats()
            sample_ms = []
            for _ in range(30):
                t0 = time.perf_counter()
                out = tr(x, c, input_pos, mask)
                torch.npu.synchronize()
                sample_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_mb = torch.npu.max_memory_allocated() / (1024**2)

            round_means = []
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(30):
                    out = tr(x, c, input_pos, mask)
                torch.npu.synchronize()
                round_means.append((time.perf_counter() - t0) * 1000.0 / 30.0)

            p50 = statistics.median(sample_ms)
            p100 = max(sample_ms)
            rmean = statistics.mean(round_means)
            rstd = statistics.stdev(round_means)
            assert out.dtype == dtype and torch.isfinite(out).all()
            print(
                f"[COMP {label:4s} {sha[:8]}] {str(dtype):14s} B={B:2d} T={T:4d} | "
                f"mean={rmean:6.3f}+/-{rstd:.3f}ms p50={p50:6.3f}ms p100={p100:6.3f}ms | peak_mem={peak_mb:6.1f}MB"
            )
            torch.save(out.cpu(), f"/tmp/omni_work/v3_out_{label}_{dtype}_{B}_{T}.pt")

torch.manual_seed(42)
tr = gpt_fast_model.Transformer(cfg).to(device="npu", dtype=torch.bfloat16).eval()
tr.setup_caches(max_batch_size=16, max_seq_length=2048, use_kv_cache=False)
for layer in tr.layers:
    layer.attention._assume_full_mask = True
x = torch.randn(2, 480, cfg.dim, device="npu", dtype=torch.bfloat16)
c = torch.randn(2, 1, cfg.dim, device="npu", dtype=torch.bfloat16)
input_pos = torch.arange(480, device="npu")
mask = torch.ones(2, 1, 480, 480, device="npu", dtype=torch.bool)
with torch.inference_mode():
    for _ in range(3):
        tr(x, c, input_pos, mask)
    torch.npu.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        tr(x, c, input_pos, mask)
        torch.npu.synchronize()
    total_ops = sum(e.count for e in prof.key_averages() if e.key.startswith(("aten::", "npu::")))
    rotary_ops = sum(e.count for e in prof.key_averages() if "rotary" in e.key.lower())
    stack_ops = sum(e.count for e in prof.key_averages() if e.key == "aten::stack")
    mul_ops = sum(e.count for e in prof.key_averages() if e.key == "aten::mul")
    print(f"[OPS {label:4s} {sha[:8]}] total_aten_npu_ops={total_ops} | npu_rotary={rotary_ops} | aten::stack={stack_ops} | aten::mul={mul_ops}")

if label == "HEAD":
    r_half = RotaryEmbedding(is_neox_style=False, half_head_dim=True)
    r_full = RotaryEmbedding(is_neox_style=False, half_head_dim=False)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for B, T in [(2, 480), (16, 480), (2, 1230)]:
            torch.manual_seed(99)
            q = torch.randn(B, T, 8, 64, device="npu", dtype=dtype)
            fc = gpt_fast_model.precompute_freqs_cis(T, 64, dtype=dtype).to("npu")
            c_h, s_h = fc[..., 0].contiguous(), fc[..., 1].contiguous()
            c_f4 = c_h.repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(2).contiguous()
            s_f4 = s_h.repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(2).contiguous()
            with torch.inference_mode():
                y0 = gpt_fast_model.apply_rotary_emb(q, fc)
                y1 = r_half(q, c_h, s_h)
                y2 = r_full(q, c_f4, s_f4)
                assert torch.equal(y0, y1) and torch.equal(y0, y2)
                for _ in range(5):
                    gpt_fast_model.apply_rotary_emb(q, fc)
                    r_half(q, c_h, s_h)
                    r_full(q, c_f4, s_f4)
                torch.npu.synchronize()
                t = time.perf_counter()
                for _ in range(26 * 20):
                    gpt_fast_model.apply_rotary_emb(q, fc)
                torch.npu.synchronize()
                ms0 = (time.perf_counter() - t) * 50.0
                t = time.perf_counter()
                for _ in range(26 * 20):
                    r_half(q, c_h, s_h)
                torch.npu.synchronize()
                ms1 = (time.perf_counter() - t) * 50.0
                t = time.perf_counter()
                for _ in range(26 * 20):
                    r_full(q, c_f4, s_f4)
                torch.npu.synchronize()
                ms2 = (time.perf_counter() - t) * 50.0
            print(f"[ROPE26 {sha[:8]}] {str(dtype):14s} B={B:2d} T={T:4d} | stock={ms0:.3f}ms | half2D={ms1:.3f}ms ({ms0/ms1:.2f}x) | full4D={ms2:.3f}ms ({ms0/ms2:.2f}x) | exact=True")
