import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
import torch_npu
from omegaconf import OmegaConf

from vllm_omni.model_executor.models.indextts2.configuration_indextts2 import IndexTTS25Config
from vllm_omni.model_executor.models.indextts2.indextts2_s2mel_decoder import (
    IndexTTS2S2MelDecoder,
    _load_bigvgan,
)
from vllm_omni.model_executor.models.indextts2.preprocess_utils import load_semantic_codec
from vllm_omni.model_executor.models.indextts2.s2mel.modules.audio import mel_spectrogram

LABEL = sys.argv[1]
SHA = sys.argv[2]
MODEL_DIR = sys.argv[3]
REF_WAV = sys.argv[4]
OUT_WAV = sys.argv[5]
OUT_JSON = sys.argv[6]

torch.npu.set_device(0)
device = torch.device("npu:0")


def load_decoder() -> tuple[IndexTTS2S2MelDecoder, IndexTTS25Config]:
    raw_cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(MODEL_DIR, "config.yaml")), resolve=True)
    cfg_kwargs = {}
    for k in ("s2mel", "semantic_codec", "vocoder", "dataset", "gpt", "w2v_stat"):
        if k in raw_cfg:
            cfg_kwargs[k] = raw_cfg[k]
    cfg_kwargs.update(
        {
            "vocoder": {"type": "bigvgan", "name": "nvidia/bigvgan_v2_22khz_80band_256x"},
            "diffusion_steps": 25,
            "inference_cfg_rate": 0.7,
            "s2mel_dit_bf16": True,
            "s2mel_cfm_batch_size": 8,
            "s2mel_dit_cuda_graph": False,
            "s2mel_dit_torch_compile": False,
            "s2mel_vocoder_bf16": False,
        }
    )
    hf_cfg = IndexTTS25Config(**cfg_kwargs)
    vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(model=MODEL_DIR, hf_config=hf_cfg))
    decoder = IndexTTS2S2MelDecoder(vllm_config=vllm_cfg).to(device=device).eval()
    with torch.device(device):
        loaded = decoder.load_weights([])
    print(f"[STAGE1 {LABEL} {SHA[:8]}] Loaded {len(loaded)} real s2mel.pth parameters onto {torch.npu.get_device_name(0)}")
    return decoder, hf_cfg


def prepare_inputs(hf_cfg: IndexTTS25Config, batch_size: int, n_codes: int = 180):
    wav_np, sr = sf.read(REF_WAV, dtype="float32")
    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=-1)
    assert sr == 22050
    wav_t = torch.from_numpy(wav_np).unsqueeze(0).to(device)
    sp = hf_cfg.s2mel["preprocess_params"]["spect_params"]
    fmax = None if str(sp.get("fmax", "None")) == "None" else float(sp["fmax"])
    ref_mel_1 = mel_spectrogram(
        wav_t,
        n_fft=int(sp["n_fft"]),
        num_mels=int(sp["n_mels"]),
        sampling_rate=22050,
        hop_size=int(sp["hop_length"]),
        win_size=int(sp["win_length"]),
        fmin=float(sp["fmin"]),
        fmax=fmax,
        center=False,
    )  # [1, 80, T_ref]
    t_ref = int(ref_mel_1.shape[-1])
    ref_mel = ref_mel_1.expand(batch_size, -1, -1).contiguous()

    torch.manual_seed(42)
    # Deterministic speech-like semantic codes in [0, codebook_size)
    codebook_size = int(hf_cfg.semantic_codec.get("codebook_size", 8192))
    mel_codes = torch.randint(0, codebook_size, (batch_size, n_codes), device=device, dtype=torch.long)
    # Reference semantic embedding [B, T_ref_sem, 1024] & speaker style [B, 192]
    t_ref_sem = max(1, t_ref // 2)
    s_ref_emb = torch.randn(batch_size, t_ref_sem, 1024, device=device, dtype=torch.float32) * 0.5
    style = torch.randn(batch_size, 192, device=device, dtype=torch.float32) * 0.5
    return mel_codes, s_ref_emb, ref_mel, style, t_ref


def run_stage1_bench(decoder: IndexTTS2S2MelDecoder, hf_cfg: IndexTTS25Config, batch_size: int, n_codes: int, warmup: int, measured: int, save_wav_path: str | None = None):
    codec = load_semantic_codec(
        MODEL_DIR,
        hf_cfg.semantic_codec,
        device,
        codec_type="enhanced",
        checkpoint_name=hf_cfg.semantic_codec_checkpoint,
    )
    bigvgan = _load_bigvgan(decoder._get_resolved_vocoder_source(), device, torch.float32)
    mel_codes, s_ref_emb, ref_mel, style, t_ref = prepare_inputs(hf_cfg, batch_size, n_codes)

    cfm = decoder.s2mel.models["cfm"]
    cfm.estimator_autocast_dtype = torch.bfloat16
    decoder._ensure_dit_caches(cfm.estimator, batch_size)
    for layer in cfm.estimator.transformer.layers:
        layer.attention._assume_full_mask = True

    semantic_time_scale = int(getattr(codec, "downsample_scale", 1) or 1)
    code_lens = [n_codes] * batch_size
    ref_lens = [t_ref] * batch_size
    s_ref_lens = [int(s_ref_emb.shape[1])] * batch_size
    target_lens = decoder._target_lengths(
        code_lens,
        semantic_time_scale=semantic_time_scale,
        mel_code_to_frame_ratio=decoder.mel_code_to_frame_ratio,
        duration_factors=[1.0] * batch_size,
    )
    seeds = [42 + i for i in range(batch_size)]

    def run_once():
        with torch.inference_mode():
            torch.npu.synchronize()
            t0 = time.perf_counter()
            s_infer = decoder._build_semantic_embedding(
                codec=codec,
                mel_codes=mel_codes,
                latent=None,
                dtype=torch.float32,
                code_lens=code_lens,
            )
            cond = decoder._regulate_lengths(s_infer, [l * semantic_time_scale for l in code_lens], target_lens).float()
            prompt_cond = decoder._regulate_lengths(s_ref_emb, s_ref_lens, ref_lens).float()
            torch.npu.synchronize()
            t1 = time.perf_counter()

            mels = decoder._run_cfm_groups(
                cfm=cfm,
                cond=cond,
                prompt_condition=prompt_cond,
                ref_mel=ref_mel.float(),
                style=style.float(),
                target_lengths=target_lens,
                ref_lengths=ref_lens,
                seeds=seeds,
                max_group_size=decoder.s2mel_cfm_batch_size,
            )
            torch.npu.synchronize()
            t2 = time.perf_counter()

            wavs = decoder._vocode_mels(mels=mels, vocode=bigvgan, voc_dtype=torch.float32)
            torch.npu.synchronize()
            t3 = time.perf_counter()

        return (
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
            (t3 - t0) * 1000.0,
            mels[0].detach().cpu().float(),
            wavs[0].detach().cpu().float(),
        )

    for _ in range(warmup):
        run_once()

    torch.npu.reset_peak_memory_stats()
    codec_ms_list, cfm_ms_list, voc_ms_list, tot_ms_list = [], [], [], []
    last_mel = None
    last_wav = None
    for _ in range(measured):
        cm, fm, vm, tm, mel0, wav0 = run_once()
        codec_ms_list.append(cm)
        cfm_ms_list.append(fm)
        voc_ms_list.append(vm)
        tot_ms_list.append(tm)
        last_mel = mel0
        last_wav = wav0
    peak_mb = torch.npu.max_memory_allocated() / (1024**2)

    audio_dur_s = last_wav.numel() / 22050.0
    total_audio_s = audio_dur_s * batch_size
    rtf_p50 = (statistics.median(tot_ms_list) / 1000.0) / total_audio_s
    wav_sha256 = None
    if save_wav_path is not None:
        sf.write(save_wav_path, last_wav.numpy(), 22050)
        wav_sha256 = hashlib.sha256(Path(save_wav_path).read_bytes()).hexdigest()
        torch.save(last_mel, save_wav_path + ".mel.pt")

    res = {
        "batch_size": batch_size,
        "cfg_dit_batch": batch_size * 2,
        "n_codes": n_codes,
        "target_mel_frames": target_lens[0],
        "ref_mel_frames": t_ref,
        "total_dit_seq_len": target_lens[0] + t_ref,
        "diffusion_steps": 25,
        "warmup": warmup,
        "measured": measured,
        "codec_lr_p50_ms": statistics.median(codec_ms_list),
        "codec_lr_mean_ms": statistics.mean(codec_ms_list),
        "cfm_p50_ms": statistics.median(cfm_ms_list),
        "cfm_p100_ms": max(cfm_ms_list),
        "cfm_mean_ms": statistics.mean(cfm_ms_list),
        "cfm_std_ms": statistics.stdev(cfm_ms_list) if len(cfm_ms_list) > 1 else 0.0,
        "bigvgan_p50_ms": statistics.median(voc_ms_list),
        "bigvgan_mean_ms": statistics.mean(voc_ms_list),
        "total_stage1_p50_ms": statistics.median(tot_ms_list),
        "total_stage1_p100_ms": max(tot_ms_list),
        "total_stage1_mean_ms": statistics.mean(tot_ms_list),
        "total_stage1_std_ms": statistics.stdev(tot_ms_list) if len(tot_ms_list) > 1 else 0.0,
        "sample_rate": 22050,
        "num_samples_per_item": int(last_wav.numel()),
        "audio_duration_s_per_item": audio_dur_s,
        "stage1_rtf_p50": rtf_p50,
        "peak_npu_mem_mb": peak_mb,
        "wav_sha256": wav_sha256,
    }
    print(
        f"[STAGE1 {LABEL:4s} {SHA[:8]} B={batch_size} (DiT_B={batch_size*2}, T={target_lens[0]+t_ref})] "
        f"codec+LR={res['codec_lr_p50_ms']:.1f}ms | CFM25={res['cfm_p50_ms']:.1f}ms (p100={res['cfm_p100_ms']:.1f}ms, mean={res['cfm_mean_ms']:.1f}+/-{res['cfm_std_ms']:.1f}ms) | "
        f"BigVGAN={res['bigvgan_p50_ms']:.1f}ms | Total={res['total_stage1_p50_ms']:.1f}ms | "
        f"dur={audio_dur_s:.3f}s (x{batch_size}) | RTF={rtf_p50:.4f} | peak_mem={peak_mb:.1f}MB"
    )
    return res


def main():
    decoder, hf_cfg = load_decoder()
    out_wav_b8 = OUT_WAV.replace(".wav", "_b8.wav")
    b1 = run_stage1_bench(decoder, hf_cfg, batch_size=1, n_codes=180, warmup=2, measured=5, save_wav_path=OUT_WAV)
    b8 = run_stage1_bench(decoder, hf_cfg, batch_size=8, n_codes=180, warmup=2, measured=3, save_wav_path=out_wav_b8)
    Path(OUT_JSON).write_text(json.dumps({"label": LABEL, "sha": SHA, "B1": b1, "B8": b8}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
