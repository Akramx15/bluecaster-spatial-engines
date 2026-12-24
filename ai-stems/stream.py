#!/usr/bin/env python3
"""Stage 5: AI 4-Stem 3D Spatializer using SCNet (ONNX Runtime CPU) -> 7-Plane ->
Sony Personal (libxm6_experimental.dll) or Valve Steam Audio v4.8.1 (phonon.dll).

Protocol:
  Reads raw interleaved 48 kHz stereo float32 PCM from stdin in 1024-frame blocks,
  writes processed 48 kHz stereo float32 PCM to stdout. Never opens an audio device.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

SAMPLE_RATE_IO = 48_000
SAMPLE_RATE_MODEL = 44_100
BLOCK_FRAMES = 1024
BLOCK_BYTES = BLOCK_FRAMES * 8

# Verified SCNet ONNX core contract (demixr/scnet-executorch v0.1.2)
N_FFT = 4096
HOP_LEN = 1024
SEG_SAMPLES = 343_980  # 7.80 s @ 44.1 kHz
STEP_SAMPLES = int(SEG_SAMPLES * 0.75)  # 25% overlap (5.85 s hop -> plenty of CPU headroom on i5-1235U)
OVERLAP_SAMPLES = SEG_SAMPLES - STEP_SAMPLES  # 1.95 s smooth raised-cosine crossfade
PAD_TRAIL = 1108  # (343980 + 1108) // 1024 + 1 == 338 frames (even # of hops)
SQRT_NFFT = math.sqrt(N_FFT)

# Source order from starrytong/SCNet: ['drums', 'bass', 'other', 'vocals']
STEM_DRUMS = 0
STEM_BASS = 1
STEM_OTHER = 2
STEM_VOCALS = 3

# 7-plane layout for Sony / Steam Audio: [C, FL, FR, SL, SR, TFL, TFR]
SPEAKER_LAYOUT = (
    (0.0, 0.0, 0.56),    # C
    (30.0, 0.0, 0.62),   # FL
    (-30.0, 0.0, 0.62),  # FR
    (110.0, 0.0, 0.54),  # SL
    (-110.0, 0.0, 0.54), # SR
    (35.0, 35.0, 0.50),  # TFL
    (-35.0, 35.0, 0.50), # TFR
)


def stft_scnet(waveform: np.ndarray) -> tuple[np.ndarray, float, float]:
    """waveform: (2, SEG_SAMPLES) float32 -> normalized (1, 4, 2049, 338) float32."""
    padded = np.pad(waveform, ((0, 0), (0, PAD_TRAIL)), mode="constant")
    # Match torch.stft(..., center=True, normalized=True, window=None [rect]).
    half = N_FFT // 2
    centered = np.pad(padded, ((0, 0), (half, half)), mode="reflect")
    num_frames = (centered.shape[1] - N_FFT) // HOP_LEN + 1  # 338
    frames = np.lib.stride_tricks.sliding_window_view(centered, N_FFT, axis=1)[:, ::HOP_LEN, :]
    # rfft over last axis -> (2, 338, 2049) complex64
    spec_c = (np.fft.rfft(frames, n=N_FFT, axis=-1) / SQRT_NFFT).astype(np.complex64)
    # -> (2, 2049, 338) -> [L_re, L_im, R_re, R_im]
    spec_c = np.transpose(spec_c, (0, 2, 1))
    spec = np.empty((1, 4, spec_c.shape[1], num_frames), dtype=np.float32)
    spec[0, 0] = spec_c[0].real
    spec[0, 1] = spec_c[0].imag
    spec[0, 2] = spec_c[1].real
    spec[0, 3] = spec_c[1].imag
    mean = float(spec.mean())
    std = float(spec.std(ddof=1))
    norm = (spec - mean) / (1e-5 + std)
    return norm, mean, std


def istft_scnet(out_spec: np.ndarray, mean: float, std: float) -> np.ndarray:
    """out_spec: (1, 4, 4, 2049, 338) -> (4, 2, SEG_SAMPLES) float32."""
    spec = out_spec[0] * std + mean  # (4, 4, 2049, 338)
    n_src, _, n_freq, n_frames = spec.shape
    padded_len = (n_frames - 1) * HOP_LEN + N_FFT
    # Exact overlap-add divisor for rectangular window (matches PyTorch istft).
    win_sum = np.zeros(padded_len, dtype=np.float32)
    for t in range(n_frames):
        s = t * HOP_LEN
        win_sum[s : s + N_FFT] += 1.0
    win_sum = np.maximum(win_sum, 1e-6)

    out = np.empty((n_src, 2, SEG_SAMPLES), dtype=np.float32)
    half = N_FFT // 2
    for src in range(n_src):
        for ch in range(2):
            re = spec[src, ch * 2]
            im = spec[src, ch * 2 + 1]
            c = np.transpose(re + 1j * im, (1, 0))  # (338, 2049)
            time_frames = (np.fft.irfft(c, n=N_FFT, axis=-1) * SQRT_NFFT).astype(np.float32)
            acc = np.zeros(padded_len, dtype=np.float32)
            for t in range(n_frames):
                s = t * HOP_LEN
                acc[s : s + N_FFT] += time_frames[t]
            acc /= win_sum
            out[src, ch] = acc[half : half + SEG_SAMPLES]
    return out


def simple_decorrelate(sig: np.ndarray, shift: int) -> np.ndarray:
    """Zero-allocation-friendly circular phase shift/all-pass proxy for height/surround spread."""
    if shift <= 0 or shift >= len(sig):
        return sig
    return np.concatenate((sig[-shift:], sig[:-shift])) * 0.72 + sig * 0.28


def stems_to_seven_planes(
    stems: np.ndarray, focus: float, spread: float, lift: float
) -> np.ndarray:
    """Map 4 separated stems (4, 2, N) -> 7 spatial planes (7, N) [C, FL, FR, SL, SR, TFL, TFR]."""
    drums_l, drums_r = stems[STEM_DRUMS, 0], stems[STEM_DRUMS, 1]
    bass_l, bass_r = stems[STEM_BASS, 0], stems[STEM_BASS, 1]
    other_l, other_r = stems[STEM_OTHER, 0], stems[STEM_OTHER, 1]
    voc_l, voc_r = stems[STEM_VOCALS, 0], stems[STEM_VOCALS, 1]

    voc_m = 0.5 * (voc_l + voc_r)
    bass_m = 0.5 * (bass_l + bass_r)
    other_s = 0.5 * (other_l - other_r)
    drums_s = 0.5 * (drums_l - drums_r)

    # Vocals anchored dead-center (focus controls C vs FL/FR bleed).
    c_plane = voc_m * (0.45 + 0.65 * focus) + bass_m * (0.25 * focus)
    fl_plane = (
        bass_l * 0.90
        + drums_l * 0.85
        + voc_l * (0.55 - 0.30 * focus)
        + other_l * (0.72 - 0.20 * spread)
    )
    fr_plane = (
        bass_r * 0.90
        + drums_r * 0.85
        + voc_r * (0.55 - 0.30 * focus)
        + other_r * (0.72 - 0.20 * spread)
    )

    # Instruments ("other") + drum ambience wrap into rear surrounds.
    sg = 0.35 + 0.70 * spread
    sl_plane = simple_decorrelate((other_l * 0.65 + other_s * 0.45 + drums_s * 0.35) * sg, 397)
    sr_plane = simple_decorrelate((other_r * 0.65 - other_s * 0.45 - drums_s * 0.35) * sg, 509)

    # Elevated height planes carry shimmering instruments + light vocal halo.
    hg = 0.55 * lift
    tfl_plane = simple_decorrelate((other_l * 0.75 + drums_l * 0.20 + voc_m * 0.12) * hg, 673)
    tfr_plane = simple_decorrelate((other_r * 0.75 + drums_r * 0.20 + voc_m * 0.12) * hg, 769)

    planes = np.stack((c_plane, fl_plane, fr_plane, sl_plane, sr_plane, tfl_plane, tfr_plane))
    return np.ascontiguousarray(planes, dtype=np.float32)


def live_fallback_seven(stereo_block: np.ndarray, focus: float, spread: float, lift: float) -> np.ndarray:
    """Fast direct stereo -> 7-plane mix used during initial AI chunk priming."""
    l = stereo_block[:, 0]
    r = stereo_block[:, 1]
    m = 0.5 * (l + r)
    s = 0.5 * (l - r)
    c = m * (0.45 * focus)
    fl = l * 0.85
    fr = r * 0.85
    sg = 0.35 * spread
    sl = (s + l * 0.15) * sg
    sr = (-s + r * 0.15) * sg
    hg = 0.28 * lift
    tfl = (s * 0.7 + l * 0.2) * hg
    tfr = (-s * 0.7 + r * 0.2) * hg
    return np.ascontiguousarray(np.stack((c, fl, fr, sl, sr, tfl, tfr)), dtype=np.float32)


def soft_limit(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.98, neginf=-0.98)
    abs_a = np.abs(arr)
    mask = abs_a > 0.80
    if np.any(mask):
        excess = abs_a[mask] - 0.80
        comp = 0.80 + 0.18 * np.tanh(excess / 0.18)
        arr = arr.copy()
        arr[mask] = np.sign(arr[mask]) * comp
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


class SonyPersonalRenderer:
    def __init__(self, assets_dir: Path, correction: str):
        dll = assets_dir / "libxm6_experimental.dll"
        if not dll.is_file():
            raise FileNotFoundError(f"missing {dll}")
        self.lib = C.CDLL(str(dll))
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.lib.xm6_experimental_create.argtypes = [C.POINTER(C.c_void_p), f32, i32, C.c_void_p, C.c_void_p, C.c_int]
        self.lib.xm6_experimental_create.restype = C.c_int
        self.lib.xm6_experimental_process.argtypes = [C.c_void_p, f32, f32, f64]
        self.lib.xm6_experimental_process.restype = C.c_int
        self.lib.xm6_experimental_destroy.argtypes = [C.c_void_p]
        self.lib.xm6_experimental_destroy.restype = None

        raw = np.fromfile(assets_dir / "assets/raw-ir.bin", dtype="<f4")
        meta = np.fromfile(assets_dir / "assets/metadata.bin", dtype="<i4")
        upl_bytes = (assets_dir / "assets/upl.music.bin").read_bytes()
        ba_path = assets_dir / "assets/hpeq-xm6.f32le"
        ba = np.fromfile(ba_path, dtype="<f4") if ba_path.is_file() else None
        corr_id = {"none": 0, "sony-xm6-ba": 1, "autoeq-wh1000xm6": 2}.get(correction, 0)
        if corr_id == 1 and ba is None:
            corr_id = 0
        self.ctx = C.c_void_p()
        upl = C.create_string_buffer(upl_bytes)
        st = self.lib.xm6_experimental_create(
            C.byref(self.ctx), raw, meta, upl, None if ba is None else C.c_void_p(ba.ctypes.data), corr_id
        )
        if st != 0 or not self.ctx:
            raise RuntimeError(f"xm6_experimental_create failed: {st}")
        self.metrics = np.zeros(3, dtype=np.float64)
        self.out = np.zeros((BLOCK_FRAMES, 2), dtype=np.float32)
        self.name = "sony-personal"

    def render(self, planes: np.ndarray) -> np.ndarray:
        st = self.lib.xm6_experimental_process(self.ctx, planes, self.out, self.metrics)
        if st != 0:
            raise RuntimeError(f"xm6_experimental_process failed: {st}")
        return soft_limit(self.out)

    def close(self) -> None:
        if self.ctx:
            self.lib.xm6_experimental_destroy(self.ctx)
            self.ctx = C.c_void_p()


class _IPLContextSettings(C.Structure):
    _fields_ = [
        ("version", C.c_uint32),
        ("logCallback", C.c_void_p),
        ("allocateCallback", C.c_void_p),
        ("freeCallback", C.c_void_p),
        ("simdLevel", C.c_int32),
        ("flags", C.c_uint32),
    ]


class _IPLAudioSettings(C.Structure):
    _fields_ = [("samplingRate", C.c_int32), ("frameSize", C.c_int32)]


class _IPLHRTFSettings(C.Structure):
    _fields_ = [
        ("type", C.c_int32),
        ("sofaFileName", C.c_char_p),
        ("sofaData", C.c_void_p),
        ("sofaDataSize", C.c_int32),
        ("volume", C.c_float),
        ("normType", C.c_int32),
    ]


class _IPLVector3(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float)]


class _IPLBinauralEffectSettings(C.Structure):
    _fields_ = [("hrtf", C.c_void_p)]


class _IPLBinauralEffectParams(C.Structure):
    _fields_ = [
        ("direction", _IPLVector3),
        ("interpolation", C.c_int32),
        ("spatialBlend", C.c_float),
        ("hrtf", C.c_void_p),
        ("peakDelays", C.c_void_p),
    ]


class _IPLAudioBuffer(C.Structure):
    _fields_ = [
        ("numChannels", C.c_int32),
        ("numSamples", C.c_int32),
        ("data", C.POINTER(C.POINTER(C.c_float))),
    ]


class SteamAudioRenderer:
    def __init__(self, dll_path: Path):
        if not dll_path.is_file():
            raise FileNotFoundError(f"missing {dll_path}")
        self.lib = C.WinDLL(str(dll_path))
        self.lib.iplContextCreate.argtypes = [C.POINTER(_IPLContextSettings), C.POINTER(C.c_void_p)]
        self.lib.iplContextCreate.restype = C.c_int32
        self.lib.iplContextRelease.argtypes = [C.POINTER(C.c_void_p)]
        self.lib.iplHRTFCreate.argtypes = [
            C.c_void_p, C.POINTER(_IPLAudioSettings), C.POINTER(_IPLHRTFSettings), C.POINTER(C.c_void_p)
        ]
        self.lib.iplHRTFCreate.restype = C.c_int32
        self.lib.iplHRTFRelease.argtypes = [C.POINTER(C.c_void_p)]
        self.lib.iplBinauralEffectCreate.argtypes = [
            C.c_void_p, C.POINTER(_IPLAudioSettings), C.POINTER(_IPLBinauralEffectSettings), C.POINTER(C.c_void_p)
        ]
        self.lib.iplBinauralEffectCreate.restype = C.c_int32
        self.lib.iplBinauralEffectRelease.argtypes = [C.POINTER(C.c_void_p)]
        self.lib.iplBinauralEffectApply.argtypes = [
            C.c_void_p, C.POINTER(_IPLBinauralEffectParams), C.POINTER(_IPLAudioBuffer), C.POINTER(_IPLAudioBuffer)
        ]
        self.lib.iplBinauralEffectApply.restype = C.c_int32

        cs = _IPLContextSettings((4 << 16) | (8 << 8) | 1, None, None, None, 3, 0)
        self.ctx = C.c_void_p()
        err = self.lib.iplContextCreate(C.byref(cs), C.byref(self.ctx))
        if err != 0 or not self.ctx:
            raise RuntimeError(f"iplContextCreate failed: {err}")

        self.audio_cfg = _IPLAudioSettings(SAMPLE_RATE_IO, BLOCK_FRAMES)
        hs = _IPLHRTFSettings(0, None, None, 0, 1.0, 1)  # DEFAULT + RMS norm
        self.hrtf = C.c_void_p()
        err = self.lib.iplHRTFCreate(self.ctx, C.byref(self.audio_cfg), C.byref(hs), C.byref(self.hrtf))
        if err != 0 or not self.hrtf:
            self.lib.iplContextRelease(C.byref(self.ctx))
            raise RuntimeError(f"iplHRTFCreate failed: {err}")

        self.effects = []
        self.dirs = []
        self.gains = []
        for az_deg, el_deg, gain in SPEAKER_LAYOUT:
            eff = C.c_void_p()
            es = _IPLBinauralEffectSettings(self.hrtf)
            err = self.lib.iplBinauralEffectCreate(self.ctx, C.byref(self.audio_cfg), C.byref(es), C.byref(eff))
            if err != 0 or not eff:
                self.close()
                raise RuntimeError(f"iplBinauralEffectCreate failed: {err}")
            az = math.radians(az_deg)
            el = math.radians(el_deg)
            self.effects.append(eff)
            self.dirs.append(_IPLVector3(-math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)))
            self.gains.append(gain)

        self.in_buf_arr = np.zeros(BLOCK_FRAMES, dtype=np.float32)
        self.out_l = np.zeros(BLOCK_FRAMES, dtype=np.float32)
        self.out_r = np.zeros(BLOCK_FRAMES, dtype=np.float32)
        self.in_ptrs = (C.POINTER(C.c_float) * 1)(self.in_buf_arr.ctypes.data_as(C.POINTER(C.c_float)))
        self.out_ptrs = (C.POINTER(C.c_float) * 2)(
            self.out_l.ctypes.data_as(C.POINTER(C.c_float)),
            self.out_r.ctypes.data_as(C.POINTER(C.c_float)),
        )
        self.in_desc = _IPLAudioBuffer(1, BLOCK_FRAMES, self.in_ptrs)
        self.out_desc = _IPLAudioBuffer(2, BLOCK_FRAMES, self.out_ptrs)
        self.name = "open-binaural-steam"

    def render(self, planes: np.ndarray) -> np.ndarray:
        sum_l = np.zeros(BLOCK_FRAMES, dtype=np.float32)
        sum_r = np.zeros(BLOCK_FRAMES, dtype=np.float32)
        for p in range(7):
            np.copyto(self.in_buf_arr, planes[p])
            params = _IPLBinauralEffectParams(self.dirs[p], 1, 1.0, self.hrtf, None)
            self.lib.iplBinauralEffectApply(
                self.effects[p], C.byref(params), C.byref(self.in_desc), C.byref(self.out_desc)
            )
            g = self.gains[p]
            sum_l += self.out_l * g
            sum_r += self.out_r * g
        return soft_limit(np.stack((sum_l, sum_r), axis=1))

    def close(self) -> None:
        for eff in getattr(self, "effects", []):
            if eff:
                self.lib.iplBinauralEffectRelease(C.byref(eff))
        self.effects = []
        if getattr(self, "hrtf", None):
            self.lib.iplHRTFRelease(C.byref(self.hrtf))
            self.hrtf = C.c_void_p()
        if getattr(self, "ctx", None):
            self.lib.iplContextRelease(C.byref(self.ctx))
            self.ctx = C.c_void_p()


def load_config(path: Path | None) -> dict:
    cfg = {
        "center_focus": 0.65,
        "ambience_spread": 0.75,
        "height_lift": 0.65,
        "renderer": "sony-personal",
        "correction": "none",
    }
    if path and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        for k in ("center_focus", "ambience_spread", "height_lift"):
            if k in data:
                v = float(data[k])
                cfg[k] = max(0.0, min(1.0, v)) if math.isfinite(v) else cfg[k]
        if isinstance(data.get("renderer"), str):
            cfg["renderer"] = data["renderer"].strip().lower()
        if isinstance(data.get("correction"), str):
            cfg["correction"] = data["correction"].strip().lower()
    return cfg


def create_renderer(stage_dir: Path, assets_dir: Path, cfg: dict):
    if cfg["renderer"] == "open-binaural":
        try:
            return SteamAudioRenderer(stage_dir / "phonon.dll")
        except Exception as ex:
            print(f"WARN Steam Audio unavailable ({ex}), trying sony-personal", file=sys.stderr, flush=True)
    try:
        return SonyPersonalRenderer(assets_dir, cfg["correction"])
    except Exception as ex:
        print(f"WARN sony-personal unavailable ({ex}), trying Steam Audio", file=sys.stderr, flush=True)
        return SteamAudioRenderer(stage_dir / "phonon.dll")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("../experimental-stft"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path, default=Path("scnet_cpu.onnx"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    stage_dir = Path(__file__).resolve().parent
    cfg = load_config(args.config)
    model_path = args.model if args.model.is_absolute() else stage_dir / args.model
    assets_dir = args.assets if args.assets.is_absolute() else (stage_dir / args.assets).resolve()

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, args.threads)
    so.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    renderer = create_renderer(stage_dir, assets_dir, cfg)

    focus = cfg["center_focus"]
    spread = cfg["ambience_spread"]
    lift = cfg["height_lift"]

    # Queues for asynchronous 4-stem AI inference
    in_q: queue.Queue[np.ndarray | None] = queue.Queue()
    out_lock = threading.Lock()
    ready_chunks: list[np.ndarray] = []  # list of (7, N_48k)
    stop_event = threading.Event()
    stats = {"ai_chunks": 0, "ai_avg_s": 0.0, "ai_total_s": 0.0}

    def ai_worker() -> None:
        buf_44k = np.zeros((2, 0), dtype=np.float32)
        prev_tail_44k: np.ndarray | None = None  # (7, OVERLAP_SAMPLES)
        fade_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, OVERLAP_SAMPLES, dtype=np.float32)))[None, :]
        fade_out = 1.0 - fade_in

        while not stop_event.is_set():
            try:
                item = in_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            # Resample 48 kHz -> 44.1 kHz (2, N)
            r44 = resample_poly(item, 147, 160, axis=1).astype(np.float32, copy=False)
            buf_44k = np.concatenate((buf_44k, r44), axis=1)

            while buf_44k.shape[1] >= SEG_SAMPLES and not stop_event.is_set():
                seg = buf_44k[:, :SEG_SAMPLES]
                buf_44k = buf_44k[:, STEP_SAMPLES:]

                t0 = time.perf_counter()
                spec_in, mean, std = stft_scnet(seg)
                out_spec = session.run(["stems_spec"], {"mix_spec": spec_in})[0]
                stems = istft_scnet(out_spec, mean, std)
                planes_44k = stems_to_seven_planes(stems, focus, spread, lift)
                dt = time.perf_counter() - t0
                stats["ai_chunks"] += 1
                stats["ai_total_s"] += dt
                stats["ai_avg_s"] = stats["ai_total_s"] / stats["ai_chunks"]

                # Smooth raised-cosine crossfade across chunk boundary
                if prev_tail_44k is not None:
                    blended = prev_tail_44k * fade_out + planes_44k[:, :OVERLAP_SAMPLES] * fade_in
                    emit_44k = np.concatenate((blended, planes_44k[:, OVERLAP_SAMPLES:STEP_SAMPLES]), axis=1)
                else:
                    emit_44k = planes_44k[:, :STEP_SAMPLES]
                prev_tail_44k = planes_44k[:, STEP_SAMPLES:SEG_SAMPLES].copy()

                emit_48k = resample_poly(emit_44k, 160, 147, axis=1).astype(np.float32, copy=False)
                with out_lock:
                    ready_chunks.append(emit_48k)

                print(
                    f"AI_CHUNK #{stats['ai_chunks']} time={dt:.2f}s ready_s={emit_48k.shape[1]/SAMPLE_RATE_IO:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )

    worker = threading.Thread(target=ai_worker, name="scnet-ai", daemon=True)
    worker.start()

    print(
        f"READY engine=scnet-ai-stems renderer={renderer.name} correction={cfg['correction']} "
        f"rate={SAMPLE_RATE_IO} channels=2 format=f32le block={BLOCK_FRAMES} threads={args.threads} "
        f"center_focus={focus:.2f} ambience_spread={spread:.2f} height_lift={lift:.2f}",
        file=sys.stderr,
        flush=True,
    )

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    accum_in: list[np.ndarray] = []
    accum_frames = 0
    BATCH_FEED_FRAMES = 48_000 // 2  # feed worker every 0.5 s

    out_ring = np.zeros((7, 0), dtype=np.float32)
    ai_active = False
    blocks = 0

    try:
        while True:
            raw = bytearray()
            while len(raw) < BLOCK_BYTES:
                chunk = stdin.read(BLOCK_BYTES - len(raw))
                if not chunk:
                    break
                raw.extend(chunk)
            if not raw:
                break
            received = len(raw)
            if received % 8 != 0:
                raise ValueError("Incomplete stereo f32le frame at EOF")
            if received < BLOCK_BYTES:
                raw.extend(bytes(BLOCK_BYTES - received))

            stereo = np.frombuffer(raw, dtype="<f4").reshape(BLOCK_FRAMES, 2)
            accum_in.append(stereo.T.copy())
            accum_frames += BLOCK_FRAMES
            if accum_frames >= BATCH_FEED_FRAMES:
                in_q.put(np.concatenate(accum_in, axis=1))
                accum_in.clear()
                accum_frames = 0

            # Pull any completed AI 7-plane chunks into the output ring buffer
            with out_lock:
                if ready_chunks:
                    out_ring = np.concatenate([out_ring, *ready_chunks], axis=1)
                    ready_chunks.clear()

            if out_ring.shape[1] >= BLOCK_FRAMES:
                planes = np.ascontiguousarray(out_ring[:, :BLOCK_FRAMES], dtype=np.float32)
                out_ring = out_ring[:, BLOCK_FRAMES:]
                if not ai_active:
                    # Smooth 21 ms fade from direct live fallback into AI stems
                    fb = live_fallback_seven(stereo, focus, spread, lift)
                    alpha = np.linspace(0.0, 1.0, BLOCK_FRAMES, dtype=np.float32)[None, :]
                    planes = np.ascontiguousarray(fb * (1.0 - alpha) + planes * alpha, dtype=np.float32)
                    ai_active = True
            else:
                planes = live_fallback_seven(stereo, focus, spread, lift)

            out_stereo = renderer.render(planes)
            out_bytes = out_stereo.astype("<f4", copy=False).tobytes()[:received]
            stdout.write(out_bytes)
            stdout.flush()
            blocks += 1

            if received < BLOCK_BYTES:
                break
    finally:
        stop_event.set()
        in_q.put(None)
        worker.join(timeout=1.0)
        renderer.close()

    print(
        f"RESULT engine=scnet-ai-stems renderer={renderer.name} blocks={blocks} "
        f"ai_chunks={stats['ai_chunks']} ai_avg_s={stats['ai_avg_s']:.2f}",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
