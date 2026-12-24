#!/usr/bin/env python3
"""Stage 5: AI 4-Stem 3D Spatializer using dynamic SCNet (rostrumstudios/scnet, MIT,
ONNX Runtime CPU) -> 7-Plane -> Sony Personal (libxm6_experimental.dll) or
Valve Steam Audio v4.8.1 (phonon.dll).

Strict constant-latency FIFO architecture:
  Never switches between live un-delayed audio and delayed AI audio, eliminating
  all forward/backward time jumps. Emits brief clean silence while priming the
  first chunk + safety cushion, then streams 4-stem separated audio strictly in
  monotonic sample order.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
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

# Dynamic SCNet contract (rostrumstudios/scnet, MIT; benchmarked optimal on i5-1235U @ threads=8)
N_FFT = 4096
HOP_LEN = 1024
TIME_FRAMES = 128                              # even frame count required by SCNet RFFT
SEG_SAMPLES = (TIME_FRAMES - 1) * HOP_LEN      # 130,048 samples (~2.95 s @ 44.1 kHz)
STEP_FRAMES = 96                               # 25% overlap (75% step)
STEP_SAMPLES = STEP_FRAMES * HOP_LEN           # 98,304 samples (~2.23 s @ 44.1 kHz)
OVERLAP_SAMPLES = SEG_SAMPLES - STEP_SAMPLES   # 31,744 samples (~0.72 s smooth crossfade)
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
    """waveform: (2, SEG_SAMPLES) float32 -> normalized (1, 4, 2049, TIME_FRAMES) float32."""
    half = N_FFT // 2
    centered = np.pad(waveform, ((0, 0), (half, half)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, N_FFT, axis=1)[:, ::HOP_LEN, :]
    spec_c = (np.fft.rfft(frames, n=N_FFT, axis=-1) / SQRT_NFFT).astype(np.complex64)
    spec_c = np.transpose(spec_c, (0, 2, 1))  # (2, 2049, TIME_FRAMES)
    spec = np.empty((1, 4, spec_c.shape[1], TIME_FRAMES), dtype=np.float32)
    spec[0, 0] = spec_c[0].real
    spec[0, 1] = spec_c[0].imag
    spec[0, 2] = spec_c[1].real
    spec[0, 3] = spec_c[1].imag
    mean = float(spec.mean())
    std = float(spec.std(ddof=1))
    norm = (spec - mean) / (1e-5 + std)
    return norm, mean, std


def istft_scnet(y: np.ndarray, mean: float, std: float) -> np.ndarray:
    """y: (8, 2049, TIME_FRAMES, 2) -> (4, 2, SEG_SAMPLES) float32."""
    y_dn = y * std + mean
    padded_len = (TIME_FRAMES - 1) * HOP_LEN + N_FFT
    win_sum = np.zeros(padded_len, dtype=np.float32)
    for k in range(TIME_FRAMES):
        win_sum[k * HOP_LEN : k * HOP_LEN + N_FFT] += 1.0
    win_sum = np.maximum(win_sum, 1e-6)

    half = N_FFT // 2
    stems = np.empty((4, 2, SEG_SAMPLES), dtype=np.float32)
    for src in range(4):
        for ch in range(2):
            idx = src * 2 + ch
            c = np.transpose(y_dn[idx, :, :, 0] + 1j * y_dn[idx, :, :, 1], (1, 0))
            tf = (np.fft.irfft(c, n=N_FFT, axis=-1) * SQRT_NFFT).astype(np.float32)
            acc = np.zeros(padded_len, dtype=np.float32)
            for k in range(TIME_FRAMES):
                s = k * HOP_LEN
                acc[s : s + N_FFT] += tf[k]
            acc /= win_sum
            stems[src, ch] = acc[half : half + SEG_SAMPLES]
    return stems


def simple_decorrelate(sig: np.ndarray, shift: int) -> np.ndarray:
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

    sg = 0.35 + 0.70 * spread
    sl_plane = simple_decorrelate((other_l * 0.65 + other_s * 0.45 + drums_s * 0.35) * sg, 397)
    sr_plane = simple_decorrelate((other_r * 0.65 - other_s * 0.45 - drums_s * 0.35) * sg, 509)

    hg = 0.55 * lift
    tfl_plane = simple_decorrelate((other_l * 0.75 + drums_l * 0.20 + voc_m * 0.12) * hg, 673)
    tfr_plane = simple_decorrelate((other_r * 0.75 + drums_r * 0.20 + voc_m * 0.12) * hg, 769)

    return np.ascontiguousarray(
        np.stack((c_plane, fl_plane, fr_plane, sl_plane, sr_plane, tfl_plane, tfr_plane)),
        dtype=np.float32,
    )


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
        hs = _IPLHRTFSettings(0, None, None, 0, 1.0, 1)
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
    parser.add_argument("--model", type=Path, default=Path("scnet.onnx"))
    parser.add_argument("--threads", type=int, default=8)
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

    # Strict constant-latency FIFO queues
    in_q: queue.Queue[np.ndarray | None] = queue.Queue()
    out_lock = threading.Lock()
    ready_chunks: list[np.ndarray] = []
    stop_event = threading.Event()
    stats = {"ai_chunks": 0, "ai_avg_s": 0.0, "ai_total_s": 0.0, "underruns": 0}

    # Safety hold after AI chunk #1 lands so chunk #2 always finishes early (~0.75 s cushion).
    START_HOLD_BLOCKS = 35  # 35 * 1024 / 48000 ≈ 0.75 s

    def ai_worker() -> None:
        # Keep raw 48 kHz input buffer and resample whole overlapping chunks cleanly.
        buf_44k = np.zeros((2, 0), dtype=np.float32)
        prev_tail_44k: np.ndarray | None = None
        fade_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, OVERLAP_SAMPLES, dtype=np.float32)))[None, :]
        fade_out = 1.0 - fade_in
        # Track fractional resample remainder seamlessly by buffering 48 kHz in multiples of 160!
        buf_48k = np.zeros((2, 0), dtype=np.float32)

        while not stop_event.is_set():
            try:
                item = in_q.get(timeout=0.02)
            except queue.Empty:
                continue
            if item is None:
                break
            buf_48k = np.concatenate((buf_48k, item), axis=1)
            # Exact integer block resampling ratio: 160 @ 48kHz -> 147 @ 44.1kHz (zero drift!)
            avail_groups = buf_48k.shape[1] // 160
            if avail_groups > 0:
                take = avail_groups * 160
                r44 = resample_poly(buf_48k[:, :take], 147, 160, axis=1).astype(np.float32, copy=False)
                buf_48k = buf_48k[:, take:]
                buf_44k = np.concatenate((buf_44k, r44), axis=1)

            while buf_44k.shape[1] >= SEG_SAMPLES and not stop_event.is_set():
                seg = buf_44k[:, :SEG_SAMPLES]
                buf_44k = buf_44k[:, STEP_SAMPLES:]

                t0 = time.perf_counter()
                spec_in, mean, std = stft_scnet(seg)
                out_y = session.run(["y"], {"spec": spec_in})[0]
                stems = istft_scnet(out_y, mean, std)
                planes_44k = stems_to_seven_planes(stems, focus, spread, lift)
                dt = time.perf_counter() - t0

                stats["ai_chunks"] += 1
                stats["ai_total_s"] += dt
                stats["ai_avg_s"] = stats["ai_total_s"] / stats["ai_chunks"]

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
        f"READY engine=scnet-ai-stems-dyn renderer={renderer.name} correction={cfg['correction']} "
        f"rate={SAMPLE_RATE_IO} channels=2 format=f32le block={BLOCK_FRAMES} frames={TIME_FRAMES} "
        f"threads={args.threads} center_focus={focus:.2f} ambience_spread={spread:.2f} height_lift={lift:.2f}",
        file=sys.stderr,
        flush=True,
    )

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # Feed worker every ~0.10 s (5 blocks = 5120 frames) to minimize startup latency.
    FEED_BLOCKS = 5
    accum_in: list[np.ndarray] = []

    out_ring = np.zeros((7, 0), dtype=np.float32)
    silence_planes = np.zeros((7, BLOCK_FRAMES), dtype=np.float32)
    primed = False
    first_chunk_seen = False
    hold_left = START_HOLD_BLOCKS
    blocks = 0
    started_block = -1
    was_starved = False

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
            if len(accum_in) >= FEED_BLOCKS:
                in_q.put(np.concatenate(accum_in, axis=1))
                accum_in.clear()

            with out_lock:
                if ready_chunks:
                    out_ring = np.concatenate([out_ring, *ready_chunks], axis=1)
                    ready_chunks.clear()
                    if not first_chunk_seen:
                        first_chunk_seen = True

            if not primed:
                if first_chunk_seen:
                    if hold_left <= 0:
                        primed = True
                        started_block = blocks
                        print(
                            f"AI_PRIMED block={blocks} delay_s={blocks*BLOCK_FRAMES/SAMPLE_RATE_IO:.2f}s "
                            f"queue_s={out_ring.shape[1]/SAMPLE_RATE_IO:.2f}s",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        hold_left -= 1

            if primed and out_ring.shape[1] >= BLOCK_FRAMES:
                planes = np.ascontiguousarray(out_ring[:, :BLOCK_FRAMES], dtype=np.float32)
                out_ring = out_ring[:, BLOCK_FRAMES:]
                if was_starved:
                    ramp = np.linspace(0.0, 1.0, BLOCK_FRAMES, dtype=np.float32)[None, :]
                    planes = np.ascontiguousarray(planes * ramp, dtype=np.float32)
                    was_starved = False
            else:
                if primed:
                    stats["underruns"] += 1
                    was_starved = True
                # Strict constant-latency FIFO: silence during prime or momentary spike, NEVER live jump!
                planes = silence_planes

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
        f"RESULT engine=scnet-ai-stems-dyn renderer={renderer.name} blocks={blocks} "
        f"primed_block={started_block} ai_chunks={stats['ai_chunks']} "
        f"ai_avg_s={stats['ai_avg_s']:.2f} underruns={stats['underruns']}",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
