use crate::config::{BLOCK_FRAMES, SAMPLE_RATE};
use crate::planes::{PLANE_COUNT, SevenPlanes};
use crate::renderers::BinauralRenderer;
use libloading::Library;
use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

const STEAMAUDIO_VERSION: u32 = (4 << 16) | (8 << 8) | 1; // v4.8.1
const IPL_SIMDLEVEL_AVX2: i32 = 3;
const IPL_HRTFTYPE_DEFAULT: i32 = 0;
const IPL_HRTFNORMTYPE_RMS: i32 = 1;
const IPL_HRTFINTERPOLATION_BILINEAR: i32 = 1;

#[repr(C)]
struct IPLContextSettings {
    version: u32,
    log_callback: *const c_void,
    allocate_callback: *const c_void,
    free_callback: *const c_void,
    simd_level: i32,
    flags: u32,
}

#[repr(C)]
struct IPLAudioSettings {
    sampling_rate: i32,
    frame_size: i32,
}

#[repr(C)]
struct IPLHRTFSettings {
    hrtf_type: i32,
    sofa_file_name: *const c_char,
    sofa_data: *const u8,
    sofa_data_size: c_int,
    volume: f32,
    norm_type: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IPLVector3 {
    x: f32,
    y: f32,
    z: f32,
}

#[repr(C)]
struct IPLBinauralEffectSettings {
    hrtf: *mut c_void,
}

#[repr(C)]
struct IPLBinauralEffectParams {
    direction: IPLVector3,
    interpolation: i32,
    spatial_blend: f32,
    hrtf: *mut c_void,
    peak_delays: *mut f32,
}

#[repr(C)]
struct IPLAudioBuffer {
    num_channels: i32,
    num_samples: i32,
    data: *mut *mut f32,
}

type FnContextCreate = unsafe extern "system" fn(*mut IPLContextSettings, *mut *mut c_void) -> i32;
type FnContextRelease = unsafe extern "system" fn(*mut *mut c_void);
type FnHRTFCreate = unsafe extern "system" fn(
    *mut c_void,
    *mut IPLAudioSettings,
    *mut IPLHRTFSettings,
    *mut *mut c_void,
) -> i32;
type FnHRTFRelease = unsafe extern "system" fn(*mut *mut c_void);
type FnBinauralCreate = unsafe extern "system" fn(
    *mut c_void,
    *mut IPLAudioSettings,
    *mut IPLBinauralEffectSettings,
    *mut *mut c_void,
) -> i32;
type FnBinauralRelease = unsafe extern "system" fn(*mut *mut c_void);
type FnBinauralApply = unsafe extern "system" fn(
    *mut c_void,
    *mut IPLBinauralEffectParams,
    *mut IPLAudioBuffer,
    *mut IPLAudioBuffer,
) -> i32;

/// Virtual 7-speaker layout: `(azimuth_deg CCW from front, elevation_deg, gain)`.
const SPEAKER_LAYOUT: [(f32, f32, f32); PLANE_COUNT] = [
    (0.0, 0.0, 0.56),    // C
    (30.0, 0.0, 0.62),   // FL
    (-30.0, 0.0, 0.62),  // FR
    (110.0, 0.0, 0.54),  // SL
    (-110.0, 0.0, 0.54), // SR
    (35.0, 35.0, 0.50),  // TFL
    (-35.0, 35.0, 0.50), // TFR
];

/// Converts `(azimuth_deg CCW from front, elevation_deg)` to Steam Audio's
/// right-handed coordinate system (`+x` = right, `+y` = up, `-z` = forward).
fn steam_dir(az_deg: f32, el_deg: f32) -> IPLVector3 {
    let az = az_deg.to_radians();
    let el = el_deg.to_radians();
    let cos_el = el.cos();
    IPLVector3 {
        x: -az.sin() * cos_el,
        y: el.sin(),
        z: -az.cos() * cos_el,
    }
}

/// Real measured, diffuse-field-equalized KEMAR HRTF renderer powered by
/// Valve Steam Audio v4.8.1 (`phonon.dll`, Apache-2.0) plus a subtle 4-channel
/// Hadamard FDN early-reflection room for convincing out-of-head externalization.
pub struct SteamAudioRenderer {
    _lib: Library,
    context: *mut c_void,
    hrtf: *mut c_void,
    effects: [*mut c_void; PLANE_COUNT],
    dirs: [IPLVector3; PLANE_COUNT],
    gains: [f32; PLANE_COUNT],
    fn_ctx_release: FnContextRelease,
    fn_hrtf_release: FnHRTFRelease,
    fn_bin_release: FnBinauralRelease,
    fn_bin_apply: FnBinauralApply,
    // Preallocated scratch buffers (deinterleaved as required by Steam Audio).
    in_mono: [f32; BLOCK_FRAMES],
    out_l: [f32; BLOCK_FRAMES],
    out_r: [f32; BLOCK_FRAMES],
    room: RoomFdn,
}

impl SteamAudioRenderer {
    pub fn find_and_load(assets_dir: &Path) -> Result<Self, String> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            candidates.push(dir.join("phonon.dll"));
        }
        candidates.push(PathBuf::from("phonon.dll"));
        candidates.push(assets_dir.join("phonon.dll"));
        candidates.push(assets_dir.join("..").join("spatial-compass-dirac").join("phonon.dll"));

        let dll = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| "phonon.dll not found next to executable or in assets".to_string())?;
        Self::load(&dll)
    }

    pub fn load(dll_path: &Path) -> Result<Self, String> {
        // SAFETY: `phonon.dll` matches Steam Audio v4.8.1 `phonon.h` ABI verified directly.
        let lib = unsafe { Library::new(dll_path) }
            .map_err(|e| format!("failed loading {}: {e}", dll_path.display()))?;

        let fn_ctx_create: FnContextCreate = *unsafe { lib.get(b"iplContextCreate\0") }
            .map_err(|e| format!("missing iplContextCreate: {e}"))?;
        let fn_ctx_release: FnContextRelease = *unsafe { lib.get(b"iplContextRelease\0") }
            .map_err(|e| format!("missing iplContextRelease: {e}"))?;
        let fn_hrtf_create: FnHRTFCreate = *unsafe { lib.get(b"iplHRTFCreate\0") }
            .map_err(|e| format!("missing iplHRTFCreate: {e}"))?;
        let fn_hrtf_release: FnHRTFRelease = *unsafe { lib.get(b"iplHRTFRelease\0") }
            .map_err(|e| format!("missing iplHRTFRelease: {e}"))?;
        let fn_bin_create: FnBinauralCreate = *unsafe { lib.get(b"iplBinauralEffectCreate\0") }
            .map_err(|e| format!("missing iplBinauralEffectCreate: {e}"))?;
        let fn_bin_release: FnBinauralRelease = *unsafe { lib.get(b"iplBinauralEffectRelease\0") }
            .map_err(|e| format!("missing iplBinauralEffectRelease: {e}"))?;
        let fn_bin_apply: FnBinauralApply = *unsafe { lib.get(b"iplBinauralEffectApply\0") }
            .map_err(|e| format!("missing iplBinauralEffectApply: {e}"))?;

        let mut ctx_settings = IPLContextSettings {
            version: STEAMAUDIO_VERSION,
            log_callback: ptr::null(),
            allocate_callback: ptr::null(),
            free_callback: ptr::null(),
            simd_level: IPL_SIMDLEVEL_AVX2,
            flags: 0,
        };
        let mut context: *mut c_void = ptr::null_mut();
        let err = unsafe { fn_ctx_create(&mut ctx_settings, &mut context) };
        if err != 0 || context.is_null() {
            return Err(format!("iplContextCreate failed: error {err}"));
        }

        let mut audio_settings = IPLAudioSettings {
            sampling_rate: SAMPLE_RATE as i32,
            frame_size: BLOCK_FRAMES as i32,
        };
        let mut hrtf_settings = IPLHRTFSettings {
            hrtf_type: IPL_HRTFTYPE_DEFAULT,
            sofa_file_name: ptr::null(),
            sofa_data: ptr::null(),
            sofa_data_size: 0,
            volume: 1.0,
            norm_type: IPL_HRTFNORMTYPE_RMS,
        };
        let mut hrtf: *mut c_void = ptr::null_mut();
        let err = unsafe { fn_hrtf_create(context, &mut audio_settings, &mut hrtf_settings, &mut hrtf) };
        if err != 0 || hrtf.is_null() {
            unsafe { fn_ctx_release(&mut context) };
            return Err(format!("iplHRTFCreate failed: error {err}"));
        }

        let mut effects = [ptr::null_mut(); PLANE_COUNT];
        for (idx, slot) in effects.iter_mut().enumerate() {
            let mut eff_settings = IPLBinauralEffectSettings { hrtf };
            let err = unsafe { fn_bin_create(context, &mut audio_settings, &mut eff_settings, slot) };
            if err != 0 || slot.is_null() {
                for created in effects.iter_mut().take(idx) {
                    if !created.is_null() {
                        unsafe { fn_bin_release(created) };
                    }
                }
                unsafe {
                    fn_hrtf_release(&mut hrtf);
                    fn_ctx_release(&mut context);
                }
                return Err(format!("iplBinauralEffectCreate[{idx}] failed: error {err}"));
            }
        }

        let mut dirs = [IPLVector3 { x: 0.0, y: 0.0, z: -1.0 }; PLANE_COUNT];
        let mut gains = [0.0f32; PLANE_COUNT];
        for (p, &(az, el, g)) in SPEAKER_LAYOUT.iter().enumerate() {
            dirs[p] = steam_dir(az, el);
            gains[p] = g;
        }

        Ok(Self {
            _lib: lib,
            context,
            hrtf,
            effects,
            dirs,
            gains,
            fn_ctx_release,
            fn_hrtf_release,
            fn_bin_release,
            fn_bin_apply,
            in_mono: [0.0; BLOCK_FRAMES],
            out_l: [0.0; BLOCK_FRAMES],
            out_r: [0.0; BLOCK_FRAMES],
            room: RoomFdn::new(),
        })
    }
}

impl BinauralRenderer for SteamAudioRenderer {
    fn name(&self) -> &'static str {
        "open-binaural-steam"
    }

    fn render(
        &mut self,
        planes: &SevenPlanes,
        out: &mut [[f32; 2]; BLOCK_FRAMES],
    ) -> Result<(), String> {
        let mut sum_l = [0.0f32; BLOCK_FRAMES];
        let mut sum_r = [0.0f32; BLOCK_FRAMES];
        let mut room_in_l = [0.0f32; BLOCK_FRAMES];
        let mut room_in_r = [0.0f32; BLOCK_FRAMES];

        for p in 0..PLANE_COUNT {
            self.in_mono.copy_from_slice(&planes.data[p]);
            let mut in_ptrs = [self.in_mono.as_mut_ptr()];
            let mut out_ptrs = [self.out_l.as_mut_ptr(), self.out_r.as_mut_ptr()];
            let mut in_buf = IPLAudioBuffer {
                num_channels: 1,
                num_samples: BLOCK_FRAMES as i32,
                data: in_ptrs.as_mut_ptr(),
            };
            let mut out_buf = IPLAudioBuffer {
                num_channels: 2,
                num_samples: BLOCK_FRAMES as i32,
                data: out_ptrs.as_mut_ptr(),
            };
            let mut params = IPLBinauralEffectParams {
                direction: self.dirs[p],
                interpolation: IPL_HRTFINTERPOLATION_BILINEAR,
                spatial_blend: 1.0,
                hrtf: self.hrtf,
                peak_delays: ptr::null_mut(),
            };
            let _ = unsafe { (self.fn_bin_apply)(self.effects[p], &mut params, &mut in_buf, &mut out_buf) };

            let g = self.gains[p];
            let rw = if p >= 3 { 0.42 } else { 0.14 };
            for i in 0..BLOCK_FRAMES {
                let l = self.out_l[i] * g;
                let r = self.out_r[i] * g;
                sum_l[i] += l;
                sum_r[i] += r;
                room_in_l[i] += l * rw;
                room_in_r[i] += r * rw;
            }
        }

        // Gentle studio early reflections so Steam Audio's anechoic KEMAR HRTF
        // externalizes cleanly outside the head.
        for (i, frame) in out.iter_mut().enumerate() {
            let (rl, rr) = self.room.process(room_in_l[i], room_in_r[i]);
            frame[0] = soft_limit(sum_l[i] + rl * 0.14);
            frame[1] = soft_limit(sum_r[i] + rr * 0.14);
        }
        Ok(())
    }
}

impl Drop for SteamAudioRenderer {
    fn drop(&mut self) {
        for eff in &mut self.effects {
            if !eff.is_null() {
                unsafe { (self.fn_bin_release)(eff) };
                *eff = ptr::null_mut();
            }
        }
        if !self.hrtf.is_null() {
            unsafe { (self.fn_hrtf_release)(&mut self.hrtf) };
            self.hrtf = ptr::null_mut();
        }
        if !self.context.is_null() {
            unsafe { (self.fn_ctx_release)(&mut self.context) };
            self.context = ptr::null_mut();
        }
    }
}

/// Picks Steam Audio (`phonon.dll` v4.8.1) when available, falling back to the
/// pure-Rust analytical renderer only if `phonon.dll` is missing.
pub fn create_best(assets_dir: &Path) -> Box<dyn BinauralRenderer> {
    match SteamAudioRenderer::find_and_load(assets_dir) {
        Ok(r) => Box::new(r),
        Err(err) => {
            eprintln!("WARN Steam Audio unavailable ({err}); falling back to analytical open-binaural");
            Box::new(AnalyticalFallbackRenderer::new())
        }
    }
}

/// Compact 4-channel Hadamard Feedback Delay Network (FDN) giving subtle early
/// room reflections (~180 ms RT60) so the binaural field externalizes outside the head.
struct RoomFdn {
    lines: [Vec<f32>; 4],
    idx: [usize; 4],
    lp: [f32; 4],
    feedback: f32,
}

impl RoomFdn {
    fn new() -> Self {
        let lens = [373, 521, 709, 929];
        Self {
            lines: [
                vec![0.0; lens[0]],
                vec![0.0; lens[1]],
                vec![0.0; lens[2]],
                vec![0.0; lens[3]],
            ],
            idx: [0; 4],
            lp: [0.0; 4],
            feedback: 0.40,
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let mut r = [0.0f32; 4];
        for (c, out_r) in r.iter_mut().enumerate() {
            let raw = self.lines[c][self.idx[c]];
            self.lp[c] = 0.65 * raw + 0.35 * self.lp[c];
            *out_r = self.lp[c];
        }
        let h0 = 0.5 * (r[0] + r[1] + r[2] + r[3]);
        let h1 = 0.5 * (r[0] - r[1] + r[2] - r[3]);
        let h2 = 0.5 * (r[0] + r[1] - r[2] - r[3]);
        let h3 = 0.5 * (r[0] - r[1] - r[2] + r[3]);
        let ins = [in_l, in_r, 0.7 * in_l - 0.3 * in_r, 0.7 * in_r - 0.3 * in_l];
        let mixed = [h0, h1, h2, h3];
        for c in 0..4 {
            self.lines[c][self.idx[c]] = ins[c] + mixed[c] * self.feedback;
            self.idx[c] += 1;
            if self.idx[c] == self.lines[c].len() {
                self.idx[c] = 0;
            }
        }
        (0.55 * r[0] + 0.45 * r[2], 0.55 * r[1] + 0.45 * r[3])
    }
}

/// Minimal pure-Rust fallback kept only for environments without `phonon.dll`.
struct AnalyticalFallbackRenderer {
    room: RoomFdn,
}

impl AnalyticalFallbackRenderer {
    fn new() -> Self {
        Self { room: RoomFdn::new() }
    }
}

impl BinauralRenderer for AnalyticalFallbackRenderer {
    fn name(&self) -> &'static str {
        "open-binaural-fallback"
    }

    fn render(
        &mut self,
        planes: &SevenPlanes,
        out: &mut [[f32; 2]; BLOCK_FRAMES],
    ) -> Result<(), String> {
        for (i, frame) in out.iter_mut().enumerate() {
            let l = planes.data[0][i] * 0.45
                + planes.data[1][i] * 0.65
                + planes.data[3][i] * 0.50
                + planes.data[5][i] * 0.42;
            let r = planes.data[0][i] * 0.45
                + planes.data[2][i] * 0.65
                + planes.data[4][i] * 0.50
                + planes.data[6][i] * 0.42;
            let (rl, rr) = self.room.process(l * 0.3, r * 0.3);
            frame[0] = soft_limit(l + rl * 0.16);
            frame[1] = soft_limit(r + rr * 0.16);
        }
        Ok(())
    }
}

/// Smooth soft-knee limiter guaranteeing finite output strictly within `[-0.98, 0.98]`.
#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    const CEILING: f32 = 0.98;
    const KNEE: f32 = 0.80;
    let abs = x.abs();
    if abs <= KNEE {
        x
    } else {
        let excess = abs - KNEE;
        let compressed = KNEE + (CEILING - KNEE) * (excess / (CEILING - KNEE)).tanh();
        x.signum() * compressed
    }
}
