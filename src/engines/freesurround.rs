use crate::config::{BLOCK_FRAMES, Config, SAMPLE_RATE};
use crate::planes::{
    DiffuseChain, PLANE_C, PLANE_FL, PLANE_FR, PLANE_SL, PLANE_SR, PLANE_TFL, PLANE_TFR,
    SevenPlanes, UpmixerEngine,
};
use std::f32::consts::PI;

/// 2nd-order Linkwitz-Riley-style biquad filter for clean zero-STFT band splitting.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn lowpass(freq: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * freq / SAMPLE_RATE;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w) * 0.5) / a0,
            b1: (1.0 - cos_w) / a0,
            b2: ((1.0 - cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(freq: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * freq / SAMPLE_RATE;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w) * 0.5) / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: ((1.0 + cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Zero-STFT dynamic matrix steering upmixer (Pro Logic II / Circle Surround style).
///
/// Operates purely in the time domain with zero FFT musical noise or phasiness:
/// - 2-band crossover at 150 Hz keeps bass punchy and centered in the front field.
/// - Smoothed L/R balance (`x`) and Mid/Side correlation (`y`) continuously steer active
///   matrix gains across `C, FL, FR, SL, SR`.
/// - A gentle high-passed ambient extraction feeds `TFL / TFR` scaled by `height_lift`.
pub struct FreeSurround {
    lp_l: Biquad,
    lp_r: Biquad,
    hp_l: Biquad,
    hp_r: Biquad,
    height_hp_l: Biquad,
    height_hp_r: Biquad,
    env_l: f32,
    env_r: f32,
    env_m: f32,
    env_s: f32,
    steer_x: f32,
    steer_y: f32,
    decor_sl: DiffuseChain,
    decor_sr: DiffuseChain,
    decor_tfl: DiffuseChain,
    decor_tfr: DiffuseChain,
}

impl FreeSurround {
    pub fn new() -> Self {
        let q = std::f32::consts::FRAC_1_SQRT_2;
        Self {
            lp_l: Biquad::lowpass(150.0, q),
            lp_r: Biquad::lowpass(150.0, q),
            hp_l: Biquad::highpass(150.0, q),
            hp_r: Biquad::highpass(150.0, q),
            height_hp_l: Biquad::highpass(900.0, q),
            height_hp_r: Biquad::highpass(900.0, q),
            env_l: 0.0,
            env_r: 0.0,
            env_m: 0.0,
            env_s: 0.0,
            steer_x: 0.0,
            steer_y: 0.0,
            decor_sl: DiffuseChain::new(97, 239, 431),
            decor_sr: DiffuseChain::new(127, 281, 499),
            decor_tfl: DiffuseChain::new(163, 337, 577),
            decor_tfr: DiffuseChain::new(191, 389, 647),
        }
    }
}

impl UpmixerEngine for FreeSurround {
    fn process(&mut self, stereo: &[[f32; 2]; BLOCK_FRAMES], cfg: &Config) -> SevenPlanes {
        let mut out = SevenPlanes::default();
        let focus = cfg.center_focus;
        let spread = cfg.ambience_spread;
        let lift = cfg.height_lift;

        // Envelope detector (~12 ms) and smooth steering (~25 ms) at 48 kHz.
        let env_a = 1.0 - (-1.0 / (0.012 * SAMPLE_RATE)).exp();
        let steer_a = 1.0 - (-1.0 / (0.025 * SAMPLE_RATE)).exp();
        let eps = 1e-7f32;

        for (i, &[in_l, in_r]) in stereo.iter().enumerate() {
            let bass_l = self.lp_l.process(in_l);
            let bass_r = self.lp_r.process(in_r);
            let l = self.hp_l.process(in_l);
            let r = self.hp_r.process(in_r);
            let m = 0.5 * (l + r);
            let s = 0.5 * (l - r);

            self.env_l += env_a * (l.abs() - self.env_l);
            self.env_r += env_a * (r.abs() - self.env_r);
            self.env_m += env_a * (m.abs() - self.env_m);
            self.env_s += env_a * (s.abs() - self.env_s);

            // Normalized steering coordinates: x = L/R balance, y = M/S dominance.
            let x_raw = ((self.env_l - self.env_r) / (self.env_l + self.env_r + eps)).clamp(-1.0, 1.0);
            let y_raw = ((self.env_m - self.env_s) / (self.env_m + self.env_s + eps)).clamp(-1.0, 1.0);
            self.steer_x += steer_a * (x_raw - self.steer_x);
            self.steer_y += steer_a * (y_raw - self.steer_y);

            let x = self.steer_x;
            let y = self.steer_y;

            // Active matrix gains (smooth, click-free, zero FFT artifacts).
            let c_steer = y.max(0.0) * (1.0 - x.abs()).clamp(0.0, 1.0);
            let s_steer = ((1.0 - y.max(0.0)) * 0.75 + (-y).max(0.0) * 0.6).clamp(0.0, 1.0);

            let g_c = c_steer * (0.45 + 0.55 * focus);
            let front_trim = (1.0 - 0.50 * g_c).clamp(0.28, 1.0);

            let bass_c = 0.5 * (bass_l + bass_r) * (0.35 * focus);
            let c = m * g_c + bass_c;
            let fl = l * front_trim + bass_l;
            let fr = r * front_trim + bass_r;

            // Surround feeds out-of-phase side + mild differential steering.
            let surr_g = (0.32 + 0.68 * spread) * s_steer;
            let raw_sl = (s + l * (0.20 * x.max(0.0))) * surr_g;
            let raw_sr = (-s + r * (0.20 * (-x).max(0.0))) * surr_g;
            let sl = self.decor_sl.process(raw_sl);
            let sr = self.decor_sr.process(raw_sr);

            // Height extracts high-passed ambient shimmer (>900 Hz).
            let hh_l = self.height_hp_l.process(raw_sl);
            let hh_r = self.height_hp_r.process(raw_sr);
            let h_gain = 0.65 * lift;
            let tfl = self.decor_tfl.process(hh_l * h_gain);
            let tfr = self.decor_tfr.process(hh_r * h_gain);

            out.data[PLANE_C][i] = c;
            out.data[PLANE_FL][i] = fl;
            out.data[PLANE_FR][i] = fr;
            out.data[PLANE_SL][i] = sl;
            out.data[PLANE_SR][i] = sr;
            out.data[PLANE_TFL][i] = tfl;
            out.data[PLANE_TFR][i] = tfr;
        }

        out
    }
}
