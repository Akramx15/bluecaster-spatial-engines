use crate::config::{BLOCK_FRAMES, Config};
use crate::planes::{
    NUM_BINS, PLANE_C, PLANE_FL, PLANE_FR, PLANE_SL, PLANE_SR, PLANE_TFL, PLANE_TFR, SevenPlanes,
    StftSevenPlane, UpmixerEngine, freq_ramp,
};
use rustfft::num_complex::Complex;
use std::f32::consts::{FRAC_PI_2, PI};

/// COMPASS / DirAC 3D covariance-domain active upmixer.
///
/// Tracks a recursively smoothed 2×2 spatial covariance matrix `C(k,t)` per STFT bin,
/// estimates inter-channel coherence (ICC), diffuseness `psi ∈ [0, 1]`, and direction-of-arrival
/// azimuth `theta ∈ [-pi/2, pi/2]`. The direct component `(1 - psi)` is steered cleanly across
/// `FL / C / FR` while the diffuse component `psi` feeds decorrelated surround (`SL / SR`) and
/// elevated height (`TFL / TFR`) planes.
pub struct CompassDirac {
    stft: StftSevenPlane,
    c_ll: [f32; NUM_BINS],
    c_rr: [f32; NUM_BINS],
    c_lr: [Complex<f32>; NUM_BINS],
    height_weight: [f32; NUM_BINS],
    bass_mask: [f32; NUM_BINS],
}

impl CompassDirac {
    pub fn new() -> Self {
        let mut height_weight = [0.0f32; NUM_BINS];
        let mut bass_mask = [0.0f32; NUM_BINS];
        for k in 0..NUM_BINS {
            // Smooth roll-in above 600 Hz so low-end stays grounded on the horizon.
            height_weight[k] = freq_ramp(k, 500.0, 2200.0);
            bass_mask[k] = 1.0 - freq_ramp(k, 100.0, 220.0);
        }
        Self {
            stft: StftSevenPlane::new(),
            c_ll: [0.0; NUM_BINS],
            c_rr: [0.0; NUM_BINS],
            c_lr: [Complex::new(0.0, 0.0); NUM_BINS],
            height_weight,
            bass_mask,
        }
    }
}

impl UpmixerEngine for CompassDirac {
    fn process(&mut self, stereo: &[[f32; 2]; BLOCK_FRAMES], cfg: &Config) -> SevenPlanes {
        let alpha = 0.22f32; // ~45 ms smoothing across 512-sample hops at 48 kHz
        let focus = cfg.center_focus;
        let spread = cfg.ambience_spread;
        let lift = cfg.height_lift;

        let c_ll = &mut self.c_ll;
        let c_rr = &mut self.c_rr;
        let c_lr = &mut self.c_lr;
        let height_weight = &self.height_weight;
        let bass_mask = &self.bass_mask;

        self.stft.process_block(stereo, |k, l, r, out| {
            let p_l = l.norm_sqr();
            let p_r = r.norm_sqr();
            let cross = l * r.conj();

            c_ll[k] += alpha * (p_l - c_ll[k]);
            c_rr[k] += alpha * (p_r - c_rr[k]);
            c_lr[k] = c_lr[k] + (cross - c_lr[k]) * alpha;

            let eps = 1e-10f32;
            let energy = c_ll[k] + c_rr[k] + eps;
            let geom = (c_ll[k] * c_rr[k]).sqrt() + eps;
            let re_icc = (c_lr[k].re / geom).clamp(-1.0, 1.0);
            let abs_icc = (c_lr[k].norm() / geom).clamp(0.0, 1.0);

            // Anti-phase content raises diffuseness so out-of-phase ambience spreads behind.
            let phase_diff = 0.5 * (1.0 - re_icc);
            let psi = ((1.0 - abs_icc) * 0.65 + phase_diff * 0.75).clamp(0.0, 1.0);
            let direct_w = (1.0 - psi).sqrt() * (1.0 - bass_mask[k]) + bass_mask[k];
            let diffuse_w = (psi * (1.0 - bass_mask[k])).sqrt();

            // DOA azimuth angle: -pi/2 (right) .. 0 (center) .. +pi/2 (left).
            let balance = ((c_ll[k] - c_rr[k]) / energy).clamp(-1.0, 1.0);
            let theta = balance * FRAC_PI_2;
            let center_affinity = theta.cos().powf(1.5 + 1.5 * focus) * re_icc.max(0.0).sqrt();

            // Direct steering across FL / C / FR using power-preserving weights.
            let mono = (l + r) * 0.5;
            let side = (l - r) * 0.5;
            let g_c = center_affinity * (0.45 + 0.55 * focus);
            let front_rem = (1.0 - 0.5 * g_c).clamp(0.25, 1.0);

            let direct_c = mono * (g_c * direct_w);
            let direct_l = l * (front_rem * direct_w);
            let direct_r = r * (front_rem * direct_w);

            // Diffuse surround extraction (ambient side + mild anti-correlated mid bed).
            let amb_l = side + mono * (0.28 * phase_diff);
            let amb_r = -side + mono * (0.28 * phase_diff);
            let surr_gain = (0.35 + 0.65 * spread) * diffuse_w;
            let height_gain = (0.55 * lift) * height_weight[k] * diffuse_w;

            // Subtle energy-balanced cross-fade into the surround & height field.
            let s_l = amb_l * surr_gain;
            let s_r = amb_r * surr_gain;
            let h_l = (amb_l * 0.8 + l * 0.2 * psi) * height_gain;
            let h_r = (amb_r * 0.8 + r * 0.2 * psi) * height_gain;

            // Keep bass anchored in FL/FR (and subtle C).
            let bass_c = mono * (0.35 * bass_mask[k] * focus);

            // Slight phase rotation on height plane enhances vertical envelopment.
            let j_rot = Complex::new((PI * 0.25).cos(), (PI * 0.25).sin());

            out[PLANE_C] = direct_c + bass_c;
            out[PLANE_FL] = direct_l + l * (0.18 * (1.0 - spread) * diffuse_w);
            out[PLANE_FR] = direct_r + r * (0.18 * (1.0 - spread) * diffuse_w);
            out[PLANE_SL] = s_l;
            out[PLANE_SR] = s_r;
            out[PLANE_TFL] = h_l * j_rot;
            out[PLANE_TFR] = h_r * j_rot.conj();
        })
    }
}

