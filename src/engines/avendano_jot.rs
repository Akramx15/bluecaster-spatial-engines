use crate::config::{BLOCK_FRAMES, Config};
use crate::planes::{
    NUM_BINS, PLANE_C, PLANE_FL, PLANE_FR, PLANE_SL, PLANE_SR, PLANE_TFL, PLANE_TFR, SevenPlanes,
    StftSevenPlane, UpmixerEngine, freq_ramp,
};

/// Avendano & Jot (2004) / FFmpeg `af_surround`-style frequency-domain 5.1.2 upmixer.
///
/// Computes per-bin similarity `Psi = 2 Re(L R*) / (|L|^2 + |R|^2)` and panning index
/// `Delta = (|L|^2 - |R|^2) / (|L|^2 + |R|^2)` to separate center dialogue/vocals,
/// hard-panned front instruments, diffuse surround ambience, and elevated height energy.
pub struct AvendanoJot {
    stft: StftSevenPlane,
    smooth_psi: [f32; NUM_BINS],
    smooth_delta: [f32; NUM_BINS],
    height_weight: [f32; NUM_BINS],
    bass_mask: [f32; NUM_BINS],
}

impl AvendanoJot {
    pub fn new() -> Self {
        let mut height_weight = [0.0f32; NUM_BINS];
        let mut bass_mask = [0.0f32; NUM_BINS];
        for k in 0..NUM_BINS {
            height_weight[k] = freq_ramp(k, 700.0, 3200.0);
            bass_mask[k] = 1.0 - freq_ramp(k, 90.0, 200.0);
        }
        Self {
            stft: StftSevenPlane::new(),
            smooth_psi: [0.0; NUM_BINS],
            smooth_delta: [0.0; NUM_BINS],
            height_weight,
            bass_mask,
        }
    }
}

impl UpmixerEngine for AvendanoJot {
    fn process(&mut self, stereo: &[[f32; 2]; BLOCK_FRAMES], cfg: &Config) -> SevenPlanes {
        let focus = cfg.center_focus;
        let spread = cfg.ambience_spread;
        let lift = cfg.height_lift;
        let alpha = 0.28f32;

        let smooth_psi = &mut self.smooth_psi;
        let smooth_delta = &mut self.smooth_delta;
        let height_weight = &self.height_weight;
        let bass_mask = &self.bass_mask;

        self.stft.process_block(stereo, |k, l, r, out| {
            let eps = 1e-10f32;
            let p_l = l.norm_sqr();
            let p_r = r.norm_sqr();
            let denom = p_l + p_r + eps;

            let psi_inst = (2.0 * (l * r.conj()).re / denom).clamp(-1.0, 1.0);
            let delta_inst = ((p_l - p_r) / denom).clamp(-1.0, 1.0);

            smooth_psi[k] += alpha * (psi_inst - smooth_psi[k]);
            smooth_delta[k] += alpha * (delta_inst - smooth_delta[k]);

            let psi = smooth_psi[k];
            let delta = smooth_delta[k];
            let bm = bass_mask[k];
            let hw = height_weight[k];

            // Primary / ambient decomposition from similarity index Psi.
            let c_mask = psi.max(0.0) * (1.0 - delta.abs()).powf(1.2 + 1.8 * focus);
            let amb_mask = ((1.0 - psi.max(0.0)) * 0.8 + (-psi).max(0.0) * 0.4).clamp(0.0, 1.0);
            let non_bass = 1.0 - bm;

            let mono = (l + r) * 0.5;
            let side = (l - r) * 0.5;

            // Center carries coherent mid-panned signal scaled by `center_focus`.
            let g_c = c_mask * (0.4 + 0.6 * focus) * non_bass + 0.3 * bm * focus;
            let center = mono * g_c;

            // Front L/R retain panned direct energy minus extracted center.
            let front_trim = (1.0 - 0.5 * c_mask * focus * non_bass).clamp(0.25, 1.0);
            let fl = l * front_trim;
            let fr = r * front_trim;

            // Surround L/R carry ambient and anti-phase energy scaled by `ambience_spread`.
            let surr_g = (0.35 + 0.70 * spread) * amb_mask * non_bass;
            let sl = (side + (l - mono * c_mask) * 0.35) * surr_g;
            let sr = (-side + (r - mono * c_mask) * 0.35) * surr_g;

            // Height TFL/TFR carry upper-band ambient shimmer scaled by `height_lift`.
            let h_g = (0.55 * lift) * hw * amb_mask * non_bass;
            let tfl = (side + l * 0.25) * h_g;
            let tfr = (-side + r * 0.25) * h_g;

            out[PLANE_C] = center;
            out[PLANE_FL] = fl;
            out[PLANE_FR] = fr;
            out[PLANE_SL] = sl;
            out[PLANE_SR] = sr;
            out[PLANE_TFL] = tfl;
            out[PLANE_TFR] = tfr;
        })
    }
}
