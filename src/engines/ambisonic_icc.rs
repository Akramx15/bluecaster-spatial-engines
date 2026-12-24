use crate::config::{BLOCK_FRAMES, Config};
use crate::planes::{
    NUM_BINS, PLANE_C, PLANE_COUNT, PLANE_FL, PLANE_FR, PLANE_SL, PLANE_SR, PLANE_TFL, PLANE_TFR,
    SevenPlanes, StftSevenPlane, UpmixerEngine, freq_ramp,
};
use std::f32::consts::FRAC_1_SQRT_2;

/// First-Order Ambisonics (B-Format W, X, Y, Z) active upmixer (`upmix-rt` style).
///
/// Encodes each STFT bin into 3D FOA `(W, X, Y, Z)` using inter-channel coherence (ICC),
/// azimuth, and diffuseness-weighted elevation, then decodes onto the 7 virtual speaker
/// coordinates via SN3D/max-rE cardioid projections:
/// - `C`   : `(0°, 0°)`
/// - `FL`  : `(+30°, 0°)`
/// - `FR`  : `(-30°, 0°)`
/// - `SL`  : `(+110°, 0°)`
/// - `SR`  : `(-110°, 0°)`
/// - `TFL` : `(+35°, +35°)`
/// - `TFR` : `(-35°, +35°)`
pub struct AmbisonicIcc {
    stft: StftSevenPlane,
    icc_smooth: [f32; NUM_BINS],
    bal_smooth: [f32; NUM_BINS],
    height_weight: [f32; NUM_BINS],
    bass_mask: [f32; NUM_BINS],
    /// Decode matrix `[plane][W, X, Y, Z]`.
    decode: [[f32; 4]; PLANE_COUNT],
}

impl AmbisonicIcc {
    pub fn new() -> Self {
        let mut height_weight = [0.0f32; NUM_BINS];
        let mut bass_mask = [0.0f32; NUM_BINS];
        for k in 0..NUM_BINS {
            height_weight[k] = freq_ramp(k, 600.0, 2800.0);
            bass_mask[k] = 1.0 - freq_ramp(k, 100.0, 210.0);
        }

        // Virtual speaker directions (azimuth deg CCW from front, elevation deg up).
        let dirs: [(f32, f32); PLANE_COUNT] = [
            (0.0, 0.0),     // C
            (30.0, 0.0),    // FL
            (-30.0, 0.0),   // FR
            (110.0, 0.0),   // SL
            (-110.0, 0.0),  // SR
            (35.0, 35.0),   // TFL
            (-35.0, 35.0),  // TFR
        ];
        // Simple energy-normalized first-order projection (max-rE weighted: W=0.5, XYZ=0.775).
        let mut decode = [[0.0f32; 4]; PLANE_COUNT];
        let norm = 0.52f32;
        for (p, &(az_deg, el_deg)) in dirs.iter().enumerate() {
            let az = az_deg.to_radians();
            let el = el_deg.to_radians();
            let x = el.cos() * az.cos();
            let y = el.cos() * az.sin();
            let z = el.sin();
            decode[p] = [0.5 * norm, 0.775 * x * norm, 0.775 * y * norm, 0.85 * z * norm];
        }

        Self {
            stft: StftSevenPlane::new(),
            icc_smooth: [0.0; NUM_BINS],
            bal_smooth: [0.0; NUM_BINS],
            height_weight,
            bass_mask,
            decode,
        }
    }
}

impl UpmixerEngine for AmbisonicIcc {
    fn process(&mut self, stereo: &[[f32; 2]; BLOCK_FRAMES], cfg: &Config) -> SevenPlanes {
        let focus = cfg.center_focus;
        let spread = cfg.ambience_spread;
        let lift = cfg.height_lift;
        let alpha = 0.24f32;

        let icc_smooth = &mut self.icc_smooth;
        let bal_smooth = &mut self.bal_smooth;
        let height_weight = &self.height_weight;
        let bass_mask = &self.bass_mask;
        let decode = &self.decode;

        self.stft.process_block(stereo, |k, l, r, out| {
            let eps = 1e-10f32;
            let p_l = l.norm_sqr();
            let p_r = r.norm_sqr();
            let denom = p_l + p_r + eps;
            let geom = (p_l * p_r).sqrt() + eps;

            let icc_inst = ((l * r.conj()).re / geom).clamp(-1.0, 1.0);
            let bal_inst = ((p_l - p_r) / denom).clamp(-1.0, 1.0);
            icc_smooth[k] += alpha * (icc_inst - icc_smooth[k]);
            bal_smooth[k] += alpha * (bal_inst - bal_smooth[k]);

            let icc = icc_smooth[k];
            let bal = bal_smooth[k];
            let bm = bass_mask[k];
            let hw = height_weight[k];

            // Diffuseness pushes soundfield rearwards (-X) and upwards (+Z).
            let diffuse = ((1.0 - icc) * 0.5).clamp(0.0, 1.0) * (1.0 - bm);
            let mono = (l + r) * 0.5;
            let side = (l - r) * 0.5;

            // Encode 3D First-Order Ambisonics (W, X, Y, Z).
            let w_b = mono * FRAC_1_SQRT_2;
            let front_bias = (1.0 - diffuse * (0.4 + 0.6 * spread)) * (0.65 + 0.35 * focus);
            let x_b = mono * front_bias - side * (0.30 * spread * diffuse);
            // Side energy widens Y (left-right); balance tilts direct center energy.
            let y_b = side * (0.65 + 0.70 * spread) + mono * (0.35 * bal * (1.0 - bm));
            // Z lifts upper-band diffuse ambience cleanly into height speakers.
            let z_b = (side * 0.75 + mono * 0.25) * (diffuse * hw * lift * 1.45);

            // Decode B-format to the 7 speaker planes.
            out[PLANE_C] = (w_b * decode[PLANE_C][0]
                + x_b * decode[PLANE_C][1]
                + y_b * decode[PLANE_C][2]
                + z_b * decode[PLANE_C][3])
                * (0.75 + 0.55 * focus);

            out[PLANE_FL] = w_b * decode[PLANE_FL][0]
                + x_b * decode[PLANE_FL][1]
                + y_b * decode[PLANE_FL][2]
                + z_b * decode[PLANE_FL][3];

            out[PLANE_FR] = w_b * decode[PLANE_FR][0]
                + x_b * decode[PLANE_FR][1]
                + y_b * decode[PLANE_FR][2]
                + z_b * decode[PLANE_FR][3];

            out[PLANE_SL] = (w_b * decode[PLANE_SL][0]
                + x_b * decode[PLANE_SL][1]
                + y_b * decode[PLANE_SL][2]
                + z_b * decode[PLANE_SL][3])
                * (0.45 + 0.85 * spread)
                * (1.0 - bm * 0.8);

            out[PLANE_SR] = (w_b * decode[PLANE_SR][0]
                + x_b * decode[PLANE_SR][1]
                + y_b * decode[PLANE_SR][2]
                + z_b * decode[PLANE_SR][3])
                * (0.45 + 0.85 * spread)
                * (1.0 - bm * 0.8);

            out[PLANE_TFL] = (w_b * decode[PLANE_TFL][0]
                + x_b * decode[PLANE_TFL][1]
                + y_b * decode[PLANE_TFL][2]
                + z_b * decode[PLANE_TFL][3])
                * (lift * hw * 1.35)
                * (1.0 - bm);

            out[PLANE_TFR] = (w_b * decode[PLANE_TFR][0]
                + x_b * decode[PLANE_TFR][1]
                + y_b * decode[PLANE_TFR][2]
                + z_b * decode[PLANE_TFR][3])
                * (lift * hw * 1.35)
                * (1.0 - bm);
        })
    }
}
