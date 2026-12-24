use crate::config::{BLOCK_FRAMES, SAMPLE_RATE};
use crate::planes::{PLANE_COUNT, SevenPlanes};
use crate::renderers::BinauralRenderer;
use std::f32::consts::PI;

const MAX_DELAY: usize = 64;

/// Compact biquad used for frequency-dependent head shadowing and pinna elevation cues.
#[derive(Clone, Copy)]
struct Filter {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Filter {
    fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn high_shelf(freq: f32, gain_db: f32) -> Self {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq / SAMPLE_RATE;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w * 0.5 * 2.0f32.sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking(freq: f32, q: f32, gain_db: f32) -> Self {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq / SAMPLE_RATE;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha / a) / a0,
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

/// Fractional delay line (linear interpolation) for interaural time difference (ITD).
struct FracDelay {
    buf: [f32; MAX_DELAY],
    idx: usize,
    delay: f32,
}

impl FracDelay {
    fn new(delay_samples: f32) -> Self {
        Self {
            buf: [0.0; MAX_DELAY],
            idx: 0,
            delay: delay_samples.clamp(0.0, (MAX_DELAY - 2) as f32),
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        self.buf[self.idx] = x;
        let d_int = self.delay.floor() as usize;
        let frac = self.delay - d_int as f32;
        let i0 = (self.idx + MAX_DELAY - d_int) % MAX_DELAY;
        let i1 = (i0 + MAX_DELAY - 1) % MAX_DELAY;
        let y = self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac;
        self.idx = (self.idx + 1) % MAX_DELAY;
        y
    }
}

struct SpeakerEar {
    itd_l: FracDelay,
    itd_r: FracDelay,
    shadow_l: Filter,
    shadow_r: Filter,
    pinna_l: Filter,
    pinna_r: Filter,
    gain_l: f32,
    gain_r: f32,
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
        // Mutually prime studio early-reflection delays (~7.7 ms .. 19.3 ms at 48 kHz).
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
            feedback: 0.42, // ~180 ms subtle studio decay
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let mut r = [0.0f32; 4];
        for (c, out_r) in r.iter_mut().enumerate() {
            let raw = self.lines[c][self.idx[c]];
            // Simple 1-pole air-absorption damping inside the loop.
            self.lp[c] = 0.65 * raw + 0.35 * self.lp[c];
            *out_r = self.lp[c];
        }
        // Orthonormal 4x4 Hadamard mixing matrix (scale = 0.5).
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
        let rev_l = 0.55 * r[0] + 0.45 * r[2];
        let rev_r = 0.55 * r[1] + 0.45 * r[3];
        (rev_l, rev_r)
    }
}

/// 100% open-source pure-Rust binaural + virtual room renderer for the 7 speaker planes
/// (`C, FL, FR, SL, SR, TFL, TFR`). Uses Woodworth spherical-head ITD, high-shelf ILD
/// head shadowing, pinna elevation notch/boost filters, and a subtle Hadamard FDN room.
pub struct OpenBinauralRenderer {
    speakers: [SpeakerEar; PLANE_COUNT],
    room: RoomFdn,
}

impl OpenBinauralRenderer {
    pub fn new() -> Self {
        // (azimuth deg CCW from front, elevation deg, base gain)
        let layout: [(f32, f32, f32); PLANE_COUNT] = [
            (0.0, 0.0, 0.55),     // C
            (30.0, 0.0, 0.60),    // FL
            (-30.0, 0.0, 0.60),   // FR
            (110.0, 0.0, 0.52),   // SL
            (-110.0, 0.0, 0.52),  // SR
            (35.0, 35.0, 0.48),   // TFL
            (-35.0, 35.0, 0.48),  // TFR
        ];

        let head_radius_m = 0.0875f32;
        let speed_of_sound = 343.0f32;
        let mut speakers = Vec::with_capacity(PLANE_COUNT);

        for &(az_deg, el_deg, base_gain) in &layout {
            let az = az_deg.to_radians();
            let el = el_deg.to_radians();
            // Effective lateral angle projection.
            let sin_lat = (az.sin() * el.cos()).clamp(-1.0, 1.0);
            let lat_abs = sin_lat.abs().asin();
            // Woodworth spherical-head ITD formula in seconds.
            let itd_sec = (head_radius_m / speed_of_sound) * (lat_abs + lat_abs.sin());
            let itd_samples = itd_sec * SAMPLE_RATE;

            // Positive azimuth = left side -> left ear leads, right ear delayed & shadowed.
            let (dl, dr) = if sin_lat >= 0.0 {
                (0.0, itd_samples)
            } else {
                (itd_samples, 0.0)
            };

            let shadow_db = -7.5 * sin_lat.abs();
            let (sl_db, sr_db) = if sin_lat >= 0.0 {
                (0.0, shadow_db)
            } else {
                (shadow_db, 0.0)
            };

            let (gl, gr) = if sin_lat >= 0.0 {
                (base_gain * (1.0 + 0.12 * sin_lat), base_gain * (1.0 - 0.30 * sin_lat))
            } else {
                let s = -sin_lat;
                (base_gain * (1.0 - 0.30 * s), base_gain * (1.0 + 0.12 * s))
            };

            // Pinna elevation/front-back cues:
            // - Behind (`az_deg.abs() > 90°`): gentler upper mids (~3.5 kHz dip).
            // - Elevated (`el_deg > 10°`): pinna boost around 7.5 kHz + slight 4 kHz dip.
            let pinna_filter = || {
                if el_deg > 10.0 {
                    Filter::peaking(7500.0, 2.2, 3.8)
                } else if az_deg.abs() > 90.0 {
                    Filter::peaking(3500.0, 1.4, -3.2)
                } else {
                    Filter::bypass()
                }
            };

            speakers.push(SpeakerEar {
                itd_l: FracDelay::new(dl),
                itd_r: FracDelay::new(dr),
                shadow_l: if sl_db.abs() > 0.05 {
                    Filter::high_shelf(1800.0, sl_db)
                } else {
                    Filter::bypass()
                },
                shadow_r: if sr_db.abs() > 0.05 {
                    Filter::high_shelf(1800.0, sr_db)
                } else {
                    Filter::bypass()
                },
                pinna_l: pinna_filter(),
                pinna_r: pinna_filter(),
                gain_l: gl,
                gain_r: gr,
            });
        }

        let speakers: [SpeakerEar; PLANE_COUNT] = speakers
            .try_into()
            .unwrap_or_else(|_| panic!("expected 7 speakers"));
        Self {
            speakers,
            room: RoomFdn::new(),
        }
    }
}

impl BinauralRenderer for OpenBinauralRenderer {
    fn name(&self) -> &'static str {
        "open-binaural"
    }

    fn render(
        &mut self,
        planes: &SevenPlanes,
        out: &mut [[f32; 2]; BLOCK_FRAMES],
    ) -> Result<(), String> {
        for (i, frame) in out.iter_mut().enumerate() {
            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;
            let mut room_l = 0.0f32;
            let mut room_r = 0.0f32;

            for (p, spk) in self.speakers.iter_mut().enumerate() {
                let x = planes.data[p][i];
                let l = spk.pinna_l.process(spk.shadow_l.process(spk.itd_l.process(x))) * spk.gain_l;
                let r = spk.pinna_r.process(spk.shadow_r.process(spk.itd_r.process(x))) * spk.gain_r;
                sum_l += l;
                sum_r += r;
                // Surround and height planes contribute slightly more to room envelopment.
                let rev_w = if p >= 3 { 0.45 } else { 0.16 };
                room_l += l * rev_w;
                room_r += r * rev_w;
            }

            let (rev_l, rev_r) = self.room.process(room_l, room_r);
            let out_l = sum_l + rev_l * 0.24;
            let out_r = sum_r + rev_r * 0.24;

            frame[0] = soft_limit(out_l);
            frame[1] = soft_limit(out_r);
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
