use crate::config::{BLOCK_FRAMES, Config};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

/// Exact 7-plane channel order expected by `libxm6_experimental.dll`:
/// `[C, FL, FR, SL, SR, TFL, TFR]`.
pub const PLANE_COUNT: usize = 7;
pub const PLANE_C: usize = 0;
pub const PLANE_FL: usize = 1;
pub const PLANE_FR: usize = 2;
pub const PLANE_SL: usize = 3;
pub const PLANE_SR: usize = 4;
pub const PLANE_TFL: usize = 5;
pub const PLANE_TFR: usize = 6;

pub const FFT_SIZE: usize = 2048;
pub const HOP_SIZE: usize = 512;
pub const NUM_BINS: usize = FFT_SIZE / 2 + 1;
pub const HOPS_PER_BLOCK: usize = BLOCK_FRAMES / HOP_SIZE; // 2 hops per 1024-frame block

/// Contiguous `[7][1024]` planar audio buffer matching the C ABI directly.
#[repr(C)]
#[derive(Clone)]
pub struct SevenPlanes {
    pub data: [[f32; BLOCK_FRAMES]; PLANE_COUNT],
}

impl Default for SevenPlanes {
    fn default() -> Self {
        Self {
            data: [[0.0; BLOCK_FRAMES]; PLANE_COUNT],
        }
    }
}

impl SevenPlanes {
    pub fn as_ptr(&self) -> *const f32 {
        self.data.as_ptr() as *const f32
    }

    #[cfg(test)]
    pub fn plane_energy(&self, plane: usize) -> f64 {
        self.data[plane]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum()
    }

    #[cfg(test)]
    pub fn all_finite(&self) -> bool {
        self.data
            .iter()
            .all(|plane| plane.iter().all(|s| s.is_finite()))
    }
}

pub trait UpmixerEngine {
    fn process(&mut self, stereo: &[[f32; 2]; BLOCK_FRAMES], cfg: &Config) -> SevenPlanes;
}

/// 1st-order all-pass phase decorrelator used to decouple diffuse surround
/// and height planes without coloration.
#[derive(Clone)]
pub struct AllPassDecorrelator {
    delay: Vec<f32>,
    idx: usize,
    coeff: f32,
}

impl AllPassDecorrelator {
    pub fn new(delay_samples: usize, coeff: f32) -> Self {
        Self {
            delay: vec![0.0; delay_samples.max(1)],
            idx: 0,
            coeff,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let d = self.delay[self.idx];
        let v = x - self.coeff * d;
        self.delay[self.idx] = v;
        self.idx += 1;
        if self.idx == self.delay.len() {
            self.idx = 0;
        }
        d + self.coeff * v
    }
}

/// Cascade of 3 mutually prime all-pass stages for smooth diffuse decorrelation.
#[derive(Clone)]
pub struct DiffuseChain {
    ap1: AllPassDecorrelator,
    ap2: AllPassDecorrelator,
    ap3: AllPassDecorrelator,
}

impl DiffuseChain {
    pub fn new(d1: usize, d2: usize, d3: usize) -> Self {
        Self {
            ap1: AllPassDecorrelator::new(d1, 0.58),
            ap2: AllPassDecorrelator::new(d2, -0.52),
            ap3: AllPassDecorrelator::new(d3, 0.45),
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.ap3.process(self.ap2.process(self.ap1.process(x)))
    }
}

/// Shared 2048-pt Hann STFT / 7-plane overlap-add iSTFT processor.
/// With `FFT_SIZE = 2048` and `HOP_SIZE = 512` (75% overlap), the squared-Hann
/// COLA sum equals `1.5`, so dividing by `1.5 * FFT_SIZE` guarantees exact
/// unity-gain reconstruction.
pub struct StftSevenPlane {
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    window: [f32; FFT_SIZE],
    in_buf: [[f32; FFT_SIZE]; 2],
    ola: [[f32; FFT_SIZE]; PLANE_COUNT],
    scratch_fwd: Vec<Complex<f32>>,
    scratch_inv: Vec<Complex<f32>>,
    fft_l: [Complex<f32>; FFT_SIZE],
    fft_r: [Complex<f32>; FFT_SIZE],
    out_spec: [[Complex<f32>; FFT_SIZE]; PLANE_COUNT],
    decor_sl: DiffuseChain,
    decor_sr: DiffuseChain,
    decor_tfl: DiffuseChain,
    decor_tfr: DiffuseChain,
    inv_norm: f32,
}

impl StftSevenPlane {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(FFT_SIZE);
        let inv = planner.plan_fft_inverse(FFT_SIZE);
        let scratch_fwd = vec![Complex::new(0.0, 0.0); fwd.get_inplace_scratch_len()];
        let scratch_inv = vec![Complex::new(0.0, 0.0); inv.get_inplace_scratch_len()];

        // Periodic Hann window (exact COLA for 75% overlap).
        let mut window = [0.0f32; FFT_SIZE];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / FFT_SIZE as f32).cos());
        }

        // Sum of w^2 over 4 overlapped hops = 1.5.
        let inv_norm = 1.0 / (1.5 * FFT_SIZE as f32);

        Self {
            fwd,
            inv,
            window,
            in_buf: [[0.0; FFT_SIZE]; 2],
            ola: [[0.0; FFT_SIZE]; PLANE_COUNT],
            scratch_fwd,
            scratch_inv,
            fft_l: [Complex::new(0.0, 0.0); FFT_SIZE],
            fft_r: [Complex::new(0.0, 0.0); FFT_SIZE],
            out_spec: [[Complex::new(0.0, 0.0); FFT_SIZE]; PLANE_COUNT],
            // Mutually prime delay lengths (ms-range) to decorrelate surround & height.
            decor_sl: DiffuseChain::new(113, 271, 467),
            decor_sr: DiffuseChain::new(139, 313, 521),
            decor_tfl: DiffuseChain::new(173, 359, 607),
            decor_tfr: DiffuseChain::new(199, 401, 673),
            inv_norm,
        }
    }

    /// Processes a 1024-frame stereo block as 2 hops of 512 frames.
    /// `mapper(bin, l, r, out_bins)` writes the 7 complex output bins for `bin ∈ [0, NUM_BINS)`.
    pub fn process_block<F>(&mut self, stereo: &[[f32; 2]; BLOCK_FRAMES], mut mapper: F) -> SevenPlanes
    where
        F: FnMut(usize, Complex<f32>, Complex<f32>, &mut [Complex<f32>; PLANE_COUNT]),
    {
        let mut out = SevenPlanes::default();

        for hop in 0..HOPS_PER_BLOCK {
            let start = hop * HOP_SIZE;
            // Shift analysis buffer left by HOP_SIZE and append new samples.
            self.in_buf[0].copy_within(HOP_SIZE..FFT_SIZE, 0);
            self.in_buf[1].copy_within(HOP_SIZE..FFT_SIZE, 0);
            for i in 0..HOP_SIZE {
                self.in_buf[0][FFT_SIZE - HOP_SIZE + i] = stereo[start + i][0];
                self.in_buf[1][FFT_SIZE - HOP_SIZE + i] = stereo[start + i][1];
            }

            // Apply analysis window and run forward FFTs.
            for i in 0..FFT_SIZE {
                let w = self.window[i];
                self.fft_l[i] = Complex::new(self.in_buf[0][i] * w, 0.0);
                self.fft_r[i] = Complex::new(self.in_buf[1][i] * w, 0.0);
            }
            self.fwd
                .process_with_scratch(&mut self.fft_l, &mut self.scratch_fwd);
            self.fwd
                .process_with_scratch(&mut self.fft_r, &mut self.scratch_fwd);

            // Map positive frequencies (0..=N/2) and mirror conjugates to negative bins.
            for k in 0..NUM_BINS {
                let mut bins = [Complex::new(0.0, 0.0); PLANE_COUNT];
                mapper(k, self.fft_l[k], self.fft_r[k], &mut bins);
                for (p, &bin_val) in bins.iter().enumerate() {
                    let v = if k == 0 || k == NUM_BINS - 1 {
                        Complex::new(bin_val.re, 0.0)
                    } else {
                        bin_val
                    };
                    self.out_spec[p][k] = v;
                    if k > 0 && k < NUM_BINS - 1 {
                        self.out_spec[p][FFT_SIZE - k] = v.conj();
                    }
                }
            }

            // Inverse FFT + synthesis window + overlap-add per plane.
            for p in 0..PLANE_COUNT {
                self.inv
                    .process_with_scratch(&mut self.out_spec[p], &mut self.scratch_inv);
                for i in 0..FFT_SIZE {
                    self.ola[p][i] += self.out_spec[p][i].re * self.window[i] * self.inv_norm;
                }
                // Drain first HOP_SIZE samples to output and apply decorrelation on diffuse planes.
                for i in 0..HOP_SIZE {
                    let s = self.ola[p][i];
                    out.data[p][start + i] = match p {
                        PLANE_SL => self.decor_sl.process(s),
                        PLANE_SR => self.decor_sr.process(s),
                        PLANE_TFL => self.decor_tfl.process(s),
                        PLANE_TFR => self.decor_tfr.process(s),
                        _ => s,
                    };
                }
                self.ola[p].copy_within(HOP_SIZE..FFT_SIZE, 0);
                self.ola[p][FFT_SIZE - HOP_SIZE..FFT_SIZE].fill(0.0);
            }
        }

        out
    }
}

/// Smoothly raises from 0.0 to 1.0 between `f_lo` and `f_hi` (Hz).
#[inline]
pub fn freq_ramp(bin: usize, f_lo: f32, f_hi: f32) -> f32 {
    let hz = bin as f32 * (crate::config::SAMPLE_RATE / FFT_SIZE as f32);
    if hz <= f_lo {
        0.0
    } else if hz >= f_hi {
        1.0
    } else {
        let t = (hz - f_lo) / (f_hi - f_lo);
        0.5 - 0.5 * (PI * t).cos()
    }
}
