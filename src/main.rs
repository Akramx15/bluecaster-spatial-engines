mod config;
mod engines;
mod planes;
mod renderers;

use config::{BLOCK_BYTES, BLOCK_FRAMES, CliArgs, Config, RendererKind};
use std::io::{self, Read, Write};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = CliArgs::parse_env().map_err(|e| format!("CLI error: {e}"))?;
    let cfg = Config::load(cli.config.as_ref()).map_err(|e| format!("Config error: {e}"))?;

    let mut engine = engines::create(cli.engine);
    let mut renderer = renderers::create(cfg.renderer, cfg.correction, &cli.assets);

    eprintln!(
        "READY engine={} renderer={} correction={} rate=48000 channels=2 format=f32le block={BLOCK_FRAMES} center_focus={:.2} ambience_spread={:.2} height_lift={:.2}",
        cli.engine.as_str(),
        renderer.name(),
        cfg.correction.as_str(),
        cfg.center_focus,
        cfg.ambience_spread,
        cfg.height_lift,
    );

    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();

    let mut in_bytes = [0u8; BLOCK_BYTES];
    let mut out_bytes = [0u8; BLOCK_BYTES];
    let mut stereo_in = [[0.0f32; 2]; BLOCK_FRAMES];
    let mut stereo_out = [[0.0f32; 2]; BLOCK_FRAMES];

    let mut blocks: u64 = 0;
    let mut total_ms: f64 = 0.0;
    let mut max_ms: f64 = 0.0;

    loop {
        let received = read_full_or_eof(&mut stdin, &mut in_bytes)?;
        if received == 0 {
            break;
        }
        if received % 8 != 0 {
            return Err("incomplete stereo f32le frame at EOF".into());
        }
        if received < BLOCK_BYTES {
            in_bytes[received..].fill(0);
        }

        for (i, frame) in stereo_in.iter_mut().enumerate() {
            let base = i * 8;
            frame[0] = f32::from_le_bytes([
                in_bytes[base],
                in_bytes[base + 1],
                in_bytes[base + 2],
                in_bytes[base + 3],
            ]);
            frame[1] = f32::from_le_bytes([
                in_bytes[base + 4],
                in_bytes[base + 5],
                in_bytes[base + 6],
                in_bytes[base + 7],
            ]);
        }

        let t0 = Instant::now();
        let seven = engine.process(&stereo_in, &cfg);
        if let Err(err) = renderer.render(&seven, &mut stereo_out) {
            // If sony-personal ever fails mid-stream, fall back cleanly instead of dying.
            if renderer.name() == RendererKind::SonyPersonal.as_str() {
                eprintln!("WARN sony-personal render error ({err}); switching to open-binaural");
                renderer = renderers::open_binaural::create_best(&cli.assets);
                renderer.render(&seven, &mut stereo_out)?;
            } else {
                return Err(err.into());
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += elapsed_ms;
        if elapsed_ms > max_ms {
            max_ms = elapsed_ms;
        }
        blocks += 1;

        for (i, frame) in stereo_out.iter().enumerate() {
            let base = i * 8;
            let l = if frame[0].is_finite() { frame[0].clamp(-1.0, 1.0) } else { 0.0 };
            let r = if frame[1].is_finite() { frame[1].clamp(-1.0, 1.0) } else { 0.0 };
            out_bytes[base..base + 4].copy_from_slice(&l.to_le_bytes());
            out_bytes[base + 4..base + 8].copy_from_slice(&r.to_le_bytes());
        }

        stdout.write_all(&out_bytes[..received])?;
        stdout.flush()?;

        if received < BLOCK_BYTES {
            break;
        }
    }

    let avg_ms = if blocks > 0 { total_ms / blocks as f64 } else { 0.0 };
    eprintln!(
        "RESULT engine={} renderer={} blocks={blocks} avg_ms={avg_ms:.3} max_ms={max_ms:.3}",
        cli.engine.as_str(),
        renderer.name(),
    );
    Ok(())
}

fn read_full_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use config::{CorrectionKind, EngineKind};
    use planes::{PLANE_C, PLANE_FL, PLANE_FR, PLANE_SL, PLANE_SR, PLANE_TFL, PLANE_TFR};
    use renderers::BinauralRenderer;
    use std::f32::consts::PI;
    use std::path::PathBuf;

    const ALL_ENGINES: [EngineKind; 4] = [
        EngineKind::CompassDirac,
        EngineKind::AvendanoJot,
        EngineKind::FreeSurround,
        EngineKind::AmbisonicIcc,
    ];

    fn make_tone(freq: f32, l_gain: f32, r_gain: f32, phase_r: f32, block: usize) -> [[f32; 2]; BLOCK_FRAMES] {
        let mut out = [[0.0f32; 2]; BLOCK_FRAMES];
        let offset = block * BLOCK_FRAMES;
        for (i, s) in out.iter_mut().enumerate() {
            let t = (offset + i) as f32 / config::SAMPLE_RATE;
            s[0] = (2.0 * PI * freq * t).sin() * l_gain;
            s[1] = (2.0 * PI * freq * t + phase_r).sin() * r_gain;
        }
        out
    }

    #[test]
    fn all_engines_finite_and_spatially_accurate() {
        for kind in ALL_ENGINES {
            // 1) Centered mono vocal (1 kHz in-phase) -> dominant front/center energy
            let mut eng = engines::create(kind);
            let cfg = Config::default();
            let mut center_front = 0.0f64;
            let mut total = 0.0f64;
            for b in 0..8 {
                let p = eng.process(&make_tone(1000.0, 0.5, 0.5, 0.0, b), &cfg);
                assert!(p.all_finite(), "{} produced non-finite output", kind.as_str());
                if b >= 4 {
                    center_front += p.plane_energy(PLANE_C) + p.plane_energy(PLANE_FL) + p.plane_energy(PLANE_FR);
                    for ch in 0..7 {
                        total += p.plane_energy(ch);
                    }
                }
            }
            assert!(total > 0.01, "{} silent on centered tone", kind.as_str());
            assert!(
                center_front / total > 0.55,
                "{} failed center localization: ratio={:.3}",
                kind.as_str(),
                center_front / total
            );

            // 2) Out-of-phase ambient high-mid (2 kHz, 180 deg) -> significant surround/height energy
            let mut eng = engines::create(kind);
            let mut amb = 0.0f64;
            let mut tot_amb = 0.0f64;
            for b in 0..8 {
                let p = eng.process(&make_tone(2000.0, 0.5, 0.5, PI, b), &cfg);
                assert!(p.all_finite());
                if b >= 4 {
                    amb += p.plane_energy(PLANE_SL)
                        + p.plane_energy(PLANE_SR)
                        + p.plane_energy(PLANE_TFL)
                        + p.plane_energy(PLANE_TFR);
                    for ch in 0..7 {
                        tot_amb += p.plane_energy(ch);
                    }
                }
            }
            assert!(
                amb / tot_amb > 0.15,
                "{} failed ambient routing: ratio={:.3}",
                kind.as_str(),
                amb / tot_amb
            );

            // 3) height_lift = 0.0 silences TFL/TFR; height_lift = 1.0 energizes them
            let mut eng_off = engines::create(kind);
            let cfg_off = Config { height_lift: 0.0, ..Config::default() };
            let mut h_off = 0.0f64;
            for b in 0..8 {
                let p = eng_off.process(&make_tone(2500.0, 0.5, 0.5, PI * 0.7, b), &cfg_off);
                h_off += p.plane_energy(PLANE_TFL) + p.plane_energy(PLANE_TFR);
            }
            assert!(h_off < 1e-6, "{} height not muted at 0.0: {h_off}", kind.as_str());

            let mut eng_on = engines::create(kind);
            let cfg_on = Config { height_lift: 1.0, ..Config::default() };
            let mut h_on = 0.0f64;
            for b in 0..8 {
                let p = eng_on.process(&make_tone(2500.0, 0.5, 0.5, PI * 0.7, b), &cfg_on);
                h_on += p.plane_energy(PLANE_TFL) + p.plane_energy(PLANE_TFR);
            }
            assert!(h_on > 0.01, "{} height silent at 1.0: {h_on}", kind.as_str());
        }
    }

    #[test]
    fn steam_audio_loads_asymmetry_and_elevation() {
        let dll = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets").join("phonon.dll");
        if !dll.is_file() {
            return;
        }
        let mut r = renderers::open_binaural::SteamAudioRenderer::load(&dll)
            .expect("phonon.dll v4.8.1 should load cleanly");
        assert_eq!(r.name(), "open-binaural-steam");

        // 1) FL louder in left ear
        let mut planes_fl = planes::SevenPlanes::default();
        for i in 0..BLOCK_FRAMES {
            planes_fl.data[PLANE_FL][i] = (2.0 * PI * 1500.0 * i as f32 / config::SAMPLE_RATE).sin() * 0.8;
        }
        let mut out_fl = [[0.0f32; 2]; BLOCK_FRAMES];
        r.render(&planes_fl, &mut out_fl).unwrap();
        let e_l: f64 = out_fl.iter().map(|f| (f[0] as f64).powi(2)).sum();
        let e_r: f64 = out_fl.iter().map(|f| (f[1] as f64).powi(2)).sum();
        assert!(e_l > e_r * 1.4, "FL should be louder in left ear: L={e_l} R={e_r}");

        // 2) FR louder in right ear
        let mut r_fr = renderers::open_binaural::SteamAudioRenderer::load(&dll).unwrap();
        let mut planes_fr = planes::SevenPlanes::default();
        for i in 0..BLOCK_FRAMES {
            planes_fr.data[PLANE_FR][i] = (2.0 * PI * 1500.0 * i as f32 / config::SAMPLE_RATE).sin() * 0.8;
        }
        let mut out_fr = [[0.0f32; 2]; BLOCK_FRAMES];
        r_fr.render(&planes_fr, &mut out_fr).unwrap();
        let fr_l: f64 = out_fr.iter().map(|f| (f[0] as f64).powi(2)).sum();
        let fr_r: f64 = out_fr.iter().map(|f| (f[1] as f64).powi(2)).sum();
        assert!(fr_r > fr_l * 1.4, "FR should be louder in right ear: L={fr_l} R={fr_r}");

        // 3) Elevation difference: TFL vs FL on broadband noise/sweep must differ meaningfully
        let mut r_tfl = renderers::open_binaural::SteamAudioRenderer::load(&dll).unwrap();
        let mut planes_tfl = planes::SevenPlanes::default();
        for i in 0..BLOCK_FRAMES {
            let t = i as f32 / config::SAMPLE_RATE;
            let sig = ((2.0 * PI * 3500.0 * t).sin() + (2.0 * PI * 7200.0 * t).sin()) * 0.4;
            planes_tfl.data[PLANE_TFL][i] = sig;
        }
        let mut out_tfl = [[0.0f32; 2]; BLOCK_FRAMES];
        r_tfl.render(&planes_tfl, &mut out_tfl).unwrap();
        let mut r_fl2 = renderers::open_binaural::SteamAudioRenderer::load(&dll).unwrap();
        let mut planes_fl2 = planes::SevenPlanes::default();
        planes_fl2.data[PLANE_FL] = planes_tfl.data[PLANE_TFL];
        let mut out_fl2 = [[0.0f32; 2]; BLOCK_FRAMES];
        r_fl2.render(&planes_fl2, &mut out_fl2).unwrap();
        let diff: f64 = out_tfl
            .iter()
            .zip(out_fl2.iter())
            .map(|(a, b)| ((a[0] - b[0]) as f64).abs() + ((a[1] - b[1]) as f64).abs())
            .sum();
        assert!(diff > 10.0, "TFL and FL should have distinct HRTF elevation filtering: diff={diff}");
        for f in &out_tfl {
            assert!(f[0].is_finite() && f[1].is_finite() && f[0].abs() <= 1.0 && f[1].abs() <= 1.0);
        }
    }

    #[test]
    fn sony_personal_loads_and_renders_when_present() {
        let Some(appdata) = std::env::var_os("APPDATA") else {
            return;
        };
        let stage_dir = PathBuf::from(appdata).join("BlueCaster").join("stages").join("experimental-stft");
        if !stage_dir.join("libxm6_experimental.dll").is_file() {
            return;
        }
        let mut renderer = renderers::sony_personal::SonyPersonalRenderer::load(
            &stage_dir,
            CorrectionKind::None,
        )
        .expect("sony-personal DLL should load");
        let mut out = [[0.0f32; 2]; BLOCK_FRAMES];
        for kind in ALL_ENGINES {
            let mut eng = engines::create(kind);
            let cfg = Config::default();
            let mut peak = 0.0f32;
            for b in 0..6 {
                let p = eng.process(&make_tone(880.0, 0.35, 0.25, 0.9, b), &cfg);
                renderer.render(&p, &mut out).expect("render should succeed");
                for f in &out {
                    assert!(f[0].is_finite() && f[1].is_finite());
                    peak = peak.max(f[0].abs()).max(f[1].abs());
                }
            }
            assert!(peak > 0.01 && peak <= 1.0, "{} sony peak={peak}", kind.as_str());
        }
    }
}
