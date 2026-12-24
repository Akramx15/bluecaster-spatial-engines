use serde::Deserialize;
use std::path::PathBuf;

pub const SAMPLE_RATE: f32 = 48_000.0;
pub const BLOCK_FRAMES: usize = 1024;
pub const STEREO_SAMPLES: usize = BLOCK_FRAMES * 2;
pub const BLOCK_BYTES: usize = STEREO_SAMPLES * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    CompassDirac,
    AvendanoJot,
    FreeSurround,
    AmbisonicIcc,
}

impl EngineKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compass-dirac" | "compass" | "dirac" => Ok(Self::CompassDirac),
            "avendano-jot" | "avendano" | "jot" => Ok(Self::AvendanoJot),
            "freesurround" | "free-surround" | "matrix" => Ok(Self::FreeSurround),
            "ambisonic-icc" | "ambisonic" | "upmix-rt" => Ok(Self::AmbisonicIcc),
            other => Err(format!(
                "unknown --engine '{other}' (expected: compass-dirac, avendano-jot, freesurround, ambisonic-icc)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::CompassDirac => "compass-dirac",
            Self::AvendanoJot => "avendano-jot",
            Self::FreeSurround => "freesurround",
            Self::AmbisonicIcc => "ambisonic-icc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RendererKind {
    #[default]
    SonyPersonal,
    OpenBinaural,
}

impl RendererKind {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "open-binaural" | "open" | "binaural" => Self::OpenBinaural,
            _ => Self::SonyPersonal,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SonyPersonal => "sony-personal",
            Self::OpenBinaural => "open-binaural",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CorrectionKind {
    #[default]
    None,
    SonyXm6Ba,
    AutoEqWh1000Xm6,
}

impl CorrectionKind {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "sony-xm6-ba" => Self::SonyXm6Ba,
            "autoeq-wh1000xm6" => Self::AutoEqWh1000Xm6,
            _ => Self::None,
        }
    }

    pub fn to_sony_id(self) -> i32 {
        match self {
            Self::None => 0,
            Self::SonyXm6Ba => 1,
            Self::AutoEqWh1000Xm6 => 2,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SonyXm6Ba => "sony-xm6-ba",
            Self::AutoEqWh1000Xm6 => "autoeq-wh1000xm6",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct RawConfig {
    center_focus: f32,
    ambience_spread: f32,
    height_lift: f32,
    renderer: String,
    correction: String,
}

impl Default for RawConfig {
    fn default() -> Self {
        Self {
            center_focus: 0.55,
            ambience_spread: 0.65,
            height_lift: 0.55,
            renderer: "sony-personal".into(),
            correction: "none".into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub center_focus: f32,
    pub ambience_spread: f32,
    pub height_lift: f32,
    pub renderer: RendererKind,
    pub correction: CorrectionKind,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            center_focus: 0.55,
            ambience_spread: 0.65,
            height_lift: 0.55,
            renderer: RendererKind::SonyPersonal,
            correction: CorrectionKind::None,
        }
    }
}

impl Config {
    pub fn load(path: Option<&PathBuf>) -> Result<Self, String> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        let raw: RawConfig = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse config {}: {e}", path.display()))?;
        Ok(Self {
            center_focus: clamp_unit(raw.center_focus, 0.55),
            ambience_spread: clamp_unit(raw.ambience_spread, 0.65),
            height_lift: clamp_unit(raw.height_lift, 0.55),
            renderer: RendererKind::parse(&raw.renderer),
            correction: CorrectionKind::parse(&raw.correction),
        })
    }
}

fn clamp_unit(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub engine: EngineKind,
    pub config: Option<PathBuf>,
    pub assets: PathBuf,
}

impl CliArgs {
    pub fn parse_env() -> Result<Self, String> {
        let mut engine: Option<EngineKind> = None;
        let mut config: Option<PathBuf> = None;
        let mut assets = PathBuf::from("../experimental-stft");
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--engine" => {
                    let v = args
                        .next()
                        .ok_or_else(|| "missing value after --engine".to_string())?;
                    engine = Some(EngineKind::parse(&v)?);
                }
                "--config" => {
                    let v = args
                        .next()
                        .ok_or_else(|| "missing value after --config".to_string())?;
                    config = Some(PathBuf::from(v));
                }
                "--assets" => {
                    let v = args
                        .next()
                        .ok_or_else(|| "missing value after --assets".to_string())?;
                    assets = PathBuf::from(v);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(Self {
            engine: engine.ok_or_else(|| "--engine is required".to_string())?,
            config,
            assets,
        })
    }
}
