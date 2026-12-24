pub mod ambisonic_icc;
pub mod avendano_jot;
pub mod compass_dirac;
pub mod freesurround;

use crate::config::EngineKind;
use crate::planes::UpmixerEngine;

pub fn create(kind: EngineKind) -> Box<dyn UpmixerEngine> {
    match kind {
        EngineKind::CompassDirac => Box::new(compass_dirac::CompassDirac::new()),
        EngineKind::AvendanoJot => Box::new(avendano_jot::AvendanoJot::new()),
        EngineKind::FreeSurround => Box::new(freesurround::FreeSurround::new()),
        EngineKind::AmbisonicIcc => Box::new(ambisonic_icc::AmbisonicIcc::new()),
    }
}
