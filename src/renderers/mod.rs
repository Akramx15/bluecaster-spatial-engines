pub mod open_binaural;
pub mod sony_personal;

use crate::config::{BLOCK_FRAMES, CorrectionKind, RendererKind};
use crate::planes::SevenPlanes;
use std::path::Path;

pub trait BinauralRenderer {
    fn name(&self) -> &'static str;
    fn render(&mut self, planes: &SevenPlanes, out: &mut [[f32; 2]; BLOCK_FRAMES]) -> Result<(), String>;
}

pub fn create(
    preferred: RendererKind,
    correction: CorrectionKind,
    assets_dir: &Path,
) -> Box<dyn BinauralRenderer> {
    match preferred {
        RendererKind::SonyPersonal => {
            match sony_personal::SonyPersonalRenderer::load(assets_dir, correction) {
                Ok(r) => Box::new(r),
                Err(err) => {
                    eprintln!("WARN sony-personal unavailable ({err}); falling back to open-binaural");
                    Box::new(open_binaural::OpenBinauralRenderer::new())
                }
            }
        }
        RendererKind::OpenBinaural => Box::new(open_binaural::OpenBinauralRenderer::new()),
    }
}
