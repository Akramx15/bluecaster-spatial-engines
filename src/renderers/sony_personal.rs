use crate::config::{BLOCK_FRAMES, CorrectionKind};
use crate::planes::SevenPlanes;
use crate::renderers::BinauralRenderer;
use libloading::Library;
use std::ffi::{c_int, c_void};
use std::path::Path;

const RAW_IR_FLOATS: usize = 229_376;
const META_INTS: usize = 21;
const UPL_BYTES: usize = 176;
const BA_FLOATS: usize = 35;

type CreateFn = unsafe extern "C" fn(
    ctx: *mut *mut c_void,
    raw_ir: *const f32,
    meta: *const i32,
    upl: *const c_void,
    ba: *const f32,
    correction: c_int,
) -> c_int;

type ProcessFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    planes: *const f32,
    output: *mut f32,
    metrics: *mut f64,
) -> c_int;

type DestroyFn = unsafe extern "C" fn(ctx: *mut c_void);

/// Dynamic wrapper around the user's personal `libxm6_experimental.dll` 7-plane
/// binaural graph (mirrors `experimental-stft/adapter/runtime.py`).
pub struct SonyPersonalRenderer {
    // Keep library alive for the entire lifetime of `ctx`.
    _lib: Library,
    ctx: *mut c_void,
    process_fn: ProcessFn,
    destroy_fn: DestroyFn,
    metrics: [f64; 3],
    // Retain buffers so nothing dangling can ever occur even if the DLL references them.
    _raw_ir: Vec<f32>,
    _meta: Vec<i32>,
    _upl: Vec<u8>,
    _ba: Option<Vec<f32>>,
}

impl SonyPersonalRenderer {
    pub fn load(stage_dir: &Path, correction: CorrectionKind) -> Result<Self, String> {
        let dll_path = stage_dir.join("libxm6_experimental.dll");
        if !dll_path.is_file() {
            return Err(format!("missing {}", dll_path.display()));
        }
        let assets = stage_dir.join("assets");
        let raw_ir = read_f32le(&assets.join("raw-ir.bin"), RAW_IR_FLOATS)?;
        let meta = read_i32le(&assets.join("metadata.bin"), META_INTS)?;
        let upl_path = assets.join("upl.music.bin");
        let upl = std::fs::read(&upl_path)
            .map_err(|e| format!("failed reading {}: {e}", upl_path.display()))?;
        if upl.len() != UPL_BYTES {
            return Err(format!(
                "invalid {} size: {} (expected {UPL_BYTES})",
                upl_path.display(),
                upl.len()
            ));
        }

        let ba_path = assets.join("hpeq-xm6.f32le");
        let ba = if ba_path.is_file() {
            Some(read_f32le(&ba_path, BA_FLOATS)?)
        } else {
            None
        };

        let mut corr_id = correction.to_sony_id();
        if corr_id == 1 && ba.is_none() {
            eprintln!("WARN sony-xm6-ba requested but hpeq-xm6.f32le missing; using none");
            corr_id = 0;
        }

        // SAFETY: The DLL path and exported C signatures match `experimental-stft/adapter/runtime.py`.
        let lib = unsafe { Library::new(&dll_path) }
            .map_err(|e| format!("failed loading {}: {e}", dll_path.display()))?;
        let create_fn: CreateFn = *unsafe { lib.get::<CreateFn>(b"xm6_experimental_create\0") }
            .map_err(|e| format!("missing xm6_experimental_create: {e}"))?;
        let process_fn: ProcessFn = *unsafe { lib.get::<ProcessFn>(b"xm6_experimental_process\0") }
            .map_err(|e| format!("missing xm6_experimental_process: {e}"))?;
        let destroy_fn: DestroyFn = *unsafe { lib.get::<DestroyFn>(b"xm6_experimental_destroy\0") }
            .map_err(|e| format!("missing xm6_experimental_destroy: {e}"))?;

        let mut ctx: *mut c_void = std::ptr::null_mut();
        let ba_ptr = ba.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
        let status = unsafe {
            create_fn(
                &mut ctx,
                raw_ir.as_ptr(),
                meta.as_ptr(),
                upl.as_ptr() as *const c_void,
                ba_ptr,
                corr_id,
            )
        };
        if status != 0 || ctx.is_null() {
            return Err(format!("xm6_experimental_create failed with status {status}"));
        }

        Ok(Self {
            _lib: lib,
            ctx,
            process_fn,
            destroy_fn,
            metrics: [0.0; 3],
            _raw_ir: raw_ir,
            _meta: meta,
            _upl: upl,
            _ba: ba,
        })
    }
}

impl BinauralRenderer for SonyPersonalRenderer {
    fn name(&self) -> &'static str {
        "sony-personal"
    }

    fn render(
        &mut self,
        planes: &SevenPlanes,
        out: &mut [[f32; 2]; BLOCK_FRAMES],
    ) -> Result<(), String> {
        let status = unsafe {
            (self.process_fn)(
                self.ctx,
                planes.as_ptr(),
                out.as_mut_ptr() as *mut f32,
                self.metrics.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(format!("xm6_experimental_process failed with status {status}"));
        }
        Ok(())
    }
}

impl Drop for SonyPersonalRenderer {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.destroy_fn)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

fn read_f32le(path: &Path, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let need = expected * 4;
    if bytes.len() != need {
        return Err(format!(
            "invalid {} size: {} bytes (expected {need})",
            path.display(),
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_i32le(path: &Path, expected: usize) -> Result<Vec<i32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let need = expected * 4;
    if bytes.len() != need {
        return Err(format!(
            "invalid {} size: {} bytes (expected {need})",
            path.display(),
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
