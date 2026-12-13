//! One GPU, single-owner, synchronous Rust boundary to the CUDA PJRT runtime.
use anyhow::{Result, anyhow, ensure};
use std::{
    env,
    ffi::{CStr, CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
};
unsafe extern "C" {
    fn mrt_style(
        base: *const c_char,
        ids: *mut i32,
        pads: *mut f32,
        noise: *mut f32,
        emb: *mut f32,
        codes: *mut i32,
        error: *mut c_char,
        len: usize,
    ) -> i32;
    fn mrt_new(plugin: *const c_char, dir: *const c_char) -> *mut c_void;
    fn mrt_free(r: *mut c_void);
    fn mrt_reset(r: *mut c_void);
    fn mrt_memory(r: *mut c_void, out: *mut i64) -> i32;
    fn mrt_encode(r: *mut c_void, frame: *const f32, codes: *mut i32) -> i32;
    fn mrt_generate(r: *mut c_void, cond: *const i32, pcm: *mut i16) -> i32;
    fn mrt_error() -> *const c_char;
}
pub fn musiccoca(
    base: &Path,
    mut ids: [i32; 128],
    mut pads: [f32; 128],
    mut noise: [f32; 768],
) -> Result<([f32; 768], [i32; 12])> {
    let dir = CString::new(base.as_os_str().as_encoded_bytes())?;
    let mut error = [0; 1024];
    let mut embedding = [0.; 768];
    let mut codes = [0; 12];
    // All buffers have the sizes checked by the native LiteRT wrapper. The
    // synchronous call owns no Rust allocations beyond this function.
    if unsafe {
        mrt_style(
            dir.as_ptr(),
            ids.as_mut_ptr(),
            pads.as_mut_ptr(),
            noise.as_mut_ptr(),
            embedding.as_mut_ptr(),
            codes.as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    } != 0
    {
        return Err(anyhow!(
            "MusicCoCa: {}",
            unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
        ));
    }
    ensure!(
        codes.iter().all(|x| (0..1024).contains(x)),
        "invalid MusicCoCa code"
    );
    Ok((embedding, codes))
}
fn last() -> anyhow::Error {
    anyhow!(
        unsafe { CStr::from_ptr(mrt_error()) }
            .to_string_lossy()
            .into_owned()
    )
}
pub struct Engine {
    instance: NonNull<c_void>,
    failed: bool,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { mrt_free(self.instance.as_ptr()) }
    }
}
impl Engine {
    pub fn load(path: &Path) -> Result<Self> {
        let plugin = CString::new(
            env::var("PJRT_PLUGIN").map_err(|_| anyhow!("source export/env.sh first"))?,
        )?;
        let dir = CString::new(path.as_os_str().as_encoded_bytes())?;
        let instance =
            NonNull::new(unsafe { mrt_new(plugin.as_ptr(), dir.as_ptr()) }).ok_or_else(last)?;
        Ok(Self {
            instance,
            failed: false,
        })
    }
    pub fn memory(&self) -> Option<[i64; 3]> {
        let mut values = [-1; 3];
        (unsafe { mrt_memory(self.instance.as_ptr(), values.as_mut_ptr()) } == 0).then_some(values)
    }
    pub fn reset(&mut self) {
        unsafe { mrt_reset(self.instance.as_ptr()) }
    }
    pub fn encode(&mut self, pcm: &[f32; 3840]) -> Result<[i32; 8]> {
        ensure!(!self.failed, "GPU program failed previously");
        let mut c = [0; 8];
        if unsafe { mrt_encode(self.instance.as_ptr(), pcm.as_ptr(), c.as_mut_ptr()) } != 0 {
            self.failed = true;
            return Err(last());
        }
        ensure!(
            c.iter().all(|x| (0..1024).contains(x)),
            "encoder returned invalid codes"
        );
        Ok(c)
    }
    pub fn generate(&mut self, c: &[i32; 24]) -> Result<[i16; 3852]> {
        ensure!(!self.failed, "GPU program failed previously");
        let mut out = [0; 3852];
        if unsafe { mrt_generate(self.instance.as_ptr(), c.as_ptr(), out.as_mut_ptr()) } != 0 {
            self.failed = true;
            return Err(last());
        }
        ensure!(
            out[3840..].iter().all(|x| (-1..1024).contains(x)),
            "sampler returned invalid codes"
        );
        Ok(out)
    }
}
