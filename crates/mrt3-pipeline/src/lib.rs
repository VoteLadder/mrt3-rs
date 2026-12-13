use anyhow::{Context, Result, ensure};
use mrt3_engine::Engine;
use std::{path::Path, time::Instant};
pub type Frame = [f32; mrt3_audio::FRAME_VALUES];
pub const ROLES: [&str; 7] = [
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
];
pub fn role_id(role: &str) -> Result<i32> {
    Ok(ROLES
        .iter()
        .position(|&s| s == role)
        .context("Unknown role")? as i32)
}
pub fn compile_prompt(base: &Path, text: &str) -> Result<([f32; 768], [i32; 12])> {
    ensure!(!text.trim().is_empty(), "empty prompt");
    let sp = sentencepiece_rs::SentencePieceProcessor::open(base.join("spm.model"))?;
    let labels = sp.encode_to_ids(&text.to_lowercase())?;
    let mut ids = [0; 128];
    let mut pads = [1.; 128];
    ids[0] = 1;
    pads[0] = 0.;
    for (i, v) in labels.iter().take(127).enumerate() {
        ids[i + 1] = (*v).try_into()?;
        pads[i + 1] = 0.;
    }
    let bytes = include_bytes!("mapper-noise.f32");
    let noise =
        std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()));
    mrt3_engine::musiccoca(base, ids, pads, noise)
}
pub fn style(text: &str) -> Result<[i32; 12]> {
    let home = std::env::var_os("MRT3_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let (_, mut codes) = compile_prompt(&home.join("models/resources/musiccoca"), text)?;
    codes[6..].fill(-1);
    Ok(codes.map(|x| x + 7))
}
pub struct Pipeline {
    engine: Engine,
    cond: [i32; 24],
    prev: Option<Frame>,
}
pub struct Block {
    pub dry: Frame,
    pub wet: Frame,
    pub codes: [i32; 8],
    pub tokens: [i16; 12],
    pub enc_ms: f64,
    pub sampler_ms: f64,
}
impl Pipeline {
    pub fn new(path: &Path, prompt: &str, role: &str) -> Result<Self> {
        let mut cond = [0; 24];
        cond[20] = 7 + role_id(role)?;
        cond[21..].copy_from_slice(&[18, 12, 29]);
        cond[..12].copy_from_slice(&style(prompt)?);
        Ok(Self {
            engine: Engine::load(path)?,
            cond,
            prev: None,
        })
    }
    pub fn memory(&self) -> Option<[i64; 3]> {
        self.engine.memory()
    }
    pub fn reset(&mut self) {
        self.prev = None;
        self.engine.reset()
    }
    pub fn set_style(&mut self, v: [i32; 12]) {
        self.cond[..12].copy_from_slice(&v)
    }
    pub fn set_role(&mut self, v: i32) {
        self.cond[20] = v + 7
    }
    pub fn push(&mut self, pcm: Frame) -> Result<Option<Block>> {
        let start = Instant::now();
        let codes = self.engine.encode(&pcm)?;
        let Some(dry) = self.prev.replace(pcm) else {
            return Ok(None);
        };
        let enc_ms = start.elapsed().as_secs_f64() * 1000.;
        let split = Instant::now();
        for (dst, v) in self.cond[12..20].iter_mut().zip(codes) {
            *dst = v + 7;
        }
        let result = self.engine.generate(&self.cond)?;
        Ok(Some(Block {
            dry,
            wet: std::array::from_fn(|i| f32::from(result[i]) / 32768.),
            tokens: result[3840..].try_into().unwrap(),
            codes,
            enc_ms,
            sampler_ms: split.elapsed().as_secs_f64() * 1000.,
        }))
    }
    pub fn warmup(&mut self, n: usize) -> Result<()> {
        for _ in 0..=n {
            self.push([0.; 3840])?;
        }
        self.reset();
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roles() {
        assert_eq!(role_id("drums").unwrap(), 1);
        assert_eq!(role_id("bass+drums+other").unwrap(), 6);
        assert!(role_id("guitar").is_err());
    }
}
