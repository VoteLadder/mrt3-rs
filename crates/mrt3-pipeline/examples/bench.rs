use anyhow::{Result, ensure};
use mrt3_pipeline::Pipeline;
fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "engines/bf16".into());
    let mut p = Pipeline::new(path.as_ref(), "warm upright bass", "bass")?;
    println!("Loaded GPU model");
    p.warmup(6)?;
    let mut v = Vec::new();
    let mut first = None;
    for i in 0..=80 {
        if let Some(b) = p.push([0.; 3840])? {
            if i <= 3 {
                println!(
                    "{:?} {:?} {:.2} {:.2}",
                    b.codes, b.tokens, b.enc_ms, b.sampler_ms
                );
            }
            if i == 1 {
                first = Some(b.tokens)
            }
            v.push(b.enc_ms + b.sampler_ms);
        }
    }
    v.sort_by(f64::total_cmp);
    println!("p50 {:.3} p95 {:.3} max {:.3}", v[39], v[75], v[79]);
    p.reset();
    p.push([0.; 3840])?;
    ensure!(
        p.push([0.; 3840])?.unwrap().tokens == first.unwrap(),
        "reset changed first output"
    );
    Ok(())
}
