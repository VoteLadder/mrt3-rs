use mrt3_audio::duplex;
use std::time::{Duration, Instant};
fn main() -> anyhow::Result<()> {
    for mono in [false, true] {
        let (mut w, _streams) = duplex::open(Some("pipewire"), Some("pipewire"), mono, 0)?;
        let start = Instant::now();
        let mut levels = Vec::new();
        while start.elapsed() < Duration::from_secs(4) {
            if let Ok(x) = w.incoming.pop() {
                levels.push(
                    10. * (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32)
                        .max(1e-10)
                        .log10(),
                );
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        levels.sort_by(f32::total_cmp);
        anyhow::ensure!(levels.len() > 80, "missing audio");
        println!(
            "mono={mono} frames={} median={} max={} aboveThreshold={}",
            levels.len(),
            levels[levels.len() / 2],
            levels.last().unwrap(),
            levels.iter().filter(|s| **s >= -34.).count()
        );
    }
    Ok(())
}
