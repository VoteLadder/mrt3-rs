//! Headless CPAL test only; requires the private graph created by pipewire_check.py.
use anyhow::{Result, ensure};
use mrt3_audio::duplex;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};
fn main() -> Result<()> {
    ensure!(
        std::env::var("MRT3_PRIVATE_GRAPH").as_deref() == Ok("yes"),
        "use export/pipewire_check.py"
    );
    let (mut w, _streams) = duplex::open(Some("mrt_in"), Some("mrt_out"), false, 0)?;
    let start = Instant::now();
    eprintln!("Running. Commands disabled");
    let mut peak = 0.0f32;
    let mut frames = 0;
    while start.elapsed() < Duration::from_secs(5) {
        if let Ok(x) = w.incoming.pop() {
            peak = x.iter().fold(peak, |a, x| a.max(x.abs()));
            w.queue(&x, &x, 1.0);
            frames += 1;
        } else {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
    println!(
        "frames={frames} peak={peak} played_pairs={} dropped_frames={} underruns={} device_errors={}",
        w.stats.played.load(Relaxed),
        w.stats.dropped.load(Relaxed),
        w.stats.underruns.load(Relaxed),
        w.stats.errors.load(Relaxed)
    );
    ensure!(
        frames > 95 && peak > 0.01 && w.stats.played.load(Relaxed) > 0,
        "no audio"
    );
    Ok(())
}
