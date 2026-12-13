use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use mrt3_audio::{
    FRAME_VALUES, FrameAssembler,
    duplex::{self, Worker},
};
use mrt3_pipeline::{self as pipe, Block, Frame, Pipeline};
use std::{
    fs::OpenOptions,
    io::{self, BufRead, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{atomic::Ordering::Relaxed, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Parser)]
#[command(about = "MRT3 accompaniment: 48 kHz stereo. Use headphones for live input.")]
struct Opt {
    /// Path to a local export. Default: $MRT3_HOME/engines/hybrid.
    #[arg(long)]
    engine: Option<PathBuf>,
    #[arg(long, default_value = "warm upright bass")]
    prompt: String,
    #[arg(long, default_value = "bass")]
    role: String,
    #[arg(long)]
    list_devices: bool,
    #[arg(long,required_unless_present_any=["live","list_devices","loopback"])]
    input: Option<PathBuf>,
    #[arg(long, requires = "input")]
    output: Option<PathBuf>,
    /// Open audio hardware; never implied by an offline run.
    #[arg(long,conflicts_with_all=["input","loopback"])]
    live: bool,
    /// Exercise the same audio queues with a paced WAV, not hardware.
    #[arg(long, conflicts_with = "input")]
    loopback: Option<PathBuf>,
    #[arg(long)]
    input_device: Option<String>,
    #[arg(long)]
    output_device: Option<String>,
    #[arg(long)]
    mono: bool,
    #[arg(long, default_value_t = 1.)]
    dry_wet: f32,
    #[arg(long, allow_hyphen_values = true, default_value_t = 0)]
    offset_ms: i32,
    #[arg(long)]
    benchmark: bool,
    /// Write per-frame timing, input and output codes to this new CSV file.
    #[arg(long)]
    trace: Option<PathBuf>,
    /// Limit live or paced operation (seconds).
    #[arg(long)]
    seconds: Option<u64>,
    /// Periodically change styles during a stress test (seconds).
    #[arg(long)]
    rotate: Option<u64>,
}
fn load(path: &Path) -> Result<(Vec<Frame>, usize)> {
    let mut w = hound::WavReader::open(path)?;
    let s = w.spec();
    ensure!(
        s.sample_rate == 48_000 && (1..=2).contains(&s.channels),
        "Expected 48 kHz mono or stereo"
    );
    let samples = match s.sample_format {
        hound::SampleFormat::Float => w.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 2f32.powi(i32::from(s.bits_per_sample) - 1);
            w.samples::<i32>()
                .map(|x| x.map(|v| v as f32 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    let n = samples.len() / usize::from(s.channels);
    ensure!(
        n > 0 && samples.iter().all(|v| v.is_finite()),
        "Invalid audio"
    );
    let mut frames = vec![];
    let mut a = FrameAssembler::default();
    if s.channels == 1 {
        a.push_mono(&samples, |x| frames.push(*x))
    } else {
        a.push_stereo(&samples, |x| frames.push(*x))
            .map_err(|_| anyhow::anyhow!("Incomplete stereo frame"))?;
    }
    if a.pending_samples() > 0 {
        let padding = 1920 - a.pending_samples();
        a.push_mono(&[0.; 1920][..padding], |x| frames.push(*x));
    }
    Ok((frames, n))
}
fn new_file(p: &Path) -> Result<BufWriter<std::fs::File>> {
    Ok(BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(p)
            .with_context(|| format!("Cannot create new file {}", p.display()))?,
    ))
}
#[derive(Default)]
struct Stats {
    trace: Option<BufWriter<std::fs::File>>,
    // Fixed-size 10 us histogram. Keep memory bounded for indefinite live runs.
    bins: Vec<u64>,
    count: u64,
    sum: f64,
    maximum: f64,
    late: u64,
    peak: f32,
    enc: f64,
    sampler: f64,
}
impl Stats {
    fn add(&mut self, b: &Block, ms: f64) -> Result<()> {
        if let Some(w) = &mut self.trace {
            write!(
                w,
                "{},{:.5},{:.5},{:.5}",
                self.count, b.enc_ms, b.sampler_ms, ms
            )?;
            for x in b.codes {
                write!(w, ",{x}")?;
            }
            for x in b.tokens {
                write!(w, ",{x}")?;
            }
            writeln!(w)?;
        }
        self.enc += b.enc_ms;
        self.sampler += b.sampler_ms;
        let bucket = ((ms * 100.).round() as usize).min(self.bins.len() - 1);
        self.bins[bucket] += 1;
        self.count += 1;
        self.sum += ms;
        self.maximum = self.maximum.max(ms);
        self.late += u64::from(ms >= 40.);
        self.peak = b.wet.iter().fold(self.peak, |a, x| a.max(x.abs()));
        Ok(())
    }
    fn report(&mut self) -> Result<()> {
        if let Some(t) = &mut self.trace {
            t.flush()?;
        }
        let n = self.count;
        ensure!(n > 0, "No complete output frames");
        let mean = self.sum / n as f64;
        let q = |p: u64| {
            let target = (n * p).div_ceil(100);
            let mut seen = 0;
            for (i, &v) in self.bins.iter().enumerate() {
                seen += v;
                if seen >= target {
                    return if i == self.bins.len() - 1 {
                        self.maximum
                    } else {
                        i as f64 / 100.
                    };
                }
            }
            self.maximum
        };
        println!(
            "frames={n} peak={:.5} encoder_mean_ms={:.3} sampler_decoder_mean_ms={:.3} total_mean_ms={mean:.3} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} max_ms={:.3} RTF={:.4} over40={}",
            self.peak,
            self.enc / n as f64,
            self.sampler / n as f64,
            q(50),
            q(95),
            q(99),
            self.maximum,
            mean / 40.,
            self.late
        );
        Ok(())
    }
}
fn offline(o: &Opt, p: &mut Pipeline, stats: &mut Stats, path: &Path) -> Result<()> {
    let (frames, n) = load(path)?;
    let mut writer = if let Some(f) = &o.output {
        Some(hound::WavWriter::new(
            new_file(f)?,
            hound::WavSpec {
                channels: 2,
                sample_rate: 48000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?)
    } else {
        ensure!(o.benchmark, "Provide --output or --benchmark");
        None
    };
    let mut left = n * 2;
    for x in frames
        .into_iter()
        .chain(std::iter::once([0.; FRAME_VALUES]))
    {
        let t = Instant::now();
        if let Some(b) = p.push(x)? {
            stats.add(&b, t.elapsed().as_secs_f64() * 1000.)?;
            if let Some(w) = &mut writer {
                for (&a, &v) in b.dry.iter().zip(&b.wet).take(left) {
                    w.write_sample(
                        (((1. - o.dry_wet) * a + o.dry_wet * v) * 32768.).round() as i16
                    )?;
                }
            }
            left = left.saturating_sub(FRAME_VALUES);
        }
    }
    ensure!(left == 0, "missing output");
    if let Some(w) = writer {
        w.finalize()?;
    }
    Ok(())
}

enum Control {
    Quit,
    Adjust(i32),
    Role(i32),
    Style([i32; 12]),
    Error(String),
}
fn controls() -> (mpsc::Receiver<Control>, mpsc::SyncSender<String>) {
    let (tx, rx) = mpsc::channel();
    let (prompt_tx, prompt_rx) = mpsc::sync_channel::<String>(2);
    let ctrl = tx.clone();
    thread::spawn(move || {
        for text in prompt_rx {
            let result = match pipe::style(&text) {
                Ok(v) => Control::Style(v),
                Err(e) => Control::Error(e.to_string()),
            };
            if ctrl.send(result).is_err() {
                return;
            }
        }
    });
    let q = prompt_tx.clone();
    thread::spawn(move || {
        for s in io::stdin().lock().lines().map_while(Result::ok) {
            let s = s.trim();
            let c = match s {
                "q" | "quit" => Control::Quit,
                "+" => Control::Adjust(5),
                "-" => Control::Adjust(-5),
                _ if s.starts_with("role ") => match pipe::role_id(s[5..].trim()) {
                    Ok(v) => Control::Role(v),
                    Err(e) => Control::Error(e.to_string()),
                },
                _ if s.starts_with("prompt ") => {
                    if q.try_send(s[7..].trim().into()).is_err() {
                        eprintln!("prompt queue busy");
                    }
                    continue;
                }
                _ => Control::Error("Use +, -, role NAME, prompt TEXT, q".into()),
            };
            if tx.send(c).is_err() {
                break;
            }
        }
    });
    (rx, prompt_tx)
}
fn stream(
    o: &Opt,
    p: &mut Pipeline,
    stats: &mut Stats,
    mut w: Worker,
    limit: Option<u64>,
) -> Result<()> {
    let (rx, prompts) = controls();
    let start = Instant::now();
    let mut changed = 0;
    let mut applied = 0;
    let mut idle = start;
    eprintln!("Running. Commands with Enter: + / - (5 ms), role NAME, prompt TEXT, q");
    'outer: loop {
        let elapsed = start.elapsed().as_secs();
        if limit.is_some_and(|sec| elapsed >= sec) {
            break;
        }
        if let Some(period) = o.rotate
            && elapsed / period > changed
        {
            changed += 1;
            let text = if changed % 2 == 1 {
                "bright plucked electric bass"
            } else {
                "warm upright bass"
            };
            let _ = prompts.try_send(text.into());
        }
        for c in rx.try_iter() {
            match c {
                Control::Quit => break 'outer,
                Control::Role(v) => {
                    p.set_role(v);
                    eprintln!("role={}", pipe::ROLES[v as usize]);
                }
                Control::Style(v) => {
                    p.set_style(v);
                    applied += 1;
                    eprintln!("style updated");
                }
                Control::Adjust(a) => {
                    let ms = (w.stats.offset.load(Relaxed) + a).clamp(-200, 400);
                    w.stats.offset.store(ms, Relaxed);
                    eprintln!("offset_ms={ms}")
                }
                Control::Error(e) => eprintln!("{e}"),
            }
        }
        if w.stats.errors.load(Relaxed) > 0 {
            bail!("Audio device error")
        }
        let Ok(x) = w.incoming.pop() else {
            ensure!(
                idle.elapsed() < Duration::from_secs(4),
                "Audio input stalled"
            );
            thread::sleep(Duration::from_micros(200));
            continue;
        };
        idle = Instant::now();
        let t = Instant::now();
        if let Some(b) = p.push(x)? {
            w.queue(&b.dry, &b.wet, o.dry_wet);
            stats.add(&b, t.elapsed().as_secs_f64() * 1000.)?;
        }
    }
    println!(
        "played_pairs={} dropped_frames={} underruns={} device_errors={} prompt_updates={} offset_ms={}",
        w.stats.played.load(Relaxed),
        w.stats.dropped.load(Relaxed),
        w.stats.underruns.load(Relaxed),
        w.stats.errors.load(Relaxed),
        applied,
        w.stats.offset.load(Relaxed)
    );
    Ok(())
}
fn main() -> Result<()> {
    let o = Opt::parse();
    if o.list_devices {
        return duplex::list();
    }
    ensure!(
        (0.0..=1.0).contains(&o.dry_wet) && (-200..=400).contains(&o.offset_ms),
        "Mix must be 0..1 and offset -200..400 ms"
    );
    ensure!(
        o.rotate != Some(0) && o.seconds != Some(0),
        "Use positive durations"
    );
    ensure!(
        o.input.is_none() || o.output.is_some() || o.benchmark,
        "Provide --output or --benchmark"
    );
    let home = std::env::var_os("MRT3_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let default_engine = home.join("engines/hybrid");
    let mut p = Pipeline::new(
        o.engine.as_deref().unwrap_or(&default_engine),
        &o.prompt,
        &o.role,
    )?;
    p.warmup(12)?;
    let mut stats = Stats {
        bins: vec![0; 100_001],
        ..Stats::default()
    };
    if let Some(f) = &o.trace {
        let mut w = new_file(f)?;
        write!(w, "frame,enc_ms,sampler_decoder_ms,total_ms")?;
        for i in 0..8 {
            write!(w, ",in{i}")?;
        }
        for i in 0..12 {
            write!(w, ",out{i}")?;
        }
        writeln!(w)?;
        stats.trace = Some(w);
    }
    if let Some(f) = &o.input {
        offline(&o, &mut p, &mut stats, f)?
    } else if let Some(path) = &o.loopback {
        let (frames, _) = load(path)?;
        let (w, mut cap, mut play) = duplex::queues(o.offset_ms);
        let seconds = o.seconds.unwrap_or(15);
        let (stop, done) = mpsc::channel::<()>();
        let device = thread::spawn(move || {
            let start = Instant::now();
            let mut buf = [0.; 960];
            let mut peak = 0f32;
            for i in 0..seconds * 100 {
                if done.try_recv().is_ok() {
                    break;
                }
                let x = &frames[(i / 4) as usize % frames.len()];
                let k = (i % 4) as usize * 960;
                cap.feed(&x[k..k + 960], 2);
                play.render(&mut buf);
                peak = buf.iter().fold(peak, |a, x| a.max(x.abs()));
                thread::sleep(
                    (start + Duration::from_millis((i + 1) * 10))
                        .saturating_duration_since(Instant::now()),
                );
            }
            peak
        });
        let run = stream(&o, &mut p, &mut stats, w, Some(seconds));
        let _ = stop.send(());
        let peak = device
            .join()
            .map_err(|_| anyhow::anyhow!("loopback failed"))?;
        run?;
        println!("paced loopback playback peak={peak:.5}");
        ensure!(peak > 0., "Loopback playback was silent");
    } else {
        let (w, _streams) = duplex::open(
            o.input_device.as_deref(),
            o.output_device.as_deref(),
            o.mono,
            o.offset_ms,
        )?;
        stream(&o, &mut p, &mut stats, w, o.seconds)?;
    }
    if o.benchmark {
        if let Some([used, peak, pool]) = p.memory() {
            println!("gpu_used_bytes={used} gpu_peak_bytes={peak} gpu_pool_bytes={pool}");
        } else {
            eprintln!("PJRT allocator stats unavailable");
        }
    }
    stats.report()
}
