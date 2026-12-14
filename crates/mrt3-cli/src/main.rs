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
    /// Probe the same input as live mode, without loading the model or playing sound.
    #[arg(long, requires = "live")]
    check_mic: bool,
    /// Play the captured test once through the selected output after capture ends.
    #[arg(long, requires = "check_mic")]
    replay_mic: bool,
    #[arg(long,required_unless_present_any=["live","list_devices","loopback"])]
    input: Option<PathBuf>,
    #[arg(long, requires = "input")]
    output: Option<PathBuf>,
    /// Save generated stereo audio before mixing, during live or paced operation.
    #[arg(long, conflicts_with_all=["input","list_devices"])]
    record: Option<PathBuf>,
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
mod gate;
use gate::InputGate;

fn level_db(x: &Frame) -> f32 {
    let rms2 = x.iter().map(|s| s * s).sum::<f32>() / FRAME_VALUES as f32;
    10. * rms2.max(1e-10).log10()
}
fn stream(
    o: &Opt,
    p: &mut Pipeline,
    stats: &mut Stats,
    mut w: Worker,
    limit: Option<u64>,
) -> Result<()> {
    let recording = if let Some(path) = &o.record {
        ensure!(!path.exists(), "Recording already exists");
        let path = path.clone();
        let tmp = path.with_added_extension("part");
        let mut wav = hound::WavWriter::new(
            new_file(&tmp)?,
            hound::WavSpec {
                channels: 2,
                sample_rate: 48000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        let (tx, audio) = mpsc::sync_channel::<Frame>(128);
        let task = thread::spawn(move || -> Result<()> {
            for frame in audio {
                for v in frame {
                    wav.write_sample((v * 32768.).round() as i16)?;
                }
            }
            let samples = wav.duration();
            wav.finalize()?;
            if samples > 0 {
                std::fs::hard_link(&tmp, &path)?;
                std::fs::remove_file(tmp)?;
            }
            Ok(())
        });
        Some((tx, task))
    } else {
        None
    };
    let (rx, prompts) = controls();
    let start = Instant::now();
    let mut changed = 0;
    let mut applied = 0;
    let mut idle = start;
    let mut gate = InputGate::default();
    let mut peak_db = -100f32;
    let mut meter_count = 0;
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
        let db = level_db(&x);
        let was_open = gate.open;
        let accepted = gate.feed(x, db);
        peak_db = peak_db.max(db);
        meter_count += 1;
        if meter_count >= 6 || gate.open != was_open {
            eprintln!(
                "input_db={peak_db:.0} gate={}",
                if gate.open { "open" } else { "waiting" }
            );
            meter_count = 0;
            peak_db = -100.;
        }
        if !accepted {
            continue;
        }
        if !was_open {
            eprintln!(
                "Band triggered: 3 of 5 frames at or above {} dBFS, last {db:.1} dBFS",
                gate.threshold_db()
            );
        }
        for x in gate.pending.drain(..) {
            let t = Instant::now();
            if let Some(b) = p.push(x)? {
                w.queue(&b.dry, &b.wet, o.dry_wet);
                if let Some((tx, _)) = &recording {
                    ensure!(
                        tx.try_send(b.wet).is_ok(),
                        "Recording writer stalled or failed"
                    );
                }
                stats.add(&b, t.elapsed().as_secs_f64() * 1000.)?;
            }
        }
    }
    if let Some((tx, task)) = recording {
        drop(tx);
        task.join()
            .map_err(|_| anyhow::anyhow!("Recording thread failed"))??;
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
#[test]
fn waits_for_sustained_signal() {
    let mut g = InputGate::new(-38.);
    for db in [
        -100., -40., -40., -39., -39., -38., -31., -53., -53., -53., -53., -53.,
    ] {
        assert!(!g.feed([0.; FRAME_VALUES], db));
    }
    for (i, db) in [-36., -46., -35., -50., -33.].into_iter().enumerate() {
        assert_eq!(g.feed([(i + 1) as f32; FRAME_VALUES], db), i == 4);
    }
    assert_eq!(
        g.pending.drain(..).map(|f| f[0]).collect::<Vec<_>>(),
        [1., 2., 3., 4., 5.]
    );
    assert!(g.feed([0.; FRAME_VALUES], -100.));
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
    if o.check_mic {
        let (mut w, _streams) = duplex::open(
            o.input_device.as_deref(),
            o.output_device.as_deref(),
            o.mono,
            0,
        )?;
        let start = Instant::now();
        let mut levels = Vec::new();
        let mut preview = Vec::with_capacity(if o.replay_mic { 160 } else { 0 });
        while start.elapsed() < Duration::from_secs(6) {
            if let Ok(x) = w.incoming.pop() {
                levels.push(level_db(&x));
                if levels.len() % 5 == 0 {
                    let recent = &levels[levels.len() - 5..];
                    let peak = recent.iter().copied().fold(-100f32, f32::max);
                    eprintln!("input_db={peak:.0} gate=waiting");
                }
                if o.replay_mic {
                    preview.push(x);
                }
            } else {
                thread::sleep(Duration::from_millis(1));
            }
        }
        ensure!(
            levels.len() > 100 && w.stats.errors.load(Relaxed) == 0,
            "Missing microphone frames"
        );
        if o.replay_mic {
            let target = (preview.len() * FRAME_VALUES / 2) as u64;
            let playback = Instant::now();
            for (i, frame) in preview.iter().enumerate() {
                w.queue(frame, frame, 0.);
                thread::sleep(
                    Duration::from_millis(40 * (i + 1) as u64).saturating_sub(playback.elapsed()),
                );
            }
            while w.stats.played.load(Relaxed) < target
                && playback.elapsed() < Duration::from_secs(8)
            {
                thread::sleep(Duration::from_millis(5));
            }
            ensure!(
                w.stats.played.load(Relaxed) >= target && w.stats.errors.load(Relaxed) == 0,
                "Test playback incomplete"
            );
            thread::sleep(Duration::from_millis(150));
        }
        let best = levels
            .windows(5)
            .map(|s| {
                let mut a = [0.; 5];
                a.copy_from_slice(s);
                a.sort_by(f32::total_cmp);
                a[2]
            })
            .fold(-100f32, f32::max);
        let mut quiet = levels[..40].to_vec();
        quiet.sort_by(f32::total_cmp);
        println!(
            "{} {:.1} {:.1} {:.1}",
            levels.len(),
            quiet[20],
            levels.iter().copied().fold(-100f32, f32::max),
            best
        );
        return Ok(());
    }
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
    if stats.count == 0 && o.live {
        return Ok(());
    }
    stats.report()
}
