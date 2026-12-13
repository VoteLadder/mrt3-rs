//! CPAL callbacks only transfer fixed stereo frames and stereo pairs. The
//! inference worker owns both non-callback ends of the bounded SPSC queues.
use super::{FRAME_SAMPLES, FRAME_VALUES, FrameAssembler, SAMPLE_RATE};
use anyhow::{Context, Result, bail};
use cpal::{
    Device, SampleFormat, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use rtrb::{Consumer, Producer, RingBuffer};
use std::sync::{
    Arc,
    atomic::{AtomicI32, AtomicU64, Ordering::Relaxed},
};
pub type Frame = [f32; FRAME_VALUES];
pub type Pair = [f32; 2];
#[derive(Default)]
pub struct Counters {
    pub dropped: AtomicU64,
    pub underruns: AtomicU64,
    pub errors: AtomicU64,
    pub played: AtomicU64,
    pub offset: AtomicI32,
}
pub struct Worker {
    pub incoming: Consumer<Frame>,
    pub outgoing: Producer<Pair>,
    pub stats: Arc<Counters>,
}
pub struct Capture {
    q: Producer<Frame>,
    stats: Arc<Counters>,
    asm: FrameAssembler,
}
pub struct Playback {
    q: Consumer<Pair>,
    stats: Arc<Counters>,
    started: bool,
    skip: usize,
    insert: usize,
    applied: i32,
    starved: bool,
}
pub fn queues(offset: i32) -> (Worker, Capture, Playback) {
    let (tx, rx) = RingBuffer::new(16);
    let (otx, orx) = RingBuffer::new(SAMPLE_RATE);
    let s = Arc::new(Counters::default());
    let offset = offset.clamp(-200, 400);
    s.offset.store(offset, Relaxed);
    (
        Worker {
            incoming: rx,
            outgoing: otx,
            stats: s.clone(),
        },
        Capture {
            q: tx,
            stats: s.clone(),
            asm: FrameAssembler::default(),
        },
        Playback {
            q: orx,
            stats: s,
            started: false,
            skip: 0,
            insert: 0,
            applied: offset,
            starved: false,
        },
    )
}
impl Capture {
    pub fn feed(&mut self, x: &[f32], channels: u16) {
        let push = |f: &Frame| {
            if self.q.push(*f).is_err() {
                self.stats.dropped.fetch_add(1, Relaxed);
            }
        };
        if channels == 1 {
            self.asm.push_mono(x, push)
        } else if self.asm.push_stereo(x, push).is_err() {
            self.stats.errors.fetch_add(1, Relaxed);
        }
    }
}
impl Playback {
    pub fn render(&mut self, out: &mut [f32]) {
        let target = self.stats.offset.load(Relaxed).clamp(-200, 400);
        if !self.started {
            // Accumulate six generated frames plus two captured frames for priming
            // and assembly. The actual latency also includes device and compute time.
            let prefill = ((240 + target) * 48) as usize;
            // Inference publishes whole frames. Wait for the whole-frame part,
            // then insert only the remaining stereo pairs. Otherwise +5 ms
            // would cost a whole extra 40 ms block at startup.
            if self.q.slots() < prefill / FRAME_SAMPLES * FRAME_SAMPLES {
                out.fill(0.);
                return;
            }
            self.insert = prefill % FRAME_SAMPLES;
            self.started = true;
            self.applied = target;
        }
        let change = (target - self.applied) * 48;
        self.applied = target;
        self.skip += (-change).max(0) as usize;
        self.insert += change.max(0) as usize;
        let mut n = 0;
        for dst in out.as_chunks_mut::<2>().0 {
            if self.insert > 0 {
                self.insert -= 1;
                *dst = [0.; 2];
                continue;
            }
            // Limit calibration work, even for a large burst of key events.
            if self.skip > 0 && self.q.slots() > 1 {
                let _ = self.q.pop();
                self.skip -= 1;
            }
            if let Ok(sample) = self.q.pop() {
                *dst = sample;
                self.starved = false;
                n += 1;
            } else {
                *dst = [0.; 2];
                if !self.starved {
                    self.stats.underruns.fetch_add(1, Relaxed);
                    self.starved = true;
                }
            }
        }
        self.stats.played.fetch_add(n, Relaxed);
    }
}
impl Worker {
    pub fn queue(&mut self, dry: &Frame, wet: &Frame, mix: f32) {
        if self.outgoing.slots() < FRAME_SAMPLES {
            self.stats.dropped.fetch_add(1, Relaxed);
            return;
        }
        for (a, b) in dry.as_chunks::<2>().0.iter().zip(wet.as_chunks::<2>().0) {
            let pair = std::array::from_fn(|k| ((1. - mix) * a[k] + mix * b[k]).clamp(-1., 1.));
            let _ = self.outgoing.push(pair);
        }
    }
}
pub fn list() -> Result<()> {
    let host = cpal::default_host();
    for d in host.input_devices()? {
        println!("in  {}", d.name()?)
    }
    for d in host.output_devices()? {
        println!("out {}", d.name()?)
    }
    Ok(())
}
fn device(name: Option<&str>, capture: bool) -> Result<Device> {
    let h = cpal::default_host();
    if let Some(name) = name {
        let mut iter = if capture {
            h.input_devices()?
        } else {
            h.output_devices()?
        };
        return iter
            .find(|d| d.name().is_ok_and(|n| n == name))
            .context("No such device; use --list-devices");
    }
    if capture {
        h.default_input_device()
    } else {
        h.default_output_device()
    }
    .context("No default audio device")
}
fn config(d: &Device, input: bool, mono: bool) -> Result<(StreamConfig, SampleFormat)> {
    let choices: Vec<_> = if input {
        d.supported_input_configs()?.collect()
    } else {
        d.supported_output_configs()?.collect()
    };
    for ch in if mono {
        [1, 1]
    } else if input {
        [2, 1]
    } else {
        [2, 2]
    } {
        for fmt in [SampleFormat::F32, SampleFormat::I16] {
            for c in &choices {
                if c.channels() == ch
                    && c.sample_format() == fmt
                    && c.min_sample_rate().0 <= 48000
                    && c.max_sample_rate().0 >= 48000
                {
                    return Ok(((*c).with_sample_rate(cpal::SampleRate(48000)).config(), fmt));
                }
            }
        }
    }
    bail!("{} has no compatible 48 kHz format", d.name()?)
}
pub fn open(
    input: Option<&str>,
    output: Option<&str>,
    mono: bool,
    offset: i32,
) -> Result<(Worker, [Stream; 2])> {
    let mic = device(input, true)?;
    let speakers = device(output, false)?;
    let (ic, inf) = config(&mic, true, mono)?;
    let (oc, outf) = config(&speakers, false, false)?;
    let (w, mut cap, mut play) = queues(offset);
    let channels = ic.channels;
    let a = w.stats.clone();
    let b = w.stats.clone();
    let e1 = move |_| {
        a.errors.fetch_add(1, Relaxed);
    };
    let e2 = move |_| {
        b.errors.fetch_add(1, Relaxed);
    };
    let i = match inf {
        SampleFormat::F32 => {
            mic.build_input_stream(&ic, move |x: &[f32], _| cap.feed(x, channels), e1, None)?
        }
        _ => mic.build_input_stream(
            &ic,
            move |x: &[i16], _| {
                let mut tmp = [0.; 512];
                for part in x.chunks(512) {
                    for (s, &v) in tmp.iter_mut().zip(part) {
                        *s = f32::from(v) / 32768.;
                    }
                    cap.feed(&tmp[..part.len()], channels)
                }
            },
            e1,
            None,
        )?,
    };
    let o = match outf {
        SampleFormat::F32 => {
            speakers.build_output_stream(&oc, move |x: &mut [f32], _| play.render(x), e2, None)?
        }
        _ => speakers.build_output_stream(
            &oc,
            move |x: &mut [i16], _| {
                let mut tmp = [0.; 512];
                for part in x.chunks_mut(512) {
                    play.render(&mut tmp[..part.len()]);
                    for (dst, &v) in part.iter_mut().zip(&tmp) {
                        *dst = (v * 32768.) as i16;
                    }
                }
            },
            e2,
            None,
        )?,
    };
    o.play()?;
    i.play()?;
    Ok((w, [i, o]))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefill_mix_and_starvation() {
        let (mut w, mut c, mut p) = queues(0);
        c.feed(&[0.25; 1920], 1);
        let dry = w.incoming.pop().unwrap();
        let mut out = [1.; FRAME_VALUES];
        for _ in 0..5 {
            w.queue(&dry, &[0.75; FRAME_VALUES], 0.5)
        }
        p.render(&mut out);
        assert_eq!(out, [0.; FRAME_VALUES]);
        w.queue(&dry, &[0.75; FRAME_VALUES], 0.5);
        for _ in 0..6 {
            p.render(&mut out);
            assert_eq!(out, [0.5; FRAME_VALUES]);
        }
        p.render(&mut out);
        p.render(&mut out);
        assert_eq!(w.stats.underruns.load(Relaxed), 1);
    }
    #[test]
    fn initial_offset_has_sample_resolution() {
        for ms in [-195, -5, 5, 35, 400] {
            let (mut w, _, mut p) = queues(ms);
            let n = ((240 + ms) * 48) as usize;
            let f = [0.75; FRAME_VALUES];
            for _ in 0..n / FRAME_SAMPLES {
                w.queue(&f, &f, 1.);
            }
            let mut out = [0.; FRAME_VALUES];
            p.render(&mut out);
            assert_eq!(
                out.iter().position(|&x| x != 0.),
                Some(2 * (n % FRAME_SAMPLES))
            );
        }
    }
    #[test]
    fn full_input_never_blocks() {
        let (w, mut c, _) = queues(0);
        for _ in 0..18 {
            c.feed(&[0.; FRAME_VALUES], 2);
        }
        assert_eq!(w.incoming.slots(), 16);
        assert_eq!(w.stats.dropped.load(Relaxed), 2);
    }
    #[test]
    fn live_offset() {
        let (mut w, _, mut p) = queues(-200);
        let f = [1.; FRAME_VALUES];
        w.queue(&f, &f, 1.);
        let mut out = [0.; 480];
        p.render(&mut out);
        assert_eq!(out, [1.; 480]);
        w.stats.offset.store(-195, Relaxed);
        p.render(&mut out);
        assert_eq!(out, [0.; 480]);
        p.render(&mut out);
        assert_eq!(out, [1.; 480]);
    }
}
