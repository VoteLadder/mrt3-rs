//! Allocation-free assembly of 48 kHz stereo audio into 40 ms model frames.
//!
//! Device setup, capture and playback are in `duplex`.
pub mod duplex;

pub const SAMPLE_RATE: usize = 48_000;
pub const FRAME_SAMPLES: usize = 1_920;
pub const CHANNELS: usize = 2;
pub const FRAME_VALUES: usize = FRAME_SAMPLES * CHANNELS;

#[derive(Debug, PartialEq, Eq)]
pub enum InputError {
    /// Stereo samples must contain complete left/right pairs.
    IncompleteStereoSample,
}

/// Accumulates arbitrary-length input slices without heap allocation.
/// Input must already be sampled at 48 kHz; no resampling is performed.
pub struct FrameAssembler {
    frame: [f32; FRAME_VALUES],
    len: usize,
}

impl Default for FrameAssembler {
    fn default() -> Self {
        Self {
            frame: [0.0; FRAME_VALUES],
            len: 0,
        }
    }
}

impl FrameAssembler {
    /// Push mono samples, duplicated to left and right. The callback receives
    /// each complete interleaved stereo frame synchronously and must not block.
    pub fn push_mono(&mut self, input: &[f32], mut on_frame: impl FnMut(&[f32; FRAME_VALUES])) {
        for &sample in input {
            self.push_pair(sample, sample, &mut on_frame);
        }
    }

    /// Push interleaved stereo samples. Odd-length input is rejected atomically.
    pub fn push_stereo(
        &mut self,
        input: &[f32],
        mut on_frame: impl FnMut(&[f32; FRAME_VALUES]),
    ) -> Result<(), InputError> {
        if !input.len().is_multiple_of(CHANNELS) {
            return Err(InputError::IncompleteStereoSample);
        }
        for pair in input.as_chunks::<CHANNELS>().0 {
            self.push_pair(pair[0], pair[1], &mut on_frame);
        }
        Ok(())
    }

    /// Number of stereo sample pairs retained for the next call.
    pub fn pending_samples(&self) -> usize {
        self.len / CHANNELS
    }

    fn push_pair(
        &mut self,
        left: f32,
        right: f32,
        on_frame: &mut impl FnMut(&[f32; FRAME_VALUES]),
    ) {
        self.frame[self.len] = left;
        self.frame[self.len + 1] = right;
        self.len += CHANNELS;
        if self.len == FRAME_VALUES {
            on_frame(&self.frame);
            self.len = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_is_duplicated_across_irregular_chunks() {
        let mut a = FrameAssembler::default();
        let mono: Vec<f32> = (0..FRAME_SAMPLES * 2 + 7).map(|x| x as f32).collect();
        let mut output = Vec::new();
        for chunk in mono.chunks(137) {
            a.push_mono(chunk, |f| output.extend_from_slice(f));
        }
        assert_eq!(a.pending_samples(), 7);
        assert_eq!(output.len(), FRAME_VALUES * 2);
        for (pair, &value) in output.as_chunks::<2>().0.iter().zip(&mono) {
            assert_eq!(*pair, [value, value]);
        }
    }

    #[test]
    fn stereo_preserves_channels_and_crosses_frame_boundary() {
        let mut a = FrameAssembler::default();
        let input: Vec<f32> = (0..(FRAME_VALUES + 8)).map(|x| x as f32).collect();
        let mut output = Vec::new();
        for chunk in input.chunks(12) {
            a.push_stereo(chunk, |f| output.extend_from_slice(f))
                .unwrap();
        }
        assert_eq!(output, input[..FRAME_VALUES]);
        assert_eq!(a.pending_samples(), 4);
    }

    #[test]
    fn odd_stereo_input_is_rejected_without_changing_state() {
        let mut a = FrameAssembler::default();
        a.push_stereo(&[1.0, 2.0], |_| panic!()).unwrap();
        assert_eq!(
            a.push_stereo(&[3.0, 4.0, 5.0], |_| panic!()),
            Err(InputError::IncompleteStereoSample)
        );
        assert_eq!(a.pending_samples(), 1);
    }

    #[test]
    fn mono_and_stereo_can_share_partial_frame() {
        let mut a = FrameAssembler::default();
        a.push_mono(&vec![0.25; FRAME_SAMPLES - 1], |_| panic!());
        let mut seen = false;
        a.push_stereo(&[0.5, -0.5], |f| {
            assert_eq!(&f[FRAME_VALUES - 2..], &[0.5, -0.5]);
            seen = true;
        })
        .unwrap();
        assert!(seen);
        assert_eq!(a.pending_samples(), 0);
    }
}
