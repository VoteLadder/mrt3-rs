use mrt3_pipeline::Frame;
pub const GATE_ENV_VAR: &str = "MRT3_GATE_DB";
pub const GATE_DEFAULT_DB: f32 = -38.0;
pub const GATE_MIN_DB: f32 = -60.0;
pub const GATE_MAX_DB: f32 = -20.0;

/// Parse a threshold value. Missing, non-numeric, or non-finite
/// input falls back to the default; finite input is clamped to
/// -60..=-20 dBFS. Pure, so it is testable without mutating env.
pub fn parse_threshold_db(raw: Option<&str>) -> f32 {
    let Some(raw) = raw else {
        return GATE_DEFAULT_DB;
    };
    match raw.trim().parse::<f32>() {
        Ok(v) if v.is_finite() => v.clamp(GATE_MIN_DB, GATE_MAX_DB),
        _ => GATE_DEFAULT_DB,
    }
}

/// Threshold from MRT3_GATE_DB, falling back safely on any error
/// (unset, non-Unicode, invalid, or non-finite value).
pub fn threshold_db_from_env() -> f32 {
    parse_threshold_db(std::env::var(GATE_ENV_VAR).ok().as_deref())
}

pub struct InputGate {
    pub open: bool,
    pub pending: Vec<Frame>,
    hits: u8,
    threshold_db: f32,
}

impl InputGate {
    pub fn new(threshold_db: f32) -> Self {
        let threshold_db = if threshold_db.is_finite() {
            threshold_db.clamp(GATE_MIN_DB, GATE_MAX_DB)
        } else {
            GATE_DEFAULT_DB
        };
        Self {
            open: false,
            pending: Vec::with_capacity(5),
            hits: 0,
            threshold_db,
        }
    }

    pub fn from_env() -> Self {
        Self::new(threshold_db_from_env())
    }

    pub fn threshold_db(&self) -> f32 {
        self.threshold_db
    }

    /// Same interface as main.rs. Returns true once open; once
    /// open it stays open. While closed, only the last 5 frames
    /// are retained in `pending` for the caller to drain on open.
    /// Non-finite `db` (idle/silent/NaN) counts as a miss, never
    /// as a hit, and never panics.
    pub fn feed(&mut self, x: Frame, db: f32) -> bool {
        if !self.open {
            let hit = db.is_finite() && db >= self.threshold_db;
            // Keep only the last 5 hit/miss bits: 3 of last 5 opens.
            self.hits = ((self.hits << 1) | u8::from(hit)) & 31;
            if self.pending.len() == 5 {
                self.pending.remove(0);
            }
            self.open = self.hits.count_ones() >= 3;
        }
        self.pending.push(x);
        self.open
    }
}

impl Default for InputGate {
    fn default() -> Self {
        Self::from_env()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(v: f32) -> Frame {
        [v; mrt3_audio::FRAME_VALUES]
    }

    #[test]
    fn waits_for_sustained_signal() {
        // Original main.rs test, now at the default -38 dBFS.
        let mut g = InputGate::new(GATE_DEFAULT_DB);
        for db in [
            -100., -40., -40., -39., -39., -38., -31., -53., -53., -53., -53., -53.,
        ] {
            assert!(!g.feed(frame(0.), db));
        }
        for (i, db) in [-36., -46., -35., -50., -33.].into_iter().enumerate() {
            assert_eq!(g.feed(frame((i + 1) as f32), db), i == 4);
        }
        assert_eq!(
            g.pending.drain(..).map(|f| f[0]).collect::<Vec<_>>(),
            [1., 2., 3., 4., 5.]
        );
        assert!(g.feed(frame(0.), -100.));
    }

    #[test]
    fn quiet_peaks_open_at_lower_threshold() {
        // Peaks below the old -38 dBFS RMS gate now open at -50:
        // 3 hits in the last 5 frames, pending keeps those 5.
        let mut g = InputGate::new(-50.0);
        for (i, db) in [-52., -48., -55., -49., -47.].into_iter().enumerate() {
            assert_eq!(g.feed(frame((i + 1) as f32), db), i == 4, "frame {i}");
        }
        assert_eq!(
            g.pending.drain(..).map(|f| f[0]).collect::<Vec<_>>(),
            [1., 2., 3., 4., 5.]
        );
    }

    #[test]
    fn idle_and_non_finite_db_never_open() {
        let mut g = InputGate::new(-60.0);
        for db in [-100., f32::NAN, f32::NEG_INFINITY, -90., f32::INFINITY] {
            assert!(!g.feed(frame(0.), db));
        }
        // NaN interspersed with real hits must not count as a hit:
        // hits are only frames 2 and 4, so 2 of 5 stays closed.
        let mut g = InputGate::new(-38.0);
        for db in [-36., f32::NAN, -36., f32::NAN, -100.] {
            assert!(!g.feed(frame(0.), db));
        }
    }

    #[test]
    fn pending_is_capped_at_last_five_while_closed() {
        let mut g = InputGate::new(GATE_DEFAULT_DB);
        for i in 1..=9 {
            assert!(!g.feed(frame(i as f32), -90.));
        }
        assert_eq!(
            g.pending.iter().map(|f| f[0]).collect::<Vec<_>>(),
            [5., 6., 7., 8., 9.]
        );
    }

    #[test]
    fn threshold_parsing_is_safe_and_clamped() {
        assert_eq!(parse_threshold_db(None), -38.0);
        assert_eq!(parse_threshold_db(Some("")), -38.0);
        assert_eq!(parse_threshold_db(Some("loud")), -38.0);
        assert_eq!(parse_threshold_db(Some("NaN")), -38.0);
        assert_eq!(parse_threshold_db(Some("inf")), -38.0);
        assert_eq!(parse_threshold_db(Some("-45.5")), -45.5);
        assert_eq!(parse_threshold_db(Some(" -50 ")), -50.0);
        assert_eq!(parse_threshold_db(Some("-70")), -60.0);
        assert_eq!(parse_threshold_db(Some("0")), -20.0);
        assert_eq!(InputGate::new(f32::NAN).threshold_db(), -38.0);
        assert_eq!(InputGate::new(-99.0).threshold_db(), -60.0);
        let d = InputGate::default();
        assert!((-60.0..=-20.0).contains(&d.threshold_db()));
        assert!(!d.open && d.pending.is_empty());
    }
}
