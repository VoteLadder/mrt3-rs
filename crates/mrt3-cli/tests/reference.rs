//! Explicit opt-in because this loads over 9 GB of parameters on a real GPU.
use std::{fs, path::Path, process::Command};
#[test]
#[ignore = "requires private A4000, full export and golden fixture"]
fn native_reference_matches_jax() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let run = dir
        .join("runs")
        .join(format!("reference-test-{}", std::process::id()));
    fs::create_dir_all(&run).unwrap();
    let out = run.join("native.wav");
    let status = Command::new(env!("CARGO_BIN_EXE_mrt3"))
        .current_dir(&dir)
        .args([
            "--engine",
            "engines/reference",
            "--input",
            "tests/fixtures/input_10s.wav",
            "--output",
        ])
        .arg(&out)
        .arg("--trace")
        .arg(run.join("frames.csv"))
        .status()
        .unwrap();
    assert!(status.success());
    let mut got = hound::WavReader::open(out).unwrap();
    let mut want =
        hound::WavReader::open(dir.join("tests/fixtures/golden/output_audio.wav")).unwrap();
    assert_eq!(got.spec(), want.spec());
    assert_eq!(got.duration(), 480000);
    for (i, (x, y)) in got.samples::<i16>().zip(want.samples::<i16>()).enumerate() {
        assert_eq!(x.unwrap(), y.unwrap(), "PCM sample {i}");
    }
}
