use voltasass_bench::{run_gate_c_suite, BenchResult};

#[test]
fn full_v100_calibration_checks_all_outputs() -> BenchResult<()> {
    let suite = run_gate_c_suite()?;
    assert_eq!(suite.measurements.len(), 4);
    for (m, bytes) in suite
        .measurements
        .iter()
        .zip([256 << 20, 256 << 20, 2usize << 30, 0])
    {
        println!(
            "{}: median {} us, p95 {} us, {:?} GB/s",
            m.name, m.median_us, m.p95_us, m.effective_gbs
        );
        assert_eq!(m.useful_bytes, bytes);
        assert_eq!(m.samples_us.len(), 15);
        let mut sorted = m.samples_us.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(m.median_us, sorted[7]);
        assert_eq!(m.p95_us, sorted[14]);
        if bytes != 0 {
            assert_eq!(m.effective_gbs.unwrap(), bytes as f64 / m.median_us / 1000.);
        }
    }
    Ok(())
}
