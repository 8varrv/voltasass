use std::{fs, path::Path};
use voltasass_bench::{run_gate_c_suite, BenchResult};

fn main() -> BenchResult<()> {
    let report = run_gate_c_suite()?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/gate_c_v100.json");
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(&path, report.to_json())?;
    println!("{}", report.gpu.name);
    for m in report.measurements {
        println!(
            "{}: median {:.6} us, p95 {:.6} us{}",
            m.name,
            m.median_us,
            m.p95_us,
            m.effective_gbs
                .map_or(String::new(), |r| format!(", {r:.6} GB/s"))
        );
    }
    Ok(())
}
