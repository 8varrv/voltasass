use std::{env, error::Error, path::Path, time::Instant};
use voltasass_engine::qwen4::Qwen4Model;
use voltasass_runtime::CudaDriver;
fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args().nth(1).ok_or("expected qwen4exp GGUF path")?;
    let trace = env::args().nth(2).as_deref() == Some("--trace-step");
    let drv = CudaDriver::load()?;
    let ctx = drv.retain_primary(drv.find_sm70_device()?.ordinal)?;
    let start = Instant::now();
    let mut model = Qwen4Model::load(Path::new(&path), ctx, 128)?;
    println!(
        "load_s={:.6} resident_bytes={} host_ple_bytes={}",
        start.elapsed().as_secs_f64(),
        model.resident_bytes,
        model.host_ple_bytes
    );
    if trace {
        // The final embedding-to-argmax interval is a decode step with a populated KV cache.
        let ids = model.tokenizer.encode("The capital of France is");
        model.generate(&ids, 2)?;
        return Ok(());
    }
    for (prompt, count) in [
        ("The capital of France is", 32),
        ("Explain how a GPU works in one concise sentence:", 48),
    ] {
        let ids = model.tokenizer.encode(prompt);
        println!("prompt={prompt:?} input_ids={ids:?}");
        let mut baseline = Vec::new();
        for graph in [false, true] {
            model.set_graph(graph);
            let r = model.generate(&ids, count)?;
            println!(
                "graph={graph} launches={} ttft_ms={:.6} tok_s={:.6}\ntext={:?}\nids={:?}",
                r.graph_launches,
                r.ttft.as_secs_f64() * 1000.,
                (count - 1) as f64 / r.decode.as_secs_f64(),
                model.tokenizer.decode(&r.tokens)?,
                r.tokens
            );
            println!(
                "ple_mean_us={:.3} ple_max_us={:.3}",
                r.ple_lookup.as_secs_f64() * 1e6 / (ids.len() + count - 1) as f64,
                r.ple_lookup_max.as_secs_f64() * 1e6
            );
            if graph {
                if r.tokens != baseline || r.graph_launches != count {
                    return Err("Qwen4 graph parity or launch count mismatch".into());
                }
            } else {
                baseline = r.tokens;
            }
        }
    }
    Ok(())
}
