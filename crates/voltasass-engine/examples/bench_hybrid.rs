use std::{env, error::Error, path::Path, time::Instant};
use voltasass_engine::{hybrid::HybridModel, SpeculativeMethod};
use voltasass_runtime::CudaDriver;
fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args().nth(1).ok_or("expected GGUF path")?;
    let driver = CudaDriver::load()?;
    let dev = driver.find_sm70_device()?;
    let ctx = driver.retain_primary(dev.ordinal)?;
    let start = Instant::now();
    let mut m = HybridModel::load(Path::new(&path), ctx, 128)?;
    println!(
        "load_s={:.3} resident_bytes={}",
        start.elapsed().as_secs_f64(),
        m.resident_bytes
    );
    for (prompt, count) in [
        ("The capital of France is", 32),
        ("Explain how a GPU works in one concise sentence:", 48),
    ] {
        let ids = m.tokenizer.encode(prompt);
        println!("prompt={prompt:?} ids={ids:?}");
        let mut baseline = Vec::new();
        for mode in ["greedy", "graph", "adaptive", "profile"] {
            m.set_graph(mode == "graph");
            let spec = mode == "adaptive";
            let method = if spec {
                SpeculativeMethod::Ngram {
                    min_n: 2,
                    max_n: 5,
                    draft_tokens: 4,
                }
            } else {
                SpeculativeMethod::None
            };
            let run = m.generate(&ids, count, method, spec, mode == "profile")?;
            println!("mode={mode} ttft_ms={:.3} tok_s={:.3} accepted={} proposed={} rollbacks={} gdn_ms={:.3} full_ms={:.3} head_ms={:.3}",run.ttft.as_secs_f64()*1000.,(count-1)as f64/run.decode.as_secs_f64(),run.accepted,run.proposed,run.rollbacks,run.gdn.as_secs_f64()*1000.,run.attention.as_secs_f64()*1000.,run.head.as_secs_f64()*1000.);
            println!("graph_launches={}", run.graph_launches);
            if mode == "graph" && run.graph_launches != count {
                return Err("expected one full graph launch per output token".into());
            }
            println!(
                "text={:?}\nids={:?}",
                m.tokenizer.decode(&run.tokens)?,
                run.tokens
            );
            if mode == "greedy" {
                baseline = run.tokens;
            } else if run.tokens != baseline {
                return Err("greedy IDs differ".into());
            }
        }
    }
    Ok(())
}
