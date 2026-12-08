use std::{env, error::Error, path::Path};
use voltasass_engine::{qwen4::Qwen4Model, SpeculativeMethod};
use voltasass_runtime::CudaDriver;

const PROMPTS: [(&str,&str,usize);3]=[
    ("France","The capital of France is",64),
    ("GPU","Explain how a GPU works in one concise sentence:",128),
    ("YAML","Repeat this exact YAML config and change only version from 1 to 2: name: voltasass, arch: sm70, gpu: Tesla V100-PCIE-32GB, version: 1, features: [pure-rust, sass-emitter, cuda-graph, paged-kv, speculative]. Output:",96),
];
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let path = args.next().ok_or("expected GGUF path")?;
    let mut kind = String::from("suite");
    let mut k = 4usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--spec-type" => kind = args.next().ok_or("missing spec type")?,
            "--spec-draft-tokens" => k = args.next().ok_or("missing K")?.parse()?,
            "--trace-step" => kind = "trace".into(),
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    let drv = CudaDriver::load()?;
    let ctx = drv.retain_primary(drv.find_sm70_device()?.ordinal)?;
    let mut baseline: Vec<Vec<usize>> = Vec::new();
    let mut baseline_bytes = 0;
    let mut parity = true;
    for native in [false, true] {
        if native && !matches!(kind.as_str(), "suite" | "mtp") {
            break;
        }
        let mut model = Qwen4Model::load_with_mtp(Path::new(&path), ctx.clone(), 256, native)?;
        model.set_graph(true);
        if !native {
            baseline_bytes = model.resident_bytes;
        }
        let modes = match (native, kind.as_str()) {
            (false, "trace") => {
                let ids = model.tokenizer.encode(PROMPTS[0].1);
                model.set_graph(false);
                model.generate(&ids, 2)?;
                return Ok(());
            }
            (false, "suite" | "ngram") => vec![("baseline", 0), ("ngram", k)],
            (false, "none" | "mtp") => vec![("baseline", 0)],
            (true, "suite") => (1..=4).map(|k| ("mtp", k)).collect(),
            (true, "mtp") => vec![("mtp", k)],
            _ => return Err("expected none, ngram, mtp, or suite".into()),
        };
        for (mode, k) in modes {
            let method = match mode {
                "mtp" => SpeculativeMethod::Mtp { draft_tokens: k },
                "ngram" => SpeculativeMethod::Ngram {
                    min_n: 2,
                    max_n: 5,
                    draft_tokens: k,
                },
                _ => SpeculativeMethod::None,
            };
            for (i, (label, prompt, count)) in PROMPTS.iter().copied().enumerate() {
                let ids = model.tokenizer.encode(prompt);
                let cold = model.generate_with_spec(&ids, count, method)?;
                if mode == "baseline" {
                    baseline.push(cold.tokens.clone());
                }
                let cold_equal = cold.tokens == baseline[i] && cold.tokens.len() == count;
                parity &= cold_equal;
                println!("warmup,{mode},{k},{label},{count},{cold_equal}");
                let r = model.generate_with_spec(&ids, count, method)?;
                let mismatch = r.tokens.iter().zip(&baseline[i]).position(|(a, b)| a != b);
                let equal = r.tokens == baseline[i];
                parity &= equal;
                println!("{mode},{k},{label},{count},{:.4},{},{},{},{:.5},{:.5},{:.4},{:.4},{},{equal},{mismatch:?}",
                    (count-1) as f64/r.decode.as_secs_f64(),r.proposed,r.accepted,r.steps,
                    r.accepted as f64/r.proposed.max(1) as f64,(count-1) as f64/r.steps as f64,
                    r.verify.as_secs_f64()*1000./r.steps as f64,r.draft.as_secs_f64()*1000./r.steps as f64,
                    (model.resident_bytes+r.workspace_bytes) as i64-baseline_bytes as i64);
            }
        }
    }
    if !parity {
        return Err("greedy parity mismatch".into());
    }
    Ok(())
}
