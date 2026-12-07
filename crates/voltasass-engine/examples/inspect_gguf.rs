use std::{env, io};
use voltasass_gguf::{dequant::type_name, reader::Gguf};

fn main() -> io::Result<()> {
    let mut g = Gguf::open(
        env::args_os()
            .nth(1)
            .ok_or_else(|| io::Error::other("expected GGUF path"))?,
    )?;
    println!("{:#?}", g.architecture());
    for (k, v) in &g.metadata {
        if !k.starts_with("qwen35.") && !k.starts_with("tokenizer.ggml.") {
            continue;
        }
        use voltasass_gguf::reader::Value;
        match v {
            Value::Array { values, .. } if values.len() > 32 => {
                println!("{k} [{} values]", values.len())
            }
            Value::Strings(s) => println!("{k} [{} strings]", s.len()),
            _ => println!("{k} {v:?}"),
        }
    }
    for t in g.tensors.clone() {
        if t.name.starts_with("blk.")
            && !t.name.starts_with("blk.0.")
            && !t.name.starts_with("blk.3.")
        {
            continue;
        }
        print!("{} {:?} {}", t.name, t.dims, type_name(t.ggml_type));
        if t.ggml_type == 0 {
            let data = g.read_tensor(&t.name)?;
            let mut sum = 0f64;
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for bytes in data.chunks_exact(4) {
                let x = f32::from_le_bytes(bytes.try_into().unwrap());
                sum += f64::from(x);
                min = min.min(x);
                max = max.max(x);
            }
            print!(
                " mean={:.6} min={min:.6} max={max:.6}",
                sum / (data.len() / 4) as f64
            );
        }
        println!();
    }
    Ok(())
}
