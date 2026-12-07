use std::{collections::BTreeMap, env, io};
use voltasass_gguf::{dequant::type_name, reader::Gguf};

fn main() -> io::Result<()> {
    let path = env::args_os().nth(1).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: voltasass-gguf <path.gguf>",
        )
    })?;
    let g = Gguf::open(path)?;
    println!(
        "GGUF v{}, {} metadata keys, {} tensors, data starts at byte {}",
        g.version,
        g.metadata.len(),
        g.tensors.len(),
        g.data_offset
    );
    if let Some(a) = g.architecture() {
        println!("{a:#?}")
    }
    let t = g.tokenizer();
    println!(
        "Tokenizer: {} tokens, {} merges, BOS {:?}, EOS {:?}",
        t.tokens.map_or(0, |x| x.len()),
        t.merges.map_or(0, |x| x.len()),
        t.bos_token_id,
        t.eos_token_id
    );
    let mut counts = BTreeMap::new();
    for t in &g.tensors {
        *counts.entry(t.ggml_type).or_insert(0usize) += 1
    }
    for (id, count) in counts {
        println!("{} ({id}): {count}", type_name(id))
    }
    println!("Sample layer tensors:");
    for t in g
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("blk."))
        .take(12)
    {
        println!("  {} {:?} {}", t.name, t.dims, type_name(t.ggml_type))
    }
    Ok(())
}
