//! Versioned QPN/G128 checkpoint directory. Payload names and shapes are
//! derived from configuration, never interpreted as paths from a manifest.
//! Publish the manifest last: incomplete writes are not loadable checkpoints.
use super::*;
use std::{collections::BTreeMap, fmt::Write, fs};
pub(crate) use voltasass_core::sha256::sha256_hex;

const VERSION: &str = "voltasass-qwen3-qpn-g128-n32-paired-v1";
pub fn load_tokenizer(dir: &Path) -> LoadResult<crate::tokenizer::Tokenizer> {
    let bytes = Reader::open(dir)?.bytes("tokenizer.json")?;
    crate::tokenizer::Tokenizer::from_value(crate::safetensors::parse_json(&bytes)?)
}
pub fn load_config(dir: &Path, capacity: usize) -> LoadResult<QwenConfig> {
    let bytes = Reader::open(dir)?.bytes("config.json")?;
    let json = crate::safetensors::parse_json(&bytes)?;
    QwenConfig::from_value(&json, capacity)
}
struct Reader<'a> {
    dir: &'a Path,
    ready: BTreeMap<String, Vec<u8>>,
    hashes: BTreeMap<String, String>,
}
fn read_checked(dir: &Path, name: &str, hash: &str) -> Result<Vec<u8>, String> {
    let bytes = fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    if sha256_hex(&bytes) != hash {
        return Err(format!("SHA-256 mismatch for {name}"));
    }
    Ok(bytes)
}

impl<'a> Reader<'a> {
    fn open(dir: &'a Path) -> LoadResult<Self> {
        let text = fs::read_to_string(dir.join("manifest.sha256"))?;
        let mut lines = text.lines();
        if lines.next() != Some(VERSION) {
            return Err("unsupported checkpoint layout/version".into());
        }
        let mut hashes = BTreeMap::new();
        for line in lines {
            let (hash, name) = line.split_once("  ").ok_or("invalid SHA-256 manifest")?;
            if hash.len() != 64
                || !hash.bytes().all(|b| b.is_ascii_hexdigit())
                || hashes.insert(name.into(), hash.into()).is_some()
            {
                return Err("invalid SHA-256 entry".into());
            }
        }
        Ok(Self {
            dir,
            hashes,
            ready: BTreeMap::new(),
        })
    }
    fn bytes(&mut self, name: &str) -> LoadResult<Vec<u8>> {
        if let Some(bytes) = self.ready.remove(name) {
            return Ok(bytes);
        }
        let hash = self
            .hashes
            .remove(name)
            .ok_or_else(|| format!("missing manifest entry: {name}"))?;
        Ok(read_checked(self.dir, name, &hash)?)
    }
    /// Verify independent payloads concurrently; only retain one layer of host weights.
    fn prefetch_layer(&mut self, idx: usize) -> LoadResult<()> {
        let dir = self.dir;
        std::thread::scope(|scope| -> LoadResult<()> {
            let mut jobs = Vec::new();
            for suffix in ["qkv.qpn", "o.qpn", "gate_up.paired", "down.qpn"] {
                let name = format!("{idx}.{suffix}");
                let hash = self
                    .hashes
                    .remove(&name)
                    .ok_or_else(|| format!("missing manifest entry: {name}"))?;
                jobs.push(scope.spawn(move || -> Result<_, String> {
                    let bytes = read_checked(dir, &name, &hash)?;
                    Ok((name, bytes))
                }));
            }
            for j in jobs {
                let (name, bytes) = j.join().map_err(|_| "checksum worker panicked")??;
                self.ready.insert(name, bytes);
            }
            Ok(())
        })
    }
    fn dense(&mut self, ctx: &CudaContext, name: &str, count: usize) -> LoadResult<DeviceBuffer> {
        let bytes = self.bytes(name)?;
        if count.checked_mul(4) != Some(bytes.len()) {
            return Err(format!("invalid dense tensor size: {name}").into());
        }
        Ok(upload(ctx, &bytes)?)
    }
    fn trunk(
        &mut self,
        e: &DecodeEngine,
        name: &str,
        n: usize,
        k: usize,
        projection: Projection,
    ) -> LoadResult<Matrix> {
        Ok(Matrix::from_trunk_tiles(
            e, n, k, &mut self.bytes(name)?, projection,
        )?)
    }
}

fn validate_save(mtp_layers: usize, context: usize, position_limit: usize) -> LoadResult<()> {
    if mtp_layers != 0 {
        return Err("vpack cannot store resident MTP layers".into());
    }
    if position_limit < context {
        return Err("position limit below resident context".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vpack_rejects_resident_mtp() {
        assert!(validate_save(0, 8, 8).is_ok());
        assert!(validate_save(1, 8, 8)
            .unwrap_err()
            .to_string()
            .contains("MTP"));
    }
}

/// Save immutable weights only (never live KV/graphs). `tokenizer` is the
/// optional tokenizer.json of this checkpoint. The position limit belongs to
/// the architecture, not to the scratch capacity used while converting it.
pub fn save(
    model: &QwenModel,
    dir: &Path,
    tokenizer: Option<&Path>,
    position_limit: usize,
) -> LoadResult<()> {
    validate_save(model.num_mtp_layers(), model.c.max_seq_len, position_limit)?;
    fs::create_dir_all(dir)?;
    if fs::read_dir(dir)?.next().is_some() {
        return Err("save-vpack destination must be empty".into());
    }
    model.e.stream().synchronize()?;
    // An exclusive staging file also prevents two concurrent writers from
    // interleaving payload files in a newly created directory.
    let mut staging = fs::File::create_new(dir.join("manifest.tmp"))?;
    let mut manifest = format!("{VERSION}\n");
    let mut put = |name: &str, data: &[u8]| -> LoadResult<()> {
        fs::write(dir.join(name), data)?;
        writeln!(manifest, "{}  {name}", sha256_hex(data))?;
        Ok(())
    };
    let c = model.c.layer;
    let window = model
        .c
        .sliding_window
        .map_or("null".into(), |w| w.to_string());
    let use_window = model.c.sliding_window.is_some();
    let scaling=model.c.rope_scaling.map_or("null".into(),|s|format!(r#"{{"rope_type":"llama3","factor":{},"low_freq_factor":{},"high_freq_factor":{},"original_max_position_embeddings":{}}}"#,s.factor,s.low_freq_factor,s.high_freq_factor,s.original_max_position_embeddings));
    let rotary = model.rotary_dim();
    let config = format!(
        r#"{{"model_type":"{}","eos_token_id":{:?},"sliding_window":{window},"use_sliding_window":{use_window},"rope_scaling":{scaling},"hidden_size":{},"intermediate_size":{},"num_attention_heads":{},"num_key_value_heads":{},"rotary_dim":{rotary},"head_dim":{},"rms_norm_eps":{},"rope_theta":{},"num_hidden_layers":{},"vocab_size":{},"tie_word_embeddings":{},"max_position_embeddings":{position_limit}}}"#,
        model.c.model_type.as_str(),
        model.c.eos_token_ids,
        c.hidden_size,
        c.intermediate_size,
        c.num_q_heads,
        c.num_kv_heads,
        c.head_dim,
        c.rms_eps,
        c.rope_theta,
        model.c.num_layers,
        model.c.vocab_size,
        model.c.tie_word_embeddings
    );
    put("config.json", config.as_bytes())?;
    put(
        "tokenizer.json",
        &tokenizer.map(fs::read).transpose()?.unwrap_or_default(),
    )?;
    let tensor = |b: Option<&DeviceBuffer>| -> LoadResult<Vec<u8>> {
        let mut data = vec![0; b.map_or(0, DeviceBuffer::size_bytes)];
        if let Some(b) = b {
            b.copy_to(&mut data)?;
        }
        Ok(data)
    };
    put("embedding.f32", &tensor(Some(&model.embeddings))?)?;
    put("norm.f32", &tensor(Some(&model.gamma))?)?;
    put("head.qpn", &tensor(Some(&model.head.data))?)?;
    for (idx, l) in model.layers.iter().enumerate() {
        let w = &l.weights;
        for (suffix, matrix) in [
            ("qkv.qpn", &w.qkv_proj),
            ("o.qpn", &w.o_proj),
            ("gate_up.paired", &w.gate_up),
            ("down.qpn", &w.down_proj),
        ] {
            put(&format!("{idx}.{suffix}"), &matrix.v1_payload()?)?;
        }
        for (suffix, b) in [
            ("q_norm", w.q_norm.as_ref()),
            ("k_norm", w.k_norm.as_ref()),
            ("input_norm", Some(&w.input_ln)),
            ("post_norm", Some(&w.post_attn_ln)),
        ] {
            put(&format!("{idx}.{suffix}"), &tensor(b)?)?;
        }
        if w.qkv_bias.is_some() {
            put(&format!("{idx}.qkv_bias"), &tensor(w.qkv_bias.as_ref())?)?;
        }
    }
    std::io::Write::write_all(&mut staging, manifest.as_bytes())?;
    drop(staging);
    fs::rename(dir.join("manifest.tmp"), dir.join("manifest.sha256"))?;
    Ok(())
}
pub fn load(
    dir: &Path,
    capacity: usize,
    ctx: CudaContext,
    opts: DecodeOptions,
) -> LoadResult<QwenModel> {
    let mut r = Reader::open(dir)?;
    let json = crate::safetensors::parse_json(&r.bytes("config.json")?)?;
    let cfg = QwenConfig::from_value(&json, capacity)?;
    let rotary = rotary_dim(&json, cfg.layer.head_dim)?;
    r.bytes("tokenizer.json")?;
    let c = cfg.layer;
    let (h, i, q, k) = (
        c.hidden_size,
        c.intermediate_size,
        c.q_width(),
        c.kv_width(),
    );
    if cfg.num_layers == 0
        || cfg.vocab_size == 0
        || cfg.vocab_size > u32::MAX as usize
        || capacity > u32::MAX as usize / k
    {
        return Err("invalid cached model shape".into());
    }
    let e = DecodeEngine::new(ctx)?;
    let ctx = &e.ctx;
    // Read and authenticate the head while the embedding is read and uploaded.
    let head_hash = r.hashes.remove("head.qpn").ok_or("missing manifest entry: head.qpn")?;
    let (embeddings, gamma, head) = std::thread::scope(|scope| -> LoadResult<_> {
        let head_job = scope.spawn(|| read_checked(dir, "head.qpn", &head_hash));
        let embeddings = r.dense(ctx, "embedding.f32", cfg.vocab_size.checked_mul(h).ok_or("embedding overflow")?)?;
        let gamma = r.dense(ctx, "norm.f32", h)?;
        let bytes = head_job.join().map_err(|_| "head checksum worker panicked")??;
        Ok((embeddings, gamma, Matrix::from_tiles(ctx, cfg.vocab_size, h, &bytes)?))
    })?;
    let mut layers = Vec::new();
    // Rendezvous bounds host memory to the layer being uploaded and one
    // prefetched layer. All CUDA allocations and uploads stay on this thread.
    std::thread::scope(|scope| -> LoadResult<()> {
        let (sender, receiver) = std::sync::mpsc::sync_channel(0);
        let total = cfg.num_layers;
        let producer = scope.spawn(move || -> Result<(), String> {
            for idx in 0..total {
                let mut layer = Reader {
                    dir,
                    hashes: BTreeMap::new(),
                    ready: BTreeMap::new(),
                };
                for suffix in [
                    "qkv.qpn",
                    "o.qpn",
                    "gate_up.paired",
                    "down.qpn",
                    "input_norm",
                    "post_norm",
                    "q_norm",
                    "k_norm",
                    "qkv_bias",
                ] {
                    let key = format!("{idx}.{suffix}");
                    if let Some(hash) = r.hashes.remove(&key) {
                        layer.hashes.insert(key, hash);
                    }
                }
                layer.prefetch_layer(idx).map_err(|e| e.to_string())?;
                if sender.send((idx, layer)).is_err() {
                    return Ok(());
                }
            }
            if !r.hashes.is_empty() {
                return Err("unexpected checkpoint manifest entries".into());
            }
            Ok(())
        });
        for (idx, mut r) in receiver {
            let name = |s: &str| format!("{idx}.{s}");
            let mut opt = |s: &str| -> LoadResult<Option<DeviceBuffer>> {
                let b = r.bytes(&name(s))?;
                if b.is_empty() {
                    Ok(None)
                } else if b.len() == 4 * c.head_dim {
                    Ok(Some(upload(ctx, &b)?))
                } else {
                    Err("invalid cached head norm size".into())
                }
            };
            let weights = GpuLayerWeights {
                q_norm: opt("q_norm")?,
                k_norm: opt("k_norm")?,
                qkv_bias: if r.hashes.contains_key(&name("qkv_bias")) {
                    Some(r.dense(ctx, &name("qkv_bias"), q + 2 * k)?)
                } else {
                    None
                },
                qkv_proj: r.trunk(&e, &name("qkv.qpn"), q + 2 * k, h, Projection::Plain)?,
                o_proj: r.trunk(&e, &name("o.qpn"), h, q, Projection::Plain)?,
                gate_up: r.trunk(&e, &name("gate_up.paired"), 2 * i, h, Projection::Paired)?,
                down_proj: r.trunk(&e, &name("down.qpn"), h, i, Projection::Down)?,
                input_ln: r.dense(ctx, &name("input_norm"), h)?,
                post_attn_ln: r.dense(ctx, &name("post_norm"), h)?,
            };
            layers.push(e.resident_arch(
                c,
                weights,
                capacity,
                opts,
                cfg.sliding_window,
                cfg.rope_scaling,
                rotary,
            )?);
        }
        producer.join().map_err(|_| "prefetch worker panicked")??;
        Ok(())
    })?;
    assemble(e, cfg, opts, layers, Vec::new(), embeddings, gamma, head)
}
