use voltasass_engine::spec_arch::tree_verify_gpu;

use std::{path::Path, rc::Rc, time::Instant};
use tree_verify_gpu::{build_ancestor_masks, AuxHiddenCapture, GpuTreeVerifyRunner};
use voltasass_engine::{
    sampling::Sampler,
    spec_arch::{
        suffix::{
            generate_lookahead, generate_suffix, LookaheadConfig, SuffixDecodingConfig,
            SuffixTreeCache,
        },
        tree_heads::DraftTree,
    },
    speculative::{generate_speculative, SpeculativeMethod},
    vpack_cache, DecodeOptions, KvFormat,
};
use voltasass_kernels_attn::{tree_attn::KV_PAGE_TOKENS, KvCompactionPlan};
use voltasass_runtime::CudaDriver;
use voltasass_verify::error_report;

const PROMPTS: [(&str, &str); 3] = [
    (
        "explanation",
        "Explain concisely how NVIDIA Volta SM70 Tensor Cores accelerate FP16 matrix multiplication and why warp-level matrix fragments improve arithmetic intensity:",
    ),
    (
        "repetition",
        "Repeat the following sentence exactly three times without changing a single word:\n\
The quick brown fox jumps over the lazy dog near the riverbank.\n\
1. The quick brown fox jumps over the lazy dog near the riverbank.\n\
2. The quick brown fox jumps over the lazy dog near the riverbank.\n\
3.",
    ),
    (
        "code_edit",
        "Refactor this Rust struct by adding a `capacity: usize` field and keeping the exact same method style:\n\
struct CacheEntry {\n    key: String,\n    value: Vec<u8>,\n    hits: u64,\n}\n\
impl CacheEntry {\n    pub fn new(key: String, value: Vec<u8>) -> Self {\n        Self { key, value, hits: 0 }\n    }\n    pub fn key(&self) -> &str { &self.key }\n    pub fn value(&self) -> &[u8] { &self.value }\n    pub fn hits(&self) -> u64 { self.hits }\n}\n\nRefactored version:\nstruct CacheEntry {\n",
    ),
];

fn xorshift32(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn rand_f32(state: &mut u32) -> f32 {
    (xorshift32(state) as i32) as f32 / i32::MAX as f32
}

/// Build a 16-node branching DraftTree with depth 4 and a non-contiguous target path
/// `[0, 2, 5, 9, 13]` so GPU KV compaction must perform real in-place slot shifts.
fn build_test_branching_tree() -> (DraftTree, Vec<usize>, usize) {
    let mut tree = DraftTree::new(100);
    // Depth 1 children of root 0: nodes 1, 2, 3
    let n1 = tree.add_node(0, 101, -0.4).unwrap();
    let n2 = tree.add_node(0, 202, -0.2).unwrap();
    let n3 = tree.add_node(0, 303, -0.6).unwrap();
    // Depth 2 children: nodes 4..=7
    let n4 = tree.add_node(n1, 111, -0.8).unwrap();
    let n5 = tree.add_node(n2, 205, -0.35).unwrap();
    let n6 = tree.add_node(n2, 206, -0.7).unwrap();
    let n7 = tree.add_node(n3, 307, -0.9).unwrap();
    // Depth 3 children: nodes 8..=11
    let _n8 = tree.add_node(n4, 118, -1.2).unwrap();
    let n9 = tree.add_node(n5, 209, -0.5).unwrap();
    let n10 = tree.add_node(n6, 210, -1.1).unwrap();
    let _n11 = tree.add_node(n7, 311, -1.3).unwrap();
    // Depth 4 children: nodes 12..=15
    let _n12 = tree.add_node(n9, 212, -0.9).unwrap();
    let n13 = tree.add_node(n9, 213, -0.65).unwrap();
    let _n14 = tree.add_node(n10, 214, -1.4).unwrap();
    let _n15 = tree.add_node(n10, 215, -1.5).unwrap();

    let winning_path = vec![0, n2, n5, n9, n13];
    let bonus_token = 999usize;
    (tree, winning_path, bonus_token)
}

/// Exact FP64 serial-decode reference attention for a single node attending to
/// `prefix[0..prefix_len]` followed by its exact ancestor chain in `k_tree`/`v_tree`.
#[allow(clippy::too_many_arguments)]
fn serial_path_attention_oracle_f64(
    q: &[f32],
    k_prefix: &[f32],
    v_prefix: &[f32],
    k_tree: &[f32],
    v_tree: &[f32],
    ancestors: &[usize],
    node_idx: usize,
    hq: usize,
    hkv: usize,
    num_nodes: usize,
    prefix_len: usize,
    kv_stride: usize,
    d: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let group = hq / hkv;
    let mut out = vec![0.0f64; hq * d];
    let mut lse = vec![f64::NEG_INFINITY; hq];

    for h in 0..hq {
        let kh = h / group;
        let q_base = (h * num_nodes + node_idx) * d;
        let mut scores = Vec::with_capacity(prefix_len + ancestors.len());
        let mut v_slices: Vec<&[f32]> = Vec::with_capacity(prefix_len + ancestors.len());

        for t in 0..prefix_len {
            let kv_base = (kh * kv_stride + t) * d;
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += f64::from(q[q_base + j]) * f64::from(k_prefix[kv_base + j]);
            }
            scores.push(dot * scale);
            v_slices.push(&v_prefix[kv_base..kv_base + d]);
        }

        for &anc in ancestors {
            let kv_base = (kh * num_nodes + anc) * d;
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += f64::from(q[q_base + j]) * f64::from(k_tree[kv_base + j]);
            }
            scores.push(dot * scale);
            v_slices.push(&v_tree[kv_base..kv_base + d]);
        }

        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_w = 0.0f64;
        for (s, v_row) in scores.iter().zip(v_slices.iter()) {
            let w = (*s - max_s).exp();
            sum_w += w;
            for j in 0..d {
                out[h * d + j] += w * f64::from(v_row[j]);
            }
        }
        for j in 0..d {
            out[h * d + j] /= sum_w;
        }
        lse[h] = max_s + sum_w.ln();
    }
    (out, lse)
}

#[test]
fn v100_qwen3_8b_vpack_suffix_lookahead_k0_fast_path() {
    let vpack_dir = Path::new(r"D:\SASS\models\Qwen3-8B-vpack");
    if !vpack_dir.exists() {
        println!("Skipping Qwen3-8B-vpack k==0 fast-path benchmark (directory not found).");
        return;
    }

    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let tok = vpack_cache::load_tokenizer(vpack_dir).unwrap();
    let max_tokens = 64usize;
    let max_prompt_len = PROMPTS
        .iter()
        .map(|(_, text)| tok.encode(text).len())
        .max()
        .unwrap_or(128);
    let capacity = max_prompt_len + max_tokens + 16;

    let opts = DecodeOptions {
        kv_format: KvFormat::Fp16,
        graph: true,
    };
    let t_load = Instant::now();
    let mut model = vpack_cache::load(vpack_dir, capacity, ctx, opts).unwrap();
    let load_s = t_load.elapsed().as_secs_f64();

    // Warm up Replay Graph capture once before timing.
    let warmup_prompt = tok.encode("Hello");
    let _ = generate_speculative(
        &mut model,
        None,
        &warmup_prompt,
        8,
        SpeculativeMethod::None,
        Sampler::default(),
    )
    .unwrap();

    println!(
        "\n================================================================================\n\
         [V100 PoC] Qwen3-8B-vpack (FP16 KV + Replay Graph) k==0 Fast-Path Verification\n\
         load={load_s:.2}s | VRAM={:.2} GiB\n\
         ================================================================================",
        model.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let suffix_cfg = SuffixDecodingConfig::default();
    let lookahead_cfg = LookaheadConfig::default();

    for (label, prompt_text) in PROMPTS {
        let prompt = tok.encode(prompt_text);

        let base = generate_speculative(
            &mut model,
            None,
            &prompt,
            max_tokens,
            SpeculativeMethod::None,
            Sampler::default(),
        )
        .unwrap();

        let mut cache = SuffixTreeCache::new(suffix_cfg.max_depth);
        let suffix = generate_suffix(
            &mut model,
            &prompt,
            max_tokens,
            &mut cache,
            &suffix_cfg,
            Sampler::default(),
        )
        .unwrap();

        let lookahead = generate_lookahead(
            &mut model,
            &prompt,
            max_tokens,
            &lookahead_cfg,
            Sampler::default(),
        )
        .unwrap();

        assert_eq!(
            suffix.tokens, base.tokens,
            "Qwen3-8B-vpack suffix token mismatch on prompt '{label}'"
        );
        assert_eq!(
            lookahead.tokens, base.tokens,
            "Qwen3-8B-vpack lookahead token mismatch on prompt '{label}'"
        );

        let base_tps = base.stats.decode_tok_s;
        let suffix_ratio = suffix.stats.decode_tok_s / base_tps;
        let lookahead_ratio = lookahead.stats.decode_tok_s / base_tps;
        println!(
            "\n--- Prompt: {label} (prompt_tok={}, gen_tok={max_tokens}, exact_match=100%) ---",
            prompt.len()
        );
        for (name, res) in [
            ("none     ", &base),
            ("suffix   ", &suffix),
            ("lookahead", &lookahead),
        ] {
            let ratio = if base_tps > 0.0 {
                res.stats.decode_tok_s / base_tps
            } else {
                0.0
            };
            println!(
                "  {name} | {:7.2} tok/s ({:.2}x) | ttft={:6.1}ms | steps={:2} | draft={:3} | acc={:3} | rate={:5.1}% | avg_tok/step={:.2}",
                res.stats.decode_tok_s,
                ratio,
                res.ttft.as_secs_f64() * 1000.0,
                res.stats.verify_steps,
                res.stats.draft_tokens,
                res.stats.accepted_tokens,
                res.stats.acceptance_rate * 100.0,
                res.stats.avg_tokens_per_step,
            );
        }

        // Low-match prompts (like `explanation`) must no longer regress to 0.71-0.84x.
        assert!(
            suffix_ratio >= 0.90,
            "suffix on '{label}' regressed below 0.90x baseline: {suffix_ratio:.2}x ({:.2} vs {:.2} tok/s)",
            suffix.stats.decode_tok_s,
            base_tps
        );
        assert!(
            lookahead_ratio >= 0.90,
            "lookahead on '{label}' regressed below 0.90x baseline: {lookahead_ratio:.2}x ({:.2} vs {:.2} tok/s)",
            lookahead.stats.decode_tok_s,
            base_tps
        );
    }
}

#[test]
fn v100_gpu_tree_verify_runner_e2e_f32_and_paged_fp16() {
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let mut runner = GpuTreeVerifyRunner::new(ctx.clone()).unwrap();
    let _ = runner.context();
    let _ = runner.stream();

    let (tree, winning_path, _) = build_test_branching_tree();
    let num_nodes = tree.len();
    assert_eq!(num_nodes, 16);

    // Verify ancestor bitmask matches DraftTree::attention_mask() 100%.
    let masks = build_ancestor_masks(&tree).unwrap();
    let bool_mask = tree.attention_mask();
    for (i, row) in bool_mask.iter().enumerate() {
        for (j, &vis) in row.iter().enumerate() {
            assert_eq!(
                ((masks[i] >> j) & 1) != 0,
                vis,
                "mask mismatch at ({i}, {j})"
            );
        }
    }

    // Qwen3-8B GQA4 D=128 geometry.
    let hq = 32usize;
    let hkv = 8usize;
    let head_dim = 128usize;
    let prefix_len = 128usize;
    let kv_stride = prefix_len + num_nodes + 16;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut seed = 0x50c1_7301u32;
    let q: Vec<f32> = (0..hq * num_nodes * head_dim)
        .map(|_| rand_f32(&mut seed))
        .collect();
    let mut k_cache = vec![0.0f32; hkv * kv_stride * head_dim];
    let mut v_cache = vec![0.0f32; hkv * kv_stride * head_dim];
    for h in 0..hkv {
        for t in 0..prefix_len {
            let base = (h * kv_stride + t) * head_dim;
            for j in 0..head_dim {
                k_cache[base + j] = rand_f32(&mut seed);
                v_cache[base + j] = rand_f32(&mut seed);
            }
        }
    }
    let k_tree: Vec<f32> = (0..hkv * num_nodes * head_dim)
        .map(|_| rand_f32(&mut seed))
        .collect();
    let v_tree: Vec<f32> = (0..hkv * num_nodes * head_dim)
        .map(|_| rand_f32(&mut seed))
        .collect();

    // Build ground-truth serial KV cache for prefix + accepted winning_path.
    let mut serial_k = k_cache.clone();
    let mut serial_v = v_cache.clone();
    for (step, &node_idx) in winning_path.iter().enumerate() {
        for h in 0..hkv {
            let dst = (h * kv_stride + prefix_len + step) * head_dim;
            let src = (h * num_nodes + node_idx) * head_dim;
            serial_k[dst..dst + head_dim].copy_from_slice(&k_tree[src..src + head_dim]);
            serial_v[dst..dst + head_dim].copy_from_slice(&v_tree[src..src + head_dim]);
        }
    }

    // Use head zero as a deterministic token readout. Label the winning draft
    // edges from serial FP64 attention and verify them with GPU-derived argmaxes.
    let mut serial_tokens = vec![0; num_nodes];
    for (i, token) in serial_tokens.iter_mut().enumerate() {
        let (out, _) = serial_path_attention_oracle_f64(
            &q,
            &k_cache,
            &v_cache,
            &k_tree,
            &v_tree,
            &tree.ancestors(i),
            i,
            hq,
            hkv,
            num_nodes,
            prefix_len,
            kv_stride,
            head_dim,
            f64::from(scale),
        );
        *token = (0..head_dim)
            .max_by(|&a, &b| out[a].total_cmp(&out[b]))
            .unwrap();
    }
    let mut labelled = DraftTree::new(tree.nodes()[0].token_id);
    for (i, node) in tree.nodes().iter().enumerate().skip(1) {
        let parent = node.parent.unwrap();
        let token = if winning_path.contains(&i) {
            serial_tokens[parent]
        } else {
            head_dim + i
        };
        labelled.add_node(parent, token, -0.5).unwrap();
    }
    let tree = labelled;
    let bonus_token = serial_tokens[*winning_path.last().unwrap()];
    let k_prefix_snapshot = k_cache.clone();
    let v_prefix_snapshot = v_cache.clone();

    let report = runner
        .verify_and_compact_f32(
            &tree,
            &q,
            &mut k_cache,
            &mut v_cache,
            &k_tree,
            &v_tree,
            hq,
            hkv,
            prefix_len,
            kv_stride,
            head_dim,
            scale,
            |attn_out, out_hq, out_nodes, out_d| {
                assert_eq!(out_hq, hq);
                assert_eq!(out_nodes, num_nodes);
                assert_eq!(out_d, head_dim);
                assert!(attn_out.iter().all(|v| v.is_finite()));
                let actual: Vec<_> = attn_out[..num_nodes * head_dim]
                    .chunks_exact(head_dim)
                    .map(|row| {
                        (0..head_dim)
                            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                            .unwrap()
                    })
                    .collect();
                assert_eq!(actual, serial_tokens);
                actual
            },
        )
        .unwrap();

    assert_eq!(
        report.non_finite_count, 0,
        "non-finite values in Tree Attention output"
    );
    assert_eq!(report.verify.accepted_node_indices, winning_path);
    assert_eq!(report.verify.bonus_token, bonus_token);
    assert_eq!(report.new_kv_len, prefix_len + winning_path.len());
    assert!(
        report.compaction.num_copies() >= 4,
        "expected non-trivial GPU KV compaction copies for non-contiguous winning path"
    );

    // 1. Verify every accepted node's 2D Tree Attention output matches serial-decode FP64 oracle.
    let mut peak_l2 = 0.0f64;
    let mut peak_abs = 0.0f64;
    for &node_idx in &winning_path {
        let ancestors = tree.ancestors(node_idx);
        let (want_out, want_lse) = serial_path_attention_oracle_f64(
            &q,
            &k_prefix_snapshot,
            &v_prefix_snapshot,
            &k_tree,
            &v_tree,
            &ancestors,
            node_idx,
            hq,
            hkv,
            num_nodes,
            prefix_len,
            kv_stride,
            head_dim,
            f64::from(scale),
        );
        let mut got_out = Vec::with_capacity(hq * head_dim);
        let mut got_lse = Vec::with_capacity(hq);
        for h in 0..hq {
            let base = (h * num_nodes + node_idx) * head_dim;
            got_out.extend(
                report.attn.out[base..base + head_dim]
                    .iter()
                    .map(|&v| f64::from(v)),
            );
            got_lse.push(f64::from(report.attn.lse[h * num_nodes + node_idx]));
        }
        let rep_o = error_report(&want_out, &got_out);
        let rep_l = error_report(&want_lse, &got_lse);
        peak_l2 = peak_l2.max(rep_o.l2_rel).max(rep_l.l2_rel);
        peak_abs = peak_abs.max(rep_o.max_abs).max(rep_l.max_abs);
        assert!(
            rep_o.non_finite_count == 0 && rep_o.l2_rel <= 2e-6 && rep_o.max_abs <= 1e-5,
            "tree attn output mismatch at accepted node {node_idx}: {rep_o:?}"
        );
        assert!(
            rep_l.non_finite_count == 0 && rep_l.l2_rel <= 2e-6 && rep_l.max_abs <= 1e-5,
            "tree attn lse mismatch at accepted node {node_idx}: {rep_l:?}"
        );
    }

    // 2. Verify GPU-compacted KV cache slots 0..new_kv_len match serial decode bit-for-bit.
    for h in 0..hkv {
        for t in 0..report.new_kv_len {
            let base = (h * kv_stride + t) * head_dim;
            for j in 0..head_dim {
                assert_eq!(
                    k_cache[base + j].to_bits(),
                    serial_k[base + j].to_bits(),
                    "compacted K mismatch at head={h} slot={t} dim={j}"
                );
                assert_eq!(
                    v_cache[base + j].to_bits(),
                    serial_v[base + j].to_bits(),
                    "compacted V mismatch at head={h} slot={t} dim={j}"
                );
            }
        }
    }

    // Compare completed batches, excluding allocation, first capture and warmup.
    let upload = |values: &[f32]| {
        let mut buf = ctx.alloc(std::mem::size_of_val(values)).unwrap();
        buf.copy_from(values).unwrap();
        buf
    };
    let dq = upload(&q);
    let mut dk = upload(&k_prefix_snapshot);
    let mut dv = upload(&v_prefix_snapshot);
    let dkt = upload(&k_tree);
    let dvt = upload(&v_tree);
    let mut dout = ctx.alloc(q.len() * 4).unwrap();
    let mut dlse = ctx.alloc(hq * num_nodes * 4).unwrap();
    let mut times = [Vec::new(), Vec::new()];
    let mut submissions = [Vec::new(), Vec::new()];
    for round in 0..8 {
        for replay in [round % 2 != 0, round % 2 == 0] {
            runner.set_replay(replay).unwrap();
            dk.copy_from(&k_prefix_snapshot).unwrap();
            dv.copy_from(&v_prefix_snapshot).unwrap();
            ctx.synchronize().unwrap();
            let start = Instant::now();
            for _ in 0..32 {
                runner
                    .enqueue_tree_attention_f32_dev(
                        &tree,
                        &dq,
                        Some(&dk),
                        Some(&dv),
                        &dkt,
                        &dvt,
                        &mut dout,
                        &mut dlse,
                        hq,
                        hkv,
                        prefix_len,
                        kv_stride,
                        head_dim,
                        scale,
                    )
                    .unwrap();
                runner
                    .enqueue_compact_kv_f32_dev(
                        &mut dk,
                        &mut dv,
                        &report.compaction,
                        hkv,
                        kv_stride,
                        head_dim,
                    )
                    .unwrap();
            }
            let submitted_us = start.elapsed().as_secs_f64() * 1e6 / 32.0;
            runner.stream().synchronize().unwrap();
            if round > 0 {
                times[usize::from(replay)].push(start.elapsed().as_secs_f64() * 1e6 / 32.0);
                submissions[usize::from(replay)].push(submitted_us);
            }
            let mut output = vec![0.0f32; q.len()];
            dout.copy_to(&mut output).unwrap();
            assert_eq!(output, report.attn.out);
        }
    }
    for samples in times.iter_mut().chain(&mut submissions) {
        samples.sort_by(f64::total_cmp);
    }
    println!(
        "Warm attention + FP32 compaction median us/step: eager {:.3}, Replay Graph {:.3}",
        times[0][3], times[1][3]
    );
    println!(
        "Host submission median us/step: eager {:.3}, Replay Graph {:.3}",
        submissions[0][3], submissions[1][3]
    );
    runner.set_replay(true).unwrap();

    // Preserve the launch geometry and all tensor addresses while changing the
    // topology and copy slots. A cached executable must see the new metadata.
    let mut chain = DraftTree::new(0);
    for i in 1..num_nodes {
        chain.add_node(i - 1, i, -0.5).unwrap();
    }
    dk.copy_from(&k_prefix_snapshot).unwrap();
    dv.copy_from(&v_prefix_snapshot).unwrap();
    ctx.synchronize().unwrap();
    for topology in [&chain, &tree] {
        runner
            .enqueue_tree_attention_f32_dev(
                topology,
                &dq,
                Some(&dk),
                Some(&dv),
                &dkt,
                &dvt,
                &mut dout,
                &mut dlse,
                hq,
                hkv,
                prefix_len,
                kv_stride,
                head_dim,
                scale,
            )
            .unwrap();
        runner.stream().synchronize().unwrap();
        let mut got = vec![0.0f32; q.len()];
        dout.copy_to(&mut got).unwrap();
        let last = num_nodes - 1;
        let (want, _) = serial_path_attention_oracle_f64(
            &q,
            &k_prefix_snapshot,
            &v_prefix_snapshot,
            &k_tree,
            &v_tree,
            &topology.ancestors(last),
            last,
            hq,
            hkv,
            num_nodes,
            prefix_len,
            kv_stride,
            head_dim,
            scale.into(),
        );
        for h in 0..hq {
            let offset = (h * num_nodes + last) * head_dim;
            for j in 0..head_dim {
                assert!((f64::from(got[offset + j]) - want[h * head_dim + j]).abs() < 1e-5);
            }
        }
    }
    for offset in [10, 20, 10] {
        let plan = KvCompactionPlan {
            src_slots: (offset..offset + 4).collect(),
            dst_slots: (0..4).collect(),
        };
        runner
            .enqueue_compact_kv_f32_dev(&mut dk, &mut dv, &plan, hkv, kv_stride, head_dim)
            .unwrap();
        runner.stream().synchronize().unwrap();
        let mut got = vec![0.0f32; k_prefix_snapshot.len()];
        dk.copy_to(&mut got).unwrap();
        for h in 0..hkv {
            let dest = h * kv_stride * head_dim;
            let src = dest + offset as usize * head_dim;
            assert_eq!(
                &got[dest..dest + 4 * head_dim],
                &k_prefix_snapshot[src..src + 4 * head_dim]
            );
        }
    }

    // 3. Verify Paged FP16 GPU KV compaction across a page boundary (prefix_len=124 -> slots 124..140).
    let page_size = KV_PAGE_TOKENS as usize;
    let paged_prefix = 124u32;
    let num_phys_pages = 6usize;
    let page_table: Vec<u32> = vec![4, 1, 5, 2];
    let accepted_u32: Vec<u32> = winning_path.iter().map(|&i| i as u32).collect();
    let paged_plan = KvCompactionPlan::from_accepted_path(paged_prefix, &accepted_u32);

    let total_u16 = num_phys_pages * hkv * page_size * head_dim;
    let mut k_pages_host = vec![0u16; total_u16];
    let mut v_pages_host = vec![0u16; total_u16];
    for i in 0..total_u16 {
        k_pages_host[i] = xorshift32(&mut seed) as u16;
        v_pages_host[i] = xorshift32(&mut seed) as u16;
    }

    let mut k_pages_serial = k_pages_host.clone();
    let mut v_pages_serial = v_pages_host.clone();
    for (&src, &dst) in paged_plan.src_slots.iter().zip(paged_plan.dst_slots.iter()) {
        let src_pp = page_table[(src as usize) / page_size] as usize;
        let src_ip = (src as usize) % page_size;
        let dst_pp = page_table[(dst as usize) / page_size] as usize;
        let dst_ip = (dst as usize) % page_size;
        for h in 0..hkv {
            let s_off = ((src_pp * hkv + h) * page_size + src_ip) * head_dim;
            let d_off = ((dst_pp * hkv + h) * page_size + dst_ip) * head_dim;
            for j in 0..head_dim {
                k_pages_serial[d_off + j] = k_pages_serial[s_off + j];
                v_pages_serial[d_off + j] = v_pages_serial[s_off + j];
            }
        }
    }

    let mut d_k_pages = ctx.alloc(total_u16 * 2).unwrap();
    let mut d_v_pages = ctx.alloc(total_u16 * 2).unwrap();
    let mut d_pt = ctx.alloc(page_table.len() * 4).unwrap();
    d_k_pages.copy_from(&k_pages_host).unwrap();
    d_v_pages.copy_from(&v_pages_host).unwrap();
    d_pt.copy_from(&page_table).unwrap();
    ctx.synchronize().unwrap();

    let compact_paged_us = runner
        .compact_kv_paged_fp16_dev(&mut d_k_pages, &mut d_v_pages, &d_pt, &paged_plan, hkv)
        .unwrap();

    let mut k_pages_got = vec![0u16; total_u16];
    let mut v_pages_got = vec![0u16; total_u16];
    d_k_pages.copy_to(&mut k_pages_got).unwrap();
    d_v_pages.copy_to(&mut v_pages_got).unwrap();
    assert_eq!(
        k_pages_got, k_pages_serial,
        "paged FP16 compacted K mismatch"
    );
    assert_eq!(
        v_pages_got, v_pages_serial,
        "paged FP16 compacted V mismatch"
    );

    println!(
        "\n[V100 PoC] GpuTreeVerifyRunner E2E (Hq={hq}, Hkv={hkv}, D={head_dim}, N={num_nodes}, P={prefix_len})\n\
         - Accepted path : {:?} (bonus={}) | compaction copies={}\n\
         - Accuracy      : non_finite={} | peak_l2={peak_l2:.3e} | peak_abs={peak_abs:.3e}\n\
         - KV Cache Match: F32 contiguous=100% bit-exact | Paged FP16 cross-page=100% bit-exact\n\
         - Latency (us)  : tree_attn={:.2} us | kv_compact_f32={:.2} us | kv_compact_paged_fp16={:.2} us",
        report.verify.accepted_node_indices,
        report.verify.bonus_token,
        report.compaction.num_copies(),
        report.non_finite_count,
        report.attn.attn_us,
        report.compact_us,
        compact_paged_us,
    );
}

#[test]
fn v100_aux_hidden_capture_hook_for_dflash2_eagle3() {
    let driver = CudaDriver::load().unwrap();
    let dev = driver.find_sm70_device().unwrap();
    let ctx = driver.retain_primary(dev.ordinal).unwrap();

    let aux_layers = vec![2usize, 16, 30];
    let hidden_size = 128usize;
    let num_nodes = 16usize;
    let target_stream = Rc::new(ctx.create_stream().unwrap());
    let mut capture = AuxHiddenCapture::new(aux_layers.clone(), hidden_size, num_nodes)
        .unwrap()
        .with_gpu_buffers_on(&ctx, Rc::clone(&target_stream))
        .unwrap();

    assert_eq!(capture.aux_layer_ids(), aux_layers.as_slice());
    assert_eq!(capture.hidden_size(), hidden_size);
    assert!(capture.has_gpu_buffers());
    assert!(capture.should_capture(16));
    assert!(!capture.should_capture(17));
    assert!(!capture.is_complete());

    // Simulate a 36-layer target pass capturing layers 2, 16 via host and layer 30 via GPU buffer.
    let make_layer_hidden = |layer_idx: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(num_nodes * hidden_size);
        for tok in 0..num_nodes {
            for d in 0..hidden_size {
                v.push((layer_idx as f32) * 100.0 + (tok as f32) + (d as f32) * 1e-3);
            }
        }
        v
    };

    let h30 = make_layer_hidden(30);
    let mut d_h30 = ctx.alloc(h30.len() * 4).unwrap();
    d_h30.copy_from(&h30).unwrap();
    ctx.synchronize().unwrap();
    for layer_idx in 0..36usize {
        if layer_idx == 30 {
            assert!(capture
                .record_layer_device_on(30, &d_h30, num_nodes, &target_stream)
                .unwrap());
        } else {
            let h = make_layer_hidden(layer_idx);
            let captured = capture.record_layer_host(layer_idx, &h).unwrap();
            assert_eq!(captured, aux_layers.contains(&layer_idx));
        }
    }
    assert!(capture.is_complete());

    let accepted_nodes = vec![0usize, 2, 5, 9, 13];
    let extracted = capture.extract_accepted_tokens(&accepted_nodes).unwrap();
    let mut flat = vec![0.0f32; accepted_nodes.len() * aux_layers.len() * hidden_size];
    capture
        .extract_accepted_tokens_into(&accepted_nodes, &mut flat)
        .unwrap();
    assert!(flat.iter().eq(extracted.iter().flatten()));
    assert_eq!(extracted.len(), accepted_nodes.len());
    for (&node_idx, vec_cat) in accepted_nodes.iter().zip(extracted.iter()) {
        assert_eq!(vec_cat.len(), aux_layers.len() * hidden_size);
        assert!(vec_cat.iter().all(|v| v.is_finite()));
        for (slot, &layer_idx) in aux_layers.iter().enumerate() {
            let expected_first = (layer_idx as f32) * 100.0 + (node_idx as f32);
            assert!((vec_cat[slot * hidden_size] - expected_first).abs() < 1e-6);
        }
    }

    capture.rollback(4).unwrap();
    assert!(capture.rollback(5).is_err());
    let mut token = vec![0.0f32; aux_layers.len() * hidden_size];
    capture.concat_for_token_into(2, &mut token).unwrap();
    assert_eq!(token, extracted[1]);
    assert!(capture.concat_for_token_into(4, &mut token).is_err());
    capture.clear().unwrap();
    let mut short = ctx.alloc(hidden_size * 4).unwrap();
    let values = vec![42.0f32; hidden_size];
    short.copy_from(&values).unwrap();
    ctx.synchronize().unwrap();
    for &layer in &aux_layers {
        capture
            .record_layer_device_on(layer, &short, 1, &target_stream)
            .unwrap();
    }
    capture.concat_for_token_into(0, &mut token).unwrap();
    assert!(token.iter().all(|&v| v == 42.0));
    capture.clear().unwrap();
    assert!(!capture.is_complete());
    println!(
        "[V100 PoC] AuxHiddenCapture verified: layers={:?}, H={hidden_size}, accepted_extracted={}",
        aux_layers,
        extracted.len()
    );
}
