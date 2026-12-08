#[path = "../src/tree_attn.rs"]
mod tree_attn;

use std::ffi::c_void;
use tree_attn::{
    build_gqa_tree_verify_attn_f32_cubin, build_kv_compact_f32_cubin,
    build_kv_compact_paged_fp16_cubin, KvCompactionPlan, KV_PAGE_TOKENS, TREE_MAX_NODES,
};
use voltasass_core::KernelManifest;
use voltasass_runtime::{
    CudaContext, CudaDriver, CudaStream, CudaTimer, DeviceBuffer, DeviceScalar,
};
use voltasass_verify::error_report;

const GUARD: usize = 32;
const POISON_U32: u32 = 0x7fc0_1735;

fn measure(stream: &CudaStream, label: &str, mut launch: impl FnMut()) {
    stream.begin_capture().unwrap();
    launch();
    let replay = stream.end_capture().unwrap().instantiate().unwrap();
    for graph in [false, true] {
        let mut enqueue = || {
            if graph {
                replay.launch(stream).unwrap()
            } else {
                launch()
            }
        };
        for _ in 0..8 {
            enqueue();
        }
        stream.synchronize().unwrap();
        let mut times = [0.0f32; 31];
        for t in &mut times {
            let timer = CudaTimer::start(stream).unwrap();
            enqueue();
            *t = 1000.0 * timer.elapsed_ms().unwrap();
        }
        times.sort_by(f32::total_cmp);
        let mode = if graph { "Replay Graph" } else { "single" };
        println!("BENCH {label} | {mode} | {:.3}", times[15]);
    }
}

fn arg<T>(x: &mut T) -> *mut c_void {
    std::ptr::from_mut(x).cast()
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, xs: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(xs).max(4)).unwrap();
    if !xs.is_empty() {
        buf.copy_from(xs).unwrap();
    }
    buf
}

fn xorshift32(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn rand_f32(state: &mut u32) -> f32 {
    (xorshift32(state) as i32) as f32 / i32::MAX as f32
}

/// Build a realistic branching draft tree of `num_nodes <= 64` (Medusa/EAGLE-style):
/// node 0 is the root (self-mask bit 0), and each subsequent node attaches to an
/// earlier parent so that multiple divergent branches exist.
fn build_branching_tree_masks(num_nodes: usize, seed: &mut u32) -> (Vec<u64>, Vec<usize>) {
    assert!((1..=TREE_MAX_NODES as usize).contains(&num_nodes));
    let mut masks = vec![0u64; num_nodes];
    let mut parents = vec![0usize; num_nodes];
    masks[0] = 1u64;
    for i in 1..num_nodes {
        // Branching factor ~2..4 with occasional deep chains.
        let parent = if i <= 3 {
            0
        } else {
            (xorshift32(seed) as usize) % i
        };
        parents[i] = parent;
        masks[i] = masks[parent] | (1u64 << i);
    }
    (masks, parents)
}

/// Extract a longest root-to-leaf path in strictly ascending node order.
fn longest_tree_path(parents: &[usize]) -> Vec<u32> {
    let n = parents.len();
    let mut depth = vec![0usize; n];
    let mut best = 0usize;
    for i in 1..n {
        depth[i] = depth[parents[i]] + 1;
        if depth[i] > depth[best] {
            best = i;
        }
    }
    let mut path = Vec::new();
    let mut cur = best;
    loop {
        path.push(cur as u32);
        if cur == 0 {
            break;
        }
        cur = parents[cur];
    }
    path.reverse();
    path
}

/// Exact FP64 CPU reference oracle for 2D Tree Attention.
/// All tensors are head-major FP32:
/// - `q`: `[hq, num_nodes, d]`
/// - `k_prefix`, `v_prefix`: `[hkv, kv_stride, d]` (first `prefix_len` rows active)
/// - `k_tree`, `v_tree`: `[hkv, num_nodes, d]`
/// - `ancestor_masks`: `[num_nodes]`
/// Returns `(out_f64 [hq, num_nodes, d], lse_f64 [hq, num_nodes])`.
#[allow(clippy::too_many_arguments)]
fn tree_attention_oracle_f64(
    q: &[f32],
    k_prefix: &[f32],
    v_prefix: &[f32],
    k_tree: &[f32],
    v_tree: &[f32],
    ancestor_masks: &[u64],
    hq: usize,
    hkv: usize,
    num_nodes: usize,
    prefix_len: usize,
    kv_stride: usize,
    d: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let group = hq / hkv;
    let mut out = vec![0.0f64; hq * num_nodes * d];
    let mut lse = vec![f64::NEG_INFINITY; hq * num_nodes];

    for h in 0..hq {
        let kh = h / group;
        for node in 0..num_nodes {
            let q_base = (h * num_nodes + node) * d;
            let mask = ancestor_masks[node];

            let mut scores = Vec::with_capacity(prefix_len + num_nodes);
            let mut v_slices: Vec<&[f32]> = Vec::with_capacity(prefix_len + num_nodes);

            for t in 0..prefix_len {
                let kv_base = (kh * kv_stride + t) * d;
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += f64::from(q[q_base + j]) * f64::from(k_prefix[kv_base + j]);
                }
                scores.push(dot * scale);
                v_slices.push(&v_prefix[kv_base..kv_base + d]);
            }

            for j_node in 0..num_nodes {
                if (mask >> j_node) & 1 != 0 {
                    let kv_base = (kh * num_nodes + j_node) * d;
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += f64::from(q[q_base + j]) * f64::from(k_tree[kv_base + j]);
                    }
                    scores.push(dot * scale);
                    v_slices.push(&v_tree[kv_base..kv_base + d]);
                }
            }

            if scores.is_empty() {
                continue;
            }
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_w = 0.0f64;
            let out_base = (h * num_nodes + node) * d;
            for (s, v_row) in scores.iter().zip(v_slices.iter()) {
                let w = (*s - max_s).exp();
                sum_w += w;
                for j in 0..d {
                    out[out_base + j] += w * f64::from(v_row[j]);
                }
            }
            for j in 0..d {
                out[out_base + j] /= sum_w;
            }
            lse[h * num_nodes + node] = max_s + sum_w.ln();
        }
    }
    (out, lse)
}

fn check_cuobjdump(m: &KernelManifest, bytes: &[u8], expected_tokens: &[&str]) {
    use std::{fs, process::Command};
    let path = std::env::temp_dir().join(format!("{}-{}.cubin", m.name, std::process::id()));
    fs::write(&path, bytes).unwrap();
    let out = Command::new("cuobjdump")
        .args(["-elf", "-sass", "-res-usage"])
        .arg(&path)
        .output()
        .unwrap();
    fs::remove_file(&path).unwrap();
    let asm = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success()
            && err.is_empty()
            && asm.contains("code for sm_70")
            && asm.contains("LOCAL:0")
            && asm.contains("STACK:0")
            && !asm.contains("LDL")
            && !asm.contains("STL")
            && !asm.to_lowercase().contains("error")
            && !asm.contains("INVALID")
            && !asm.contains("????"),
        "cuobjdump failed for {}:\n{asm}\n{err}",
        m.name
    );
    for tok in expected_tokens {
        assert!(
            asm.contains(tok),
            "expected `{tok}` in SASS for {}:\n{asm}",
            m.name
        );
    }
}

#[test]
fn cuobjdump_tree_attn_and_kv_compact_clean() {
    let (m_tree, bin_tree) = build_gqa_tree_verify_attn_f32_cubin();
    check_cuobjdump(
        &m_tree,
        &bin_tree,
        &[
            "LDG.E.128",
            "LDG.E.64",
            "STG.E.128",
            "STG.E.64",
            "LOP3",
            "SHF.R.U32.HI",
            "SHFL.BFLY",
        ],
    );

    let (m_cf32, bin_cf32) = build_kv_compact_f32_cubin();
    check_cuobjdump(
        &m_cf32,
        &bin_cf32,
        &["LDG.E.128", "STG.E.128", "LDG.E.64", "STG.E.64"],
    );

    let (m_cpaged, bin_cpaged) = build_kv_compact_paged_fp16_cubin();
    check_cuobjdump(
        &m_cpaged,
        &bin_cpaged,
        &[
            "LDG.E.128",
            "STG.E.128",
            "LDG.E.64",
            "STG.E.64",
            "SHF.R.U32.HI",
            "LOP3",
        ],
    );
    println!(
        "cuobjdump clean: {} ({}B), {} ({}B), {} ({}B)",
        m_tree.name,
        bin_tree.len(),
        m_cf32.name,
        bin_cf32.len(),
        m_cpaged.name,
        bin_cpaged.len()
    );
}

#[test]
fn tree_verify_attn_f32_v100_accuracy_and_latency() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_kern, bin) = build_gqa_tree_verify_attn_f32_cubin();
    let func = ctx
        .load_cubin(&bin)
        .unwrap()
        .get_function(&m_kern.name)
        .unwrap();

    let configs = [(32usize, 8usize), (8usize, 8usize)];
    let dims = [64usize, 128usize];
    let node_counts = [8usize, 16, 32, 64];
    let prefix_lens = [0usize, 1, 2, 3, 17, 128, 512];

    let mut peak_l2 = 0.0f64;
    let mut peak_abs = 0.0f64;
    for &(hq, hkv) in &configs {
        for &d in &dims {
            let mut scale = 1.0f32 / (d as f32).sqrt();
            for &num_nodes in &node_counts {
                for &prefix_len in &prefix_lens {
                    // Only run N=64 on representative prefix lengths to keep suite fast
                    // while still verifying upper-32-bit mask transitions thoroughly.
                    if num_nodes == 64 && !matches!(prefix_len, 0 | 128) {
                        continue;
                    }
                    let kv_stride = prefix_len + 13; // non-compact KV stride
                    let mut seed = 0x9e37_79b9u32
                        ^ ((hq as u32) << 20)
                        ^ ((d as u32) << 12)
                        ^ ((num_nodes as u32) << 6)
                        ^ (prefix_len as u32);
                    let (masks, _parents) = build_branching_tree_masks(num_nodes, &mut seed);

                    let q: Vec<f32> = (0..hq * num_nodes * d)
                        .map(|_| rand_f32(&mut seed))
                        .collect();
                    let mut k_prefix = vec![f32::NAN; hkv * kv_stride * d];
                    let mut v_prefix = vec![f32::NAN; hkv * kv_stride * d];
                    for h in 0..hkv {
                        for t in 0..prefix_len {
                            let base = (h * kv_stride + t) * d;
                            for j in 0..d {
                                k_prefix[base + j] = rand_f32(&mut seed);
                                v_prefix[base + j] = rand_f32(&mut seed);
                            }
                        }
                    }
                    let k_tree: Vec<f32> = (0..hkv * num_nodes * d)
                        .map(|_| rand_f32(&mut seed))
                        .collect();
                    let v_tree: Vec<f32> = (0..hkv * num_nodes * d)
                        .map(|_| rand_f32(&mut seed))
                        .collect();

                    let dq = upload(&ctx, &q);
                    let dkp = upload(&ctx, &k_prefix);
                    let dvp = upload(&ctx, &v_prefix);
                    let dkt = upload(&ctx, &k_tree);
                    let dvt = upload(&ctx, &v_tree);
                    let dmasks = upload(&ctx, &masks);
                    let out = upload(&ctx, &vec![POISON_U32; hq * num_nodes * d + 2 * GUARD]);
                    let lse = upload(&ctx, &vec![POISON_U32; hq * num_nodes + 2 * GUARD]);

                    let mut q_ptr = dq.device_ptr();
                    let mut kp_ptr = if prefix_len == 0 { 0 } else { dkp.device_ptr() };
                    let mut vp_ptr = if prefix_len == 0 { 0 } else { dvp.device_ptr() };
                    let mut kt_ptr = dkt.device_ptr();
                    let mut vt_ptr = dvt.device_ptr();
                    let mut m_ptr = dmasks.device_ptr();
                    let mut out_ptr = out.device_ptr() + (4 * GUARD) as u64;
                    let mut lse_ptr = lse.device_ptr() + (4 * GUARD) as u64;
                    let mut hq_u = hq as u32;
                    let mut hkv_u = hkv as u32;
                    let mut n_u = num_nodes as u32;
                    let mut p_u = prefix_len as u32;
                    let mut stride_u = kv_stride as u32;
                    let mut d_u = d as u32;

                    let oracle_scale = f64::from(scale);
                    let mut launch = || unsafe {
                        func.launch(
                            [hq_u, n_u, 1],
                            [32, 1, 1],
                            0,
                            stream.as_raw(),
                            &mut [
                                arg(&mut q_ptr),
                                arg(&mut kp_ptr),
                                arg(&mut vp_ptr),
                                arg(&mut kt_ptr),
                                arg(&mut vt_ptr),
                                arg(&mut m_ptr),
                                arg(&mut out_ptr),
                                arg(&mut lse_ptr),
                                arg(&mut hq_u),
                                arg(&mut hkv_u),
                                arg(&mut n_u),
                                arg(&mut p_u),
                                arg(&mut stride_u),
                                arg(&mut d_u),
                                arg(&mut scale),
                            ],
                        )
                        .unwrap();
                    };
                    launch();
                    stream.synchronize().unwrap();

                    let (want_out, want_lse) = tree_attention_oracle_f64(
                        &q,
                        &k_prefix,
                        &v_prefix,
                        &k_tree,
                        &v_tree,
                        &masks,
                        hq,
                        hkv,
                        num_nodes,
                        prefix_len,
                        kv_stride,
                        d,
                        oracle_scale,
                    );

                    for (label, buf, expected) in
                        [("out", &out, &want_out), ("lse", &lse, &want_lse)]
                    {
                        let mut raw = vec![0u32; expected.len() + 2 * GUARD];
                        buf.copy_to(&mut raw).unwrap();
                        let end = GUARD + expected.len();
                        assert!(
                            raw[..GUARD]
                                .iter()
                                .chain(&raw[end..])
                                .all(|&x| x == POISON_U32),
                            "guard corrupted for {label} Hq={hq} Hkv={hkv} D={d} N={num_nodes} P={prefix_len}"
                        );
                        let actual: Vec<f64> = raw[GUARD..end]
                            .iter()
                            .map(|&bits| f64::from(f32::from_bits(bits)))
                            .collect();
                        let rep = error_report(expected, &actual);
                        peak_l2 = peak_l2.max(rep.l2_rel);
                        peak_abs = peak_abs.max(rep.max_abs);
                        assert!(
                            rep.non_finite_count == 0 && rep.l2_rel <= 2e-6 && rep.max_abs <= 1e-5,
                            "tree_attn {label} Hq={hq} Hkv={hkv} D={d} N={num_nodes} P={prefix_len}: {rep:?}"
                        );
                    }

                    // Measure V100 median latency for representative GQA4 D=128/64 cases.
                    if hq == 32
                        && hkv == 8
                        && matches!(num_nodes, 8 | 16 | 32)
                        && matches!(prefix_len, 128 | 512)
                    {
                        measure(
                            &stream,
                            &format!("tree D={d} N={num_nodes} P={prefix_len}"),
                            launch,
                        );
                    }
                }
            }
            println!(
                "tree_verify_attn_f32 Hq={hq} Hkv={hkv} D={d}: all configured node counts and prefix lengths passed"
            );
        }
    }
    println!("Tree FP64 peak relative L2 {peak_l2:e}, peak absolute {peak_abs:e}");
}

#[test]
fn kv_compact_f32_v100_bit_exact() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_kern, bin) = build_kv_compact_f32_cubin();
    let func = ctx
        .load_cubin(&bin)
        .unwrap()
        .get_function(&m_kern.name)
        .unwrap();

    for d in [64usize, 128usize] {
        for (hkv, prefix_len, num_nodes) in [(8usize, 37u32, 32usize), (4usize, 0u32, 16usize)] {
            let kv_stride = prefix_len as usize + num_nodes + 19;
            let mut seed = 0x51a7_3301u32 ^ (d as u32) ^ ((hkv as u32) << 8) ^ prefix_len;
            let (_masks, parents) = build_branching_tree_masks(num_nodes, &mut seed);
            let accepted = longest_tree_path(&parents);
            let plan = KvCompactionPlan::from_accepted_path(prefix_len, &accepted);

            // Also include an explicit src==dst copy plus overlapping in-place chain to stress ordering.
            let mut src_slots = plan.src_slots.clone();
            let mut dst_slots = plan.dst_slots.clone();
            src_slots.insert(0, prefix_len);
            dst_slots.insert(0, prefix_len);

            let total_elems = hkv * kv_stride * d;
            let mut k_host = vec![POISON_U32; total_elems + 2 * GUARD];
            let mut v_host = vec![POISON_U32; total_elems + 2 * GUARD];
            for i in 0..total_elems {
                k_host[GUARD + i] = xorshift32(&mut seed);
                v_host[GUARD + i] = xorshift32(&mut seed);
            }

            let mut k_ref = k_host.clone();
            let mut v_ref = v_host.clone();
            for (&src, &dst) in src_slots.iter().zip(dst_slots.iter()) {
                for h in 0..hkv {
                    let s_off = GUARD + (h * kv_stride + src as usize) * d;
                    let d_off = GUARD + (h * kv_stride + dst as usize) * d;
                    for j in 0..d {
                        k_ref[d_off + j] = k_ref[s_off + j];
                        v_ref[d_off + j] = v_ref[s_off + j];
                    }
                }
            }

            let dk = upload(&ctx, &k_host);
            let dv = upload(&ctx, &v_host);
            let dsrc = upload(&ctx, &src_slots);
            let ddst = upload(&ctx, &dst_slots);

            let mut k_ptr = dk.device_ptr() + (4 * GUARD) as u64;
            let mut v_ptr = dv.device_ptr() + (4 * GUARD) as u64;
            let mut src_ptr = dsrc.device_ptr();
            let mut dst_ptr = ddst.device_ptr();
            let mut num_copies = src_slots.len() as u32;
            let mut hkv_u = hkv as u32;
            let mut stride_u = kv_stride as u32;
            let mut d_u = d as u32;

            // Test num_copies == 0 no-op first with null slot pointers.
            let mut zero = 0u32;
            let mut null_ptr = 0u64;
            unsafe {
                func.launch(
                    [hkv_u, 1, 1],
                    [32, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [
                        arg(&mut k_ptr),
                        arg(&mut v_ptr),
                        arg(&mut null_ptr),
                        arg(&mut null_ptr),
                        arg(&mut zero),
                        arg(&mut hkv_u),
                        arg(&mut stride_u),
                        arg(&mut d_u),
                    ],
                )
                .unwrap();
            }
            let mut launch = || unsafe {
                func.launch(
                    [hkv_u, 1, 1],
                    [32, 1, 1],
                    0,
                    stream.as_raw(),
                    &mut [
                        arg(&mut k_ptr),
                        arg(&mut v_ptr),
                        arg(&mut src_ptr),
                        arg(&mut dst_ptr),
                        arg(&mut num_copies),
                        arg(&mut hkv_u),
                        arg(&mut stride_u),
                        arg(&mut d_u),
                    ],
                )
                .unwrap();
            };
            launch();
            stream.synchronize().unwrap();

            let mut k_got = vec![0u32; k_host.len()];
            let mut v_got = vec![0u32; v_host.len()];
            dk.copy_to(&mut k_got).unwrap();
            dv.copy_to(&mut v_got).unwrap();
            assert_eq!(
                k_got, k_ref,
                "kv_compact_f32 K mismatch for D={d} Hkv={hkv}"
            );
            assert_eq!(
                v_got, v_ref,
                "kv_compact_f32 V mismatch for D={d} Hkv={hkv}"
            );
            measure(&stream, &format!("kv_f32 D={d} Hkv={hkv}"), launch);
        }
        println!("kv_compact_f32 D={d}: bit-exact in-place compaction passed");
    }
}

#[test]
fn kv_compact_paged_fp16_v100_bit_exact() {
    let drv = CudaDriver::load().unwrap();
    let dev = drv.find_sm70_device().unwrap();
    let ctx = drv.retain_primary(dev.ordinal).unwrap();
    let stream = ctx.create_stream().unwrap();

    let (m_kern, bin) = build_kv_compact_paged_fp16_cubin();
    let func = ctx
        .load_cubin(&bin)
        .unwrap()
        .get_function(&m_kern.name)
        .unwrap();

    const D: usize = 128;
    const PAGE: usize = KV_PAGE_TOKENS as usize;
    let hkv = 8usize;
    let num_phys_pages = 8usize;
    // Non-identity physical page table permutation.
    let page_table: Vec<u32> = vec![5, 2, 7, 0, 4];
    let mut seed = 0x7777_4321u32;

    // Cross a page boundary: prefix_len = 124, tree spans logical pages 0 and 1 (slots 124..156).
    let prefix_len = 124u32;
    let num_nodes = 32usize;
    let (_masks, parents) = build_branching_tree_masks(num_nodes, &mut seed);
    let accepted = longest_tree_path(&parents);
    let plan = KvCompactionPlan::from_accepted_path(prefix_len, &accepted);

    // Also test a multi-page in-place shift chain across pages 1 -> 0 and 2 -> 1.
    let mut src_slots = plan.src_slots.clone();
    let mut dst_slots = plan.dst_slots.clone();
    src_slots.extend_from_slice(&[127, 130, 260, 265]);
    dst_slots.extend_from_slice(&[127, 126, 255, 256]);
    assert!(plan.num_copies() <= accepted.len() as u32);

    let total_u16 = num_phys_pages * hkv * PAGE * D;
    for guard_u16 in [GUARD * 2, GUARD * 2 + 4] {
        let poison_u16 = 0x7e35u16;
        let mut k_host = vec![poison_u16; total_u16 + 2 * guard_u16];
        let mut v_host = vec![poison_u16; total_u16 + 2 * guard_u16];
        for i in 0..total_u16 {
            k_host[guard_u16 + i] = xorshift32(&mut seed) as u16;
            v_host[guard_u16 + i] = xorshift32(&mut seed) as u16;
        }

        let mut k_ref = k_host.clone();
        let mut v_ref = v_host.clone();
        for (&src, &dst) in src_slots.iter().zip(dst_slots.iter()) {
            let src_pp = page_table[(src as usize) / PAGE] as usize;
            let src_ip = (src as usize) % PAGE;
            let dst_pp = page_table[(dst as usize) / PAGE] as usize;
            let dst_ip = (dst as usize) % PAGE;
            for h in 0..hkv {
                let s_off = guard_u16 + ((src_pp * hkv + h) * PAGE + src_ip) * D;
                let d_off = guard_u16 + ((dst_pp * hkv + h) * PAGE + dst_ip) * D;
                for j in 0..D {
                    k_ref[d_off + j] = k_ref[s_off + j];
                    v_ref[d_off + j] = v_ref[s_off + j];
                }
            }
        }

        let dk = upload(&ctx, &k_host);
        let dv = upload(&ctx, &v_host);
        let dt = upload(&ctx, &page_table);
        let dsrc = upload(&ctx, &src_slots);
        let ddst = upload(&ctx, &dst_slots);

        let mut k_ptr = dk.device_ptr() + (2 * guard_u16) as u64;
        let mut v_ptr = dv.device_ptr() + (2 * guard_u16) as u64;
        let mut t_ptr = dt.device_ptr();
        let mut src_ptr = dsrc.device_ptr();
        let mut dst_ptr = ddst.device_ptr();
        let mut num_copies = src_slots.len() as u32;
        let mut hkv_u = hkv as u32;

        // Test num_copies == 0 no-op first.
        let mut zero = 0u32;
        let mut null_ptr = 0u64;
        unsafe {
            func.launch(
                [hkv_u, 1, 1],
                [32, 1, 1],
                0,
                stream.as_raw(),
                &mut [
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut t_ptr),
                    arg(&mut null_ptr),
                    arg(&mut null_ptr),
                    arg(&mut zero),
                    arg(&mut hkv_u),
                ],
            )
            .unwrap();
        }
        let mut launch = || unsafe {
            func.launch(
                [hkv_u, 1, 1],
                [32, 1, 1],
                0,
                stream.as_raw(),
                &mut [
                    arg(&mut k_ptr),
                    arg(&mut v_ptr),
                    arg(&mut t_ptr),
                    arg(&mut src_ptr),
                    arg(&mut dst_ptr),
                    arg(&mut num_copies),
                    arg(&mut hkv_u),
                ],
            )
            .unwrap();
        };
        launch();
        stream.synchronize().unwrap();

        let mut k_got = vec![0u16; k_host.len()];
        let mut v_got = vec![0u16; v_host.len()];
        dk.copy_to(&mut k_got).unwrap();
        dv.copy_to(&mut v_got).unwrap();
        assert_eq!(k_got, k_ref, "kv_compact_paged_fp16 K mismatch");
        assert_eq!(v_got, v_ref, "kv_compact_paged_fp16 V mismatch");
        if guard_u16 == GUARD * 2 {
            measure(&stream, &format!("kv_fp16 Hkv={hkv}"), launch);
        }
        println!(
        "kv_compact_paged_fp16 Hkv={hkv} D={D} copies={num_copies}: bit-exact cross-page compaction passed"
    );
    }
}
