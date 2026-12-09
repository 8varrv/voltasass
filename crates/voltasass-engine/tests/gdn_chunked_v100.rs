#[path = "../src/gdn_chunked.rs"]
mod gdn_chunked;

use gdn_chunked::{
    gdn_prefill_cpu_ref, GdnChunkConfig, GdnChunkedRunner, GdnChunkedWorkspace, GDN_CHUNK_SIZE,
    GDN_HEAD_DIM,
};
use voltasass_runtime::{CudaContext, CudaDriver, DeviceBuffer, DeviceScalar};
use voltasass_verify::error_report;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn signed(&mut self) -> f32 {
        2.0 * ((self.next() >> 8) as f32 / 16777216.0) - 1.0
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 8) as f32 / 16777216.0)
    }
}

fn upload<T: DeviceScalar>(ctx: &CudaContext, data: &[T]) -> DeviceBuffer {
    let mut buf = ctx.alloc(std::mem::size_of_val(data)).expect("alloc");
    buf.copy_from(data).expect("copy_from");
    buf
}

fn gen_inputs(
    cfg: GdnChunkConfig,
    seq_len: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let padded = seq_len.div_ceil(GDN_CHUNK_SIZE) * GDN_CHUNK_SIZE;
    let hk = cfg.num_k_heads;
    let hv = cfg.num_v_heads;
    let d = GDN_HEAD_DIM;

    let mut q = vec![0.0f32; padded * hk * d];
    let mut k = vec![0.0f32; padded * hk * d];
    let mut v = vec![0.0f32; padded * hv * d];
    let mut g = vec![0.0f32; padded * hv];
    let mut beta = vec![0.0f32; padded * hv];

    for t in 0..seq_len {
        for kh in 0..hk {
            let base = (t * hk + kh) * d;
            let (mut nq, mut nk) = (0.0f32, 0.0f32);
            for i in 0..d {
                let qv = rng.signed();
                let kv = rng.signed();
                q[base + i] = qv;
                k[base + i] = kv;
                nq += qv * qv;
                nk += kv * kv;
            }
            let iq = 1.0 / (nq + 1e-6).sqrt();
            let ik = 1.0 / (nk + 1e-6).sqrt();
            for i in 0..d {
                q[base + i] *= iq;
                k[base + i] *= ik;
            }
        }
        for h in 0..hv {
            let base = (t * hv + h) * d;
            for i in 0..d {
                v[base + i] = rng.signed() * 0.5;
            }
            // Typical GDN log-decay in [-0.15, -0.005], beta in [0.05, 0.6]
            g[t * hv + h] = rng.uniform(-0.15, -0.005);
            beta[t * hv + h] = rng.uniform(0.05, 0.6);
        }
    }

    let state0: Vec<f32> = (0..hv * d * d).map(|_| rng.signed() * 0.05).collect();
    (q, k, v, g, beta, state0)
}

#[test]
fn gdn_chunked_wy_matches_cpu_and_seq_gpu_v100() {
    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");
    let stream = ctx.create_stream().expect("create stream");
    let runner = GdnChunkedRunner::new(&ctx).expect("build GDN kernels");

    let cfg = GdnChunkConfig {
        num_k_heads: 2,
        num_v_heads: 6,
        d_k: GDN_HEAD_DIM,
        d_v: GDN_HEAD_DIM,
    };

    for &seq_len in &[32usize, 77, 128] {
        let padded = seq_len.div_ceil(GDN_CHUNK_SIZE) * GDN_CHUNK_SIZE;
        let num_chunks = padded / GDN_CHUNK_SIZE;
        let (q, k, v, g, beta, state0) = gen_inputs(cfg, seq_len, 700 + seq_len as u64);

        // 1) CPU reference
        let mut cpu_state = state0.clone();
        let cpu_out = gdn_prefill_cpu_ref(cfg, seq_len, &q, &k, &v, &g, &beta, &mut cpu_state);

        // 2) GPU sequential baseline
        let dq = upload(&ctx, &q);
        let dk = upload(&ctx, &k);
        let dv = upload(&ctx, &v);
        let dg = upload(&ctx, &g);
        let db = upload(&ctx, &beta);
        let ds_seq = upload(&ctx, &state0);
        let do_seq = ctx.alloc(padded * cfg.num_v_heads * GDN_HEAD_DIM * 4).unwrap();
        ctx.synchronize().unwrap();

        runner
            .launch_sequential(&stream, cfg, seq_len, &dq, &dk, &dv, &dg, &db, &ds_seq, &do_seq)
            .expect("launch_sequential");
        stream.synchronize().unwrap();

        let mut seq_out = vec![0.0f32; padded * cfg.num_v_heads * GDN_HEAD_DIM];
        let mut seq_state = vec![0.0f32; state0.len()];
        do_seq.copy_to(&mut seq_out).unwrap();
        ds_seq.copy_to(&mut seq_state).unwrap();

        // 3) GPU chunked WY
        let ws = GdnChunkedWorkspace::new(&ctx, cfg, padded).expect("workspace");
        let ds_chk = upload(&ctx, &state0);
        let do_chk = ctx.alloc(padded * cfg.num_v_heads * GDN_HEAD_DIM * 4).unwrap();
        ctx.synchronize().unwrap();

        runner
            .launch_chunked(
                &stream, cfg, num_chunks, &dq, &dk, &dv, &dg, &db, &ds_chk, &do_chk, &ws,
            )
            .expect("launch_chunked");
        stream.synchronize().unwrap();

        let mut chk_out = vec![0.0f32; padded * cfg.num_v_heads * GDN_HEAD_DIM];
        let mut chk_state = vec![0.0f32; state0.len()];
        do_chk.copy_to(&mut chk_out).unwrap();
        ds_chk.copy_to(&mut chk_state).unwrap();

        let valid = seq_len * cfg.num_v_heads * GDN_HEAD_DIM;
        let to_f64 = |s: &[f32]| s.iter().copied().map(f64::from).collect::<Vec<_>>();
        let rep_seq_out = error_report(&to_f64(&cpu_out), &to_f64(&seq_out[..valid]));
        let rep_seq_st = error_report(&to_f64(&cpu_state), &to_f64(&seq_state));
        let rep_chk_out = error_report(&to_f64(&cpu_out), &to_f64(&chk_out[..valid]));
        let rep_chk_st = error_report(&to_f64(&cpu_state), &to_f64(&chk_state));

        println!(
            "L={seq_len:4} (chunks={num_chunks}): seq_gpu vs cpu out_l2={:.3e} st_l2={:.3e} | chunk_wy vs cpu out_l2={:.3e} st_l2={:.3e}",
            rep_seq_out.l2_rel, rep_seq_st.l2_rel, rep_chk_out.l2_rel, rep_chk_st.l2_rel
        );
        assert_eq!(rep_seq_out.non_finite_count, 0);
        assert_eq!(rep_chk_out.non_finite_count, 0);
        assert_eq!(rep_chk_st.non_finite_count, 0);
        assert!(rep_seq_out.l2_rel < 1e-5, "seq_gpu out error: {rep_seq_out:?}");
        assert!(rep_seq_st.l2_rel < 1e-5, "seq_gpu state error: {rep_seq_st:?}");
        assert!(rep_chk_out.l2_rel < 5e-5, "chunk_wy out error: {rep_chk_out:?}");
        assert!(rep_chk_st.l2_rel < 5e-5, "chunk_wy state error: {rep_chk_st:?}");
    }
}

#[test]
fn gdn_chunked_wy_benchmark_qwen35_27b_v100() {
    let driver = CudaDriver::load().expect("load CUDA driver");
    let dev = driver.find_sm70_device().expect("find Tesla V100");
    let ctx = driver.retain_primary(dev.ordinal).expect("retain primary");
    let stream = ctx.create_stream().expect("create stream");
    let runner = GdnChunkedRunner::new(&ctx).expect("build GDN kernels");

    // Full Qwen3.5-27B GDN layer geometry: H_k=16, H_v=48, D=128
    let cfg = GdnChunkConfig::qwen35_27b();
    let max_len = 1024;
    let ws = GdnChunkedWorkspace::new(&ctx, cfg, max_len).expect("workspace");

    println!(
        "\n=== V100 GDN Chunked Prefill Benchmark ({}, Hk={}, Hv={}, D={}, C={}) ===",
        dev.name, cfg.num_k_heads, cfg.num_v_heads, GDN_HEAD_DIM, GDN_CHUNK_SIZE
    );
    for &seq_len in &[256usize, 512, 1024] {
        let num_chunks = seq_len / GDN_CHUNK_SIZE;
        let (q, k, v, g, beta, state0) = gen_inputs(cfg, seq_len, 2000 + seq_len as u64);

        let dq = upload(&ctx, &q);
        let dk = upload(&ctx, &k);
        let dv = upload(&ctx, &v);
        let dg = upload(&ctx, &g);
        let db = upload(&ctx, &beta);
        let mut ds_seq = upload(&ctx, &state0);
        let mut ds_chk = upload(&ctx, &state0);
        let do_seq = ctx.alloc(seq_len * cfg.num_v_heads * GDN_HEAD_DIM * 4).unwrap();
        let do_chk = ctx.alloc(seq_len * cfg.num_v_heads * GDN_HEAD_DIM * 4).unwrap();
        ctx.synchronize().unwrap();

        // Accuracy check first (clean initial state)
        runner
            .launch_sequential(&stream, cfg, seq_len, &dq, &dk, &dv, &dg, &db, &ds_seq, &do_seq)
            .unwrap();
        runner
            .launch_chunked(
                &stream, cfg, num_chunks, &dq, &dk, &dv, &dg, &db, &ds_chk, &do_chk, &ws,
            )
            .unwrap();
        stream.synchronize().unwrap();

        let mut seq_out = vec![0.0f32; seq_len * cfg.num_v_heads * GDN_HEAD_DIM];
        let mut chk_out = vec![0.0f32; seq_len * cfg.num_v_heads * GDN_HEAD_DIM];
        let mut seq_st = vec![0.0f32; state0.len()];
        let mut chk_st = vec![0.0f32; state0.len()];
        do_seq.copy_to(&mut seq_out).unwrap();
        do_chk.copy_to(&mut chk_out).unwrap();
        ds_seq.copy_to(&mut seq_st).unwrap();
        ds_chk.copy_to(&mut chk_st).unwrap();

        let to_f64 = |s: &[f32]| s.iter().copied().map(f64::from).collect::<Vec<_>>();
        let rep_out = error_report(&to_f64(&seq_out), &to_f64(&chk_out));
        let rep_st = error_report(&to_f64(&seq_st), &to_f64(&chk_st));
        assert_eq!(rep_out.non_finite_count, 0);
        assert_eq!(rep_st.non_finite_count, 0);
        assert!(rep_out.l2_rel < 5e-4, "L={seq_len} out l2_rel too high: {rep_out:?}");
        assert!(rep_st.l2_rel < 5e-4, "L={seq_len} state l2_rel too high: {rep_st:?}");

        // Timing benchmark (reset state to avoid drift during timing)
        ds_seq.copy_from(&state0).unwrap();
        ds_chk.copy_from(&state0).unwrap();
        ctx.synchronize().unwrap();

        let seq_ms = GdnChunkedRunner::bench_ms(&stream, 2, 7, || {
            runner.launch_sequential(
                &stream, cfg, seq_len, &dq, &dk, &dv, &dg, &db, &ds_seq, &do_seq,
            )
        })
        .unwrap();
        let chk_ms = GdnChunkedRunner::bench_ms(&stream, 3, 11, || {
            runner.launch_chunked(
                &stream, cfg, num_chunks, &dq, &dk, &dv, &dg, &db, &ds_chk, &do_chk, &ws,
            )
        })
        .unwrap();

        let seq_tps = (seq_len as f64) / (seq_ms * 1e-3);
        let chk_tps = (seq_len as f64) / (chk_ms * 1e-3);
        let speedup = seq_ms / chk_ms;
        println!(
            "L={seq_len:4}: seq={seq_ms:7.3} ms ({seq_tps:9.0} tok/s) | chunk_wy={chk_ms:6.3} ms ({chk_tps:9.0} tok/s) | speedup={speedup:5.2}x | out_l2_rel={:.3e} | state_l2_rel={:.3e}",
            rep_out.l2_rel, rep_st.l2_rel
        );
        assert!(
            speedup > 1.2,
            "expected chunked WY to beat sequential baseline at L={seq_len}, got {speedup:.2}x"
        );
    }
}
