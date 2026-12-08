use super::*;
use qwen4_loader::Layout;
use voltasass_pack::fp16::f16_to_f64;

// Read represented K16/K32 weights, independently of the production projection kernels.
struct CpuWeight<'a> {
    w: &'a Weight,
    raw: Vec<u8>,
}
impl<'a> CpuWeight<'a> {
    fn new(w: &'a Weight) -> Self {
        let mut raw = vec![0; w.buffer.size_bytes()];
        w.buffer.copy_to(&mut raw).unwrap();
        Self { w, raw }
    }
    fn row(&self, expert: usize, row: usize) -> Vec<f64> {
        let w = self.w;
        let raw = &self.raw[expert * w.expert_stride_bytes..];
        let k = w.columns;
        if w.layout == Layout::F32 {
            return raw[row * k * 4..(row + 1) * k * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                .collect();
        }
        let lane = (row & 3) | ((row & 4) << 2) | ((row & 24) >> 1);
        let stripe = if w.layout == Layout::K32 { 32 } else { 16 };
        let scales = w.rows.next_multiple_of(32) * k / 2;
        let mut out = Vec::with_capacity(k);
        for group in 0..k / 128 {
            let off = scales + 2 * ((row / 32 * (k / 128) + group) * 32 + lane);
            let scale = f16_to_f64(u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()));
            for c in group * 128..(group + 1) * 128 {
                let tile = row / 32 * (k / stripe) + c / stripe;
                let off = (tile * 32 + lane) * stripe / 2 + (c % stripe / 16) * 8;
                let slot = (c & 8) | ((c & 6) >> 1) | ((c & 1) << 2);
                let code = (raw[off + slot / 2] >> (4 * (slot % 2))) & 15;
                out.push((f64::from(code) - 8.) * scale);
            }
        }
        out
    }
    fn project(&self, x: &[f64], expert: usize) -> Vec<f64> {
        (0..self.w.rows)
            .map(|r| dot(&self.row(expert, r), x))
            .collect()
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn norm(x: &[f64], gamma: &[f64]) -> Vec<f64> {
    let rms = (dot(x, x) / x.len() as f64 + 1e-6).sqrt();
    x.iter().zip(gamma).map(|(v, g)| v * g / rms).collect()
}
fn project(w: &Weights, name: &str, x: &[f64]) -> Vec<f64> {
    CpuWeight::new(&w[name]).project(x, 0)
}
fn gamma(w: &Weights, name: &str) -> Vec<f64> {
    CpuWeight::new(&w[name]).row(0, 0)
}
fn hc(w: &Weights, stem: &str, h: &[f64], inject: bool) -> (Vec<f64>, Vec<f64>) {
    let g = gamma(w, &format!("{stem}_norm.weight"));
    let n: Vec<_> = h
        .chunks_exact(H)
        .zip(g.chunks_exact(H))
        .flat_map(|(x, g)| norm(x, g))
        .collect();
    let suffix = if inject { "down_inject" } else { "down" };
    let d = project(w, &format!("{stem}_{suffix}.weight"), &n);
    let low: Vec<_> = d[..256]
        .iter()
        .map(|&x| x * 0.25 * sigmoid(x * 0.25))
        .collect();
    let gates = project(w, &format!("{stem}_up.weight"), &low);
    let x = (0..H)
        .map(|i| {
            (0..4)
                .map(|j| sigmoid(gates[j * H + i]) * n[j * H + i] * 0.25)
                .sum()
        })
        .collect();
    (
        x,
        d[256..].iter().map(|v| 2. * sigmoid(*v * 0.25)).collect(),
    )
}
fn inject(h: &mut [f64], y: &[f64], j: &[f64]) {
    for (stream, gate) in h.chunks_exact_mut(H).zip(j) {
        for (v, a) in stream.iter_mut().zip(y) {
            *v += gate * a;
        }
    }
}
fn swiglu(pairs: &[f64]) -> Vec<f64> {
    pairs
        .chunks_exact(2)
        .map(|p| p[0] * sigmoid(p[0]) * p[1])
        .collect()
}
fn rope1(x: &mut [f64], base: f64) {
    for j in 0..32 {
        let (s, c) = base.powf(-((2 * j) as f64) / 64.).sin_cos();
        (x[j], x[j + 32]) = (x[j] * c - x[j + 32] * s, x[j] * s + x[j + 32] * c);
    }
}
#[test]
#[ignore = "requires the Qwen4 GGUF and a 32 GiB SM70 device"]
fn qwen4_native_mtp_logits_fp64() -> ResultT<()> {
    let path = std::env::var_os("QWEN4_GGUF")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-IQ4_XS.gguf")
        });
    let driver = CudaDriver::load()?;
    let ctx = driver.retain_primary(driver.find_sm70_device()?.ordinal)?;
    let mut model = Qwen4Model::load_with_mtp(&path, ctx.clone(), 8, true)?;
    let mut s = Scratch::new(&ctx)?;
    let token = 1234;
    let previous: Vec<f32> = (0..8192)
        .map(|i| ((i * 101 % 997) as f32 / 498. - 1.) * (1 + i / H) as f32)
        .collect();
    let mut hdev = ctx.alloc(8192 * 4)?;
    hdev.copy_from(&previous)?;
    let make_cache = |seed: usize| {
        (0..8 * 512)
            .map(|i| ((i * seed % 1031) as f32 - 515.) / 515.)
            .collect::<Vec<_>>()
    };
    let kc = make_cache(73);
    let vc = make_cache(31);
    if let Some(Cache::Qsa(k, v)) = &mut model.mtp_cache {
        k.copy_from(&kc)?;
        v.copy_from(&vc)?;
    }
    s.step.copy_from(&model.step(token, 1))?;
    model.mtp(&s, hdev.device_ptr(), true)?;
    model.e.stream.synchronize()?;
    let w = model.w.mtp.as_ref().unwrap();
    let embed = CpuWeight::new(&model.w.global["token_embd.weight"]).row(0, token);
    let en = norm(&embed, &gamma(w, "nextn.enorm.weight"));
    let hidden = norm(
        &previous.iter().copied().map(f64::from).collect::<Vec<_>>(),
        &gamma(w, "nextn.hnorm.weight"),
    );
    let mut h: Vec<_> = hidden
        .chunks_exact(H)
        .flat_map(|stream| {
            let cat = [en.as_slice(), stream].concat();
            project(w, "nextn.eh_proj.weight", &cat)
        })
        .collect();
    let (x, j) = hc(w, "hc_attn", &h, true);
    let q = project(w, "attn_q.weight", &x);
    let k = project(w, "attn_k.weight", &x);
    let v = project(w, "attn_v.weight", &x);
    let qg = gamma(w, "attn_q_norm.weight");
    let kg = gamma(w, "attn_k_norm.weight");
    let mut attended = Vec::new();
    for head in 0..16 {
        let group = head / 8;
        let cache = group * 8 * 256;
        let mut query = norm(&q[head * 512..head * 512 + 256], &qg);
        let mut key = norm(&k[group * 256..(group + 1) * 256], &kg);
        rope1(&mut query, model.w.rope_freq_base);
        rope1(&mut key, model.w.rope_freq_base);
        let prior: Vec<_> = kc[cache..cache + 256]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let a = sigmoid((dot(&query, &key) - dot(&query, &prior)) / 16.);
        attended.extend((0..256).map(|i| {
            sigmoid(q[head * 512 + 256 + i])
                * ((1. - a) * f64::from(vc[cache + i]) + a * v[group * 256 + i])
        }));
    }
    inject(&mut h, &project(w, "attn_output.weight", &attended), &j);
    let (x, j) = hc(w, "hc_ffn", &h, true);
    let router = project(w, "ffn_gate_inp.weight", &x);
    let mut order: Vec<_> = (0..256).collect();
    order.sort_by(|&a, &b| router[b].total_cmp(&router[a]));
    let top = &order[..8];
    let probs: Vec<_> = top
        .iter()
        .map(|&i| (router[i] - router[top[0]]).exp())
        .collect();
    let total: f64 = probs.iter().sum();
    let mut y = project(
        w,
        "ffn_down_shexp.weight",
        &swiglu(&project(w, "ffn_gate_shexp.weight", &x)),
    );
    let shared_gate = sigmoid(dot(&x, &gamma(w, "ffn_gate_inp_shexp.weight")));
    y.iter_mut().for_each(|v| *v *= shared_gate);
    let gu = CpuWeight::new(&w["ffn_gate_exps.weight"]);
    let down = CpuWeight::new(&w["ffn_down_exps.weight"]);
    for (&expert, prob) in top.iter().zip(probs) {
        let value = down.project(&swiglu(&gu.project(&x, expert)), expert);
        for (dst, v) in y.iter_mut().zip(value) {
            *dst += prob / total * v;
        }
    }
    inject(&mut h, &y, &j);
    let (read, _) = hc(w, "nextn.hc_head", &h, false);
    let expected = project(&model.w.global, "output.weight", &read);
    let mut actual = vec![0f32; VOCAB];
    s.logits.copy_to(&mut actual)?;
    let rel = (actual
        .iter()
        .zip(&expected)
        .map(|(&a, b)| (f64::from(a) - b).powi(2))
        .sum::<f64>()
        / dot(&expected, &expected))
    .sqrt();
    eprintln!("MTP full-vocabulary logits relative L2 = {rel:e}");
    assert!(rel <= 5e-4);
    assert_eq!(
        model.winner(&s)?,
        expected
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    );
    Ok(())
}
