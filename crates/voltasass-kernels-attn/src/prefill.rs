use super::*;

/// Number of query rows (and warps) in a prefill CTA. The key tile has
/// the same height, so the last tile visited by CTA x is exactly tile x.
pub const PREFILL_BR: u32 = 8;

// LDS/STS vector at [addr + byte_offset]; width encodings match LDG/STG.
pub(super) fn shared(load: bool, data: u8, addr: u8, byte_offset: u32, w: Width) -> Instruction {
    Instruction {
        lo: if load {
            0x7984 | u64::from(data) << 16
        } else {
            0x7388 | u64::from(data) << 32
        } | u64::from(addr) << 24
            | u64::from(byte_offset) << 40,
        hi: (w as u64) << 9,
    }
}

/// Emit a native FP32 causal GQA prefill kernel. Launch with grid
/// `(seq_len.div_ceil(PREFILL_BR), hq, 1)`, block `(32 * PREFILL_BR, 1, 1)`,
/// zero dynamic shared bytes. Skip the launch for an empty sequence.
/// ABI: `q,k,v,out,lse` device pointers, `hq,hkv,seq_len,head_dim` u32s,
/// and `scale` f32. All tensors are contiguous and head-major; LSE is the
/// natural log of the row's unnormalized softmax sum. `hq` is a positive
/// multiple of `hkv > 0`; `head_dim` is 64 or 128. Align K/V to 16 bytes,
/// Q/out to 8 bytes (D=64) or 16 bytes (D=128), and LSE to 4 bytes.
pub fn build_flash_attn_prefill_f32_cubin() -> (KernelManifest, Vec<u8>) {
    use KernelParam as P;
    let mut m = splitkv::manifest(
        "flash_attn_prefill_f32",
        vec![
            P::ptr("q"),
            P::ptr("k"),
            P::ptr("v"),
            P::ptr("out"),
            P::ptr("lse"),
            P::u32("hq"),
            P::u32("hkv"),
            P::u32("seq_len"),
            P::u32("head_dim"),
            P::f32("scale"),
        ],
        53,
    );
    m.max_threads_per_block = PREFILL_BR * 32;
    m.static_shared_bytes = 2 * PREFILL_BR * 128 * 4;
    m.named_barriers = 1;
    let mut c = Code::default();
    splitkv::load_args(&mut c, &m, &[16, 18, 20, 22, 24, 3, 4, 5, 6, 7]);
    c.result(s2r(0, Special::LaneId));
    c.result(s2r(8, Special::TidX));
    c.op(mov32i(9, 5));
    c.op(shf_r_hi(8, RZ, 9, 8)); // warp
    c.result(s2r(2, Special::CtaidX));
    let mut head = s2r(13, Special::CtaidX);
    head.hi += 1 << 8; // SR_CTAID.Y
    c.result(head);
    // R10 = head / (hq / hkv), including non-power-of-two group sizes.
    c.op(mov(9, RZ));
    c.op(mov(11, RZ));
    let group = c.0.len();
    c.op(iadd_imm(9, 9, 1));
    c.op(iadd3(11, 11, 4, RZ));
    c.op(isetp_u32(0, Compare::Lt, 11, 3));
    c.back(group);
    c.op(mov(10, RZ));
    c.op(mov(11, RZ));
    let scan = c.0.len();
    c.op(iadd3(11, 11, 9, RZ));
    c.op(isetp_u32(0, Compare::Le, 11, 13));
    c.op(nop());
    c.op(iadd_imm(10, 10, 1).pred(0, false));
    c.back(scan);
    c.op(mov32i(3, PREFILL_BR));
    c.op(imad(4, 2, 3, 8)); // query position
    c.op(isetp_u32(2, Compare::Lt, 4, 5)); // valid query
    c.op(mov32i(9, 128));
    c.op(isetp_u32(0, Compare::Eq, 6, 9));
    let dispatch = c.0.len();
    c.op(nop());
    body(&mut c, 2, Width::B64);
    c.branch_at(dispatch, c.0.len(), 0);
    body(&mut c, 4, Width::B128);
    let bytes = emit_cubin(&m, &c.0);
    (m, bytes)
}

fn body(c: &mut Code, n: u8, w: Width) {
    let row = 128 * u32::from(n);
    let plane = PREFILL_BR * row;
    c.op(mov32i(12, row));
    c.op(mov32i(6, 4 * u32::from(n)));
    c.op(mov32i(29, 16)); // K/V staging always uses four-float vectors
                          // Head offsets use full 64-bit products. Add the position and lane
                          // offsets separately so a head with >4GiB of preceding data is safe.
    for (h, ptrs) in [(13, &[16, 22, 24][..]), (10, &[18, 20][..])] {
        c.op(imad_wide(14, h, 5, RZ));
        for &ptr in ptrs {
            let stride = if ptr == 24 {
                c.op(mov32i(9, 4));
                9
            } else {
                12
            };
            c.op(imad_wide(ptr, 14, stride, ptr));
            c.op(imad(ptr + 1, 15, stride, ptr + 1));
            let pos = if ptr == 18 || ptr == 20 { 8 } else { 4 };
            c.op(imad_wide(ptr, pos, stride, ptr));
            if ptr != 24 {
                let step = if ptr == 18 || ptr == 20 { 29 } else { 6 };
                c.op(imad_wide(ptr, 0, step, ptr));
            }
        }
    }
    c.op(imad(9, 0, 6, RZ)); // shared load: lane-vector offset
    c.op(imad(10, 0, 29, RZ));
    c.op(imad(10, 8, 12, 10)); // shared store: warp's assigned key row
    if n == 2 {
        c.op(isetp_u32(3, Compare::Lt, 0, 29)); // first 16 lanes stage D=64
    }
    c.op(mov(11, 8)); // absolute key position this warp stages
    c.op(mov(13, RZ)); // tile index
    c.op(mov32i(28, std::f32::consts::LOG2_E.to_bits()));
    c.op(mov32i(26, f32::NEG_INFINITY.to_bits()));
    c.op(mov(27, RZ));
    for j in 0..n {
        c.op(mov(44 + j, RZ));
    }
    c.result(ldg(32, 16, w, Scope::Sys).pred(2, false));
    let tile = c.0.len();
    let stage_key = if n == 2 {
        c.op(mov(15, 5));
        c.op(mov(15, 11).pred(3, false));
        15
    } else {
        11
    };
    c.op(isetp_u32(0, Compare::Lt, stage_key, 5));
    c.op(nop());
    c.producer(ldg(36, 18, Width::B128, Scope::Sys).pred(0, false), 0);
    c.producer(ldg(40, 20, Width::B128, Scope::Sys).pred(0, false), 1);
    c.wait(3, nop());
    c.store(shared(false, 36, 10, 0, Width::B128).pred(0, false));
    c.store(shared(false, 40, 10, plane, Width::B128).pred(0, false));
    c.op(bar_sync());
    // Uniform within each warp: earlier tiles contribute all eight keys,
    // the diagonal tile only [0..=warp]. Invalid query warps still stage
    // keys and rendezvous at both barriers, but never read Q or store.
    c.op(isetp_u32(0, Compare::Eq, 2, 13));
    c.op(mov32i(14, PREFILL_BR - 1));
    c.op(mov(14, 8).pred(0, false)); // inclusive last key in this tile
    c.op(isetp_u32(0, Compare::Ge, 4, 5));
    let mut skips = vec![c.0.len()];
    c.op(nop());
    for j in 0..PREFILL_BR {
        if j != 0 {
            c.op(mov32i(15, j));
            c.op(isetp_u32(0, Compare::Lt, 14, 15));
            skips.push(c.0.len());
            c.op(nop());
        }
        c.producer(shared(true, 36, 9, j * row, w), 0);
        c.producer(shared(true, 40, 9, plane + j * row, w), 1);
        update_accumulator(c, n);
    }
    for from in skips {
        c.branch_at(from, c.0.len(), 0);
    }
    c.op(bar_sync());
    c.op(imad_wide(18, 3, 12, 18));
    c.op(imad_wide(20, 3, 12, 20));
    c.op(iadd_imm(11, 11, PREFILL_BR as i32));
    c.op(iadd_imm(13, 13, 1));
    c.op(isetp_u32(0, Compare::Le, 13, 2));
    c.back(tile);
    c.op(exit().pred(2, true));
    c.result(mufu(31, 27, Mufu::Rcp));
    for j in 0..n {
        c.op(fmul(44 + j, 44 + j, 31));
    }
    c.result(sm70::lg2(27, 27));
    c.op(mov32i(31, std::f32::consts::LN_2.to_bits()));
    c.op(ffma(26, 27, 31, 26));
    c.op(isetp_u32(1, Compare::Eq, 0, RZ));
    c.store(stg(22, 44, w, Scope::Sys));
    c.store(stg(24, 26, Width::B32, Scope::Sys).pred(1, false));
    c.op(exit());
}
