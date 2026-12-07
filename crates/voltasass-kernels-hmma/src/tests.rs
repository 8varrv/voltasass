use super::*;
use std::{fs, process::Command};
use voltasass_pack::fp16::{f16_to_f32, f32_to_f16};
use voltasass_runtime::CudaDriver;
use voltasass_verify::{error_report, gemm_f64_from_f32};

#[test]
fn disassembly() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!(".disasm-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for tile in [16, 64, 128] {
        let (_, ins) = kernel::program(tile);
        let path = dir.join("kernel.bin");
        fs::write(
            &path,
            ins.iter().flat_map(|i| i.bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        let (_, image) = kernel::build(tile);
        let cubin = dir.join("kernel.cubin");
        fs::write(&cubin, image).unwrap();
        for result in [
            Command::new("nvdisasm")
                .args(["-b", "SM70"])
                .arg(path)
                .output()
                .unwrap(),
            Command::new("cuobjdump")
                .args(["-elf", "-sass"])
                .arg(cubin)
                .output()
                .unwrap(),
        ] {
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let text = String::from_utf8(result.stdout).unwrap();
            if tile == 128 {
                let steps: Vec<_> = text.lines().filter(|l| l.contains("HMMA.884.")).collect();
                assert_eq!(steps.len(), 256);
                assert!(steps.iter().all(|line| line.matches(".reuse").count() == 2));
            }
            assert!(
                !text.to_lowercase().contains("error")
                    && !String::from_utf8_lossy(&result.stderr)
                        .to_lowercase()
                        .contains("error"),
                "disassembler reported errors for tile {tile}"
            );
            for step in 0..4 {
                assert!(text.contains(&format!("HMMA.884.F32.F32.STEP{step}")));
            }
            for token in [
                "STS.128",
                "LDG.E.128",
                "LDS.128",
                "BAR.SYNC",
                "SR_CTAID.Y",
                "SHF.R.U32.HI",
                "LOP3.LUT",
                "IMAD",
            ] {
                assert!(text.contains(token), "{token}");
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

// Trace the address-producing integer subset of the emitted SASS itself.
// Analyze every shared instruction in the prologue and two non-tail loop
// iterations, so both physical stages are covered. Unrelated global-data,
// predicate and accumulator values do not feed the shared address chain.
#[test]
fn emitted_shared_bank_map() {
    let (_, ops) = kernel::program(128);
    let end = ops.iter().position(|i| i.lo & 0xfff == 0x947).unwrap();
    let displacement = (ops[end].lo >> 32) as i32;
    let top = (end as i32 + 1 + displacement / 16) as usize;
    let mut transactions = 0;
    for warp in 0..8 {
        let mut regs = [[0u32; 256]; 32];
        for pc in (0..end).chain(top..end) {
            let i = ops[pc];
            let opcode = i.lo & 0xfff;
            let d = (i.lo >> 16) as u8 as usize;
            let a = (i.lo >> 24) as u8 as usize;
            let imm = (i.lo >> 32) as u32;
            let c = i.hi as u8 as usize;
            if matches!(opcode, 0x984 | 0x388) {
                let mut banks = [None; 32];
                for (lane, r) in regs.iter().enumerate() {
                    if lane % 8 == 0 {
                        banks.fill(None);
                        transactions += 1;
                    }
                    let addr = r[a] + (i.lo >> 40) as u32;
                    assert!(addr.is_multiple_of(16) && addr + 16 <= 32768);
                    for word in addr / 4..addr / 4 + 4 {
                        let previous = banks[word as usize % 32].replace(word);
                        // A repeated load of the same word is a broadcast.
                        assert!(
                            previous.is_none() || (opcode == 0x984 && previous == Some(word)),
                            "conflict at PC {pc}, warp {warp}, lane {lane}, word {word}"
                        );
                    }
                }
                continue;
            }
            for (lane, r) in regs.iter_mut().enumerate() {
                let b = if opcode & 0xf00 == 0x800 {
                    imm
                } else {
                    r[imm as u8 as usize]
                };
                r[d] = match opcode {
                    0x919 if (i.hi >> 8) & 255 == 0x21 => (warp * 32 + lane) as u32,
                    0x919 | 0xa02 => 0,
                    0x202 | 0x802 => b,
                    0x219 | 0x819 => r[c] >> (b % 32),
                    0x210 | 0x810 => r[a].wrapping_add(b).wrapping_add(r[c]),
                    0x224 | 0x824 => r[a].wrapping_mul(b).wrapping_add(r[c]),
                    0x212 | 0x812 => match (i.hi >> 8) & 255 {
                        0xc0 => r[a] & b,
                        0x3c => r[a] ^ b,
                        lut => panic!("unexpected LOP3 {lut}"),
                    },
                    _ => continue,
                };
            }
        }
    }
    assert_eq!(transactions, (10 + 2 * (4 + 24)) * 8 * 4);
    println!("{transactions} shared vector transactions: zero conflicting words");
}
// Probe 2 operands x 32 source lanes x 4 FP16 register slots. Pair each
// isolated one-hot with unique signed integers in every opposing register.
fn raw_fragments(ctx: &CudaContext, st: &CudaStream) {
    let cases = 256;
    let mut a = vec![0u16; cases * 128];
    let mut b = a.clone();
    let tag = |l, k| 2. * (4 * l + k) as f32 - 127.; // signed, distinct and nonzero
    for case in 0..cases {
        let (one, dense) = if case < 128 {
            (&mut a, &mut b)
        } else {
            (&mut b, &mut a)
        };
        one[case * 128 + case % 128] = f32_to_f16(1.);
        for l in 0..32 {
            for k in 0..4 {
                dense[case * 128 + 4 * l + k] = f32_to_f16(tag(l, k));
            }
        }
    }
    let mut aa = ctx.alloc(a.len() * 2).unwrap();
    let mut bb = ctx.alloc(b.len() * 2).unwrap();
    aa.copy_from(&a).unwrap();
    bb.copy_from(&b).unwrap();
    ctx.synchronize().unwrap();
    let out = ctx.alloc(cases * 32 * 8 * 4).unwrap();
    let (m, image) = kernel::fragment_probe();
    let module = unsafe { ctx.load_trusted_cubin(&image) }.unwrap();
    let f = module.get_function(&m.name).unwrap();
    let mut args = [aa.device_ptr(), bb.device_ptr(), out.device_ptr()];
    let mut ptrs = args.each_mut().map(|v| ptr::from_mut(v).cast());
    unsafe { f.launch([cases as u32, 1, 1], [32, 1, 1], 0, st.as_raw(), &mut ptrs) }.unwrap();
    st.synchronize().unwrap();
    let mut actual = vec![0f32; cases * 256];
    out.copy_to(&mut actual).unwrap();
    for case in 0..cases {
        let source = (case % 128) / 4;
        for lane in 0..32 {
            for i in 0..8 {
                let step = i / 2;
                let row = (lane & 1) + (lane & 16) / 4 + (step & 1) * 2;
                let col = (lane & 2) + (step / 2) * 4 + i % 2;
                // Invert the input fragment map at fixed quad-pair q:
                // physical source lane = 4*q + (index mod 4) + 16*(index/4).
                let input_lane = |j| (lane & 12) + (j & 3) + 16 * (j / 4);
                let (active, partner) = if case < 128 { (row, col) } else { (col, row) };
                let want = if input_lane(active) == source {
                    tag(input_lane(partner), case % 4)
                } else {
                    0.
                };
                assert_eq!(
                    actual[case * 256 + lane * 8 + i],
                    want,
                    "case {case} lane {lane} register {i}"
                );
            }
        }
    }
    println!(
        "raw fragment probe: all {} lane-register outputs exact",
        actual.len()
    );
}

fn check(
    ctx: &CudaContext,
    st: &CudaStream,
    a: Vec<u16>,
    b: Vec<u16>,
    shape: [usize; 3],
    exact: bool,
) {
    let [m, n, k] = shape;
    let decode = |s: &[u16]| s.iter().copied().map(f16_to_f32).collect::<Vec<_>>();
    let reference = gemm_f64_from_f32(&decode(&a), &decode(&b), m, n, k);
    let (out, us) = run_hmma_gemm(ctx, st, &a, &b, m, n, k).unwrap();
    let err = error_report(
        &reference,
        &out.iter().copied().map(f64::from).collect::<Vec<_>>(),
    );
    println!("{m}x{n}x{k} exact={exact} {err:?}, median {us:.6} us");
    assert_eq!(err.non_finite_count, 0);
    if exact {
        for (i, (e, r)) in reference.iter().zip(&out).enumerate() {
            assert_eq!(*e, f64::from(*r), "at [{},{}]", i / n, i % n);
        }
    }
    assert!(err.l2_rel <= 5e-4);
}

#[test]
fn live_v100() {
    let driver = CudaDriver::load().unwrap();
    let device = driver.find_sm70_device().unwrap();
    println!("{device:?}");
    let ctx = driver.retain_primary(device.ordinal).unwrap();
    let st = ctx.create_stream().unwrap();
    raw_fragments(&ctx, &st);
    let eye = (0..256)
        .map(|i| f32_to_f16(if i / 16 == i % 16 { 1. } else { 0. }))
        .collect::<Vec<_>>();
    let sig = (0..256)
        .map(|i| f32_to_f16((i as f32) - 125.))
        .collect::<Vec<_>>();
    check(&ctx, &st, eye.clone(), sig.clone(), [16; 3], true);
    check(&ctx, &st, sig, eye, [16; 3], true);
    let mut seed = 0x31415926u32;
    let mut random = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32_to_f16((seed >> 8) as f32 * (1. / 8388608.) - 1.)
            })
            .collect::<Vec<_>>()
    };
    for [m, n, k] in [
        [16; 3],
        [64; 3],
        [128, 128, 32],
        [128; 3],
        [256; 3],
        [1024; 3],
        [48, 80, 32],
        [128, 192, 80],
        [256, 384, 32],
        [128, 256, 96],
        [128, 128, 48],
    ] {
        check(&ctx, &st, random(m * k), random(n * k), [m, n, k], false);
    }
    for [m, n, k] in [[2048; 3], [4096; 3], [8192, 4096, 4096]] {
        let (out, us) = run_hmma_gemm(
            &ctx,
            &st,
            &vec![f32_to_f16(0.5); m * k],
            &vec![f32_to_f16(-0.25); n * k],
            m,
            n,
            k,
        )
        .unwrap();
        assert!(out.iter().all(|&v| v == -0.125 * k as f32));
        println!(
            "{m}x{n}x{k} median {us:.6} us, {:.9} useful TFLOPS",
            2. * m as f64 * n as f64 * k as f64 / us / 1e6
        );
    }
}
