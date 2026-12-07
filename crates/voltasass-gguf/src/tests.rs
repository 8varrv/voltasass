use crate::{dequant::*, parallel_pack::*, reader::*};
use std::{fs, io::ErrorKind, time::Instant};

fn decode(t: u32, b: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.; n];
    dequantize_into(t, b, &mut out).unwrap();
    out
}

#[test]
fn scalar_and_q8_vectors() {
    assert_eq!(decode(0, &(-17.25f32).to_le_bytes(), 1), [-17.25]);
    assert_eq!(decode(1, &[1, 0, 0, 0xc1], 2), [2f32.powi(-24), -2.5]);
    assert_eq!(decode(30, &[0xa0, 0xc0], 1), [-5.]);
    let mut q = vec![0, 0x38];
    q.extend(0x78..0x98);
    let y = decode(8, &q, 32);
    for (i, v) in y.iter().enumerate() {
        assert_eq!(*v, 0.5 * ((120 + i) as i8 as f32))
    }
    assert!(dequantize_into(8, &q[..33], &mut [0.; 32]).is_err());
}
#[test]
fn iq4_nonlinear_vectors() {
    let qs: Vec<u8> = (0..16).map(|i| i | ((15 - i) << 4)).collect();
    let levels = [
        -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.,
    ];
    let mut b = vec![0, 0x3c];
    b.extend(&qs);
    let y = decode(20, &b, 32);
    assert_eq!(&y[..16], &levels);
    assert!(y[16..].iter().rev().eq(&levels));
    // High two-bit scale fields 0,1,2,3,0,1,2,3 and distinct low nibbles.
    let mut b = vec![0, 0x38, 0xe4, 0xe4, 0x10, 0x32, 0x54, 0x76];
    for _ in 0..8 {
        b.extend(&qs)
    }
    let y = decode(23, &b, 256);
    for (j, scale) in [-32., -15., 2., 19., -28., -11., 6., 23.]
        .iter()
        .enumerate()
    {
        for i in 0..16 {
            assert_eq!(y[32 * j + i], 0.5 * scale * levels[i]);
            assert_eq!(y[32 * j + i + 16], 0.5 * scale * levels[15 - i]);
        }
    }
}
#[test]
fn q4k_q5k_scale_min_and_bit_planes() {
    for t in [12, 13] {
        let mut b = vec![0, 0x40, 0, 0x38]; // d=2, dmin=0.5
        b.extend([
            0xc1, 0x82, 0x43, 0x04, 0x45, 0x86, 0xc7, 0x08, 0x91, 0xa2, 0xb3, 0xc4,
        ]);
        if t == 13 {
            b.extend((0..32).map(|i| 1 << (i % 8)))
        }
        for pair in 0..4 {
            b.extend((0..32).map(|i| ((i + pair) % 16) | (((15 - i % 16 + pair) % 16) << 4)))
        }
        let y = decode(t, &b, 256);
        for j in 0..8 {
            for i in 0..32 {
                let q = if j % 2 == 0 {
                    (i + j / 2) % 16
                } else {
                    (15 - i % 16 + j / 2) % 16
                };
                let high = if t == 13 && i % 8 == j { 16 } else { 0 };
                let sc = [1, 2, 3, 4, 49, 34, 19, 4][j];
                let min = [5, 6, 7, 8, 25, 42, 59, 12][j];
                assert_eq!(
                    y[j * 32 + i],
                    (2 * sc * (q + high)) as f32 - 0.5 * min as f32
                )
            }
        }
    }
}
#[test]
fn q6k_signed_scales_and_bit_planes() {
    let mut b = vec![0x51; 32];
    b.extend([0xa3; 32]);
    b.extend([0x79; 32]);
    b.extend([0xb4; 32]);
    b.extend([0xe4; 32]);
    b.extend([0x1b; 32]);
    b.extend((-8i8..8).map(|s| s as u8));
    b.extend([0, 0x38]);
    let y = decode(14, &b, 256);
    let q = [-31, -13, 5, 26, 25, 4, -9, -21];
    for i in 0..256 {
        assert_eq!(y[i], 0.5 * ((i / 16) as i32 - 8) as f32 * q[i / 32] as f32)
    }
}

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes())
}
fn string_val(s: &str) -> Vec<u8> {
    let mut b = Vec::new();
    string(&mut b, s);
    b
}
fn strings(v: &[&str]) -> Vec<u8> {
    let mut b = 8u32.to_le_bytes().to_vec();
    b.extend((v.len() as u64).to_le_bytes());
    for s in v {
        string(&mut b, s)
    }
    b
}
#[test]
fn v2_v3_metadata_and_random_tensor_reads() {
    let entries = vec![
        ("u8", 0, vec![255], Value::U8(255)),
        ("i8", 1, vec![0xf8], Value::I8(-8)),
        ("u16", 2, vec![2, 1], Value::U16(258)),
        ("i16", 3, vec![0, 0x80], Value::I16(-32768)),
        ("general.alignment", 4, vec![64, 0, 0, 0], Value::U32(64)),
        ("i32", 5, (-7i32).to_le_bytes().to_vec(), Value::I32(-7)),
        (
            "a.rope.freq_base",
            6,
            10000f32.to_le_bytes().to_vec(),
            Value::F32(10000.),
        ),
        ("bool", 7, vec![1], Value::Bool(true)),
        (
            "general.architecture",
            8,
            string_val("a"),
            Value::String("a".into()),
        ),
        (
            "tokenizer.ggml.tokens",
            9,
            strings(&["cat", "猫"]),
            Value::Strings(vec!["cat".into(), "猫".into()]),
        ),
        (
            "u64",
            10,
            u64::MAX.to_le_bytes().to_vec(),
            Value::U64(u64::MAX),
        ),
        (
            "i64",
            11,
            i64::MIN.to_le_bytes().to_vec(),
            Value::I64(i64::MIN),
        ),
        ("f64", 12, 0.25f64.to_le_bytes().to_vec(), Value::F64(0.25)),
        (
            "array",
            9,
            [
                2u32.to_le_bytes().as_slice(),
                &2u64.to_le_bytes(),
                &[1, 0, 2, 0],
            ]
            .concat(),
            Value::Array {
                element_type: 2,
                values: vec![Value::U16(1), Value::U16(2)],
            },
        ),
    ];
    let path =
        std::env::temp_dir().join(format!("voltasass-gguf-roundtrip-{}", std::process::id()));
    for version in [2u32, 3] {
        let mut b = b"GGUF".to_vec();
        b.extend(version.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend((entries.len() as u64).to_le_bytes());
        for (k, ty, bytes, _) in &entries {
            string(&mut b, k);
            b.extend((*ty as u32).to_le_bytes());
            b.extend(bytes)
        }
        for (name, off) in [("last", 64u64), ("first", 0)] {
            string(&mut b, name);
            b.extend(1u32.to_le_bytes());
            b.extend(2u64.to_le_bytes());
            b.extend(1u32.to_le_bytes());
            b.extend(off.to_le_bytes())
        }
        let data = b.len().next_multiple_of(64);
        b.resize(data + 68, 0);
        b[data..data + 4].copy_from_slice(&[1, 2, 3, 4]);
        b[data + 64..].copy_from_slice(&[5, 6, 7, 8]);
        fs::write(&path, &b).unwrap();
        let mut g = Gguf::open(&path).unwrap();
        assert_eq!(g.version, version);
        assert_eq!(g.data_offset, data as u64);
        for (k, _, _, v) in &entries {
            assert_eq!(&g.metadata[*k], v)
        }
        assert_eq!(g.architecture().unwrap().rope_theta, Some(10000.));
        assert_eq!(g.tokenizer().tokens.unwrap()[1], "猫");
        assert_eq!(g.read_tensor("last").unwrap(), [5, 6, 7, 8]);
        assert_eq!(g.read_tensor("first").unwrap(), [1, 2, 3, 4]);
        drop(g);
        fs::write(&path, &b[..b.len() - 1]).unwrap();
        assert_eq!(
            Gguf::open(&path)
                .unwrap()
                .read_tensor("last")
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );
    }
    fs::remove_file(path).unwrap()
}
#[test]
fn big_endian_v3() {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_be_bytes());
    b.extend(1u64.to_be_bytes());
    b.extend(0u64.to_be_bytes());
    b.extend(1u64.to_be_bytes());
    b.push(b'w');
    b.extend(1u32.to_be_bytes());
    b.extend(32u64.to_be_bytes());
    b.extend(20u32.to_be_bytes());
    b.extend(0u64.to_be_bytes());
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend([0x3c, 0]);
    b.extend([0x88; 16]);
    let path = std::env::temp_dir().join(format!("voltasass-gguf-be-{}", std::process::id()));
    fs::write(&path, b).unwrap();
    let b = Gguf::open(&path).unwrap().read_tensor("w").unwrap();
    assert_eq!(decode(20, &b, 32), vec![1.; 32]);
    fs::remove_file(path).unwrap()
}

fn iq4_matrix(rows: usize, cols: usize) -> Vec<u8> {
    let mut data = vec![0; rows * (cols / 256) * 136];
    let mut state = 19u32;
    for block in data.as_chunks_mut::<136>().0 {
        block[..2].copy_from_slice(&0x2000u16.to_le_bytes());
        for v in &mut block[2..] {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (state >> 24) as u8
        }
    }
    data
}
#[test]
fn parallel_plain_and_paired_tail_match_canonical() {
    let data = iq4_matrix(83, 256);
    let up: Vec<u8> = data.iter().rev().copied().collect();
    let a = Matrix {
        ggml_type: 23,
        data: &data,
        rows: 83,
        cols: 256,
    };
    let mut up = up;
    for b in up.as_chunks_mut::<136>().0 {
        b[..2].copy_from_slice(&[0, 0x21])
    }
    for b in [None, Some(Matrix { data: &up, ..a })] {
        let p = repack_with_threads(a, b, 1).unwrap();
        let q = repack_with_threads(a, b, 3).unwrap();
        assert_eq!(p.payload(), q.payload());
        assert_eq!(p.manifest().to_json(), q.manifest().to_json())
    }
}
#[test]
fn benchmark_iq4_xs_4096_by_12288() {
    let data = iq4_matrix(4096, 12288);
    let a = Matrix {
        data: &data,
        ggml_type: 23,
        rows: 4096,
        cols: 12288,
    };
    let start = Instant::now();
    let p = repack_with_threads(a, None, 1).unwrap();
    let single = start.elapsed();
    let start = Instant::now();
    let q = repack(a).unwrap();
    let parallel = start.elapsed();
    assert_eq!(p.payload(), q.payload());
    assert_eq!(p.manifest().to_json(), q.manifest().to_json());
    println!(
        "4096 x 12288 IQ4_XS, {} workers: single {:.6}s, parallel {:.6}s, speedup {:.3}x",
        available_workers().min(128),
        single.as_secs_f64(),
        parallel.as_secs_f64(),
        single.as_secs_f64() / parallel.as_secs_f64()
    )
}
