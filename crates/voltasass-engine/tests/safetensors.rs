use std::{collections::BTreeMap, fs};
use voltasass_engine::safetensors::*;

fn path(label: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "voltasass-{label}-{}.safetensors",
        std::process::id()
    ))
}
#[test]
fn mixed_dtype_and_escaped_names() {
    let p = path("mixed");
    let map = BTreeMap::from([
        ("\"\\π\n".into(), TensorData::f32(vec![2], &[1.25, -2.])),
        (
            "half".into(),
            TensorData {
                dtype: Dtype::F16,
                shape: vec![2],
                data: vec![0, 0x3c, 0, 0xc0],
            },
        ),
        (
            "brain".into(),
            TensorData {
                dtype: Dtype::BF16,
                shape: vec![],
                data: vec![0xa0, 0x3f],
            },
        ),
        ("empty".into(), TensorData::f32(vec![0], &[])),
    ]);
    write_safetensors(&p, &map).unwrap();
    let mut f = Safetensors::open(&p).unwrap();
    assert_eq!(f.read_range("\"\\π\n", 1, 1).unwrap(), [-2.]);
    assert_eq!(f.read_range("half", 0, 2).unwrap(), [1., -2.]);
    assert_eq!(f.read_range("brain", 0, 1).unwrap(), [1.25]);
    assert!(f.read_range("empty", 0, 1).is_err());
    drop(f);
    fs::remove_file(p).unwrap();
}
#[test]
fn sharded_matches_single() -> std::io::Result<()> {
    let dir = path("shards");
    fs::create_dir_all(&dir)?;
    let a = BTreeMap::from([("a".into(), TensorData::f32(vec![3], &[1., 2., 3.]))]);
    let b = BTreeMap::from([("b".into(), TensorData::f32(vec![4], &[-1., -2., -3., -4.]))]);
    write_safetensors(dir.join("1.safetensors"), &a)?;
    write_safetensors(dir.join("2.safetensors"), &b)?;
    write_safetensors(
        dir.join("model.safetensors"),
        &a.into_iter().chain(b).collect(),
    )?;
    let mut single = Safetensors::open(&dir)?;
    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"b":"2.safetensors","a":"1.safetensors"}}"#,
    )?;
    let mut shards = Safetensors::open(&dir)?;
    for key in ["b", "a", "b"] {
        assert_eq!(single.info(key)?.shape, shards.info(key)?.shape);
        let n = single.info(key)?.shape[0];
        assert_eq!(
            single.read_range(key, 1, n - 1)?,
            shards.read_range(key, 1, n - 1)?
        );
    }
    drop((single, shards));
    fs::remove_dir_all(dir)
}
#[test]
fn rejects_malformed_files() {
    let p = path("bad");
    for (hdr, len, raw) in [
        ("{}", 20, 0),
        (
            r#"{"a":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#,
            0,
            4,
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            0,
            3,
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
            0,
            5,
        ),
        (
            r#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,4]}}"#,
            0,
            4,
        ),
        (
            r#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            0,
            2,
        ),
        (
            r#"{"a":{"dtype":"F32","dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            0,
            0,
        ),
        (r#"{"__metadata__":{"x":1}}"#, 0, 0),
        ("{}", 0, 1),
        (r#"{"\uD800":{}}"#, 0, 0),
        (
            r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
            0,
            0,
        ),
    ] {
        let mut blob = ((if len == 0 { hdr.len() } else { len }) as u64)
            .to_le_bytes()
            .to_vec();
        blob.extend(hdr.as_bytes());
        blob.resize(blob.len() + raw, 0);
        fs::write(&p, blob).unwrap();
        assert!(Safetensors::open(&p).is_err(), "{hdr}");
    }
    fs::remove_file(p).unwrap();
}
