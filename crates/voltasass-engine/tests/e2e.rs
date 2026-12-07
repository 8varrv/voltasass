use voltasass_engine::{fixture::four_steps, DecodeEngine};
use voltasass_runtime::CudaDriver;

#[test]
fn live_v100_four_steps() {
    let driver = CudaDriver::load().unwrap();
    let info = driver.find_sm70_device().unwrap();
    println!("SM70 device: {}", info.name);
    let e = DecodeEngine::new(driver.retain_primary(info.ordinal).unwrap()).unwrap();
    for (pos, r) in four_steps(&e).unwrap().iter().enumerate() {
        println!("pos={pos}: {r:?}");
        assert_eq!(r.non_finite_count, 0);
        assert!(r.l2_rel <= 5e-4, "{r:?}");
    }
}

#[test]
fn splitkv_transition_and_capacity_stride() {
    use voltasass_engine::{
        fixture::{signal, weights, SMALL},
        forward_decode_layer,
        ref_layer::{forward_reference, ReferenceCache},
        ModelConfig,
    };
    use voltasass_verify::error_report;
    let driver = CudaDriver::load().unwrap();
    let e = DecodeEngine::new(
        driver
            .retain_primary(driver.find_sm70_device().unwrap().ordinal)
            .unwrap(),
    )
    .unwrap();
    let c = ModelConfig {
        num_q_heads: 4,
        head_dim: 128,
        intermediate_size: 128,
        ..SMALL
    };
    let w = weights(c, 199);
    let mut gpu = e.layer(c, &w, 66).unwrap();
    let mut x = e.hidden(&vec![0.; c.hidden_size]).unwrap();
    let mut cache = ReferenceCache::default();
    for pos in 0..66 {
        let input = signal(c.hidden_size, 1101 + pos as u64);
        x.upload(&input).unwrap();
        forward_decode_layer(&mut gpu, &mut x, pos).unwrap();
        let expected = forward_reference(
            c,
            &w,
            &mut cache,
            &input.into_iter().map(f64::from).collect::<Vec<_>>(),
            pos,
        );
        if pos >= 62 {
            let r = error_report(
                &expected,
                &x.download()
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
            );
            println!("D=128 S={} cap=66: l2_rel={:.12e}", pos + 1, r.l2_rel);
            assert_eq!(r.non_finite_count, 0);
            assert!(r.l2_rel <= 5e-4);
        }
    }
}
