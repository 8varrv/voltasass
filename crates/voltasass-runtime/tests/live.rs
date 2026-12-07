use std::{mem::size_of, ptr};
use voltasass_runtime::{ffi::*, *};

#[test]
fn c17_layouts() {
    macro_rules! layout {
        ($t:ty,$bytes:expr,$field:ident,$off:expr) => {{
            assert_eq!(
                (
                    size_of::<$t>(),
                    std::mem::align_of::<$t>(),
                    std::mem::offset_of!($t, $field)
                ),
                ($bytes, 8, $off)
            );
        }};
    }
    layout!(vs_context_desc, 56, borrowed_context, 16);
    layout!(vs_device_info, 296, name, 40);
    layout!(vs_tensor, 88, strides_bytes, 56);
    layout!(vs_workspace, 24, size_bytes, 8);
    layout!(vs_weight_desc, 112, device_address, 96);
    layout!(vs_gemm_desc, 128, workspace_bytes, 120);
    layout!(vs_bindings, 208, workspace_bytes, 184);
}

#[test]
fn sm70_discovery() {
    let driver = CudaDriver::load().unwrap();
    let target = driver.find_sm70_device().unwrap();
    println!(
        "CUDA driver API version {}: {:?}",
        driver.version().unwrap(),
        target
    );
    assert!(target.name.contains("V100"));
    assert_eq!((target.sm_major, target.sm_minor), (7, 0));
}
#[test]
fn primary_and_borrowed_round_trip() {
    let d = CudaDriver::load().unwrap();
    let ordinal = d.find_sm70_device().unwrap().ordinal;
    let before = d.current_context().unwrap();
    let owned = d.retain_primary(ordinal).unwrap();
    {
        let ctx = unsafe { d.borrow_context(owned.as_raw(), ordinal) }.unwrap();
        let data: Vec<_> = (0..4096u32).map(|v| v.wrapping_mul(0x1234567)).collect();
        let mut buffer = ctx.alloc(std::mem::size_of_val(data.as_slice())).unwrap();
        buffer.copy_from(&data).unwrap();
        let mut out = vec![0; data.len()];
        buffer.copy_to(&mut out).unwrap();
        assert_eq!(data, out);
        assert!(buffer.copy_to(&mut [0u64; 4096]).is_err());
        let stream = ctx.create_stream().unwrap();
        assert!(CudaTimer::start(&stream).unwrap().elapsed_ms().unwrap() >= 0.);
    }
    assert_eq!(d.current_context().unwrap(), before);
    owned.synchronize().unwrap();
    drop(owned);
    assert_eq!(d.current_context().unwrap(), before);
}
fn context_desc() -> vs_context_desc {
    vs_context_desc {
        abi_version: 1,
        struct_size: size_of::<vs_context_desc>() as u32,
        device_ordinal: -1,
        precision_policy: 0,
        borrowed_context: ptr::null_mut(),
        registry_hash: [0; 32],
    }
}
#[test]
fn abi_context_lifecycle() {
    unsafe {
        let mut out = ptr::null_mut();
        let d = context_desc();
        assert_eq!(vs_context_create(&d, &mut out), VS_OK);
        let mut info: vs_device_info = std::mem::zeroed();
        info.abi_version = 1;
        info.struct_size = size_of::<vs_device_info>() as u32;
        assert_eq!(vs_context_get_device_info(out, &mut info), VS_OK);
        let mut supports_graphs = 0;
        assert_eq!(vs_context_supports_graphs(out, &mut supports_graphs), VS_OK);
        assert_eq!(supports_graphs, 1);
        assert_eq!((info.sm_major, info.sm_minor), (7, 0));
        assert!(String::from_utf8_lossy(&info.name).contains("V100"));
        assert_eq!(vs_context_destroy(out), VS_OK);
    }
}

const INCREMENT: &[u8] = include_bytes!("fixtures/increment.cubin");
fn increment_record() -> KernelRecord {
    KernelRecord {
        name: "increment".into(),
        sha256: [
            0x10, 0x58, 0x93, 0x40, 0x72, 0xe0, 0x87, 0x23, 0x82, 0x07, 0xc1, 0x0b, 0x90, 0xb3,
            0xcc, 0x34, 0xda, 0x89, 0x37, 0x4e, 0x0f, 0x3b, 0xee, 0x9c, 0xd4, 0x41, 0x96, 0xfc,
            0xe4, 0x14, 0x46, 0xbc,
        ],
        reg_count: 8,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        max_threads_per_block: 1024,
        measured_median_us: None,
    }
}
fn target_context() -> CudaContext {
    let d = CudaDriver::load().unwrap();
    d.retain_primary(d.find_sm70_device().unwrap().ordinal)
        .unwrap()
}
#[test]
fn kernel_registry_checks_manifest_and_reuses_handle() {
    let mut registry = KernelRegistry::new(&target_context());
    let record = increment_record();
    assert!(registry.get("counter").is_none());
    let mut corrupt = INCREMENT.to_vec();
    *corrupt.last_mut().unwrap() ^= 1;
    assert!(registry
        .register("counter", record.clone(), &corrupt)
        .is_err());
    let mut bad = record.clone();
    bad.reg_count += 1;
    assert!(registry
        .register("counter", bad.clone(), INCREMENT)
        .is_err());
    assert!(registry.get("counter").is_none());
    let first = ptr::from_ref(
        registry
            .register("counter", record.clone(), INCREMENT)
            .unwrap(),
    );
    assert!(registry.register("counter", bad, INCREMENT).is_err());
    assert_eq!(
        first,
        ptr::from_ref(registry.register("counter", record, INCREMENT).unwrap())
    );
    assert_eq!(first, ptr::from_ref(registry.get("counter").unwrap()));
}
#[test]
fn graph_replay_100_kernels() {
    let ctx = target_context();
    let stream = ctx.create_stream().unwrap();
    let mut registry = KernelRegistry::new(&ctx);
    let kernel = registry
        .register("counter", increment_record(), INCREMENT)
        .unwrap();
    let mut counter = ctx.alloc(4).unwrap();
    counter.copy_from(&[0u32]).unwrap();
    let read = || {
        let mut n = [0u32];
        counter.copy_to(&mut n).unwrap();
        n[0]
    };
    let enqueue = |s: &CudaStream| {
        let mut addr = counter.device_ptr();
        let mut args = [ptr::from_mut(&mut addr).cast()];
        for _ in 0..100 {
            unsafe {
                kernel
                    .function
                    .launch([1; 3], [1; 3], 0, s.as_raw(), &mut args)?
            };
        }
        Ok(())
    };
    let key = GraphBucketKey {
        active_batch: 1,
        seq_bucket: 128,
        layout_hash: 17,
        precision_mode: 1,
    };
    let mut cache = GraphBucketCache::new(&ctx);
    assert!(cache.get(&key).is_none());
    assert!(cache
        .get_or_capture(key, &stream, |_| Err(RuntimeError::InvalidArg("abort")))
        .is_err());
    assert!(cache.get(&key).is_none());
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
    cache
        .get_or_capture(key, &stream, |s| {
            assert_eq!(s.capture_status()?, CaptureStatus::Active);
            enqueue(s)
        })
        .unwrap();
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::None);
    assert_eq!(read(), 0, "capturing must not execute the kernels");
    assert!(cache
        .get(&GraphBucketKey {
            seq_bucket: 256,
            ..key
        })
        .is_none());
    let exec = cache
        .get_or_capture(key, &stream, |_| panic!("recaptured on cache hit"))
        .unwrap();
    exec.launch(&stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(read(), 100);
    enqueue(&stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(read(), 200);

    // Warm both paths; alternate order to reduce clock/order bias. CudaTimer
    // measures the stream timeline. Instant measures just host submission.
    let mut samples = [Vec::new(), Vec::new()];
    let mut host = [Vec::new(), Vec::new()];
    const PAIRS: u32 = 51;
    for pair in 0..PAIRS {
        for idx in [pair as usize % 2, 1 - pair as usize % 2] {
            let timer = CudaTimer::start(&stream).unwrap();
            let start = std::time::Instant::now();
            if idx == 0 {
                enqueue(&stream).unwrap();
            } else {
                exec.launch(&stream).unwrap();
            }
            host[idx].push(start.elapsed().as_secs_f64() * 1e6);
            samples[idx].push(f64::from(timer.elapsed_ms().unwrap()) * 1000.);
        }
    }
    assert_eq!(read(), (PAIRS + 1) * 2 * 100);
    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_unstable_by(f64::total_cmp);
        v[v.len() / 2]
    }
    let [e, g] = samples.map(median);
    let [eh, gh] = host.map(median);
    println!("100 ordered increment kernels, {PAIRS} pairs: event medians eager {e:.3} us, graph {g:.3} us ({:.2}x); host enqueue eager {eh:.3} us, graph {gh:.3} us ({:.2}x); final counter {}",e/g,eh/gh,read());
}
#[test]
fn abi_rejects_invalid_headers_and_nulls() {
    unsafe {
        let mut d = context_desc();
        let mut out = ptr::null_mut();
        d.abi_version = 2;
        assert_eq!(vs_context_create(&d, &mut out), VS_ERR_ABI_MISMATCH);
        assert!(out.is_null());
        d.abi_version = 1;
        d.struct_size = 8;
        assert_eq!(vs_context_create(&d, &mut out), VS_ERR_ABI_MISMATCH);
        assert_eq!(vs_context_create(ptr::null(), &mut out), VS_ERR_INVALID_ARG);
        assert_eq!(vs_context_create(&d, ptr::null_mut()), VS_ERR_INVALID_ARG);
        assert_eq!(vs_context_destroy(ptr::null_mut()), VS_ERR_INVALID_ARG);
    }
}
