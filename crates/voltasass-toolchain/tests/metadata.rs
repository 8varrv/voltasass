use voltasass_core::{KernelManifest, KernelParam};
use voltasass_toolchain::{
    cubin::emit_cubin,
    isa::{bar_sync, exit},
};

/// Read the serialized records, not the emitter's internal layout. This
/// fixture has both parameter alignment padding and a shared NOBITS section.
#[test]
fn manifest_roundtrip() {
    let m = KernelManifest {
        name: "padded".into(),
        params: vec![KernelParam::u32("n"), KernelParam::ptr("p")],
        reg_count: 8,
        static_shared_bytes: 160,
        dynamic_shared_bytes: 0,
        named_barriers: 1,
        max_threads_per_block: 64,
    };
    let elf = emit_cubin(&m, &[bar_sync(), exit()]);
    let w = |i: usize| u32::from_le_bytes(elf[i..i + 4].try_into().unwrap());
    let dw = |i: usize| u64::from_le_bytes(elf[i..i + 8].try_into().unwrap()) as usize;
    let h = |index: usize| dw(40) + index * 64;
    let bytes = |index: usize| &elf[dw(h(index) + 24)..dw(h(index) + 24) + dw(h(index) + 32)];
    let names = bytes(1);
    let section = |name: &str| {
        (1..9)
            .find(|&i| names[w(h(i)) as usize..].split(|&c| c == 0).next() == Some(name.as_bytes()))
            .unwrap()
    };
    let cb = section(".nv.constant0.padded");
    assert_eq!(bytes(cb).len(), 0x170);
    let text = section(".text.padded");
    assert_eq!(w(h(text) + 44) >> 24, 8);
    assert_eq!(dw(h(text) + 8) >> 20, 1);
    let shared = section(".nv.shared.padded");
    assert_eq!(w(h(shared) + 4), 8);
    assert_eq!(dw(h(shared) + 32), 160);
    let syms = bytes(section(".symtab"));
    let mut attrs = bytes(section(".nv.info.padded"));
    let mut params = vec![];
    let mut bank = None;
    let mut exit_pc = None;
    while !attrs.is_empty() {
        let h = u16::from_le_bytes(attrs[2..4].try_into().unwrap()) as usize;
        let size = if attrs[0] == 4 { h } else { 0 };
        let data = &attrs[4..4 + size];
        let w = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        match attrs[1] {
            0x0a => {
                let sym = w(0) as usize * 24;
                assert_eq!(syms[sym + 4], 3);
                assert_eq!(
                    u16::from_le_bytes(syms[sym + 6..sym + 8].try_into().unwrap()) as usize,
                    cb
                );
                bank = Some(w(4))
            }
            0x17 => params.push((w(4) & 65535, w(4) >> 16, w(8) >> 18)),
            0x1c => exit_pc = Some(w(0)),
            _ => (),
        }
        attrs = &attrs[4 + size..];
    }
    params.sort();
    assert_eq!(params, [(0, 0, 4), (1, 8, 8)]);
    assert_eq!(bank, Some(16 << 16 | 0x160));
    assert_eq!(exit_pc, Some(16));
}
