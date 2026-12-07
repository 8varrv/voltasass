//! Single-entry ELF64 CUBIN in CUDA 12.6's SM70 layout. All offsets are
//! file-relative; the CUDA loader lays out constant, code and shared spaces.
use crate::isa::{nop, Instruction};
use voltasass_core::{layout_kernel_params, sm70_hw::PARAM_CBANK_BASE, KernelManifest};
fn u16le(b: &mut Vec<u8>, v: u16) {
    b.extend(v.to_le_bytes())
}
fn u32le(b: &mut Vec<u8>, v: u32) {
    b.extend(v.to_le_bytes())
}
fn u64le(b: &mut Vec<u8>, v: u64) {
    b.extend(v.to_le_bytes())
}
fn align(b: &mut Vec<u8>, n: usize) {
    b.resize(b.len().next_multiple_of(n), 0)
}
fn name(b: &mut Vec<u8>, s: &str) -> u32 {
    let off = b.len() as u32;
    b.extend(s.bytes());
    b.push(0);
    off
}
fn attr(b: &mut Vec<u8>, id: u8, words: &[u32]) {
    b.extend([4, id]);
    u16le(b, (words.len() * 4).try_into().unwrap());
    for w in words {
        u32le(b, *w)
    }
}
fn half(b: &mut Vec<u8>, id: u8, val: u16) {
    b.extend([3, id]);
    u16le(b, val)
}
fn symbol(b: &mut Vec<u8>, n: u32, info: u8, other: u8, section: u16, size: u64) {
    u32le(b, n);
    b.extend([info, other]);
    u16le(b, section);
    u64le(b, 0);
    u64le(b, size);
}
fn ph(b: &mut Vec<u8>, kind: u32, flags: u32, offset: usize, file: usize, mem: usize) {
    u32le(b, kind);
    u32le(b, flags);
    for x in [offset, 0, 0, file, mem, 8] {
        u64le(b, x as u64)
    }
}
/// Emit a single one-dimensional kernel. Panics on manifests that cannot be
/// represented. Dynamic shared allocation is supplied at launch, not in NOBITS size.
pub fn emit_cubin(m: &KernelManifest, code: &[Instruction]) -> Vec<u8> {
    assert!(!m.name.is_empty() && !m.name.contains('\0') && !code.is_empty());
    assert!(
        (1..=255).contains(&m.reg_count)
            && m.named_barriers <= 16
            && m.max_threads_per_block <= 1024
    );
    let mut end = 0usize;
    for p in &m.params {
        assert!(p.size > 0 && p.align.is_power_of_two());
        end = end.next_multiple_of(p.align as usize) + p.size as usize;
        assert!(end <= 4096, "SM70 parameter bank overflow")
    }
    let (params, total) = layout_kernel_params(&m.params);
    let shared = m.static_shared_bytes > 0 || m.dynamic_shared_bytes > 0;
    const CB: u16 = 6;
    const TEXT: u16 = 7;
    const SHARED: u16 = 8;
    const CBSYM: u32 = 2;
    let func = if shared { 4 } else { 3 };
    let mut names: Vec<String> = ["", ".shstrtab", ".strtab", ".symtab", ".nv.info"]
        .map(str::to_owned)
        .into();
    for prefix in [".nv.info.", ".nv.constant0.", ".text."] {
        names.push(format!("{prefix}{}", m.name))
    }
    if shared {
        names.push(format!(".nv.shared.{}", m.name))
    }
    let mut shstr = vec![];
    let shnames: Vec<_> = names.iter().map(|s| name(&mut shstr, s)).collect();
    let mut strtab = vec![0];
    let mut symbols = vec![0; 24];
    let textsize = (16 * code.len()).next_multiple_of(128);
    for idx in [TEXT, CB, SHARED]
        .into_iter()
        .take(if shared { 3 } else { 2 })
    {
        symbol(
            &mut symbols,
            name(&mut strtab, &names[idx as usize]),
            3,
            0,
            idx,
            0,
        )
    }
    symbol(
        &mut symbols,
        name(&mut strtab, &m.name),
        0x12,
        0x10,
        TEXT,
        textsize as u64,
    );
    let mut global = vec![];
    for (id, val) in [(0x2f, m.reg_count), (0x11, 0), (0x12, 0)] {
        attr(&mut global, id, &[func, val])
    }
    let mut info = vec![];
    attr(&mut info, 0x37, &[126]);
    attr(&mut info, 0x0a, &[CBSYM, (total << 16) | PARAM_CBANK_BASE]);
    half(&mut info, 0x19, total as u16);
    for (ord, &(off, size)) in params.iter().enumerate().rev() {
        attr(
            &mut info,
            0x17,
            &[0, (off << 16) | ord as u32, 0x1f000 | (size << 18)],
        )
    }
    half(&mut info, 0x1b, 255);
    let mut text = vec![];
    let mut exits = vec![];
    for &i in code {
        if i.is_exit() {
            exits.push(text.len() as u32)
        }
        text.extend(i.bytes())
    }
    while text.len() < textsize {
        text.extend(nop().bytes())
    }
    if !exits.is_empty() {
        attr(&mut info, 0x1c, &exits)
    }
    if m.max_threads_per_block != 0 {
        attr(&mut info, 0x05, &[m.max_threads_per_block, 1, 1])
    }

    let mut elf = vec![0; 64];
    let mut sht = vec![0; 64];
    // (section bytes, type, flags, link, info, alignment, entry size)
    let cb = vec![0; (PARAM_CBANK_BASE + total) as usize];
    let mut load_start = 0;
    let mut shared_off = 0;
    let sections = [
        (shstr, 3, 0, 0, 0, 1, 0),
        (strtab, 3, 0, 0, 0, 1, 0),
        (symbols, 2, 0, 2, func, 8, 24),
        (global, 0x70000000, 0, 3, 0, 4, 0),
        (info, 0x70000000, 0x40, 3, TEXT.into(), 4, 0),
        (cb, 1, 0x42, 0, TEXT.into(), 4, 0),
        (
            text,
            1,
            6 | (m.named_barriers << 20),
            3,
            (m.reg_count << 24) | func,
            128,
            0,
        ),
        (vec![], 8, 0x43, 0, TEXT.into(), 16, 0),
    ];
    for (i, (data, ty, flags, link, info, alignment, entsize)) in
        sections.into_iter().take(names.len() - 1).enumerate()
    {
        align(&mut elf, if i + 1 == CB as usize { 8 } else { alignment });
        let off = elf.len();
        if i + 1 == CB as usize {
            load_start = off
        }
        if i + 1 == SHARED as usize {
            shared_off = off
        }
        u32le(&mut sht, shnames[i + 1]);
        u32le(&mut sht, ty);
        u64le(&mut sht, flags.into());
        u64le(&mut sht, 0);
        u64le(&mut sht, off as u64);
        u64le(
            &mut sht,
            if ty == 8 {
                m.static_shared_bytes.into()
            } else {
                data.len() as u64
            },
        );
        u32le(&mut sht, link);
        u32le(&mut sht, info);
        u64le(&mut sht, alignment as u64);
        u64le(&mut sht, entsize);
        elf.extend(data);
    }
    let load_size = elf.len() - load_start;
    align(&mut elf, 8);
    let shoff = elf.len();
    elf.extend(sht);
    let phoff = elf.len();
    let count = if shared { 4 } else { 3 };
    let phsize = 56 * count;
    ph(&mut elf, 6, 5, phoff, phsize, phsize);
    ph(&mut elf, 1, 5, load_start, load_size, load_size);
    if shared {
        ph(
            &mut elf,
            1,
            6,
            shared_off,
            0,
            m.static_shared_bytes as usize,
        )
    }
    ph(&mut elf, 1, 5, phoff, phsize, phsize);
    let mut header = b"\x7fELF\x02\x01\x01\x33\x07\0\0\0\0\0\0\0".to_vec();
    u16le(&mut header, 2);
    u16le(&mut header, 190);
    u32le(&mut header, 126);
    u64le(&mut header, 0);
    u64le(&mut header, phoff as u64);
    u64le(&mut header, shoff as u64);
    u32le(&mut header, 0x460546);
    for x in [64, 56, count as u16, 64, names.len() as u16, 1] {
        u16le(&mut header, x)
    }
    elf[..64].copy_from_slice(&header);
    elf
}
