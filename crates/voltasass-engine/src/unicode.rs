//! Compact Unicode data for the Qwen pre-tokenizer's NFC and `\p{L}`.
use std::{collections::HashMap, sync::LazyLock};
#[derive(Default)]
struct Tables {
    letters: Vec<(u32, u32)>,
    marks: Vec<(u32, u32)>,
    cc: HashMap<u32, u32>,
    d: HashMap<u32, Vec<u32>>,
    p: HashMap<(u32, u32), u32>,
}
static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut t = Tables::default();
    for row in include_str!("unicode.txt").lines() {
        let mut fields = row.split_ascii_whitespace();
        let tag = fields.next().unwrap();
        let mut n = fields.map(|f| f.parse::<u32>().unwrap());
        let a = n.next().unwrap();
        match tag {
            "L" => t.letters.push((a, n.next().unwrap())),
            "M" => t.marks.push((a, n.next().unwrap())),
            "C" => {
                t.cc.insert(a, n.next().unwrap());
            }
            "D" => {
                t.d.insert(a, n.collect());
            }
            "P" => {
                t.p.insert((a, n.next().unwrap()), n.next().unwrap());
            }
            _ => unreachable!(),
        }
    }
    t
});
pub fn letter_or_mark(c: char) -> bool {
    if letter(c) {
        return true;
    }
    let n = c as u32;
    TABLES
        .marks
        .get(TABLES.marks.partition_point(|&(_, end)| end < n))
        .is_some_and(|&(start, _)| start <= n)
}
pub fn letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    let n = c as u32;
    TABLES
        .letters
        .get(TABLES.letters.partition_point(|&(_, end)| end < n))
        .is_some_and(|&(start, _)| start <= n)
}
fn compose(a: u32, b: u32) -> Option<u32> {
    if (0x1100..0x1113).contains(&a) && (0x1161..0x1176).contains(&b) {
        Some(0xac00 + (a - 0x1100) * 588 + (b - 0x1161) * 28)
    } else if (0xac00..0xd7a4).contains(&a)
        && (a - 0xac00) % 28 == 0
        && (0x11a8..0x11c3).contains(&b)
    {
        Some(a + b - 0x11a7)
    } else {
        TABLES.p.get(&(a, b)).copied()
    }
}
pub fn nfc(s: &str) -> String {
    if s.is_ascii() {
        return s.into();
    }
    let mut decomposed = Vec::new();
    for c in s.chars().map(u32::from) {
        if (0xac00..0xd7a4).contains(&c) {
            let n = c - 0xac00;
            decomposed.extend([0x1100 + n / 588, 0x1161 + n % 588 / 28]);
            if n % 28 != 0 {
                decomposed.push(0x11a7 + n % 28)
            }
        } else if let Some(seq) = TABLES.d.get(&c) {
            decomposed.extend(seq)
        } else {
            decomposed.push(c)
        }
    }
    let cc = |n: &u32| TABLES.cc.get(n).copied().unwrap_or(0);
    let mut marks = 0;
    for i in 0..decomposed.len() {
        if cc(&decomposed[i]) == 0 {
            decomposed[marks..i].sort_by_key(cc);
            marks = i + 1
        }
    }
    decomposed[marks..].sort_by_key(cc);
    let mut out = Vec::new();
    let mut starter = None;
    let mut last = 0;
    for c in decomposed {
        let class = cc(&c);
        if let Some(i) = starter {
            if last == 0 || last < class {
                if let Some(new) = compose(out[i], c) {
                    out[i] = new;
                    continue;
                }
            }
        }
        if class == 0 {
            starter = Some(out.len())
        }
        out.push(c);
        last = class;
    }
    out.into_iter()
        .map(|n| char::from_u32(n).unwrap())
        .collect()
}
