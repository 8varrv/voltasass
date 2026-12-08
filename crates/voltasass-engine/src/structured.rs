//! Structured output (Constrained Decoding: JSON Schema / GBNF / Regex),
//! streaming parsers for Reasoning (`<think>`) and Tool Calling (`<tool_call>`),
//! and advanced sampling algorithms (Logit Bias, DRY, Min-P, Typical-P, XTC,
//! Mirostat v2, Top-Logprobs, Beam Search).
//!
//! Zero external crate dependencies (Rust standard library only).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

// ============================================================================
// 1. Constrained Decoding: Common Trait
// ============================================================================

/// Common trait for incremental logit constraints used in constrained decoding.
pub trait LogitConstraint {
    /// Returns `true` if `text` is a valid prefix of at least one string
    /// accepted by this constraint.
    fn is_prefix_valid(&self, text: &str) -> bool;

    /// Returns `true` if `text` is a complete, valid string accepted by this
    /// constraint.
    fn is_complete(&self, text: &str) -> bool;

    /// Boundaries of intervals of interchangeable non-ASCII scalar values.
    /// Byte tokenizers use this optional acceleration to check partial UTF-8.
    /// The default checks every possible completion exactly.
    fn non_ascii_boundaries(&self) -> Option<Vec<u32>> {
        None
    }

    /// Masks disallowed tokens in `logits` to `-inf` given the already
    /// generated `prefix` and vocabulary token strings `vocab_tokens`.
    fn mask_logits(&self, prefix: &str, vocab_tokens: &[&str], logits: &mut [f32]) {
        let mut buf = String::with_capacity(prefix.len() + 32);
        buf.push_str(prefix);
        for (tok, logit) in vocab_tokens.iter().zip(logits.iter_mut()) {
            if !logit.is_finite() {
                continue;
            }
            buf.truncate(prefix.len());
            buf.push_str(tok);
            if !self.is_prefix_valid(&buf) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

// ============================================================================
// 1a. Lightweight JSON Value & Parser (used by JsonSchemaConstraint & ToolCallParser)
// ============================================================================

/// Minimal JSON value representation (zero external dependencies).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Integer(i64),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Serializes this value into compact canonical JSON.
    pub fn to_json_string(&self) -> String {
        match self {
            JsonValue::Null => "null".to_string(),
            JsonValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            JsonValue::Integer(n) => n.to_string(),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    format!("{}", n)
                } else {
                    "null".to_string()
                }
            }
            JsonValue::String(s) => escape_json_string(s),
            JsonValue::Array(items) => {
                let mut out = String::from("[");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&item.to_json_string());
                }
                out.push(']');
                out
            }
            JsonValue::Object(map) => {
                let mut out = String::from("{");
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&escape_json_string(k));
                    out.push(':');
                    out.push_str(&v.to_json_string());
                }
                out.push('}');
                out
            }
        }
    }
}

fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Parses a complete JSON string into a `JsonValue`.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let bytes = input.as_bytes();
    let pos = skip_ws(bytes, 0);
    let (val, end) = parse_json_value(bytes, pos, 0)?;
    let end = skip_ws(bytes, end);
    if end != bytes.len() {
        return Err(format!("trailing characters at byte {}", end));
    }
    Ok(val)
}

const MAX_NESTING: usize = 64;

fn skip_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

fn parse_json_string_complete(bytes: &[u8], pos: usize) -> Result<(String, usize), String> {
    match step_json_string(bytes, pos) {
        KeyStep::Complete(value, end) => Ok((value.into_owned(), end)),
        KeyStep::Incomplete(_) => Err(format!("unterminated JSON string at byte {pos}")),
        KeyStep::Invalid => Err(format!("invalid JSON string at byte {pos}")),
    }
}

fn parse_json_value(bytes: &[u8], pos: usize, depth: usize) -> Result<(JsonValue, usize), String> {
    let pos = skip_ws(bytes, pos);
    if pos >= bytes.len() {
        return Err("unexpected end of JSON".to_string());
    }
    if depth >= MAX_NESTING && matches!(bytes[pos], b'[' | b'{') {
        return Err("JSON nesting limit exceeded".into());
    }
    match bytes[pos] {
        b'n' => {
            if bytes[pos..].starts_with(b"null") {
                Ok((JsonValue::Null, pos + 4))
            } else {
                Err("invalid literal".to_string())
            }
        }
        b't' => {
            if bytes[pos..].starts_with(b"true") {
                Ok((JsonValue::Bool(true), pos + 4))
            } else {
                Err("invalid literal".to_string())
            }
        }
        b'f' => {
            if bytes[pos..].starts_with(b"false") {
                Ok((JsonValue::Bool(false), pos + 5))
            } else {
                Err("invalid literal".to_string())
            }
        }
        b'"' => {
            let (s, end) = parse_json_string_complete(bytes, pos)?;
            Ok((JsonValue::String(s), end))
        }
        b'[' => {
            let mut i = skip_ws(bytes, pos + 1);
            let mut items = Vec::new();
            if i < bytes.len() && bytes[i] == b']' {
                return Ok((JsonValue::Array(items), i + 1));
            }
            loop {
                let (v, next) = parse_json_value(bytes, i, depth + 1)?;
                items.push(v);
                i = skip_ws(bytes, next);
                if i >= bytes.len() {
                    return Err("unterminated array".to_string());
                }
                if bytes[i] == b']' {
                    return Ok((JsonValue::Array(items), i + 1));
                }
                if bytes[i] != b',' {
                    return Err(format!("expected ',' or ']' at byte {}", i));
                }
                i = skip_ws(bytes, i + 1);
            }
        }
        b'{' => {
            let mut i = skip_ws(bytes, pos + 1);
            let mut map = BTreeMap::new();
            if i < bytes.len() && bytes[i] == b'}' {
                return Ok((JsonValue::Object(map), i + 1));
            }
            loop {
                let (k, next) = parse_json_string_complete(bytes, i)?;
                i = skip_ws(bytes, next);
                if i >= bytes.len() || bytes[i] != b':' {
                    return Err(format!("expected ':' at byte {}", i));
                }
                let (v, next) = parse_json_value(bytes, i + 1, depth + 1)?;
                map.insert(k, v);
                i = skip_ws(bytes, next);
                if i >= bytes.len() {
                    return Err("unterminated object".to_string());
                }
                if bytes[i] == b'}' {
                    return Ok((JsonValue::Object(map), i + 1));
                }
                if bytes[i] != b',' {
                    return Err(format!("expected ',' or '}}' at byte {}", i));
                }
                i = skip_ws(bytes, i + 1);
            }
        }
        b'-' | b'0'..=b'9' => {
            let start = pos;
            let mut i = pos;
            if bytes[i] == b'-' {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("incomplete number".to_string());
            }
            if bytes[i] == b'0' {
                i += 1;
            } else if bytes[i].is_ascii_digit() {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            } else {
                return Err("invalid number".to_string());
            }
            let mut is_float = false;
            if i < bytes.len() && bytes[i] == b'.' {
                is_float = true;
                i += 1;
                if i >= bytes.len() || !bytes[i].is_ascii_digit() {
                    return Err("invalid fraction".to_string());
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                is_float = true;
                i += 1;
                if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                }
                if i >= bytes.len() || !bytes[i].is_ascii_digit() {
                    return Err("invalid exponent".to_string());
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| "invalid utf-8")?;
            if !is_float {
                if let Ok(n) = s.parse::<i64>() {
                    return Ok((JsonValue::Integer(n), i));
                }
            }
            let f = s.parse::<f64>().map_err(|_| "invalid float".to_string())?;
            Ok((JsonValue::Number(f), i))
        }
        other => Err(format!("unexpected byte '{}' at {}", other as char, pos)),
    }
}

// ============================================================================
// 1b. JsonSchemaConstraint
// ============================================================================

/// JSON Schema definition supported by `JsonSchemaConstraint`.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonSchema {
    Object {
        properties: BTreeMap<String, JsonSchema>,
        required: Vec<String>,
        additional_properties: bool,
    },
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Array {
        items: Box<JsonSchema>,
        min_items: Option<usize>,
        max_items: Option<usize>,
    },
    Enum(Vec<JsonValue>),
    Any,
}

impl JsonSchema {
    /// Convenience constructor for an object schema.
    pub fn object(
        properties: impl IntoIterator<Item = (impl Into<String>, JsonSchema)>,
        required: impl IntoIterator<Item = impl Into<String>>,
        additional_properties: bool,
    ) -> Self {
        JsonSchema::Object {
            properties: properties.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            required: required.into_iter().map(Into::into).collect(),
            additional_properties,
        }
    }

    /// Convenience constructor for an array schema.
    pub fn array(items: JsonSchema) -> Self {
        JsonSchema::Array {
            items: Box::new(items),
            min_items: None,
            max_items: None,
        }
    }
}

/// Incremental JSON Schema prefix validator and logit mask constraint.
#[derive(Debug, Clone)]
pub struct JsonSchemaConstraint {
    schema: JsonSchema,
}

impl JsonSchemaConstraint {
    pub fn new(schema: JsonSchema) -> Self {
        Self { schema }
    }

    pub fn schema(&self) -> &JsonSchema {
        &self.schema
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Complete(usize),
    Incomplete,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyStep<'a> {
    Complete(Cow<'a, str>, usize),
    Incomplete(Cow<'a, str>),
    Invalid,
}

fn step_literal(bytes: &[u8], pos: usize, lit: &[u8]) -> Step {
    let rem = &bytes[pos..];
    if rem.len() >= lit.len() {
        if &rem[..lit.len()] == lit {
            Step::Complete(pos + lit.len())
        } else {
            Step::Invalid
        }
    } else if lit.starts_with(rem) {
        Step::Incomplete
    } else {
        Step::Invalid
    }
}

fn step_json_string(bytes: &[u8], pos: usize) -> KeyStep<'_> {
    if pos >= bytes.len() {
        return KeyStep::Incomplete(Cow::Borrowed(""));
    }
    if bytes[pos] != b'"' {
        return KeyStep::Invalid;
    }
    // Borrow the common unescaped key/value directly from the input.
    let start = pos + 1;
    let end = bytes[start..]
        .iter()
        .position(|&b| b == b'"' || b == b'\\' || b < 0x20)
        .map_or(bytes.len(), |n| start + n);
    let Ok(initial) = std::str::from_utf8(&bytes[start..end]) else {
        return KeyStep::Invalid;
    };
    match bytes.get(end) {
        None => return KeyStep::Incomplete(Cow::Borrowed(initial)),
        Some(b'"') => return KeyStep::Complete(Cow::Borrowed(initial), end + 1),
        Some(b'\\') => {}
        _ => return KeyStep::Invalid,
    }
    let mut i = end;
    let mut out = initial.to_owned();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return KeyStep::Complete(out.into(), i + 1);
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return KeyStep::Incomplete(out.into());
            }
            match bytes[i] {
                b'"' => {
                    out.push('"');
                    i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    i += 1;
                }
                b'/' => {
                    out.push('/');
                    i += 1;
                }
                b'b' => {
                    out.push('\x08');
                    i += 1;
                }
                b'f' => {
                    out.push('\x0c');
                    i += 1;
                }
                b'n' => {
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    out.push('\t');
                    i += 1;
                }
                b'u' => {
                    let mut high: Option<u32> = None;
                    loop {
                        let digits = &bytes[i + 1..bytes.len().min(i + 5)];
                        if !digits.iter().all(u8::is_ascii_hexdigit) {
                            return KeyStep::Invalid;
                        }
                        if digits.len() < 4 {
                            return KeyStep::Incomplete(out.into());
                        }
                        let unit =
                            u32::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap();
                        i += 5;
                        if let Some(high) = high {
                            if !(0xdc00..=0xdfff).contains(&unit) {
                                return KeyStep::Invalid;
                            }
                            let scalar = 0x10000 + ((high - 0xd800) << 10) + unit - 0xdc00;
                            out.push(char::from_u32(scalar).unwrap());
                            break;
                        }
                        if let Some(ch) = char::from_u32(unit) {
                            out.push(ch);
                            break;
                        }
                        if unit >= 0xdc00 {
                            return KeyStep::Invalid;
                        }
                        high = Some(unit);
                        let rest = &bytes[i..];
                        if !rest.starts_with(br"\u") {
                            return if br"\u".starts_with(rest) {
                                KeyStep::Incomplete(out.into())
                            } else {
                                KeyStep::Invalid
                            };
                        }
                        i += 1;
                    }
                }
                _ => return KeyStep::Invalid,
            }
        } else if b < 0x20 {
            return KeyStep::Invalid;
        } else {
            let s = match std::str::from_utf8(&bytes[i..]) {
                Ok(s) => s,
                Err(_) => return KeyStep::Invalid,
            };
            let ch = match s.chars().next() {
                Some(c) => c,
                None => return KeyStep::Incomplete(out.into()),
            };
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    KeyStep::Incomplete(out.into())
}

fn step_number(bytes: &[u8], pos: usize, allow_float: bool) -> Step {
    if pos >= bytes.len() {
        return Step::Incomplete;
    }
    let mut i = pos;
    if bytes[i] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return Step::Incomplete;
        }
    }
    if bytes[i] == b'0' {
        i += 1;
        // Leading zero cannot be followed by another digit.
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            return Step::Invalid;
        }
    } else if matches!(bytes[i], b'1'..=b'9') {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return Step::Invalid;
    }

    if allow_float {
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i >= bytes.len() {
                return Step::Incomplete;
            }
            if !bytes[i].is_ascii_digit() {
                return Step::Invalid;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
            i += 1;
            if i >= bytes.len() {
                return Step::Incomplete;
            }
            if matches!(bytes[i], b'+' | b'-') {
                i += 1;
                if i >= bytes.len() {
                    return Step::Incomplete;
                }
            }
            if !bytes[i].is_ascii_digit() {
                return Step::Invalid;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
    }
    Step::Complete(i)
}

fn step_enum(bytes: &[u8], pos: usize, values: &[JsonValue]) -> Step {
    let rem = match std::str::from_utf8(&bytes[pos..]) {
        Ok(s) => s,
        Err(_) => return Step::Invalid,
    };
    if rem.is_empty() {
        return Step::Incomplete;
    }
    let mut best_complete: Option<usize> = None;
    let mut any_prefix = false;
    for v in values {
        let cand = v.to_json_string();
        if rem.len() >= cand.len() && rem.starts_with(&cand) {
            let after = &rem.as_bytes()[cand.len()..];
            let boundary_ok = match v {
                JsonValue::String(_) | JsonValue::Array(_) | JsonValue::Object(_) => true,
                _ => {
                    after.is_empty()
                        || matches!(after[0], b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}')
                }
            };
            if boundary_ok {
                let end = pos + cand.len();
                best_complete = Some(best_complete.map_or(end, |cur: usize| cur.max(end)));
            }
        }
        if cand.starts_with(rem) && cand.len() > rem.len() {
            any_prefix = true;
        }
    }
    if let Some(end) = best_complete {
        Step::Complete(end)
    } else if any_prefix {
        Step::Incomplete
    } else {
        Step::Invalid
    }
}

fn step_any(bytes: &[u8], pos: usize, depth: usize) -> Step {
    let pos = skip_ws(bytes, pos);
    if pos >= bytes.len() {
        return Step::Incomplete;
    }
    match bytes[pos] {
        b'n' => step_literal(bytes, pos, b"null"),
        b't' => step_literal(bytes, pos, b"true"),
        b'f' => step_literal(bytes, pos, b"false"),
        b'"' => match step_json_string(bytes, pos) {
            KeyStep::Complete(_, end) => Step::Complete(end),
            KeyStep::Incomplete(_) => Step::Incomplete,
            KeyStep::Invalid => Step::Invalid,
        },
        b'-' | b'0'..=b'9' => step_number(bytes, pos, true),
        b'[' => step_array(depth, bytes, pos, &JsonSchema::Any, None, None),
        b'{' => step_object(depth, bytes, pos, &BTreeMap::new(), &[], true),
        _ => Step::Invalid,
    }
}

fn step_array(
    depth: usize,
    bytes: &[u8],
    pos: usize,
    item_schema: &JsonSchema,
    min_items: Option<usize>,
    max_items: Option<usize>,
) -> Step {
    if pos >= bytes.len() {
        return Step::Incomplete;
    }
    if bytes[pos] != b'[' {
        return Step::Invalid;
    }
    let mut i = skip_ws(bytes, pos + 1);
    if i >= bytes.len() {
        return Step::Incomplete;
    }
    let min_req = min_items.unwrap_or(0);
    if bytes[i] == b']' {
        return if min_req == 0 {
            Step::Complete(i + 1)
        } else {
            Step::Invalid
        };
    }
    let mut count = 0usize;
    loop {
        if let Some(max_n) = max_items {
            if count >= max_n {
                return Step::Invalid;
            }
        }
        match step_schema(bytes, i, item_schema, depth + 1) {
            Step::Invalid => return Step::Invalid,
            Step::Incomplete => return Step::Incomplete,
            Step::Complete(next) => {
                count += 1;
                i = skip_ws(bytes, next);
                if i >= bytes.len() {
                    return Step::Incomplete;
                }
                if bytes[i] == b']' {
                    return if count >= min_req {
                        Step::Complete(i + 1)
                    } else {
                        Step::Invalid
                    };
                }
                if bytes[i] == b',' {
                    if let Some(max_n) = max_items {
                        if count >= max_n {
                            return Step::Invalid;
                        }
                    }
                    i = skip_ws(bytes, i + 1);
                    if i >= bytes.len() {
                        return Step::Incomplete;
                    }
                    if bytes[i] == b']' {
                        return Step::Invalid;
                    }
                } else {
                    return Step::Invalid;
                }
            }
        }
    }
}

fn step_object(
    depth: usize,
    bytes: &[u8],
    pos: usize,
    properties: &BTreeMap<String, JsonSchema>,
    required: &[String],
    additional_properties: bool,
) -> Step {
    if pos >= bytes.len() {
        return Step::Incomplete;
    }
    if bytes[pos] != b'{' {
        return Step::Invalid;
    }
    let mut i = skip_ws(bytes, pos + 1);
    if i >= bytes.len() {
        return Step::Incomplete;
    }
    let mut seen = HashSet::new();
    if bytes[i] == b'}' {
        return if required.is_empty() {
            Step::Complete(i + 1)
        } else {
            Step::Invalid
        };
    }
    loop {
        if i >= bytes.len() {
            return Step::Incomplete;
        }
        let key = match step_json_string(bytes, i) {
            KeyStep::Invalid => return Step::Invalid,
            KeyStep::Incomplete(partial_key) => {
                if !additional_properties {
                    let has_matching_prop = properties
                        .keys()
                        .any(|k| !seen.contains(k.as_str()) && k.starts_with(partial_key.as_ref()));
                    if !has_matching_prop {
                        return Step::Invalid;
                    }
                }
                return Step::Incomplete;
            }
            KeyStep::Complete(k, next) => {
                if seen.contains(&k) {
                    return Step::Invalid;
                }
                if !additional_properties && !properties.contains_key(k.as_ref()) {
                    return Step::Invalid;
                }
                i = skip_ws(bytes, next);
                k
            }
        };
        if i >= bytes.len() {
            return Step::Incomplete;
        }
        if bytes[i] != b':' {
            return Step::Invalid;
        }
        i = skip_ws(bytes, i + 1);
        if i >= bytes.len() {
            return Step::Incomplete;
        }
        let val_schema = properties.get(key.as_ref()).unwrap_or(&JsonSchema::Any);
        match step_schema(bytes, i, val_schema, depth + 1) {
            Step::Invalid => return Step::Invalid,
            Step::Incomplete => return Step::Incomplete,
            Step::Complete(next) => {
                seen.insert(key);
                i = skip_ws(bytes, next);
                if i >= bytes.len() {
                    return Step::Incomplete;
                }
                if bytes[i] == b'}' {
                    let all_required = required.iter().all(|r| seen.contains(r.as_str()));
                    return if all_required {
                        Step::Complete(i + 1)
                    } else {
                        Step::Invalid
                    };
                }
                if bytes[i] == b',' {
                    if !additional_properties && seen.len() >= properties.len() {
                        return Step::Invalid;
                    }
                    i = skip_ws(bytes, i + 1);
                    if i >= bytes.len() {
                        return Step::Incomplete;
                    }
                    if bytes[i] == b'}' {
                        return Step::Invalid;
                    }
                } else {
                    return Step::Invalid;
                }
            }
        }
    }
}

fn step_schema(bytes: &[u8], pos: usize, schema: &JsonSchema, depth: usize) -> Step {
    let pos = skip_ws(bytes, pos);
    if pos >= bytes.len() {
        return Step::Incomplete;
    }
    if depth >= MAX_NESTING && matches!(bytes[pos], b'[' | b'{') {
        return Step::Invalid;
    }
    match schema {
        JsonSchema::Null => step_literal(bytes, pos, b"null"),
        JsonSchema::Boolean => match bytes[pos] {
            b't' => step_literal(bytes, pos, b"true"),
            b'f' => step_literal(bytes, pos, b"false"),
            _ => Step::Invalid,
        },
        JsonSchema::Integer => step_number(bytes, pos, false),
        JsonSchema::Number => step_number(bytes, pos, true),
        JsonSchema::String => match step_json_string(bytes, pos) {
            KeyStep::Complete(_, end) => Step::Complete(end),
            KeyStep::Incomplete(_) => Step::Incomplete,
            KeyStep::Invalid => Step::Invalid,
        },
        JsonSchema::Enum(values) => step_enum(bytes, pos, values),
        JsonSchema::Array {
            items,
            min_items,
            max_items,
        } => step_array(depth, bytes, pos, items, *min_items, *max_items),
        JsonSchema::Object {
            properties,
            required,
            additional_properties,
        } => step_object(
            depth,
            bytes,
            pos,
            properties,
            required,
            *additional_properties,
        ),
        JsonSchema::Any => step_any(bytes, pos, depth),
    }
}

impl LogitConstraint for JsonSchemaConstraint {
    fn mask_logits(&self, prefix: &str, tokens: &[&str], logits: &mut [f32]) {
        // At a JSON punctuation, quote, or literal, most vocabulary entries
        // can be ruled out after checking just their first byte once.
        let mut ascii = [None; 128];
        let mut text = String::with_capacity(prefix.len() + 32);
        text.push_str(prefix);
        for (token, logit) in tokens.iter().zip(logits) {
            if !logit.is_finite() {
                continue;
            }
            text.truncate(prefix.len());
            if let Some(&first) = token.as_bytes().first().filter(|b| b.is_ascii()) {
                let valid = *ascii[first as usize].get_or_insert_with(|| {
                    text.push(char::from(first));
                    self.is_prefix_valid(&text)
                });
                if !valid {
                    *logit = f32::NEG_INFINITY;
                    continue;
                }
                if token.len() == 1 {
                    continue;
                }
                text.truncate(prefix.len());
            }
            text.push_str(token);
            if !self.is_prefix_valid(&text) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn non_ascii_boundaries(&self) -> Option<Vec<u32>> {
        fn literal(text: &str, bounds: &mut Vec<u32>) {
            for ch in text.chars().filter(|c| !c.is_ascii()) {
                bounds.extend([ch as u32, ch as u32 + 1]);
            }
        }
        fn visit(schema: &JsonSchema, bounds: &mut Vec<u32>) {
            match schema {
                JsonSchema::Object {
                    properties,
                    required,
                    ..
                } => {
                    for (key, value) in properties {
                        literal(key, bounds);
                        visit(value, bounds);
                    }
                    for key in required {
                        literal(key, bounds);
                    }
                }
                JsonSchema::Enum(values) => {
                    for value in values {
                        literal(&value.to_json_string(), bounds);
                    }
                }
                JsonSchema::Array { items, .. } => visit(items, bounds),
                _ => {}
            }
        }
        let mut bounds = Vec::new();
        visit(&self.schema, &mut bounds);
        Some(bounds)
    }

    fn is_prefix_valid(&self, text: &str) -> bool {
        let bytes = text.as_bytes();
        match step_schema(bytes, 0, &self.schema, 0) {
            Step::Incomplete => true,
            Step::Complete(end) => skip_ws(bytes, end) == bytes.len(),
            Step::Invalid => false,
        }
    }

    fn is_complete(&self, text: &str) -> bool {
        let bytes = text.as_bytes();
        match step_schema(bytes, 0, &self.schema, 0) {
            Step::Complete(end) => skip_ws(bytes, end) == bytes.len(),
            Step::Incomplete | Step::Invalid => false,
        }
    }
}

// ============================================================================
// 1c. Shared Character Matcher (for RegexConstraint & GbnfGrammar)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum CharMatcher {
    Any,
    Exact(char),
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
}

impl CharMatcher {
    fn boundaries(&self, bounds: &mut Vec<u32>) {
        match self {
            Self::Any => {}
            Self::Exact(c) => bounds.extend([*c as u32, *c as u32 + 1]),
            Self::Class { ranges, .. } => {
                for &(a, b) in ranges {
                    bounds.extend([a as u32, b as u32 + 1]);
                }
            }
        }
    }

    fn matches(&self, c: char) -> bool {
        match self {
            CharMatcher::Any => c != '\n',
            CharMatcher::Exact(target) => c == *target,
            CharMatcher::Class { negated, ranges } => {
                let hit = ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi);
                if *negated {
                    !hit
                } else {
                    hit
                }
            }
        }
    }
}

fn push_escape_ranges(ch: char, ranges: &mut Vec<(char, char)>) {
    match ch {
        'd' => ranges.push(('0', '9')),
        'w' => {
            ranges.push(('a', 'z'));
            ranges.push(('A', 'Z'));
            ranges.push(('0', '9'));
            ranges.push(('_', '_'));
        }
        's' => {
            ranges.push((' ', ' '));
            ranges.push(('\t', '\t'));
            ranges.push(('\n', '\n'));
            ranges.push(('\r', '\r'));
        }
        'n' => ranges.push(('\n', '\n')),
        'r' => ranges.push(('\r', '\r')),
        't' => ranges.push(('\t', '\t')),
        other => ranges.push((other, other)),
    }
}

fn parse_char_class(chars: &[char], pos: &mut usize) -> Result<CharMatcher, String> {
    if *pos >= chars.len() || chars[*pos] != '[' {
        return Err("expected '['".to_string());
    }
    *pos += 1;
    let mut negated = false;
    if *pos < chars.len() && chars[*pos] == '^' {
        negated = true;
        *pos += 1;
    }
    let mut ranges = Vec::new();
    let mut first = true;
    while *pos < chars.len() {
        let ch = chars[*pos];
        if ch == ']' && !first {
            *pos += 1;
            return Ok(CharMatcher::Class { negated, ranges });
        }
        first = false;
        let lo = if ch == '\\' {
            *pos += 1;
            if *pos >= chars.len() {
                return Err("unterminated escape in char class".to_string());
            }
            let esc = chars[*pos];
            *pos += 1;
            if matches!(esc, 'd' | 'w' | 's') {
                push_escape_ranges(esc, &mut ranges);
                continue;
            }
            match esc {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                other => other,
            }
        } else {
            *pos += 1;
            ch
        };

        if *pos + 1 < chars.len() && chars[*pos] == '-' && chars[*pos + 1] != ']' {
            *pos += 1; // skip '-'
            let hi = if chars[*pos] == '\\' {
                *pos += 1;
                if *pos >= chars.len() {
                    return Err("unterminated escape in char range".to_string());
                }
                let esc = chars[*pos];
                *pos += 1;
                match esc {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                }
            } else {
                let c = chars[*pos];
                *pos += 1;
                c
            };
            if lo > hi {
                return Err(format!("invalid char range '{}-{}'", lo, hi));
            }
            ranges.push((lo, hi));
        } else {
            ranges.push((lo, lo));
        }
    }
    Err("unterminated character class '['".to_string())
}

// ============================================================================
// 1d. RegexConstraint (Thompson NFA Incremental Prefix Validator)
// ============================================================================

#[derive(Debug, Clone)]
enum NfaState {
    Match,
    Split(usize, usize),
    Jump(usize),
    Char(CharMatcher, usize),
}

#[derive(Debug, Clone)]
enum RegexAst {
    Empty,
    Matcher(CharMatcher),
    Seq(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    ZeroOrMore(Box<RegexAst>),
    OneOrMore(Box<RegexAst>),
    Optional(Box<RegexAst>),
}

impl RegexAst {
    fn height(&self) -> usize {
        match self {
            Self::Seq(items) | Self::Alt(items) => {
                1 + items.iter().map(Self::height).max().unwrap_or(0)
            }
            Self::ZeroOrMore(inner) | Self::OneOrMore(inner) | Self::Optional(inner) => {
                1 + inner.height()
            }
            _ => 1,
        }
    }
}

/// NFA-based incremental regular expression constraint.
///
/// Supports concatenation, alternation (`|`), grouping (`(...)`), quantifiers
/// (`*`, `+`, `?`), character classes (`[a-z0-9]`, `[^...]`), wildcard (`.`),
/// and standard escapes (`\d`, `\w`, `\s`, `\n`, `\t`, `\.`, etc.).
#[derive(Debug, Clone)]
pub struct RegexConstraint {
    states: Vec<NfaState>,
    start: usize,
    can_reach_match: Vec<bool>,
}

impl RegexConstraint {
    /// Compiles a regular expression pattern into an NFA constraint.
    pub fn new(pattern: &str) -> Result<Self, String> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut pos = 0;
        let ast = parse_regex_alt(&chars, &mut pos, 0)?;
        if pos != chars.len() {
            return Err(format!("unexpected character '{}' at {}", chars[pos], pos));
        }

        let mut states = Vec::new();
        let (start, end) = build_nfa(&ast, &mut states);
        let match_id = states.len();
        states.push(NfaState::Match);
        if let Some(st) = states.get_mut(end) {
            *st = NfaState::Jump(match_id);
        }

        // Reverse reachability BFS to identify all live states that can reach Match.
        let n = states.len();
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, st) in states.iter().enumerate() {
            match *st {
                NfaState::Match => {}
                NfaState::Jump(to) | NfaState::Char(_, to) => rev[to].push(idx),
                NfaState::Split(a, b) => {
                    rev[a].push(idx);
                    rev[b].push(idx);
                }
            }
        }
        let mut can_reach_match = vec![false; n];
        let mut queue = VecDeque::new();
        can_reach_match[match_id] = true;
        queue.push_back(match_id);
        while let Some(u) = queue.pop_front() {
            for &prev in &rev[u] {
                if !can_reach_match[prev] {
                    can_reach_match[prev] = true;
                    queue.push_back(prev);
                }
            }
        }

        Ok(Self {
            states,
            start,
            can_reach_match,
        })
    }

    fn epsilon_closure(
        &self,
        seeds: &[usize],
        visited: &mut [bool],
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        visited.fill(false);
        out.clear();
        stack.clear();
        for &s in seeds {
            if !visited[s] {
                visited[s] = true;
                stack.push(s);
            }
        }
        while let Some(s) = stack.pop() {
            match self.states[s] {
                NfaState::Jump(to) => {
                    if !visited[to] {
                        visited[to] = true;
                        stack.push(to);
                    }
                }
                NfaState::Split(a, b) => {
                    if !visited[a] {
                        visited[a] = true;
                        stack.push(a);
                    }
                    if !visited[b] {
                        visited[b] = true;
                        stack.push(b);
                    }
                }
                NfaState::Match | NfaState::Char(_, _) => {
                    out.push(s);
                }
            }
        }
    }

    fn run_states(&self, text: &str) -> Vec<usize> {
        let mut visited = vec![false; self.states.len()];
        let mut current = Vec::new();
        let mut next_seeds = Vec::new();
        let mut stack = Vec::new();
        self.epsilon_closure(&[self.start], &mut visited, &mut current, &mut stack);
        self.advance(
            text,
            &mut current,
            &mut visited,
            &mut next_seeds,
            &mut stack,
        );
        current
    }
    fn advance(
        &self,
        text: &str,
        current: &mut Vec<usize>,
        visited: &mut [bool],
        seeds: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        for ch in text.chars() {
            seeds.clear();
            for &state in current.iter() {
                if let NfaState::Char(ref matcher, to) = self.states[state] {
                    if matcher.matches(ch) {
                        seeds.push(to);
                    }
                }
            }
            if seeds.is_empty() {
                current.clear();
                break;
            }
            self.epsilon_closure(seeds, visited, current, stack);
        }
    }
}

impl LogitConstraint for RegexConstraint {
    fn mask_logits(&self, prefix: &str, tokens: &[&str], logits: &mut [f32]) {
        let initial = self.run_states(prefix);
        let mut current = Vec::with_capacity(self.states.len());
        let mut visited = vec![false; self.states.len()];
        let mut seeds = Vec::new();
        let mut stack = Vec::new();
        for (token, logit) in tokens.iter().zip(logits) {
            if !logit.is_finite() {
                continue;
            }
            current.clone_from(&initial);
            self.advance(token, &mut current, &mut visited, &mut seeds, &mut stack);
            if !current.iter().any(|&i| self.can_reach_match[i]) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
    fn non_ascii_boundaries(&self) -> Option<Vec<u32>> {
        let mut bounds = Vec::new();
        for state in &self.states {
            if let NfaState::Char(m, _) = state {
                m.boundaries(&mut bounds);
            }
        }
        Some(bounds)
    }

    fn is_prefix_valid(&self, text: &str) -> bool {
        let active = self.run_states(text);
        active.iter().any(|&s| self.can_reach_match[s])
    }

    fn is_complete(&self, text: &str) -> bool {
        let active = self.run_states(text);
        active
            .iter()
            .any(|&s| matches!(self.states[s], NfaState::Match))
    }
}

fn parse_regex_alt(chars: &[char], pos: &mut usize, depth: usize) -> Result<RegexAst, String> {
    if depth > MAX_NESTING {
        return Err("group nesting limit exceeded".into());
    }
    let mut branches = vec![parse_regex_seq(chars, pos, depth)?];
    while *pos < chars.len() && chars[*pos] == '|' {
        *pos += 1;
        branches.push(parse_regex_seq(chars, pos, depth)?);
    }
    if branches.len() == 1 {
        Ok(branches.pop().unwrap())
    } else {
        Ok(RegexAst::Alt(branches))
    }
}

fn parse_regex_seq(chars: &[char], pos: &mut usize, depth: usize) -> Result<RegexAst, String> {
    let mut items = Vec::new();
    while *pos < chars.len() {
        let ch = chars[*pos];
        if ch == ')' || ch == '|' {
            break;
        }
        let mut atom = parse_regex_atom(chars, pos, depth)?;
        let mut height = None;
        while matches!(chars.get(*pos), Some('*' | '+' | '?')) {
            let height = height.get_or_insert_with(|| atom.height());
            if *height >= MAX_NESTING {
                return Err("quantifier nesting limit exceeded".into());
            }
            *height += 1;
            match chars[*pos] {
                '*' => {
                    *pos += 1;
                    atom = RegexAst::ZeroOrMore(Box::new(atom));
                }
                '+' => {
                    *pos += 1;
                    atom = RegexAst::OneOrMore(Box::new(atom));
                }
                '?' => {
                    *pos += 1;
                    atom = RegexAst::Optional(Box::new(atom));
                }
                _ => break,
            }
        }
        items.push(atom);
    }
    match items.len() {
        0 => Ok(RegexAst::Empty),
        1 => Ok(items.pop().unwrap()),
        _ => Ok(RegexAst::Seq(items)),
    }
}

fn parse_regex_atom(chars: &[char], pos: &mut usize, depth: usize) -> Result<RegexAst, String> {
    if *pos >= chars.len() {
        return Err("unexpected end of regex".to_string());
    }
    match chars[*pos] {
        '(' => {
            *pos += 1;
            let inner = parse_regex_alt(chars, pos, depth + 1)?;
            if *pos >= chars.len() || chars[*pos] != ')' {
                return Err("unclosed '(' in regex".to_string());
            }
            *pos += 1;
            Ok(inner)
        }
        '[' => {
            let m = parse_char_class(chars, pos)?;
            Ok(RegexAst::Matcher(m))
        }
        '.' => {
            *pos += 1;
            Ok(RegexAst::Matcher(CharMatcher::Any))
        }
        '\\' => {
            *pos += 1;
            if *pos >= chars.len() {
                return Err("trailing '\\' in regex".to_string());
            }
            let esc = chars[*pos];
            *pos += 1;
            if matches!(esc, 'd' | 'w' | 's') {
                let mut ranges = Vec::new();
                push_escape_ranges(esc, &mut ranges);
                Ok(RegexAst::Matcher(CharMatcher::Class {
                    negated: false,
                    ranges,
                }))
            } else {
                let c = match esc {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                };
                Ok(RegexAst::Matcher(CharMatcher::Exact(c)))
            }
        }
        '*' | '+' | '?' => Err(format!("unexpected quantifier '{}'", chars[*pos])),
        ch => {
            *pos += 1;
            Ok(RegexAst::Matcher(CharMatcher::Exact(ch)))
        }
    }
}

/// Builds a Thompson NFA fragment `(start_state, dangling_exit_state)`.
/// The exit state is initially a placeholder `Jump(0)` to be patched by the caller.
fn build_nfa(ast: &RegexAst, states: &mut Vec<NfaState>) -> (usize, usize) {
    match ast {
        RegexAst::Empty => {
            let s = states.len();
            states.push(NfaState::Jump(0));
            (s, s)
        }
        RegexAst::Matcher(m) => {
            let exit = states.len();
            states.push(NfaState::Jump(0));
            let s = states.len();
            states.push(NfaState::Char(m.clone(), exit));
            (s, exit)
        }
        RegexAst::Seq(items) => {
            if items.is_empty() {
                return build_nfa(&RegexAst::Empty, states);
            }
            let (first_s, mut prev_e) = build_nfa(&items[0], states);
            for item in &items[1..] {
                let (s, e) = build_nfa(item, states);
                states[prev_e] = NfaState::Jump(s);
                prev_e = e;
            }
            (first_s, prev_e)
        }
        RegexAst::Alt(branches) => {
            if branches.is_empty() {
                return build_nfa(&RegexAst::Empty, states);
            }
            let exit = states.len();
            states.push(NfaState::Jump(0));
            let mut frags = Vec::with_capacity(branches.len());
            for b in branches {
                let (s, e) = build_nfa(b, states);
                states[e] = NfaState::Jump(exit);
                frags.push(s);
            }
            let mut cur = frags[0];
            for &s in &frags[1..] {
                let split = states.len();
                states.push(NfaState::Split(cur, s));
                cur = split;
            }
            (cur, exit)
        }
        RegexAst::ZeroOrMore(inner) => {
            let (s, e) = build_nfa(inner, states);
            let exit = states.len();
            states.push(NfaState::Jump(0));
            let split = states.len();
            states.push(NfaState::Split(s, exit));
            states[e] = NfaState::Jump(split);
            (split, exit)
        }
        RegexAst::OneOrMore(inner) => {
            let (s, e) = build_nfa(inner, states);
            let exit = states.len();
            states.push(NfaState::Jump(0));
            let split = states.len();
            states.push(NfaState::Split(s, exit));
            states[e] = NfaState::Jump(split);
            (s, exit)
        }
        RegexAst::Optional(inner) => {
            let (s, e) = build_nfa(inner, states);
            let exit = states.len();
            states.push(NfaState::Jump(0));
            let split = states.len();
            states.push(NfaState::Split(s, exit));
            states[e] = NfaState::Jump(exit);
            (split, exit)
        }
    }
}

// ============================================================================
// 1e. GbnfGrammar (llama.cpp-compatible subset + Earley Incremental Parser)
// ============================================================================

#[derive(Debug, Clone)]
enum GbnfExpr {
    Literal(String),
    CharClass(CharMatcher),
    NonTerm(String),
    Seq(Vec<GbnfExpr>),
    Alt(Vec<GbnfExpr>),
    ZeroOrMore(Box<GbnfExpr>),
    OneOrMore(Box<GbnfExpr>),
    Optional(Box<GbnfExpr>),
}

impl GbnfExpr {
    fn height(&self) -> usize {
        match self {
            Self::Seq(items) | Self::Alt(items) => {
                1 + items.iter().map(Self::height).max().unwrap_or(0)
            }
            Self::ZeroOrMore(inner) | Self::OneOrMore(inner) | Self::Optional(inner) => {
                1 + inner.height()
            }
            _ => 1,
        }
    }
}

#[derive(Debug, Clone)]
enum BnfSym {
    Term(CharMatcher),
    NonTerm(usize),
}

#[derive(Debug, Clone)]
struct BnfRule {
    lhs: usize,
    rhs: Vec<BnfSym>,
}

/// llama.cpp-compatible GBNF grammar constraint with incremental Earley prefix recognition.
///
/// Supports `root ::= ...`, string literals `"..."`, character classes `[a-z0-9]` / `[^...]`,
/// concatenation, alternation (`|`), quantifiers (`*`, `+`, `?`), grouping `(...)`,
/// comments (`# ...`), and recursive non-terminal references.
#[derive(Debug, Clone)]
pub struct GbnfGrammar {
    root_id: usize,
    rules: Vec<BnfRule>,
    rules_by_lhs: Vec<Vec<usize>>,
    nullable: Vec<bool>,
    root_productive: bool,
}

impl GbnfGrammar {
    /// Parses a GBNF grammar specification. Requires a `root` rule.
    pub fn parse(input: &str) -> Result<Self, String> {
        let raw_rules = parse_gbnf_source(input)?;
        if raw_rules.is_empty() {
            return Err("empty GBNF grammar".to_string());
        }

        let mut name_to_id: HashMap<String, usize> = HashMap::new();
        for (name, _) in &raw_rules {
            if !name_to_id.contains_key(name) {
                let id = name_to_id.len();
                name_to_id.insert(name.clone(), id);
            }
        }
        let root_id = *name_to_id
            .get("root")
            .ok_or_else(|| "GBNF grammar must define a 'root' rule".to_string())?;

        let mut next_nt = name_to_id.len();
        let mut bnf_rules: Vec<BnfRule> = Vec::new();

        for (name, expr) in raw_rules {
            let lhs = name_to_id[&name];
            desugar_rule_rhs(lhs, &expr, &name_to_id, &mut next_nt, &mut bnf_rules)?;
        }

        let num_nt = next_nt;
        // Compute productive non-terminals (can derive at least one terminal string).
        let mut productive = vec![false; num_nt];
        loop {
            let mut changed = false;
            for rule in &bnf_rules {
                if productive[rule.lhs] {
                    continue;
                }
                let ok = rule.rhs.iter().all(|sym| match sym {
                    BnfSym::Term(_) => true,
                    BnfSym::NonTerm(nt) => productive[*nt],
                });
                if ok {
                    productive[rule.lhs] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Keep only productive rules so every reachable Earley state can complete.
        let rules: Vec<BnfRule> = bnf_rules
            .into_iter()
            .filter(|r| {
                productive[r.lhs]
                    && r.rhs.iter().all(|sym| match sym {
                        BnfSym::Term(_) => true,
                        BnfSym::NonTerm(nt) => productive[*nt],
                    })
            })
            .collect();

        let mut rules_by_lhs: Vec<Vec<usize>> = vec![Vec::new(); num_nt];
        for (idx, r) in rules.iter().enumerate() {
            rules_by_lhs[r.lhs].push(idx);
        }

        // Compute nullable non-terminals for Aycock-Horspool Earley handling.
        let mut nullable = vec![false; num_nt];
        loop {
            let mut changed = false;
            for r in &rules {
                if nullable[r.lhs] {
                    continue;
                }
                let is_null = r.rhs.iter().all(|sym| match sym {
                    BnfSym::Term(_) => false,
                    BnfSym::NonTerm(nt) => nullable[*nt],
                });
                if is_null {
                    nullable[r.lhs] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Ok(Self {
            root_id,
            rules,
            rules_by_lhs,
            nullable,
            root_productive: productive[root_id],
        })
    }

    fn start_chart(&self) -> Vec<EarleyColumn> {
        let mut chart = vec![EarleyColumn::default()];
        if self.root_productive {
            for &rule in &self.rules_by_lhs[self.root_id] {
                chart[0].insert((rule, 0, 0));
            }
            self.close_column(&mut chart, 0);
        }
        chart
    }

    fn close_column(&self, chart: &mut [EarleyColumn], i: usize) {
        let mut j = 0;
        while j < chart[i].items.len() {
            let (r_idx, dot, origin) = chart[i].items[j];
            j += 1;
            let rule = &self.rules[r_idx];
            if dot < rule.rhs.len() {
                match &rule.rhs[dot] {
                    BnfSym::NonTerm(nt) => {
                        // Predictor
                        for &pred_r in &self.rules_by_lhs[*nt] {
                            let new_item = (pred_r, 0, i);
                            chart[i].insert(new_item);
                        }
                        // Aycock-Horspool nullable step
                        if self.nullable[*nt] {
                            let adv = (r_idx, dot + 1, origin);
                            chart[i].insert(adv);
                        }
                    }
                    BnfSym::Term(_) => {}
                }
            } else {
                // Completer
                let completed_lhs = rule.lhs;
                let origin_len = chart[origin].items.len();
                for k in 0..origin_len {
                    let (orig_r, orig_dot, orig_origin) = chart[origin].items[k];
                    let orig_rule = &self.rules[orig_r];
                    if orig_dot < orig_rule.rhs.len() {
                        if let BnfSym::NonTerm(nt) = orig_rule.rhs[orig_dot] {
                            if nt == completed_lhs {
                                let adv = (orig_r, orig_dot + 1, orig_origin);
                                chart[i].insert(adv);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Only columns beyond start are mutated. Candidate pieces can therefore
    /// share the complete prefix chart and recycle their extension columns.
    fn advance_chart(
        &self,
        chart: &mut Vec<EarleyColumn>,
        start: usize,
        piece: &str,
    ) -> Option<usize> {
        let mut pos = start;
        if chart[pos].items.is_empty() {
            return None;
        }
        for ch in piece.chars() {
            if pos + 1 == chart.len() {
                chart.push(EarleyColumn::default());
            }
            let (previous, tail) = chart.split_at_mut(pos + 1);
            let next = &mut tail[0];
            next.items.clear();
            next.seen.clear();
            for &(r, dot, origin) in &previous[pos].items {
                if let Some(BnfSym::Term(m)) = self.rules[r].rhs.get(dot) {
                    if m.matches(ch) {
                        next.insert((r, dot + 1, origin));
                    }
                }
            }
            if next.items.is_empty() {
                return None;
            }
            pos += 1;
            self.close_column(chart, pos);
        }
        Some(pos)
    }

    fn earley_parse(&self, text: &str) -> (bool, bool) {
        let mut chart = self.start_chart();
        let Some(end) = self.advance_chart(&mut chart, 0, text) else {
            return (false, false);
        };
        let complete = chart[end].items.iter().any(|&(r, dot, origin)| {
            origin == 0 && self.rules[r].lhs == self.root_id && dot == self.rules[r].rhs.len()
        });
        (true, complete)
    }
}

#[derive(Default)]
struct EarleyColumn {
    items: Vec<(usize, usize, usize)>,
    seen: HashSet<(usize, usize, usize)>,
}
impl EarleyColumn {
    fn insert(&mut self, item: (usize, usize, usize)) {
        if self.seen.insert(item) {
            self.items.push(item);
        }
    }
}

impl LogitConstraint for GbnfGrammar {
    fn mask_logits(&self, prefix: &str, tokens: &[&str], logits: &mut [f32]) {
        let mut chart = self.start_chart();
        let start = self.advance_chart(&mut chart, 0, prefix);
        for (token, l) in tokens.iter().zip(logits) {
            if l.is_finite()
                && start
                    .and_then(|i| self.advance_chart(&mut chart, i, token))
                    .is_none()
            {
                *l = f32::NEG_INFINITY;
            }
        }
    }

    fn non_ascii_boundaries(&self) -> Option<Vec<u32>> {
        let mut bounds = Vec::new();
        for rule in &self.rules {
            for sym in &rule.rhs {
                if let BnfSym::Term(m) = sym {
                    m.boundaries(&mut bounds);
                }
            }
        }
        Some(bounds)
    }

    fn is_prefix_valid(&self, text: &str) -> bool {
        self.earley_parse(text).0
    }

    fn is_complete(&self, text: &str) -> bool {
        self.earley_parse(text).1
    }
}

fn desugar_rule_rhs(
    lhs: usize,
    expr: &GbnfExpr,
    name_to_id: &HashMap<String, usize>,
    next_nt: &mut usize,
    out: &mut Vec<BnfRule>,
) -> Result<(), String> {
    match expr {
        GbnfExpr::Alt(branches) => {
            for b in branches {
                let syms = desugar_expr_to_syms(b, name_to_id, next_nt, out)?;
                out.push(BnfRule { lhs, rhs: syms });
            }
            Ok(())
        }
        other => {
            let syms = desugar_expr_to_syms(other, name_to_id, next_nt, out)?;
            out.push(BnfRule { lhs, rhs: syms });
            Ok(())
        }
    }
}

fn desugar_expr_to_syms(
    expr: &GbnfExpr,
    name_to_id: &HashMap<String, usize>,
    next_nt: &mut usize,
    out: &mut Vec<BnfRule>,
) -> Result<Vec<BnfSym>, String> {
    match expr {
        GbnfExpr::Literal(s) => Ok(s
            .chars()
            .map(|c| BnfSym::Term(CharMatcher::Exact(c)))
            .collect()),
        GbnfExpr::CharClass(m) => Ok(vec![BnfSym::Term(m.clone())]),
        GbnfExpr::NonTerm(name) => {
            let &id = name_to_id
                .get(name)
                .ok_or_else(|| format!("undefined GBNF non-terminal '{}'", name))?;
            Ok(vec![BnfSym::NonTerm(id)])
        }
        GbnfExpr::Seq(items) => {
            let mut syms = Vec::new();
            for item in items {
                syms.extend(desugar_expr_to_syms(item, name_to_id, next_nt, out)?);
            }
            Ok(syms)
        }
        GbnfExpr::Alt(branches) => {
            let nt = *next_nt;
            *next_nt += 1;
            for b in branches {
                let syms = desugar_expr_to_syms(b, name_to_id, next_nt, out)?;
                out.push(BnfRule { lhs: nt, rhs: syms });
            }
            Ok(vec![BnfSym::NonTerm(nt)])
        }
        GbnfExpr::ZeroOrMore(inner) => {
            let nt = *next_nt;
            *next_nt += 1;
            let mut inner_syms = desugar_expr_to_syms(inner, name_to_id, next_nt, out)?;
            out.push(BnfRule {
                lhs: nt,
                rhs: Vec::new(),
            });
            inner_syms.push(BnfSym::NonTerm(nt));
            out.push(BnfRule {
                lhs: nt,
                rhs: inner_syms,
            });
            Ok(vec![BnfSym::NonTerm(nt)])
        }
        GbnfExpr::OneOrMore(inner) => {
            let nt = *next_nt;
            *next_nt += 1;
            let inner_syms = desugar_expr_to_syms(inner, name_to_id, next_nt, out)?;
            out.push(BnfRule {
                lhs: nt,
                rhs: inner_syms.clone(),
            });
            let mut rec = inner_syms;
            rec.push(BnfSym::NonTerm(nt));
            out.push(BnfRule { lhs: nt, rhs: rec });
            Ok(vec![BnfSym::NonTerm(nt)])
        }
        GbnfExpr::Optional(inner) => {
            let nt = *next_nt;
            *next_nt += 1;
            let inner_syms = desugar_expr_to_syms(inner, name_to_id, next_nt, out)?;
            out.push(BnfRule {
                lhs: nt,
                rhs: Vec::new(),
            });
            out.push(BnfRule {
                lhs: nt,
                rhs: inner_syms,
            });
            Ok(vec![BnfSym::NonTerm(nt)])
        }
    }
}

fn is_gbnf_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

fn skip_gbnf_ws_and_comments(chars: &[char], pos: &mut usize, skip_newlines: bool) {
    loop {
        while *pos < chars.len() {
            let c = chars[*pos];
            if c == ' ' || c == '\t' || c == '\r' || (skip_newlines && c == '\n') {
                *pos += 1;
            } else {
                break;
            }
        }
        if *pos < chars.len() && chars[*pos] == '#' {
            while *pos < chars.len() && chars[*pos] != '\n' {
                *pos += 1;
            }
            if skip_newlines && *pos < chars.len() && chars[*pos] == '\n' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
}

fn parse_gbnf_source(input: &str) -> Result<Vec<(String, GbnfExpr)>, String> {
    let chars: Vec<char> = input.chars().collect();
    let mut pos = 0;
    let mut rules = Vec::new();
    loop {
        skip_gbnf_ws_and_comments(&chars, &mut pos, true);
        if pos >= chars.len() {
            break;
        }
        let name = parse_gbnf_ident(&chars, &mut pos)?;
        skip_gbnf_ws_and_comments(&chars, &mut pos, false);
        if pos + 2 >= chars.len()
            || chars[pos] != ':'
            || chars[pos + 1] != ':'
            || chars[pos + 2] != '='
        {
            return Err(format!("expected '::=' after rule '{}'", name));
        }
        pos += 3;
        let expr = parse_gbnf_alt(&chars, &mut pos, 0)?;
        rules.push((name, expr));
    }
    Ok(rules)
}

fn parse_gbnf_ident(chars: &[char], pos: &mut usize) -> Result<String, String> {
    let start = *pos;
    while *pos < chars.len() && is_gbnf_ident_char(chars[*pos]) {
        *pos += 1;
    }
    if *pos == start {
        return Err(format!("expected identifier at char {}", start));
    }
    Ok(chars[start..*pos].iter().collect())
}

fn looks_like_rule_header(chars: &[char], mut pos: usize) -> bool {
    let start = pos;
    while pos < chars.len() && is_gbnf_ident_char(chars[pos]) {
        pos += 1;
    }
    if pos == start {
        return false;
    }
    skip_gbnf_ws_and_comments(chars, &mut pos, false);
    pos + 2 < chars.len() && chars[pos] == ':' && chars[pos + 1] == ':' && chars[pos + 2] == '='
}

fn parse_gbnf_alt(chars: &[char], pos: &mut usize, depth: usize) -> Result<GbnfExpr, String> {
    if depth > MAX_NESTING {
        return Err("group nesting limit exceeded".into());
    }
    let mut branches = vec![parse_gbnf_seq(chars, pos, depth)?];
    loop {
        skip_gbnf_ws_and_comments(chars, pos, false);
        if *pos < chars.len() && chars[*pos] == '|' {
            *pos += 1;
            skip_gbnf_ws_and_comments(chars, pos, true);
            branches.push(parse_gbnf_seq(chars, pos, depth)?);
        } else {
            break;
        }
    }
    if branches.len() == 1 {
        Ok(branches.pop().unwrap())
    } else {
        Ok(GbnfExpr::Alt(branches))
    }
}

fn parse_gbnf_seq(chars: &[char], pos: &mut usize, depth: usize) -> Result<GbnfExpr, String> {
    let mut items = Vec::new();
    loop {
        skip_gbnf_ws_and_comments(chars, pos, false);
        if *pos >= chars.len() {
            break;
        }
        let ch = chars[*pos];
        if ch == '\n' || ch == '|' || ch == ')' {
            break;
        }
        if is_gbnf_ident_char(ch) && looks_like_rule_header(chars, *pos) {
            break;
        }
        let mut atom = parse_gbnf_atom(chars, pos, depth)?;
        let mut height = None;
        while matches!(chars.get(*pos), Some('*' | '+' | '?')) {
            let height = height.get_or_insert_with(|| atom.height());
            if *height >= MAX_NESTING {
                return Err("quantifier nesting limit exceeded".into());
            }
            *height += 1;
            match chars[*pos] {
                '*' => {
                    *pos += 1;
                    atom = GbnfExpr::ZeroOrMore(Box::new(atom));
                }
                '+' => {
                    *pos += 1;
                    atom = GbnfExpr::OneOrMore(Box::new(atom));
                }
                '?' => {
                    *pos += 1;
                    atom = GbnfExpr::Optional(Box::new(atom));
                }
                _ => break,
            }
        }
        items.push(atom);
    }
    match items.len() {
        0 => Ok(GbnfExpr::Literal(String::new())),
        1 => Ok(items.pop().unwrap()),
        _ => Ok(GbnfExpr::Seq(items)),
    }
}

fn parse_gbnf_atom(chars: &[char], pos: &mut usize, depth: usize) -> Result<GbnfExpr, String> {
    if *pos >= chars.len() {
        return Err("unexpected end of GBNF expression".to_string());
    }
    match chars[*pos] {
        '"' => {
            *pos += 1;
            let mut s = String::new();
            while *pos < chars.len() {
                let c = chars[*pos];
                *pos += 1;
                if c == '"' {
                    return Ok(GbnfExpr::Literal(s));
                }
                if c == '\\' {
                    if *pos >= chars.len() {
                        return Err("unterminated escape in GBNF string literal".to_string());
                    }
                    let esc = chars[*pos];
                    *pos += 1;
                    match esc {
                        '"' => s.push('"'),
                        '\\' => s.push('\\'),
                        'n' => s.push('\n'),
                        'r' => s.push('\r'),
                        't' => s.push('\t'),
                        other => s.push(other),
                    }
                } else {
                    s.push(c);
                }
            }
            Err("unterminated GBNF string literal".to_string())
        }
        '[' => {
            let m = parse_char_class(chars, pos)?;
            Ok(GbnfExpr::CharClass(m))
        }
        '(' => {
            *pos += 1;
            skip_gbnf_ws_and_comments(chars, pos, true);
            let inner = parse_gbnf_alt(chars, pos, depth + 1)?;
            skip_gbnf_ws_and_comments(chars, pos, true);
            if *pos >= chars.len() || chars[*pos] != ')' {
                return Err("unclosed '(' in GBNF".to_string());
            }
            *pos += 1;
            Ok(inner)
        }
        c if is_gbnf_ident_char(c) => {
            let ident = parse_gbnf_ident(chars, pos)?;
            Ok(GbnfExpr::NonTerm(ident))
        }
        other => Err(format!("unexpected character '{}' in GBNF", other)),
    }
}

// ============================================================================
// 2. Streaming Parsers (Reasoning & Tool Calling)
// ============================================================================

/// Incremental delta emitted by `ReasoningParser`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StreamDelta {
    pub reasoning_content: String,
    pub content: String,
}

fn longest_tag_prefix_suffix(buf: &str, tag: &str) -> usize {
    let max_len = buf.len().min(tag.len().saturating_sub(1));
    if max_len == 0 {
        return 0;
    }
    for len in (1..=max_len).rev() {
        if buf.as_bytes().ends_with(&tag.as_bytes()[..len]) {
            return len;
        }
    }
    0
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Channel {
    Content,
    Reasoning,
    Tool,
}

#[derive(Debug)]
pub enum ParsedEvent<'a> {
    Content(&'a str),
    Reasoning(&'a str),
    ToolCall(ParsedToolCall),
}

/// Stateful delimiter scanner. An open block owns its payload, even if it
/// contains the other channel's opening tag.
#[derive(Clone, Debug)]
pub(crate) struct TaggedStream {
    reasoning: Option<(String, String)>,
    tool: Option<(String, String)>,
    channel: Channel,
    pending: String,
    payload: String,
    quoted: bool,
    escaped: bool,
    next_id: usize,
}

impl TaggedStream {
    pub(crate) fn new(reasoning: Option<(String, String)>, tool: Option<(String, String)>) -> Self {
        let valid = |tags: &(String, String)| !tags.0.is_empty() && !tags.1.is_empty();
        Self {
            reasoning: reasoning.filter(valid),
            tool: tool.filter(valid),
            channel: Channel::Content,
            pending: String::new(),
            payload: String::new(),
            quoted: false,
            escaped: false,
            next_id: 0,
        }
    }

    pub(crate) fn push(
        &mut self,
        chunk: &str,
        mut emit: impl FnMut(ParsedEvent<'_>) -> bool,
    ) -> bool {
        self.pending.push_str(chunk);
        let mut pos = 0;
        while pos < self.pending.len() {
            let text = &self.pending[pos..];
            // Scan each committed payload character once. Leave only a possible
            // delimiter prefix in pending so its interpretation can wait for more input.
            if self.channel == Channel::Tool {
                let close = &self.tool.as_ref().unwrap().1;
                let mut end = text.len();
                for (i, ch) in text.char_indices() {
                    if self.quoted {
                        if self.escaped {
                            self.escaped = false;
                        } else if ch == '\\' {
                            self.escaped = true;
                        } else if ch == '"' {
                            self.quoted = false;
                        }
                    } else if text[i..].starts_with(close) || close.starts_with(&text[i..]) {
                        end = i;
                        break;
                    } else if ch == '"' {
                        self.quoted = true;
                    }
                }
                self.payload.push_str(&text[..end]);
                pos += end;
                if !text[end..].starts_with(close) {
                    break;
                }
                pos += close.len();
                let (open, close) = self.tool.as_ref().unwrap();
                if let Some(call) = decode_tool_payload(&self.payload, &mut self.next_id) {
                    if !emit(ParsedEvent::ToolCall(call)) {
                        return false;
                    }
                } else if !emit(ParsedEvent::Content(open))
                    || !emit(ParsedEvent::Content(&self.payload))
                    || !emit(ParsedEvent::Content(close))
                {
                    return false;
                }
                self.payload.clear();
                self.channel = Channel::Content;
                continue;
            }
            let tags = match self.channel {
                Channel::Content => [
                    self.reasoning
                        .as_ref()
                        .map(|t| (t.0.as_str(), Channel::Reasoning)),
                    self.tool.as_ref().map(|t| (t.0.as_str(), Channel::Tool)),
                ],
                Channel::Reasoning => [
                    self.reasoning
                        .as_ref()
                        .map(|t| (t.1.as_str(), Channel::Content)),
                    None,
                ],
                Channel::Tool => unreachable!(),
            };
            let hit = match tags {
                [Some((a, first)), Some((b, second))] => {
                    // The combined scanner uses standard tags, both starting with '<'.
                    text.match_indices('<').find_map(|(at, _)| {
                        let tail = &text[at..];
                        if tail.starts_with(a) {
                            Some((at, a, first))
                        } else if tail.starts_with(b) {
                            Some((at, b, second))
                        } else {
                            None
                        }
                    })
                }
                _ => tags
                    .iter()
                    .flatten()
                    .find_map(|&(tag, to)| text.find(tag).map(|at| (at, tag, to))),
            };
            let end = hit.map_or_else(
                || {
                    text.len()
                        - tags
                            .iter()
                            .flatten()
                            .map(|(tag, _)| longest_tag_prefix_suffix(text, tag))
                            .max()
                            .unwrap_or(0)
                },
                |x| x.0,
            );
            if end != 0 {
                let part = &text[..end];
                match self.channel {
                    Channel::Content if !emit(ParsedEvent::Content(part)) => return false,
                    Channel::Reasoning if !emit(ParsedEvent::Reasoning(part)) => return false,
                    _ => {}
                }
            }
            pos += end;
            let Some((_, tag, to)) = hit else { break };
            pos += tag.len();
            self.channel = to;
            if to == Channel::Tool {
                self.quoted = false;
                self.escaped = false;
            }
        }
        self.pending.drain(..pos);
        true
    }

    pub(crate) fn finish(&mut self, mut emit: impl FnMut(ParsedEvent<'_>) -> bool) -> bool {
        if self.channel == Channel::Tool {
            self.channel = Channel::Content;
            if !emit(ParsedEvent::Content(&self.tool.as_ref().unwrap().0))
                || !emit(ParsedEvent::Content(&self.payload))
            {
                return false;
            }
            self.payload.clear();
        }
        let ok = self.pending.is_empty()
            || emit(if self.channel == Channel::Reasoning {
                ParsedEvent::Reasoning(&self.pending)
            } else {
                ParsedEvent::Content(&self.pending)
            });
        self.pending.clear();
        ok
    }
}

/// Separates reasoning and plain content across arbitrary chunk boundaries.
#[derive(Debug, Clone)]
pub struct ReasoningParser(TaggedStream);

impl Default for ReasoningParser {
    fn default() -> Self {
        Self::new()
    }
}
impl ReasoningParser {
    pub fn new() -> Self {
        Self::with_tags("<think>", "</think>")
    }
    pub fn with_tags(open_tag: impl Into<String>, close_tag: impl Into<String>) -> Self {
        Self(TaggedStream::new(
            Some((open_tag.into(), close_tag.into())),
            None,
        ))
    }
    pub fn is_in_reasoning(&self) -> bool {
        self.0.channel == Channel::Reasoning
    }
    pub fn push(&mut self, chunk: &str) -> StreamDelta {
        let mut delta = StreamDelta::default();
        self.0.push(chunk, |ev| delta.append(ev));
        delta
    }
    pub fn finish(&mut self) -> StreamDelta {
        let mut delta = StreamDelta::default();
        self.0.finish(|ev| delta.append(ev));
        delta
    }
}
impl StreamDelta {
    fn append(&mut self, ev: ParsedEvent<'_>) -> bool {
        match ev {
            ParsedEvent::Content(s) => self.content.push_str(s),
            ParsedEvent::Reasoning(s) => self.reasoning_content.push_str(s),
            ParsedEvent::ToolCall(_) => unreachable!(),
        }
        true
    }
}

/// Structured tool call extracted from `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Incremental delta emitted by `ToolCallParser`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolCallStreamDelta {
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Streaming and batch parser for `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`.
#[derive(Debug, Clone)]
pub struct ToolCallParser(TaggedStream);

impl Default for ToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}
impl ToolCallParser {
    pub fn new() -> Self {
        Self::with_tags("<tool_call>", "</tool_call>")
    }
    pub fn with_tags(open_tag: impl Into<String>, close_tag: impl Into<String>) -> Self {
        Self(TaggedStream::new(
            None,
            Some((open_tag.into(), close_tag.into())),
        ))
    }
    pub fn parse_all(text: &str) -> ToolCallStreamDelta {
        let mut parser = Self::new();
        let mut delta = parser.push(text);
        parser.0.finish(|ev| delta.append(ev));
        delta
    }
    pub fn push(&mut self, chunk: &str) -> ToolCallStreamDelta {
        let mut delta = ToolCallStreamDelta::default();
        self.0.push(chunk, |ev| delta.append(ev));
        delta
    }
    pub fn finish(&mut self) -> ToolCallStreamDelta {
        let mut delta = ToolCallStreamDelta::default();
        self.0.finish(|ev| delta.append(ev));
        delta
    }
}
impl ToolCallStreamDelta {
    fn append(&mut self, ev: ParsedEvent<'_>) -> bool {
        match ev {
            ParsedEvent::Content(s) => self.content.push_str(s),
            ParsedEvent::ToolCall(call) => self.tool_calls.push(call),
            ParsedEvent::Reasoning(_) => unreachable!(),
        }
        true
    }
}
fn decode_tool_payload(payload: &str, next_id: &mut usize) -> Option<ParsedToolCall> {
    let val = parse_json(payload.trim()).ok()?;
    let map = match val {
        JsonValue::Object(m) => m,
        _ => return None,
    };
    let name = match map.get("name") {
        Some(JsonValue::String(s)) => s.clone(),
        _ => return None,
    };
    let id = match map.get("id") {
        Some(JsonValue::String(s)) if !s.is_empty() => s.clone(),
        _ => {
            let id = format!("call_{}", *next_id);
            *next_id += 1;
            id
        }
    };
    let arguments_json = match map.get("arguments") {
        Some(JsonValue::String(s)) => s.clone(),
        Some(other) => other.to_json_string(),
        None => "{}".to_string(),
    };
    Some(ParsedToolCall {
        id,
        name,
        arguments_json,
    })
}

// ============================================================================
// 3. Advanced Samplers & Beam Search
// ============================================================================

/// Selected token along with its log-probability and optional top-K logprobs.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub token_id: usize,
    pub logprob: f32,
    pub top_logprobs: Vec<(usize, f32)>,
}

/// Configuration for the advanced sampling pipeline.
#[derive(Debug, Clone)]
pub struct AdvancedSamplerConfig {
    /// Sampling temperature (`<= 0.0` performs greedy selection).
    pub temperature: f32,
    /// Per-token additive logit bias (`token_id -> bias`).
    pub logit_bias: HashMap<usize, f32>,
    /// DRY (Don't Repeat Yourself) penalty multiplier (`0.0` disables DRY).
    pub dry_multiplier: f32,
    /// DRY exponential base (typically `1.75`).
    pub dry_base: f32,
    /// Minimum matching N-gram length before DRY penalty applies (typically `2`).
    pub dry_allowed_length: usize,
    /// Maximum lookback window in token history for DRY penalty.
    pub dry_penalty_last_n: usize,
    /// Optional token IDs that break N-gram matching for DRY.
    pub dry_sequence_breakers: Vec<usize>,
    /// Min-P threshold (`p >= min_p * p_max`; `<= 0.0` disables).
    pub min_p: f32,
    /// Typical-P cumulative probability mass (`>= 1.0` or `<= 0.0` disables).
    pub typical_p: f32,
    /// XTC probability threshold (`p >= xtc_threshold` candidates may be excluded).
    pub xtc_threshold: f32,
    /// XTC activation probability in `[0.0, 1.0]` (`<= 0.0` disables).
    pub xtc_probability: f32,
    /// Enables Mirostat v2 adaptive surprise sampling.
    pub mirostat_v2: bool,
    /// Mirostat v2 target surprise (`tau`).
    pub mirostat_tau: f32,
    /// Mirostat v2 learning rate (`eta`).
    pub mirostat_eta: f32,
    /// Number of top logprobs to return in `TokenLogprob::top_logprobs`.
    pub top_logprobs: usize,
    /// PRNG seed.
    pub seed: u64,
}

impl Default for AdvancedSamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            logit_bias: HashMap::new(),
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 256,
            dry_sequence_breakers: Vec::new(),
            min_p: 0.0,
            typical_p: 1.0,
            xtc_threshold: 0.1,
            xtc_probability: 0.0,
            mirostat_v2: false,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            top_logprobs: 0,
            seed: 42,
        }
    }
}

/// Mutable state maintained across decoding steps (PRNG, Mirostat `mu`, token history).
#[derive(Debug, Clone)]
pub struct AdvancedSamplerState {
    pub mirostat_mu: f32,
    pub history: Vec<usize>,
    rng_state: u64,
}

impl AdvancedSamplerState {
    pub fn new(config: &AdvancedSamplerConfig) -> Self {
        Self {
            mirostat_mu: 2.0 * config.mirostat_tau,
            history: Vec::new(),
            rng_state: config.seed,
        }
    }

    /// Draws a uniform `[0.0, 1.0)` variate using SplitMix64.
    pub fn next_f64(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 11) as f64) * 2f64.powi(-53)
    }

    /// Records a token into the generation history (used by DRY penalty).
    pub fn record_token(&mut self, token_id: usize) {
        self.history.push(token_id);
    }

    /// Applies additive logit bias in place (preserving `-inf` masked tokens).
    pub fn apply_logit_bias(logits: &mut [f32], bias: &HashMap<usize, f32>) {
        for (&token_id, &delta) in bias {
            if let Some(slot) = logits.get_mut(token_id) {
                if slot.is_finite() {
                    *slot += delta;
                }
            }
        }
    }

    /// Applies DRY (Don't Repeat Yourself) exponential N-gram continuation penalty.
    pub fn apply_dry_penalty(
        logits: &mut [f32],
        history: &[usize],
        multiplier: f32,
        base: f32,
        allowed_length: usize,
        last_n: usize,
        sequence_breakers: &[usize],
    ) {
        if multiplier <= 0.0 || history.len() < allowed_length.max(1) || last_n == 0 {
            return;
        }
        let start = history.len().saturating_sub(last_n);
        let window = &history[start..];
        if window.len() < 2 {
            return;
        }
        let last_tok = *window.last().unwrap();
        if sequence_breakers.contains(&last_tok) {
            return;
        }

        let mut max_match_for_next: HashMap<usize, usize> = HashMap::new();
        let end_idx = window.len() - 1;
        for i in 0..end_idx {
            if window[i] != last_tok {
                continue;
            }
            let next_tok = window[i + 1];
            if sequence_breakers.contains(&next_tok) {
                continue;
            }
            let mut match_len = 1usize;
            while i >= match_len
                && end_idx >= match_len
                && window[i - match_len] == window[end_idx - match_len]
                && !sequence_breakers.contains(&window[i - match_len])
            {
                match_len += 1;
            }
            if match_len >= allowed_length {
                let entry = max_match_for_next.entry(next_tok).or_insert(0);
                if match_len > *entry {
                    *entry = match_len;
                }
            }
        }

        for (tok, match_len) in max_match_for_next {
            if let Some(slot) = logits.get_mut(tok) {
                if slot.is_finite() {
                    let exp = (match_len - allowed_length) as i32;
                    let penalty = multiplier * base.powi(exp);
                    *slot -= penalty;
                }
            }
        }
    }

    /// Computes normalized probabilities and log-probabilities from finite logits.
    pub fn softmax_logprobs(logits: &[f32], temperature: f32) -> Vec<(usize, f64, f64)> {
        let temp = if temperature > 0.0 {
            f64::from(temperature)
        } else {
            1.0
        };
        let mut max_scaled = f64::NEG_INFINITY;
        for &l in logits {
            if l.is_finite() {
                let s = f64::from(l) / temp;
                if s > max_scaled {
                    max_scaled = s;
                }
            }
        }
        if !max_scaled.is_finite() {
            return Vec::new();
        }
        let mut exps: Vec<(usize, f64)> = Vec::new();
        let mut sum = 0.0f64;
        for (id, &l) in logits.iter().enumerate() {
            if l.is_finite() {
                let w = ((f64::from(l) / temp) - max_scaled).exp();
                sum += w;
                exps.push((id, w));
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Vec::new();
        }
        let log_sum = sum.ln();
        exps.into_iter()
            .map(|(id, w)| {
                let p = w / sum;
                let lp = ((f64::from(logits[id]) / temp) - max_scaled) - log_sum;
                (id, p, lp)
            })
            .collect()
    }

    /// Min-P filter: retains candidates with `p >= min_p * p_max` (always keeping >= 1).
    pub fn filter_min_p(candidates: &mut Vec<(usize, f64)>, min_p: f32) {
        if min_p <= 0.0 || candidates.len() <= 1 {
            return;
        }
        let p_max = candidates.iter().map(|&(_, p)| p).fold(0.0f64, f64::max);
        let threshold = f64::from(min_p) * p_max;
        let best = *candidates
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap();
        candidates.retain(|&(_, p)| p >= threshold);
        if candidates.is_empty() {
            candidates.push(best);
        }
    }

    /// Typical-P filter: retains candidates closest to local entropy until cumulative
    /// probability reaches `typical_p` (always keeping >= 1).
    pub fn filter_typical_p(candidates: &mut Vec<(usize, f64)>, typical_p: f32) {
        if typical_p <= 0.0 || typical_p >= 1.0 || candidates.len() <= 1 {
            return;
        }
        let total: f64 = candidates.iter().map(|&(_, p)| p).sum();
        if total <= 0.0 {
            return;
        }
        let entropy: f64 = candidates
            .iter()
            .map(|&(_, p)| {
                let pn = p / total;
                if pn > 0.0 {
                    -pn * pn.ln()
                } else {
                    0.0
                }
            })
            .sum();

        let mut scored: Vec<(usize, f64, f64)> = candidates
            .iter()
            .map(|&(id, p)| {
                let pn = p / total;
                let surprisal = if pn > 0.0 { -pn.ln() } else { f64::INFINITY };
                let dev = (surprisal - entropy).abs();
                (id, pn, dev)
            })
            .collect();
        scored.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        let target = f64::from(typical_p);
        let mut cum = 0.0f64;
        let mut keep = Vec::new();
        for (id, pn, _) in scored {
            keep.push((id, pn));
            cum += pn;
            if cum >= target {
                break;
            }
        }
        *candidates = keep;
    }

    /// XTC (Exclude Top Choices): with probability `xtc_probability`, excludes top
    /// candidates except the least probable eligible choice and the below-threshold tail.
    pub fn apply_xtc(
        candidates: &mut Vec<(usize, f64)>,
        xtc_threshold: f32,
        xtc_probability: f32,
        u: f64,
    ) {
        if xtc_probability <= 0.0 || candidates.len() <= 1 {
            return;
        }
        if u >= f64::from(xtc_probability) {
            return;
        }
        let total: f64 = candidates.iter().map(|&(_, p)| p).sum();
        if total <= 0.0 {
            return;
        }
        let eligible = |p: f64| p > 0.0 && (p / total) as f32 >= xtc_threshold;
        if let Some(&(keep, _)) = candidates
            .iter()
            .filter(|x| eligible(x.1))
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        {
            candidates.retain(|&(id, p)| id == keep || !eligible(p));
        }
    }

    /// Runs the complete sampling pipeline and records the selected token into history.
    pub fn sample(
        &mut self,
        raw_logits: &[f32],
        config: &AdvancedSamplerConfig,
    ) -> Result<TokenLogprob, &'static str> {
        self.sample_truncated(raw_logits, config, None)
    }

    pub(crate) fn sample_truncated(
        &mut self,
        raw_logits: &[f32],
        config: &AdvancedSamplerConfig,
        base: Option<&mut crate::sampling::Sampler>,
    ) -> Result<TokenLogprob, &'static str> {
        if raw_logits.is_empty() {
            return Err("empty logits");
        }
        let (top_k, top_p) = base.as_ref().map_or((0, 1.0), |s| (s.top_k, s.top_p));
        let mut logits = Cow::Borrowed(raw_logits);

        // 1. Logit Bias
        if !config.logit_bias.is_empty() {
            Self::apply_logit_bias(logits.to_mut(), &config.logit_bias);
        }

        // 2. DRY Penalty
        if config.dry_multiplier > 0.0 {
            Self::apply_dry_penalty(
                logits.to_mut(),
                &self.history,
                config.dry_multiplier,
                config.dry_base,
                config.dry_allowed_length,
                config.dry_penalty_last_n,
                &config.dry_sequence_breakers,
            );
        }

        // 3. Softmax & Logprobs
        let dist = Self::softmax_logprobs(&logits, config.temperature);
        if dist.is_empty() {
            return Err("no finite logits after constraints/penalties");
        }

        let top_logprobs = if config.top_logprobs > 0 {
            let mut sorted: Vec<(usize, f32)> =
                dist.iter().map(|&(id, _, lp)| (id, lp as f32)).collect();
            let rank = |a: &(usize, f32), b: &(usize, f32)| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            };
            if config.top_logprobs < sorted.len() {
                sorted.select_nth_unstable_by(config.top_logprobs, rank);
                sorted.truncate(config.top_logprobs);
            }
            sorted.sort_unstable_by(rank);
            sorted
        } else {
            Vec::new()
        };

        // Greedy path when temperature <= 0
        if config.temperature <= 0.0 {
            let (best_id, _, lp) = dist
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap();
            self.record_token(best_id);
            return Ok(TokenLogprob {
                token_id: best_id,
                logprob: lp as f32,
                top_logprobs,
            });
        }

        // Metadata and deterministic penalties must not change the base
        // sampler's seeded draws when no additional distribution filter runs.
        if !config.mirostat_v2
            && config.min_p <= 0.0
            && (config.typical_p <= 0.0 || config.typical_p >= 1.0)
            && config.xtc_probability <= 0.0
        {
            if let Some(base) = base {
                let token_id = base.sample(&logits)?;
                let idx = dist
                    .binary_search_by_key(&token_id, |v| v.0)
                    .map_err(|_| "selected nonfinite logit")?;
                self.record_token(token_id);
                return Ok(TokenLogprob {
                    token_id,
                    logprob: dist[idx].2 as f32,
                    top_logprobs,
                });
            }
        }

        let mut candidates: Vec<(usize, f64)> = dist
            .iter()
            .filter(|x| x.1 > 0.0)
            .map(|&(id, p, _)| (id, p))
            .collect();

        // 4. Mirostat v2 path (overrides standard truncation filters)
        let selected_id = if config.mirostat_v2 {
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mu = f64::from(self.mirostat_mu);
            let mut truncated: Vec<(usize, f64)> = candidates
                .iter()
                .copied()
                .filter(|&(_, p)| p > 0.0 && (-p.log2()) <= mu)
                .collect();
            if truncated.is_empty() {
                truncated.push(candidates[0]);
            }
            let chosen = self.sample_categorical(&truncated)?;
            let retained_mass: f64 = truncated.iter().map(|x| x.1).sum();
            let chosen_weight = truncated.iter().find(|x| x.0 == chosen).unwrap().1;
            let observed_surprise = -(chosen_weight / retained_mass).log2() as f32;
            let error = observed_surprise - config.mirostat_tau;
            self.mirostat_mu -= config.mirostat_eta * error;
            chosen
        } else {
            if top_k != 0 || top_p < 1.0 {
                candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                if top_k != 0 {
                    candidates.truncate(top_k);
                }
                let target = candidates.iter().map(|x| x.1).sum::<f64>() * top_p;
                let mut mass = 0.0;
                if let Some(last) = candidates.iter().position(|x| {
                    mass += x.1;
                    mass >= target
                }) {
                    candidates.truncate(last + 1);
                }
                let kept: f64 = candidates.iter().map(|x| x.1).sum();
                for x in &mut candidates {
                    x.1 /= kept;
                }
            }
            // 4a. Min-P
            Self::filter_min_p(&mut candidates, config.min_p);
            // 4b. Typical-P
            Self::filter_typical_p(&mut candidates, config.typical_p);
            // 4c. XTC
            let u_xtc = self.next_f64();
            Self::apply_xtc(
                &mut candidates,
                config.xtc_threshold,
                config.xtc_probability,
                u_xtc,
            );
            // 4d. Categorical sample
            self.sample_categorical(&candidates)?
        };

        self.record_token(selected_id);
        Ok(TokenLogprob {
            token_id: selected_id,
            logprob: dist[dist.binary_search_by_key(&selected_id, |x| x.0).unwrap()].2 as f32,
            top_logprobs,
        })
    }

    fn sample_categorical(&mut self, candidates: &[(usize, f64)]) -> Result<usize, &'static str> {
        let mut positive = candidates.iter().copied().filter(|x| x.1 > 0.0);
        let (last, _) = positive
            .next_back()
            .ok_or("no positive candidate weights")?;
        if candidates.len() == 1 {
            return Ok(last);
        }
        let total: f64 = candidates.iter().map(|x| x.1).sum();
        let target = self.next_f64() * total;
        let mut cumulative = 0.0;
        for (id, weight) in positive {
            cumulative += weight;
            if target < cumulative {
                return Ok(id);
            }
        }
        Ok(last)
    }
}

// ============================================================================
// 3b. Beam Search Decoder
// ============================================================================

/// A single beam hypothesis tracked by `BeamSearchDecoder`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamHypothesis {
    pub tokens: Vec<usize>,
    pub logprob_sum: f64,
    pub finished: bool,
}

impl BeamHypothesis {
    /// Length-penalized score: `logprob_sum / (len^length_penalty)`.
    pub fn score(&self, length_penalty: f64) -> f64 {
        let len = self.tokens.len().max(1) as f64;
        self.logprob_sum / len.powf(length_penalty)
    }
}

/// Beam Search decoder with configurable `beam_width`, `length_penalty`, and EOS management.
#[derive(Debug, Clone)]
pub struct BeamSearchDecoder {
    beam_width: usize,
    length_penalty: f64,
    eos_token_id: usize,
    active_beams: Vec<BeamHypothesis>,
    finished_beams: Vec<BeamHypothesis>,
}

impl BeamSearchDecoder {
    pub fn new(beam_width: usize, length_penalty: f64, eos_token_id: usize) -> Self {
        let width = beam_width.max(1);
        Self {
            beam_width: width,
            length_penalty,
            eos_token_id,
            active_beams: vec![BeamHypothesis {
                tokens: Vec::new(),
                logprob_sum: 0.0,
                finished: false,
            }],
            finished_beams: Vec::new(),
        }
    }

    pub fn active_beams(&self) -> &[BeamHypothesis] {
        &self.active_beams
    }

    pub fn finished_beams(&self) -> &[BeamHypothesis] {
        &self.finished_beams
    }

    pub fn is_done(&self) -> bool {
        self.active_beams.is_empty()
    }

    /// Advances all active beams by one decoding step using one logit slice per active beam.
    pub fn step(&mut self, beam_logits: &[&[f32]]) -> Result<(), &'static str> {
        if self.active_beams.is_empty() {
            return Ok(());
        }
        if beam_logits.len() != self.active_beams.len() {
            return Err("beam_logits length must match active_beams length");
        }

        let mut candidates: Vec<BeamHypothesis> = Vec::new();
        for (beam, &logits) in self.active_beams.iter().zip(beam_logits.iter()) {
            let log_probs = log_softmax(logits);
            for (tok_id, lp) in log_probs {
                let mut tokens = beam.tokens.clone();
                tokens.push(tok_id);
                candidates.push(BeamHypothesis {
                    tokens,
                    logprob_sum: beam.logprob_sum + lp,
                    finished: tok_id == self.eos_token_id,
                });
            }
        }

        let lp = self.length_penalty;
        candidates.sort_by(|a, b| {
            b.score(lp)
                .total_cmp(&a.score(lp))
                .then_with(|| a.tokens.cmp(&b.tokens))
        });

        let mut next_active = Vec::with_capacity(self.beam_width);
        let top_limit = self.beam_width.saturating_mul(2);
        for cand in candidates.into_iter().take(top_limit) {
            if cand.finished {
                self.finished_beams.push(cand);
            } else {
                next_active.push(cand);
                if next_active.len() >= self.beam_width {
                    break;
                }
            }
        }

        self.finished_beams.sort_by(|a, b| {
            b.score(lp)
                .total_cmp(&a.score(lp))
                .then_with(|| a.tokens.cmp(&b.tokens))
        });
        self.finished_beams.truncate(self.beam_width);
        self.active_beams = next_active;
        Ok(())
    }

    /// Returns the best hypotheses ranked by length-penalized score.
    /// Prefers finished beams if any exist; otherwise falls back to active beams.
    pub fn best_hypotheses(&self) -> Vec<BeamHypothesis> {
        let lp = self.length_penalty;
        let mut all = if !self.finished_beams.is_empty() {
            self.finished_beams.clone()
        } else {
            self.active_beams.clone()
        };
        all.sort_by(|a, b| {
            b.score(lp)
                .total_cmp(&a.score(lp))
                .then_with(|| a.tokens.cmp(&b.tokens))
        });
        all
    }
}

fn log_softmax(logits: &[f32]) -> Vec<(usize, f64)> {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() {
            let v = f64::from(x);
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !max_v.is_finite() {
        return Vec::new();
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        if x.is_finite() {
            sum_exp += (f64::from(x) - max_v).exp();
        }
    }
    let log_z = max_v + sum_exp.ln();
    logits
        .iter()
        .enumerate()
        .filter(|(_, &x)| x.is_finite())
        .map(|(i, &x)| (i, f64::from(x) - log_z))
        .collect()
}
