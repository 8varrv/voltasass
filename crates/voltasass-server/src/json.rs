//! Minimal JSON DOM for requests. Keep number spellings so integer parameters
//! never pass through a lossy floating-point conversion.
use std::{collections::BTreeMap, fmt::Write};

#[derive(Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}
impl Json {
    pub fn object(&self) -> Result<&BTreeMap<String, Json>, &'static str> {
        match self {
            Self::Object(o) => Ok(o),
            _ => Err("expected object"),
        }
    }
    pub fn array(&self) -> Result<&[Json], &'static str> {
        match self {
            Self::Array(a) => Ok(a),
            _ => Err("expected array"),
        }
    }
    pub fn text(&self) -> Result<&str, &'static str> {
        match self {
            Self::String(s) => Ok(s),
            _ => Err("expected string"),
        }
    }
    pub fn number(&self) -> Result<&str, &'static str> {
        match self {
            Self::Number(s) => Ok(s),
            _ => Err("expected number"),
        }
    }
    pub fn bool(&self) -> Result<bool, &'static str> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err("expected boolean"),
        }
    }
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }
    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => out.push_str(n),
            Self::String(s) => quote_into(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    quote_into(out, k);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote_into(&mut out, s);
    out
}

pub fn quote_into(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
}
type R<T> = Result<T, &'static str>;
struct Parser<'a>(&'a str);
impl Parser<'_> {
    fn byte(&self) -> Option<u8> {
        self.0.as_bytes().first().copied()
    }
    fn eat(&mut self, p: &str) -> bool {
        if let Some(s) = self.0.strip_prefix(p) {
            self.0 = s;
            true
        } else {
            false
        }
    }
    fn ws(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t', '\r', '\n']);
    }
    fn hex(&mut self) -> R<u32> {
        let s = self
            .0
            .get(..4)
            .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("bad Unicode escape")?;
        self.0 = &self.0[4..];
        Ok(u32::from_str_radix(s, 16).unwrap())
    }
    fn string(&mut self) -> R<String> {
        self.ws();
        if !self.eat("\"") {
            return Err("expected quoted string");
        }
        let mut out = String::new();
        loop {
            let c = self.0.chars().next().ok_or("unterminated string")?;
            self.0 = &self.0[c.len_utf8()..];
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let e = self.byte().filter(u8::is_ascii).ok_or("invalid escape")?;
                    self.0 = &self.0[1..];
                    out.push(match e {
                        b'"' | b'/' | b'\\' => char::from(e),
                        b'b' => '\x08',
                        b'f' => '\x0c',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut n = self.hex()?;
                            if (0xd800..=0xdbff).contains(&n) {
                                if !self.eat("\\u") {
                                    return Err("missing low surrogate");
                                }
                                let lo = self.hex()?;
                                if !(0xdc00..=0xdfff).contains(&lo) {
                                    return Err("bad low surrogate");
                                }
                                n = 0x10000 + ((n - 0xd800) << 10) + (lo - 0xdc00);
                            }
                            char::from_u32(n).ok_or("bad codepoint")?
                        }
                        _ => return Err("invalid escape"),
                    });
                }
                c if c < ' ' => return Err("unescaped control character"),
                _ => out.push(c),
            }
        }
    }
    fn digits(&mut self) -> R<()> {
        let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 {
            return Err("expected digit");
        }
        self.0 = &self.0[n..];
        Ok(())
    }
    fn value(&mut self, depth: usize) -> R<Json> {
        if depth > 64 {
            return Err("JSON nesting too deep");
        }
        self.ws();
        Ok(match self.byte() {
            Some(b'{') => {
                self.eat("{");
                self.ws();
                let mut map = BTreeMap::new();
                if !self.eat("}") {
                    loop {
                        let k = self.string()?;
                        self.ws();
                        if !self.eat(":") {
                            return Err("expected colon");
                        }
                        if map.insert(k, self.value(depth + 1)?).is_some() {
                            return Err("duplicate object key");
                        }
                        self.ws();
                        if self.eat("}") {
                            break;
                        }
                        if !self.eat(",") {
                            return Err("expected comma");
                        }
                    }
                }
                Json::Object(map)
            }
            Some(b'[') => {
                self.eat("[");
                self.ws();
                let mut a = Vec::new();
                if !self.eat("]") {
                    loop {
                        a.push(self.value(depth + 1)?);
                        self.ws();
                        if self.eat("]") {
                            break;
                        }
                        if !self.eat(",") {
                            return Err("expected comma");
                        }
                    }
                }
                Json::Array(a)
            }
            Some(b'"') => Json::String(self.string()?),
            Some(b'0'..=b'9' | b'-') => {
                let start = self.0;
                self.eat("-");
                if !self.eat("0") {
                    self.digits()?
                }
                if self.eat(".") {
                    self.digits()?
                }
                if self.eat("e") || self.eat("E") {
                    if !self.eat("+") {
                        self.eat("-");
                    }
                    self.digits()?
                }
                Json::Number(start[..start.len() - self.0.len()].to_owned())
            }
            _ if self.eat("true") => Json::Bool(true),
            _ if self.eat("false") => Json::Bool(false),
            _ if self.eat("null") => Json::Null,
            _ => return Err("expected JSON value"),
        })
    }
}
pub fn parse(s: &str) -> R<Json> {
    let mut p = Parser(s);
    let v = p.value(0)?;
    p.ws();
    if !p.0.is_empty() {
        return Err("trailing JSON input");
    }
    Ok(v)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_and_escaping() {
        let text = "🎵\x00\r\n\t\"\\\x08";
        assert_eq!(parse(&quote(text)).unwrap().text().unwrap(), text);
        assert_eq!(parse(r#""\ud83c\udfb5""#).unwrap().text().unwrap(), "🎵");
    }
    #[test]
    fn rejects_malformed() {
        for s in [
            "true false",
            "[1,]",
            "1.e2",
            "01",
            r#""\ud800""#,
            r#"{"a":2,"a":1}"#,
            &"[".repeat(70),
        ] {
            assert!(parse(s).is_err(), "{s}");
        }
    }
}
