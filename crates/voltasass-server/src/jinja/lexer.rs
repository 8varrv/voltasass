use super::JinjaError;

// 1. Template Block Tokenizer (with `{{-`, `-}}`, `{%-`, `-%}`, `{#-`, `-#}`)
// ============================================================================

#[derive(Debug, Clone)]
pub(super) enum Block {
    Text(String),
    Expr(String),
    Stmt(String),
}

pub(super) fn tokenize_template(src: &str) -> Result<Vec<Block>, JinjaError> {
    let mut blocks: Vec<Block> = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut trim_next_leading = false;

    while i < bytes.len() {
        // Find next `{{`, `{%`, or `{#`
        let mut next_tag = None;
        let mut j = i;
        while j + 1 < bytes.len() {
            if bytes[j] == b'{' && matches!(bytes[j + 1], b'{' | b'%' | b'#') {
                next_tag = Some((j, bytes[j + 1]));
                break;
            }
            j += 1;
        }

        let Some((tag_pos, kind)) = next_tag else {
            let mut text = src[i..].to_string();
            if trim_next_leading {
                text = text.trim_start().to_string();
            }
            if !text.is_empty() {
                blocks.push(Block::Text(text));
            }
            break;
        };

        let mut text = src[i..tag_pos].to_string();
        if trim_next_leading {
            text = text.trim_start().to_string();
            trim_next_leading = false;
        }

        let mut inner_start = tag_pos + 2;
        let trim_prev_trailing = if inner_start < bytes.len() && bytes[inner_start] == b'-' {
            inner_start += 1;
            true
        } else {
            false
        };

        if trim_prev_trailing {
            text = text.trim_end().to_string();
            if text.is_empty() {
                if let Some(Block::Text(prev)) = blocks.last_mut() {
                    *prev = prev.trim_end().to_string();
                }
            }
        }
        if !text.is_empty() {
            blocks.push(Block::Text(text));
        }

        let close_pair: [u8; 2] = match kind {
            b'{' => [b'}', b'}'],
            b'%' => [b'%', b'}'],
            b'#' => [b'#', b'}'],
            _ => unreachable!(),
        };

        // Scan for closing delimiter, respecting string literals inside `{{ }}` and `{% %}`.
        let mut k = inner_start;
        let mut in_quote: Option<u8> = None;
        let mut found_end = None;
        while k + 1 < bytes.len() {
            if kind != b'#' {
                if let Some(q) = in_quote {
                    if bytes[k] == b'\\' && k + 1 < bytes.len() {
                        k += 2;
                        continue;
                    }
                    if bytes[k] == q {
                        in_quote = None;
                    }
                    k += 1;
                    continue;
                } else if bytes[k] == b'\'' || bytes[k] == b'"' {
                    in_quote = Some(bytes[k]);
                    k += 1;
                    continue;
                }
            }
            if bytes[k] == close_pair[0] && bytes[k + 1] == close_pair[1] {
                found_end = Some(k);
                break;
            }
            k += 1;
        }

        let Some(end_pos) = found_end else {
            return Err(JinjaError::Lex(format!(
                "unterminated template tag starting at byte {tag_pos}"
            )));
        };

        let mut inner_end = end_pos;
        if inner_end > inner_start && bytes[inner_end - 1] == b'-' {
            trim_next_leading = true;
            inner_end -= 1;
        }

        let inner = src[inner_start..inner_end].trim().to_string();
        match kind {
            b'{' => blocks.push(Block::Expr(inner)),
            b'%' => blocks.push(Block::Stmt(inner)),
            b'#' => {} // comment
            _ => unreachable!(),
        }

        i = end_pos + 2;
    }

    Ok(blocks)
}

// ============================================================================
// 2. Expression Lexer
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Dot,
    Comma,
    Colon,
    Pipe,
    Plus,
    Minus,
    Star,
    Slash,
    DoubleSlash,
    Percent,
    Tilde,
    Eq,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
}

pub(super) fn lex_expr(src: &str) -> Result<Vec<Tok>, JinjaError> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i >= bytes.len() {
                        return Err(JinjaError::Lex("unterminated escape in string".into()));
                    }
                    match bytes[i] {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'\'' => s.push('\''),
                        b'"' => s.push('"'),
                        b'0' => s.push('\0'),
                        other => {
                            s.push('\\');
                            s.push(other as char);
                        }
                    }
                    i += 1;
                } else if bytes[i] == quote {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(JinjaError::Lex("unterminated string literal".into()));
            }
            toks.push(Tok::Str(s));
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let raw = &src[start..i];
            if is_float {
                let f = raw
                    .parse::<f64>()
                    .map_err(|_| JinjaError::Lex(format!("invalid float '{raw}'")))?;
                toks.push(Tok::Float(f));
            } else {
                let n = raw
                    .parse::<i64>()
                    .map_err(|_| JinjaError::Lex(format!("invalid int '{raw}'")))?;
                toks.push(Tok::Int(n));
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }

        // Two-character operators
        if i + 1 < bytes.len() {
            let two = &bytes[i..i + 2];
            let matched = match two {
                b"==" => Some(Tok::EqEq),
                b"!=" => Some(Tok::NotEq),
                b"<=" => Some(Tok::Le),
                b">=" => Some(Tok::Ge),
                b"//" => Some(Tok::DoubleSlash),
                _ => None,
            };
            if let Some(t) = matched {
                toks.push(t);
                i += 2;
                continue;
            }
        }

        let single = match b {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'[' => Tok::LBracket,
            b']' => Tok::RBracket,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b'.' => Tok::Dot,
            b',' => Tok::Comma,
            b':' => Tok::Colon,
            b'|' => Tok::Pipe,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'~' => Tok::Tilde,
            b'=' => Tok::Eq,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            other => {
                return Err(JinjaError::Lex(format!(
                    "unexpected character '{}' in expression",
                    other as char
                )))
            }
        };
        toks.push(single);
        i += 1;
    }

    Ok(toks)
}

// ============================================================================
