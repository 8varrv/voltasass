//! Pure-Rust Jinja2 subset interpreter for GGUF `tokenizer.chat_template`
//! and `tokenizer_config.json` chat template rendering.
//!
//! Zero external crate dependencies (standard library + `voltasass_engine::structured`).

use std::collections::BTreeMap;
use std::fmt;
use voltasass_engine::structured::{parse_json, JsonValue};

/// Errors returned while lexing, parsing, or evaluating a Jinja2 template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JinjaError {
    Lex(String),
    Parse(String),
    Eval(String),
    Raised(String),
}

impl fmt::Display for JinjaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JinjaError::Lex(m) => write!(f, "jinja lex error: {m}"),
            JinjaError::Parse(m) => write!(f, "jinja parse error: {m}"),
            JinjaError::Eval(m) => write!(f, "jinja eval error: {m}"),
            JinjaError::Raised(m) => write!(f, "template exception: {m}"),
        }
    }
}

impl std::error::Error for JinjaError {}

/// Runtime value in the Jinja2 interpreter.
#[derive(Debug, Clone, PartialEq)]
pub enum JinjaValue {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<JinjaValue>),
    Map(BTreeMap<String, JinjaValue>),
}

impl JinjaValue {
    pub fn from_json(v: JsonValue) -> Self {
        match v {
            JsonValue::Null => JinjaValue::None,
            JsonValue::Bool(b) => JinjaValue::Bool(b),
            JsonValue::Integer(n) => JinjaValue::Int(n),
            JsonValue::Number(n) => JinjaValue::Float(n),
            JsonValue::String(s) => JinjaValue::Str(s),
            JsonValue::Array(items) => {
                JinjaValue::List(items.into_iter().map(JinjaValue::from_json).collect())
            }
            JsonValue::Object(map) => JinjaValue::Map(
                map.into_iter()
                    .map(|(k, v)| (k, JinjaValue::from_json(v)))
                    .collect(),
            ),
        }
    }

    pub fn from_json_str(s: &str) -> Result<Self, JinjaError> {
        parse_json(s)
            .map(JinjaValue::from_json)
            .map_err(JinjaError::Eval)
    }

    pub fn to_json_value(&self) -> JsonValue {
        match self {
            JinjaValue::Undefined | JinjaValue::None => JsonValue::Null,
            JinjaValue::Bool(b) => JsonValue::Bool(*b),
            JinjaValue::Int(n) => JsonValue::Integer(*n),
            JinjaValue::Float(n) => JsonValue::Number(*n),
            JinjaValue::Str(s) => JsonValue::String(s.clone()),
            JinjaValue::List(items) => {
                JsonValue::Array(items.iter().map(JinjaValue::to_json_value).collect())
            }
            JinjaValue::Map(map) => JsonValue::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), v.to_json_value()))
                    .collect(),
            ),
        }
    }

    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }

    pub fn is_truthy(&self) -> bool {
        match self {
            JinjaValue::Undefined | JinjaValue::None => false,
            JinjaValue::Bool(b) => *b,
            JinjaValue::Int(n) => *n != 0,
            JinjaValue::Float(n) => *n != 0.0 && !n.is_nan(),
            JinjaValue::Str(s) => !s.is_empty(),
            JinjaValue::List(v) => !v.is_empty(),
            JinjaValue::Map(m) => !m.is_empty(),
        }
    }

    pub fn is_defined(&self) -> bool {
        !matches!(self, JinjaValue::Undefined)
    }

    pub fn to_render_string(&self) -> String {
        match self {
            JinjaValue::Undefined | JinjaValue::None => String::new(),
            JinjaValue::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            JinjaValue::Int(n) => n.to_string(),
            JinjaValue::Float(n) => format!("{n}"),
            JinjaValue::Str(s) => s.clone(),
            JinjaValue::List(_) | JinjaValue::Map(_) => self.to_json_string(),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JinjaValue::Int(n) => Some(*n as f64),
            JinjaValue::Float(n) => Some(*n),
            JinjaValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn eq_val(&self, other: &Self) -> bool {
        match (self, other) {
            (JinjaValue::Undefined, JinjaValue::Undefined)
            | (JinjaValue::None, JinjaValue::None) => true,
            (JinjaValue::Bool(a), JinjaValue::Bool(b)) => a == b,
            (JinjaValue::Int(a), JinjaValue::Int(b)) => a == b,
            (JinjaValue::Int(a), JinjaValue::Float(b)) => (*a as f64) == *b,
            (JinjaValue::Float(a), JinjaValue::Int(b)) => *a == (*b as f64),
            (JinjaValue::Float(a), JinjaValue::Float(b)) => a == b,
            (JinjaValue::Str(a), JinjaValue::Str(b)) => a == b,
            (JinjaValue::List(a), JinjaValue::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_val(y))
            }
            (JinjaValue::Map(a), JinjaValue::Map(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, v)| b.get(k).is_some_and(|ov| v.eq_val(ov)))
            }
            _ => false,
        }
    }

    fn cmp_val(&self, other: &Self) -> Result<std::cmp::Ordering, JinjaError> {
        match (self, other) {
            (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(a.cmp(b)),
            (JinjaValue::Str(a), JinjaValue::Str(b)) => Ok(a.cmp(b)),
            (a, b) => match (a.as_f64(), b.as_f64()) {
                (Some(x), Some(y)) => x
                    .partial_cmp(&y)
                    .ok_or_else(|| JinjaError::Eval("cannot compare NaN".into())),
                _ => Err(JinjaError::Eval(format!(
                    "cannot order values {:?} and {:?}",
                    a, b
                ))),
            },
        }
    }
}

/// High-level chat template rendering context matching HuggingFace / GGUF variables.
#[derive(Debug, Clone, Default)]
pub struct ChatTemplateContext {
    pub messages: Vec<JinjaValue>,
    pub bos_token: String,
    pub eos_token: String,
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub tools: Option<Vec<JinjaValue>>,
    pub extra: BTreeMap<String, JinjaValue>,
}

impl ChatTemplateContext {
    pub fn new(messages: Vec<JinjaValue>) -> Self {
        Self {
            messages,
            bos_token: String::new(),
            eos_token: String::new(),
            add_generation_prompt: true,
            enable_thinking: None,
            tools: None,
            extra: BTreeMap::new(),
        }
    }

    pub fn message(role: &str, content: &str) -> JinjaValue {
        let mut map = BTreeMap::new();
        map.insert("role".to_string(), JinjaValue::Str(role.to_string()));
        map.insert("content".to_string(), JinjaValue::Str(content.to_string()));
        JinjaValue::Map(map)
    }

    pub fn to_vars(&self) -> BTreeMap<String, JinjaValue> {
        let mut vars = self.extra.clone();
        vars.insert("messages".to_string(), JinjaValue::List(self.messages.clone()));
        vars.insert("bos_token".to_string(), JinjaValue::Str(self.bos_token.clone()));
        vars.insert("eos_token".to_string(), JinjaValue::Str(self.eos_token.clone()));
        vars.insert(
            "add_generation_prompt".to_string(),
            JinjaValue::Bool(self.add_generation_prompt),
        );
        if let Some(thinking) = self.enable_thinking {
            vars.insert("enable_thinking".to_string(), JinjaValue::Bool(thinking));
        }
        if let Some(tools) = &self.tools {
            vars.insert("tools".to_string(), JinjaValue::List(tools.clone()));
        }
        vars
    }
}

/// Extracts `"chat_template"` from a `tokenizer_config.json` document.
pub fn extract_chat_template_from_tokenizer_config(json_str: &str) -> Result<String, JinjaError> {
    let val = parse_json(json_str).map_err(JinjaError::Eval)?;
    let JsonValue::Object(map) = val else {
        return Err(JinjaError::Eval(
            "tokenizer_config.json root must be an object".into(),
        ));
    };
    match map.get("chat_template") {
        Some(JsonValue::String(s)) => Ok(s.clone()),
        Some(_) => Err(JinjaError::Eval("chat_template must be a string".into())),
        None => Err(JinjaError::Eval("missing chat_template field".into())),
    }
}

/// Renders a Jinja2 chat template using a `ChatTemplateContext`.
pub fn render_chat_template(
    template: &str,
    ctx: &ChatTemplateContext,
) -> Result<String, JinjaError> {
    render(template, &ctx.to_vars())
}

/// Renders an arbitrary Jinja2 template string with the given top-level variables.
pub fn render(template: &str, vars: &BTreeMap<String, JinjaValue>) -> Result<String, JinjaError> {
    let template = template.trim_start_matches('\u{feff}');
    let blocks = tokenize_template(template)?;
    let ast = parse_blocks(&blocks)?;
    let mut env = Env::new(vars.clone());
    let mut out = String::with_capacity(template.len());
    eval_stmts(&ast, &mut env, &mut out)?;
    Ok(out)
}

// ============================================================================
// 1. Template Block Tokenizer (with `{{-`, `-}}`, `{%-`, `-%}`, `{#-`, `-#}`)
// ============================================================================

#[derive(Debug, Clone)]
enum Block {
    Text(String),
    Expr(String),
    Stmt(String),
}

fn tokenize_template(src: &str) -> Result<Vec<Block>, JinjaError> {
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
enum Tok {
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

fn lex_expr(src: &str) -> Result<Vec<Tok>, JinjaError> {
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
// 3. AST & Parsers
// ============================================================================

#[derive(Debug, Clone)]
enum Stmt {
    Text(String),
    Output(Expr),
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
    },
    For {
        var: String,
        second_var: Option<String>,
        iter: Expr,
        body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Set {
        target: SetTarget,
        expr: Expr,
    },
    Macro {
        name: String,
        params: Vec<(String, Option<Expr>)>,
        body: Vec<Stmt>,
    },
    Generation(Vec<Stmt>),
}

#[derive(Debug, Clone)]
enum SetTarget {
    Var(String),
    Attr(String, String),
}

#[derive(Debug, Clone)]
enum Expr {
    Literal(JinjaValue),
    Var(String),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Test {
        expr: Box<Expr>,
        test_name: String,
        negated: bool,
    },
    Filter {
        expr: Box<Expr>,
        name: String,
        args: Vec<CallArg>,
    },
    Attr {
        obj: Box<Expr>,
        name: String,
    },
    Index {
        obj: Box<Expr>,
        index: Box<Expr>,
    },
    Slice {
        obj: Box<Expr>,
        start: Option<Box<Expr>>,
        end: Option<Box<Expr>>,
        step: Option<Box<Expr>>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
}

#[derive(Debug, Clone)]
enum CallArg {
    Pos(Expr),
    Kw(String, Expr),
}

#[derive(Debug, Clone, Copy)]
enum UnaryOp {
    Not,
    Neg,
    Pos,
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Or,
    And,
    Eq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Tilde,
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
}

fn parse_blocks(blocks: &[Block]) -> Result<Vec<Stmt>, JinjaError> {
    let mut idx = 0;
    let stmts = parse_stmt_list(blocks, &mut idx, &[])?;
    if idx != blocks.len() {
        return Err(JinjaError::Parse("unexpected trailing block".into()));
    }
    Ok(stmts)
}

fn stmt_keyword(s: &str) -> &str {
    s.split_whitespace().next().unwrap_or("")
}

fn parse_stmt_list(
    blocks: &[Block],
    idx: &mut usize,
    stop_keywords: &[&str],
) -> Result<Vec<Stmt>, JinjaError> {
    let mut out = Vec::new();
    while *idx < blocks.len() {
        match &blocks[*idx] {
            Block::Text(t) => {
                out.push(Stmt::Text(t.clone()));
                *idx += 1;
            }
            Block::Expr(e) => {
                let expr = parse_expr_str(e)?;
                out.push(Stmt::Output(expr));
                *idx += 1;
            }
            Block::Stmt(raw) => {
                let kw = stmt_keyword(raw);
                if stop_keywords.contains(&kw) {
                    return Ok(out);
                }
                match kw {
                    "if" => {
                        let cond_src = raw[2..].trim();
                        let mut branches = Vec::new();
                        let cond = parse_expr_str(cond_src)?;
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["elif", "else", "endif"])?;
                        branches.push((cond, body));

                        let mut else_body = Vec::new();
                        loop {
                            if *idx >= blocks.len() {
                                return Err(JinjaError::Parse("unclosed {% if %} block".into()));
                            }
                            let Block::Stmt(next_raw) = &blocks[*idx] else {
                                unreachable!()
                            };
                            match stmt_keyword(next_raw) {
                                "elif" => {
                                    let c = parse_expr_str(next_raw[4..].trim())?;
                                    *idx += 1;
                                    let b =
                                        parse_stmt_list(blocks, idx, &["elif", "else", "endif"])?;
                                    branches.push((c, b));
                                }
                                "else" => {
                                    *idx += 1;
                                    else_body = parse_stmt_list(blocks, idx, &["endif"])?;
                                }
                                "endif" => {
                                    *idx += 1;
                                    break;
                                }
                                other => {
                                    return Err(JinjaError::Parse(format!(
                                        "unexpected tag '{other}' inside if block"
                                    )));
                                }
                            }
                        }
                        out.push(Stmt::If {
                            branches,
                            else_body,
                        });
                    }
                    "for" => {
                        let rest = raw[3..].trim();
                        let (var, second_var, iter) = parse_for_header(rest)?;
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["else", "endfor"])?;
                        let mut else_body = Vec::new();
                        if *idx < blocks.len() {
                            if let Block::Stmt(next_raw) = &blocks[*idx] {
                                if stmt_keyword(next_raw) == "else" {
                                    *idx += 1;
                                    else_body = parse_stmt_list(blocks, idx, &["endfor"])?;
                                }
                            }
                        }
                        if *idx >= blocks.len() {
                            return Err(JinjaError::Parse("unclosed {% for %} block".into()));
                        }
                        if let Block::Stmt(end_raw) = &blocks[*idx] {
                            if stmt_keyword(end_raw) != "endfor" {
                                return Err(JinjaError::Parse(format!(
                                    "expected endfor, got '{end_raw}'"
                                )));
                            }
                        }
                        *idx += 1;
                        out.push(Stmt::For {
                            var,
                            second_var,
                            iter,
                            body,
                            else_body,
                        });
                    }
                    "set" => {
                        let rest = raw[3..].trim();
                        let (target, expr) = parse_set_stmt(rest)?;
                        out.push(Stmt::Set { target, expr });
                        *idx += 1;
                    }
                    "macro" => {
                        let rest = raw[5..].trim();
                        let (name, params) = parse_macro_header(rest)?;
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["endmacro"])?;
                        if *idx >= blocks.len() {
                            return Err(JinjaError::Parse("unclosed {% macro %} block".into()));
                        }
                        if let Block::Stmt(end_raw) = &blocks[*idx] {
                            if stmt_keyword(end_raw) != "endmacro" {
                                return Err(JinjaError::Parse(format!(
                                    "expected endmacro, got '{end_raw}'"
                                )));
                            }
                        }
                        *idx += 1;
                        out.push(Stmt::Macro { name, params, body });
                    }
                    "generation" => {
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["endgeneration"])?;
                        if *idx >= blocks.len() {
                            return Err(JinjaError::Parse(
                                "unclosed {% generation %} block".into(),
                            ));
                        }
                        if let Block::Stmt(end_raw) = &blocks[*idx] {
                            if stmt_keyword(end_raw) != "endgeneration" {
                                return Err(JinjaError::Parse(format!(
                                    "expected endgeneration, got '{end_raw}'"
                                )));
                            }
                        }
                        *idx += 1;
                        out.push(Stmt::Generation(body));
                    }
                    other => {
                        return Err(JinjaError::Parse(format!(
                            "unsupported statement tag '{{% {other} %}}'"
                        )));
                    }
                }
            }
        }
    }
    Ok(out)
}

fn parse_for_header(src: &str) -> Result<(String, Option<String>, Expr), JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let var = p.expect_ident()?;
    let second_var = if p.eat(&Tok::Comma) {
        Some(p.expect_ident()?)
    } else {
        None
    };
    if !p.eat_ident("in") {
        return Err(JinjaError::Parse("expected 'in' in for loop".into()));
    }
    let iter = p.parse_expr()?;
    if !p.at_end() {
        return Err(JinjaError::Parse("trailing tokens in for loop".into()));
    }
    Ok((var, second_var, iter))
}

fn parse_macro_header(src: &str) -> Result<(String, Vec<(String, Option<Expr>)>), JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let name = p.expect_ident()?;
    if !p.eat(&Tok::LParen) {
        return Err(JinjaError::Parse("expected '(' in macro definition".into()));
    }
    let mut params = Vec::new();
    if !p.eat(&Tok::RParen) {
        loop {
            let param = p.expect_ident()?;
            let default = if p.eat(&Tok::Eq) {
                Some(p.parse_expr()?)
            } else {
                None
            };
            params.push((param, default));
            if p.eat(&Tok::Comma) {
                if p.eat(&Tok::RParen) {
                    break;
                }
                continue;
            }
            if p.eat(&Tok::RParen) {
                break;
            }
            return Err(JinjaError::Parse(
                "expected ',' or ')' in macro parameter list".into(),
            ));
        }
    }
    if !p.at_end() {
        return Err(JinjaError::Parse(
            "trailing tokens in macro definition".into(),
        ));
    }
    Ok((name, params))
}

fn parse_set_stmt(src: &str) -> Result<(SetTarget, Expr), JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let name = p.expect_ident()?;
    let target = if p.eat(&Tok::Dot) {
        let attr = p.expect_ident()?;
        SetTarget::Attr(name, attr)
    } else {
        SetTarget::Var(name)
    };
    if !p.eat(&Tok::Eq) {
        return Err(JinjaError::Parse("expected '=' in set statement".into()));
    }
    let expr = p.parse_expr()?;
    if !p.at_end() {
        return Err(JinjaError::Parse("trailing tokens in set statement".into()));
    }
    Ok((target, expr))
}

fn parse_expr_str(src: &str) -> Result<Expr, JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let expr = p.parse_expr()?;
    if !p.at_end() {
        return Err(JinjaError::Parse(format!(
            "unexpected trailing token {:?} in expression '{src}'",
            p.peek()
        )));
    }
    Ok(expr)
}

struct ExprParser<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(toks: &'a [Tok]) -> Self {
        Self { toks, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.toks.len()
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&'a Tok> {
        self.toks.get(self.pos + n)
    }

    fn next(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, target: &Tok) -> bool {
        if self.peek() == Some(target) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn is_ident(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(s)) if s == kw)
    }

    fn eat_ident(&mut self, kw: &str) -> bool {
        if self.is_ident(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self) -> Result<String, JinjaError> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s.clone()),
            other => Err(JinjaError::Parse(format!(
                "expected identifier, got {:?}",
                other
            ))),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, JinjaError> {
        let expr = self.parse_or()?;
        if self.eat_ident("if") {
            let cond = self.parse_or()?;
            let else_expr = if self.eat_ident("else") {
                self.parse_expr()?
            } else {
                Expr::Literal(JinjaValue::Str(String::new()))
            };
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(expr)
    }

    fn parse_or(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_and()?;
        while self.eat_ident("or") {
            let right = self.parse_and()?;
            left = Expr::Binary {
                op: BinOp::Or,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_not()?;
        while self.eat_ident("and") {
            let right = self.parse_not()?;
            left = Expr::Binary {
                op: BinOp::And,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr, JinjaError> {
        if self.eat_ident("not") {
            let expr = self.parse_not()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(expr),
            });
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_concat()?;
        loop {
            if self.eat(&Tok::EqEq) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Eq,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::NotEq) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::NotEq,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Lt) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Lt,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Le) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Le,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Gt) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Gt,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Ge) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Ge,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat_ident("in") {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::In,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.is_ident("not")
                && matches!(self.peek_n(1), Some(Tok::Ident(s)) if s == "in")
            {
                self.pos += 2;
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::NotIn,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat_ident("is") {
                let negated = self.eat_ident("not");
                let test_name = self.expect_ident()?;
                left = Expr::Test {
                    expr: Box::new(left),
                    test_name,
                    negated,
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_add()?;
        while self.eat(&Tok::Tilde) {
            let right = self.parse_add()?;
            left = Expr::Binary {
                op: BinOp::Tilde,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_mul()?;
        loop {
            if self.eat(&Tok::Plus) {
                let right = self.parse_mul()?;
                left = Expr::Binary {
                    op: BinOp::Add,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Minus) {
                let right = self.parse_mul()?;
                left = Expr::Binary {
                    op: BinOp::Sub,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_unary()?;
        loop {
            if self.eat(&Tok::Star) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::Mul,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Slash) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::Div,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::DoubleSlash) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::FloorDiv,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Percent) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::Mod,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, JinjaError> {
        if self.eat(&Tok::Minus) {
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(expr),
            });
        }
        if self.eat(&Tok::Plus) {
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Pos,
                expr: Box::new(expr),
            });
        }
        self.parse_filter()
    }

    fn parse_filter(&mut self) -> Result<Expr, JinjaError> {
        let mut expr = self.parse_postfix()?;
        while self.eat(&Tok::Pipe) {
            let name = self.expect_ident()?;
            let args = if self.eat(&Tok::LParen) {
                self.parse_call_args()?
            } else {
                Vec::new()
            };
            expr = Expr::Filter {
                expr: Box::new(expr),
                name,
                args,
            };
        }
        Ok(expr)
    }

    fn parse_postfix(&mut self) -> Result<Expr, JinjaError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&Tok::Dot) {
                let name = self.expect_ident()?;
                expr = Expr::Attr {
                    obj: Box::new(expr),
                    name,
                };
            } else if self.eat(&Tok::LParen) {
                let args = self.parse_call_args()?;
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                };
            } else if self.eat(&Tok::LBracket) {
                expr = self.parse_index_or_slice(expr)?;
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_index_or_slice(&mut self, obj: Expr) -> Result<Expr, JinjaError> {
        let first = if self.peek() == Some(&Tok::Colon) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        if self.eat(&Tok::Colon) {
            let second = if matches!(self.peek(), Some(Tok::Colon | Tok::RBracket)) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            let third = if self.eat(&Tok::Colon) {
                if self.peek() == Some(&Tok::RBracket) {
                    None
                } else {
                    Some(self.parse_expr()?)
                }
            } else {
                None
            };
            if !self.eat(&Tok::RBracket) {
                return Err(JinjaError::Parse("expected ']' after slice".into()));
            }
            Ok(Expr::Slice {
                obj: Box::new(obj),
                start: first.map(Box::new),
                end: second.map(Box::new),
                step: third.map(Box::new),
            })
        } else {
            if !self.eat(&Tok::RBracket) {
                return Err(JinjaError::Parse("expected ']' after index".into()));
            }
            let idx = first.ok_or_else(|| JinjaError::Parse("empty index".into()))?;
            Ok(Expr::Index {
                obj: Box::new(obj),
                index: Box::new(idx),
            })
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, JinjaError> {
        let mut args = Vec::new();
        if self.eat(&Tok::RParen) {
            return Ok(args);
        }
        loop {
            if let (Some(Tok::Ident(k)), Some(Tok::Eq)) = (self.peek(), self.peek_n(1)) {
                let key = k.clone();
                self.pos += 2;
                let val = self.parse_expr()?;
                args.push(CallArg::Kw(key, val));
            } else {
                args.push(CallArg::Pos(self.parse_expr()?));
            }
            if self.eat(&Tok::Comma) {
                if self.eat(&Tok::RParen) {
                    break;
                }
                continue;
            }
            if self.eat(&Tok::RParen) {
                break;
            }
            return Err(JinjaError::Parse("expected ',' or ')' in call args".into()));
        }
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, JinjaError> {
        match self.next() {
            Some(Tok::Int(n)) => Ok(Expr::Literal(JinjaValue::Int(*n))),
            Some(Tok::Float(f)) => Ok(Expr::Literal(JinjaValue::Float(*f))),
            Some(Tok::Str(s)) => Ok(Expr::Literal(JinjaValue::Str(s.clone()))),
            Some(Tok::Ident(s)) => match s.as_str() {
                "true" | "True" => Ok(Expr::Literal(JinjaValue::Bool(true))),
                "false" | "False" => Ok(Expr::Literal(JinjaValue::Bool(false))),
                "none" | "None" => Ok(Expr::Literal(JinjaValue::None)),
                _ => Ok(Expr::Var(s.clone())),
            },
            Some(Tok::LParen) => {
                if self.eat(&Tok::RParen) {
                    return Ok(Expr::List(Vec::new()));
                }
                let first = self.parse_expr()?;
                if self.eat(&Tok::Comma) {
                    let mut items = vec![first];
                    if !self.eat(&Tok::RParen) {
                        loop {
                            items.push(self.parse_expr()?);
                            if self.eat(&Tok::Comma) {
                                if self.eat(&Tok::RParen) {
                                    break;
                                }
                                continue;
                            }
                            if self.eat(&Tok::RParen) {
                                break;
                            }
                            return Err(JinjaError::Parse("expected ',' or ')' in tuple".into()));
                        }
                    }
                    Ok(Expr::List(items))
                } else {
                    if !self.eat(&Tok::RParen) {
                        return Err(JinjaError::Parse("expected ')'".into()));
                    }
                    Ok(first)
                }
            }
            Some(Tok::LBracket) => {
                let mut items = Vec::new();
                if !self.eat(&Tok::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if self.eat(&Tok::Comma) {
                            if self.eat(&Tok::RBracket) {
                                break;
                            }
                            continue;
                        }
                        if self.eat(&Tok::RBracket) {
                            break;
                        }
                        return Err(JinjaError::Parse("expected ',' or ']' in list".into()));
                    }
                }
                Ok(Expr::List(items))
            }
            Some(Tok::LBrace) => {
                let mut entries = Vec::new();
                if !self.eat(&Tok::RBrace) {
                    loop {
                        let k = self.parse_expr()?;
                        if !self.eat(&Tok::Colon) {
                            return Err(JinjaError::Parse("expected ':' in dict".into()));
                        }
                        let v = self.parse_expr()?;
                        entries.push((k, v));
                        if self.eat(&Tok::Comma) {
                            if self.eat(&Tok::RBrace) {
                                break;
                            }
                            continue;
                        }
                        if self.eat(&Tok::RBrace) {
                            break;
                        }
                        return Err(JinjaError::Parse("expected ',' or '}' in dict".into()));
                    }
                }
                Ok(Expr::Dict(entries))
            }
            other => Err(JinjaError::Parse(format!(
                "unexpected token {:?} in expression",
                other
            ))),
        }
    }
}

// ============================================================================
// 4. Evaluator
// ============================================================================

#[derive(Clone)]
struct MacroDef {
    params: Vec<(String, Option<Expr>)>,
    body: Vec<Stmt>,
}

struct Env {
    scopes: Vec<BTreeMap<String, JinjaValue>>,
    macros: BTreeMap<String, MacroDef>,
}

impl Env {
    fn new(globals: BTreeMap<String, JinjaValue>) -> Self {
        Self {
            scopes: vec![globals],
            macros: BTreeMap::new(),
        }
    }

    fn define_macro(&mut self, name: String, def: MacroDef) {
        self.macros.insert(name, def);
    }

    fn get_macro(&self, name: &str) -> Option<MacroDef> {
        self.macros.get(name).cloned()
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn get(&self, name: &str) -> JinjaValue {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return v.clone();
            }
        }
        JinjaValue::Undefined
    }

    fn set_var(&mut self, name: String, val: JinjaValue) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, val);
        }
    }

    fn set_attr(&mut self, obj_name: &str, attr: String, val: JinjaValue) -> Result<(), JinjaError> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(target) = scope.get_mut(obj_name) {
                if let JinjaValue::Map(map) = target {
                    map.insert(attr, val);
                    return Ok(());
                }
                return Err(JinjaError::Eval(format!(
                    "cannot set attribute '{attr}' on non-namespace '{obj_name}'"
                )));
            }
        }
        Err(JinjaError::Eval(format!("undefined variable '{obj_name}'")))
    }
}

fn eval_stmts(stmts: &[Stmt], env: &mut Env, out: &mut String) -> Result<(), JinjaError> {
    for stmt in stmts {
        match stmt {
            Stmt::Text(t) => out.push_str(t),
            Stmt::Output(expr) => {
                let v = eval_expr(expr, env)?;
                out.push_str(&v.to_render_string());
            }
            Stmt::Set { target, expr } => {
                let val = eval_expr(expr, env)?;
                match target {
                    SetTarget::Var(name) => env.set_var(name.clone(), val),
                    SetTarget::Attr(obj, attr) => env.set_attr(obj, attr.clone(), val)?,
                }
            }
            Stmt::If {
                branches,
                else_body,
            } => {
                let mut matched = false;
                for (cond, body) in branches {
                    if eval_expr(cond, env)?.is_truthy() {
                        eval_stmts(body, env, out)?;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    eval_stmts(else_body, env, out)?;
                }
            }
            Stmt::For {
                var,
                second_var,
                iter,
                body,
                else_body,
            } => {
                let seq = eval_expr(iter, env)?;
                let items: Vec<JinjaValue> = match seq {
                    JinjaValue::List(v) => v,
                    JinjaValue::Map(m) => m.into_keys().map(JinjaValue::Str).collect(),
                    JinjaValue::Str(s) => s.chars().map(|c| JinjaValue::Str(c.to_string())).collect(),
                    JinjaValue::Undefined | JinjaValue::None => Vec::new(),
                    other => {
                        return Err(JinjaError::Eval(format!(
                            "cannot iterate over {:?}",
                            other
                        )))
                    }
                };
                if items.is_empty() {
                    eval_stmts(else_body, env, out)?;
                    continue;
                }
                let total = items.len();
                env.push_scope();
                for idx in 0..total {
                    let item = items[idx].clone();
                    let mut loop_obj = BTreeMap::new();
                    loop_obj.insert("index0".to_string(), JinjaValue::Int(idx as i64));
                    loop_obj.insert("index".to_string(), JinjaValue::Int((idx + 1) as i64));
                    loop_obj.insert("first".to_string(), JinjaValue::Bool(idx == 0));
                    loop_obj.insert("last".to_string(), JinjaValue::Bool(idx + 1 == total));
                    loop_obj.insert("length".to_string(), JinjaValue::Int(total as i64));
                    loop_obj.insert(
                        "revindex0".to_string(),
                        JinjaValue::Int((total - 1 - idx) as i64),
                    );
                    loop_obj.insert(
                        "revindex".to_string(),
                        JinjaValue::Int((total - idx) as i64),
                    );
                    loop_obj.insert(
                        "previtem".to_string(),
                        if idx > 0 {
                            items[idx - 1].clone()
                        } else {
                            JinjaValue::Undefined
                        },
                    );
                    loop_obj.insert(
                        "nextitem".to_string(),
                        if idx + 1 < total {
                            items[idx + 1].clone()
                        } else {
                            JinjaValue::Undefined
                        },
                    );
                    env.set_var("loop".to_string(), JinjaValue::Map(loop_obj));
                    if let Some(second) = second_var {
                        match item {
                            JinjaValue::List(pair) if pair.len() == 2 => {
                                env.set_var(var.clone(), pair[0].clone());
                                env.set_var(second.clone(), pair[1].clone());
                            }
                            _ => {
                                env.pop_scope();
                                return Err(JinjaError::Eval(
                                    "for-loop unpacking expects 2-element sequence".into(),
                                ));
                            }
                        }
                    } else {
                        env.set_var(var.clone(), item);
                    }
                    eval_stmts(body, env, out)?;
                }
                env.pop_scope();
            }
            Stmt::Macro { name, params, body } => {
                env.define_macro(
                    name.clone(),
                    MacroDef {
                        params: params.clone(),
                        body: body.clone(),
                    },
                );
            }
            Stmt::Generation(body) => {
                eval_stmts(body, env, out)?;
            }
        }
    }
    Ok(())
}

fn eval_call_args(
    args: &[CallArg],
    env: &mut Env,
) -> Result<(Vec<JinjaValue>, BTreeMap<String, JinjaValue>), JinjaError> {
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    for a in args {
        match a {
            CallArg::Pos(e) => pos.push(eval_expr(e, env)?),
            CallArg::Kw(k, e) => {
                kw.insert(k.clone(), eval_expr(e, env)?);
            }
        }
    }
    Ok((pos, kw))
}

fn eval_expr(expr: &Expr, env: &mut Env) -> Result<JinjaValue, JinjaError> {
    match expr {
        Expr::Literal(v) => Ok(v.clone()),
        Expr::Var(name) => Ok(env.get(name)),
        Expr::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_expr(item, env)?);
            }
            Ok(JinjaValue::List(out))
        }
        Expr::Dict(entries) => {
            let mut map = BTreeMap::new();
            for (k, v) in entries {
                let key = eval_expr(k, env)?.to_render_string();
                let val = eval_expr(v, env)?;
                map.insert(key, val);
            }
            Ok(JinjaValue::Map(map))
        }
        Expr::Unary { op, expr } => {
            let v = eval_expr(expr, env)?;
            match op {
                UnaryOp::Not => Ok(JinjaValue::Bool(!v.is_truthy())),
                UnaryOp::Neg => match v {
                    JinjaValue::Int(n) => Ok(JinjaValue::Int(-n)),
                    JinjaValue::Float(f) => Ok(JinjaValue::Float(-f)),
                    _ => Err(JinjaError::Eval("unary '-' expects number".into())),
                },
                UnaryOp::Pos => match v {
                    JinjaValue::Int(n) => Ok(JinjaValue::Int(n)),
                    JinjaValue::Float(f) => Ok(JinjaValue::Float(f)),
                    _ => Err(JinjaError::Eval("unary '+' expects number".into())),
                },
            }
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            if eval_expr(cond, env)?.is_truthy() {
                eval_expr(then_expr, env)
            } else {
                eval_expr(else_expr, env)
            }
        }
        Expr::Binary { op, left, right } => {
            // Short-circuit logical operators
            match op {
                BinOp::And => {
                    let l = eval_expr(left, env)?;
                    return if !l.is_truthy() {
                        Ok(l)
                    } else {
                        eval_expr(right, env)
                    };
                }
                BinOp::Or => {
                    let l = eval_expr(left, env)?;
                    return if l.is_truthy() {
                        Ok(l)
                    } else {
                        eval_expr(right, env)
                    };
                }
                _ => {}
            }
            let l = eval_expr(left, env)?;
            let r = eval_expr(right, env)?;
            match op {
                BinOp::Eq => Ok(JinjaValue::Bool(l.eq_val(&r))),
                BinOp::NotEq => Ok(JinjaValue::Bool(!l.eq_val(&r))),
                BinOp::Lt => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_lt())),
                BinOp::Le => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_le())),
                BinOp::Gt => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_gt())),
                BinOp::Ge => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_ge())),
                BinOp::In => Ok(JinjaValue::Bool(contains_val(&l, &r)?)),
                BinOp::NotIn => Ok(JinjaValue::Bool(!contains_val(&l, &r)?)),
                BinOp::Tilde => Ok(JinjaValue::Str(format!(
                    "{}{}",
                    l.to_render_string(),
                    r.to_render_string()
                ))),
                BinOp::Add => match (l, r) {
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(JinjaValue::Int(a + b)),
                    (JinjaValue::Str(a), JinjaValue::Str(b)) => Ok(JinjaValue::Str(a + &b)),
                    (JinjaValue::List(mut a), JinjaValue::List(b)) => {
                        a.extend(b);
                        Ok(JinjaValue::List(a))
                    }
                    (a, b) => match (a.as_f64(), b.as_f64()) {
                        (Some(x), Some(y)) => Ok(JinjaValue::Float(x + y)),
                        _ => Err(JinjaError::Eval(format!(
                            "cannot add {:?} and {:?}",
                            a, b
                        ))),
                    },
                },
                BinOp::Sub => match (l, r) {
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(JinjaValue::Int(a - b)),
                    (a, b) => match (a.as_f64(), b.as_f64()) {
                        (Some(x), Some(y)) => Ok(JinjaValue::Float(x - y)),
                        _ => Err(JinjaError::Eval("cannot subtract values".into())),
                    },
                },
                BinOp::Mul => match (l, r) {
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(JinjaValue::Int(a * b)),
                    (JinjaValue::Str(s), JinjaValue::Int(n))
                    | (JinjaValue::Int(n), JinjaValue::Str(s)) => {
                        Ok(JinjaValue::Str(s.repeat(n.max(0) as usize)))
                    }
                    (a, b) => match (a.as_f64(), b.as_f64()) {
                        (Some(x), Some(y)) => Ok(JinjaValue::Float(x * y)),
                        _ => Err(JinjaError::Eval("cannot multiply values".into())),
                    },
                },
                BinOp::Div => match (l.as_f64(), r.as_f64()) {
                    (Some(_), Some(y)) if y == 0.0 => Err(JinjaError::Eval("division by zero".into())),
                    (Some(x), Some(y)) => Ok(JinjaValue::Float(x / y)),
                    _ => Err(JinjaError::Eval("cannot divide values".into())),
                },
                BinOp::FloorDiv => match (l, r) {
                    (JinjaValue::Int(_), JinjaValue::Int(0)) => {
                        Err(JinjaError::Eval("division by zero".into()))
                    }
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => {
                        Ok(JinjaValue::Int(a.div_euclid(b)))
                    }
                    _ => Err(JinjaError::Eval("floor division expects integers".into())),
                },
                BinOp::Mod => match (l, r) {
                    (JinjaValue::Int(_), JinjaValue::Int(0)) => {
                        Err(JinjaError::Eval("modulo by zero".into()))
                    }
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => {
                        Ok(JinjaValue::Int(a.rem_euclid(b)))
                    }
                    _ => Err(JinjaError::Eval("modulo expects integers".into())),
                },
                BinOp::And | BinOp::Or => unreachable!(),
            }
        }
        Expr::Test {
            expr,
            test_name,
            negated,
        } => {
            let v = eval_expr(expr, env)?;
            let matched = match test_name.as_str() {
                "defined" => v.is_defined(),
                "undefined" => !v.is_defined(),
                "none" => matches!(v, JinjaValue::None),
                "string" => matches!(v, JinjaValue::Str(_)),
                "mapping" => matches!(v, JinjaValue::Map(_)),
                "iterable" => matches!(
                    v,
                    JinjaValue::List(_) | JinjaValue::Map(_) | JinjaValue::Str(_)
                ),
                "sequence" => matches!(v, JinjaValue::List(_) | JinjaValue::Str(_)),
                "boolean" => matches!(v, JinjaValue::Bool(_)),
                "number" => matches!(v, JinjaValue::Int(_) | JinjaValue::Float(_)),
                "true" => matches!(v, JinjaValue::Bool(true)),
                "false" => matches!(v, JinjaValue::Bool(false)),
                other => return Err(JinjaError::Eval(format!("unknown test '{other}'"))),
            };
            Ok(JinjaValue::Bool(if *negated { !matched } else { matched }))
        }
        Expr::Filter { expr, name, args } => {
            let v = eval_expr(expr, env)?;
            let (pos, kw) = eval_call_args(args, env)?;
            apply_filter(v, name, &pos, &kw)
        }
        Expr::Attr { obj, name } => {
            let target = eval_expr(obj, env)?;
            match target {
                JinjaValue::Map(map) => Ok(map.get(name).cloned().unwrap_or(JinjaValue::Undefined)),
                JinjaValue::Undefined | JinjaValue::None => Ok(JinjaValue::Undefined),
                _ => Err(JinjaError::Eval(format!(
                    "cannot access attribute '.{name}' on {:?}",
                    target
                ))),
            }
        }
        Expr::Index { obj, index } => {
            let target = eval_expr(obj, env)?;
            let idx = eval_expr(index, env)?;
            eval_index(target, idx)
        }
        Expr::Slice {
            obj,
            start,
            end,
            step,
        } => {
            let target = eval_expr(obj, env)?;
            let s = match start {
                Some(e) => Some(as_isize(&eval_expr(e, env)?)?),
                None => None,
            };
            let en = match end {
                Some(e) => Some(as_isize(&eval_expr(e, env)?)?),
                None => None,
            };
            let st = match step {
                Some(e) => as_isize(&eval_expr(e, env)?)?,
                None => 1,
            };
            eval_slice(target, s, en, st)
        }
        Expr::Call { callee, args } => {
            let (pos, kw) = eval_call_args(args, env)?;
            match callee.as_ref() {
                Expr::Attr { obj, name } => {
                    let receiver = eval_expr(obj, env)?;
                    eval_method(receiver, name, &pos, &kw)
                }
                Expr::Var(fn_name) => {
                    if let Some(macro_def) = env.get_macro(fn_name) {
                        let mut bound = Vec::with_capacity(macro_def.params.len());
                        for (idx, (param_name, default_expr)) in macro_def.params.iter().enumerate()
                        {
                            let val = if idx < pos.len() {
                                pos[idx].clone()
                            } else if let Some(v) = kw.get(param_name) {
                                v.clone()
                            } else if let Some(def) = default_expr {
                                eval_expr(def, env)?
                            } else {
                                JinjaValue::Undefined
                            };
                            bound.push((param_name.clone(), val));
                        }
                        env.push_scope();
                        for (k, v) in bound {
                            env.set_var(k, v);
                        }
                        let mut rendered = String::new();
                        let res = eval_stmts(&macro_def.body, env, &mut rendered);
                        env.pop_scope();
                        res?;
                        Ok(JinjaValue::Str(rendered))
                    } else {
                        eval_builtin(fn_name, &pos, &kw)
                    }
                }
                _ => Err(JinjaError::Eval("callee is not callable".into())),
            }
        }
    }
}

fn contains_val(needle: &JinjaValue, haystack: &JinjaValue) -> Result<bool, JinjaError> {
    match haystack {
        JinjaValue::List(items) => Ok(items.iter().any(|x| x.eq_val(needle))),
        JinjaValue::Map(map) => match needle {
            JinjaValue::Str(k) => Ok(map.contains_key(k)),
            _ => Ok(false),
        },
        JinjaValue::Str(s) => match needle {
            JinjaValue::Str(sub) => Ok(s.contains(sub.as_str())),
            _ => Ok(false),
        },
        JinjaValue::Undefined | JinjaValue::None => Ok(false),
        _ => Err(JinjaError::Eval(
            "right-hand side of 'in' must be a sequence, mapping, or string".into(),
        )),
    }
}

fn as_isize(v: &JinjaValue) -> Result<isize, JinjaError> {
    match v {
        JinjaValue::Int(n) => Ok(*n as isize),
        _ => Err(JinjaError::Eval(format!(
            "expected integer index, got {:?}",
            v
        ))),
    }
}

fn eval_index(target: JinjaValue, idx: JinjaValue) -> Result<JinjaValue, JinjaError> {
    match (target, idx) {
        (JinjaValue::Map(map), JinjaValue::Str(k)) => {
            Ok(map.get(&k).cloned().unwrap_or(JinjaValue::Undefined))
        }
        (JinjaValue::List(items), JinjaValue::Int(n)) => {
            let len = items.len() as i64;
            let resolved = if n < 0 { len + n } else { n };
            if resolved < 0 || resolved >= len {
                Ok(JinjaValue::Undefined)
            } else {
                Ok(items[resolved as usize].clone())
            }
        }
        (JinjaValue::Str(s), JinjaValue::Int(n)) => {
            let chars: Vec<char> = s.chars().collect();
            let len = chars.len() as i64;
            let resolved = if n < 0 { len + n } else { n };
            if resolved < 0 || resolved >= len {
                Ok(JinjaValue::Undefined)
            } else {
                Ok(JinjaValue::Str(chars[resolved as usize].to_string()))
            }
        }
        (JinjaValue::Undefined | JinjaValue::None, _) => Ok(JinjaValue::Undefined),
        (t, i) => Err(JinjaError::Eval(format!(
            "cannot index {:?} with {:?}",
            t, i
        ))),
    }
}

fn slice_indices(len: isize, start: Option<isize>, end: Option<isize>, step: isize) -> Vec<usize> {
    if step == 0 || len == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if step > 0 {
        let mut s = start.unwrap_or(0);
        if s < 0 {
            s += len;
        }
        s = s.clamp(0, len);
        let mut e = end.unwrap_or(len);
        if e < 0 {
            e += len;
        }
        e = e.clamp(0, len);
        let mut i = s;
        while i < e {
            out.push(i as usize);
            i += step;
        }
    } else {
        let mut s = start.unwrap_or(len - 1);
        if s < 0 {
            s += len;
        }
        s = s.clamp(-1, len - 1);
        let mut e = end.unwrap_or(-len - 1);
        if e < 0 {
            e += len;
        }
        e = e.clamp(-1, len - 1);
        let mut i = s;
        while i > e {
            if i >= 0 && i < len {
                out.push(i as usize);
            }
            i += step;
        }
    }
    out
}

fn eval_slice(
    target: JinjaValue,
    start: Option<isize>,
    end: Option<isize>,
    step: isize,
) -> Result<JinjaValue, JinjaError> {
    if step == 0 {
        return Err(JinjaError::Eval("slice step cannot be zero".into()));
    }
    match target {
        JinjaValue::List(items) => {
            let idxs = slice_indices(items.len() as isize, start, end, step);
            Ok(JinjaValue::List(
                idxs.into_iter().map(|i| items[i].clone()).collect(),
            ))
        }
        JinjaValue::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            let idxs = slice_indices(chars.len() as isize, start, end, step);
            let res: String = idxs.into_iter().map(|i| chars[i]).collect();
            Ok(JinjaValue::Str(res))
        }
        _ => Err(JinjaError::Eval("slicing requires list or string".into())),
    }
}

fn eval_builtin(
    name: &str,
    pos: &[JinjaValue],
    kw: &BTreeMap<String, JinjaValue>,
) -> Result<JinjaValue, JinjaError> {
    match name {
        "namespace" => Ok(JinjaValue::Map(kw.clone())),
        "raise_exception" => {
            let msg = pos
                .first()
                .map(JinjaValue::to_render_string)
                .unwrap_or_else(|| "template error".to_string());
            Err(JinjaError::Raised(msg))
        }
        "range" => {
            let (start, stop, step) = match pos.len() {
                1 => (0, as_isize(&pos[0])?, 1),
                2 => (as_isize(&pos[0])?, as_isize(&pos[1])?, 1),
                3 => (as_isize(&pos[0])?, as_isize(&pos[1])?, as_isize(&pos[2])?),
                _ => return Err(JinjaError::Eval("range() expects 1..=3 args".into())),
            };
            if step == 0 {
                return Err(JinjaError::Eval("range() step cannot be 0".into()));
            }
            let mut out = Vec::new();
            let mut cur = start;
            if step > 0 {
                while cur < stop {
                    out.push(JinjaValue::Int(cur as i64));
                    cur += step;
                }
            } else {
                while cur > stop {
                    out.push(JinjaValue::Int(cur as i64));
                    cur += step;
                }
            }
            Ok(JinjaValue::List(out))
        }
        "len" | "length" => {
            let v = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("len() expects 1 argument".into()))?;
            apply_filter(v.clone(), "length", &[], kw)
        }
        other => Err(JinjaError::Eval(format!("unknown function '{other}'"))),
    }
}

fn eval_method(
    receiver: JinjaValue,
    method: &str,
    pos: &[JinjaValue],
    _kw: &BTreeMap<String, JinjaValue>,
) -> Result<JinjaValue, JinjaError> {
    match (receiver, method) {
        (JinjaValue::Str(s), "strip" | "trim") => {
            if let Some(JinjaValue::Str(chars)) = pos.first() {
                let cs: Vec<char> = chars.chars().collect();
                Ok(JinjaValue::Str(s.trim_matches(cs.as_slice()).to_string()))
            } else {
                Ok(JinjaValue::Str(s.trim().to_string()))
            }
        }
        (JinjaValue::Str(s), "lstrip") => {
            if let Some(JinjaValue::Str(chars)) = pos.first() {
                let cs: Vec<char> = chars.chars().collect();
                Ok(JinjaValue::Str(
                    s.trim_start_matches(cs.as_slice()).to_string(),
                ))
            } else {
                Ok(JinjaValue::Str(s.trim_start().to_string()))
            }
        }
        (JinjaValue::Str(s), "rstrip") => {
            if let Some(JinjaValue::Str(chars)) = pos.first() {
                let cs: Vec<char> = chars.chars().collect();
                Ok(JinjaValue::Str(
                    s.trim_end_matches(cs.as_slice()).to_string(),
                ))
            } else {
                Ok(JinjaValue::Str(s.trim_end().to_string()))
            }
        }
        (JinjaValue::Str(s), "lower") => Ok(JinjaValue::Str(s.to_lowercase())),
        (JinjaValue::Str(s), "upper") => Ok(JinjaValue::Str(s.to_uppercase())),
        (JinjaValue::Str(s), "startswith") => {
            let pref = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("startswith expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(s.starts_with(&pref)))
        }
        (JinjaValue::Str(s), "endswith") => {
            let suf = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("endswith expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(s.ends_with(&suf)))
        }
        (JinjaValue::Str(s), "split") => {
            let parts: Vec<JinjaValue> = if let Some(sep_val) = pos.first() {
                let sep = sep_val.to_render_string();
                if let Some(JinjaValue::Int(maxsplit)) = pos.get(1) {
                    s.splitn((*maxsplit).max(0) as usize + 1, &sep)
                        .map(|p| JinjaValue::Str(p.to_string()))
                        .collect()
                } else {
                    s.split(&sep)
                        .map(|p| JinjaValue::Str(p.to_string()))
                        .collect()
                }
            } else {
                s.split_whitespace()
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            };
            Ok(JinjaValue::List(parts))
        }
        (JinjaValue::Str(s), "rsplit") => {
            let sep = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("rsplit expects separator".into()))?
                .to_render_string();
            let mut parts: Vec<JinjaValue> = if let Some(JinjaValue::Int(maxsplit)) = pos.get(1) {
                s.rsplitn((*maxsplit).max(0) as usize + 1, &sep)
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            } else {
                s.rsplit(&sep)
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            };
            parts.reverse();
            Ok(JinjaValue::List(parts))
        }
        (JinjaValue::Str(s), "replace") => {
            if pos.len() < 2 {
                return Err(JinjaError::Eval("replace expects 2 args".into()));
            }
            let old = pos[0].to_render_string();
            let new = pos[1].to_render_string();
            Ok(JinjaValue::Str(s.replace(&old, &new)))
        }
        (JinjaValue::Str(sep), "join") => {
            let Some(JinjaValue::List(items)) = pos.first() else {
                return Err(JinjaError::Eval("str.join expects a list".into()));
            };
            let parts: Vec<String> = items.iter().map(JinjaValue::to_render_string).collect();
            Ok(JinjaValue::Str(parts.join(&sep)))
        }
        (JinjaValue::Map(map), "get") => {
            let key = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("dict.get expects key".into()))?
                .to_render_string();
            let default = pos.get(1).cloned().unwrap_or(JinjaValue::None);
            Ok(map.get(&key).cloned().unwrap_or(default))
        }
        (JinjaValue::Map(map), "keys") => Ok(JinjaValue::List(
            map.into_keys().map(JinjaValue::Str).collect(),
        )),
        (JinjaValue::Map(map), "values") => Ok(JinjaValue::List(map.into_values().collect())),
        (JinjaValue::Map(map), "items") => Ok(JinjaValue::List(
            map.into_iter()
                .map(|(k, v)| JinjaValue::List(vec![JinjaValue::Str(k), v]))
                .collect(),
        )),
        (recv, m) => Err(JinjaError::Eval(format!(
            "unsupported method '.{m}' on {:?}",
            recv
        ))),
    }
}

fn apply_filter(
    val: JinjaValue,
    name: &str,
    pos: &[JinjaValue],
    kw: &BTreeMap<String, JinjaValue>,
) -> Result<JinjaValue, JinjaError> {
    match name {
        "trim" => Ok(JinjaValue::Str(val.to_render_string().trim().to_string())),
        "lower" => Ok(JinjaValue::Str(val.to_render_string().to_lowercase())),
        "upper" => Ok(JinjaValue::Str(val.to_render_string().to_uppercase())),
        "tojson" => Ok(JinjaValue::Str(val.to_json_string())),
        "safe" => Ok(val),
        "items" => match val {
            JinjaValue::Map(m) => Ok(JinjaValue::List(
                m.into_iter()
                    .map(|(k, v)| JinjaValue::List(vec![JinjaValue::Str(k), v]))
                    .collect(),
            )),
            JinjaValue::Undefined | JinjaValue::None => Ok(JinjaValue::List(Vec::new())),
            _ => Err(JinjaError::Eval("items filter expects mapping".into())),
        },
        "sort" => match val {
            JinjaValue::List(mut items) => {
                let reverse = kw.get("reverse").is_some_and(JinjaValue::is_truthy)
                    || pos.first().is_some_and(JinjaValue::is_truthy);
                let attr = kw.get("attribute").and_then(|v| match v {
                    JinjaValue::Str(s) => Some(s.as_str()),
                    _ => None,
                });
                items.sort_by(|a, b| {
                    let ka = match (attr, a) {
                        (Some(k), JinjaValue::Map(m)) => m.get(k).unwrap_or(&JinjaValue::Undefined),
                        _ => a,
                    };
                    let kb = match (attr, b) {
                        (Some(k), JinjaValue::Map(m)) => m.get(k).unwrap_or(&JinjaValue::Undefined),
                        _ => b,
                    };
                    let ord = ka.cmp_val(kb).unwrap_or(std::cmp::Ordering::Equal);
                    if reverse {
                        ord.reverse()
                    } else {
                        ord
                    }
                });
                Ok(JinjaValue::List(items))
            }
            JinjaValue::Undefined | JinjaValue::None => Ok(JinjaValue::List(Vec::new())),
            _ => Err(JinjaError::Eval("sort filter expects list".into())),
        },
        "string" => Ok(JinjaValue::Str(val.to_render_string())),
        "bool" => Ok(JinjaValue::Bool(val.is_truthy())),
        "int" => match val {
            JinjaValue::Int(n) => Ok(JinjaValue::Int(n)),
            JinjaValue::Float(f) => Ok(JinjaValue::Int(f as i64)),
            JinjaValue::Bool(b) => Ok(JinjaValue::Int(if b { 1 } else { 0 })),
            JinjaValue::Str(s) => Ok(JinjaValue::Int(s.trim().parse::<i64>().unwrap_or(0))),
            _ => Ok(JinjaValue::Int(0)),
        },
        "length" => {
            let n = match val {
                JinjaValue::Str(s) => s.chars().count(),
                JinjaValue::List(v) => v.len(),
                JinjaValue::Map(m) => m.len(),
                JinjaValue::Undefined | JinjaValue::None => 0,
                _ => return Err(JinjaError::Eval("length filter expects collection or string".into())),
            };
            Ok(JinjaValue::Int(n as i64))
        }
        "first" => match val {
            JinjaValue::List(v) => Ok(v.into_iter().next().unwrap_or(JinjaValue::Undefined)),
            JinjaValue::Str(s) => Ok(s
                .chars()
                .next()
                .map(|c| JinjaValue::Str(c.to_string()))
                .unwrap_or(JinjaValue::Undefined)),
            _ => Ok(JinjaValue::Undefined),
        },
        "last" => match val {
            JinjaValue::List(v) => Ok(v.into_iter().last().unwrap_or(JinjaValue::Undefined)),
            JinjaValue::Str(s) => Ok(s
                .chars()
                .last()
                .map(|c| JinjaValue::Str(c.to_string()))
                .unwrap_or(JinjaValue::Undefined)),
            _ => Ok(JinjaValue::Undefined),
        },
        "reverse" => match val {
            JinjaValue::List(mut v) => {
                v.reverse();
                Ok(JinjaValue::List(v))
            }
            JinjaValue::Str(s) => Ok(JinjaValue::Str(s.chars().rev().collect())),
            _ => Err(JinjaError::Eval("reverse expects list or string".into())),
        },
        "join" => {
            let sep = pos
                .first()
                .map(JinjaValue::to_render_string)
                .unwrap_or_default();
            match val {
                JinjaValue::List(items) => {
                    let parts: Vec<String> =
                        items.iter().map(JinjaValue::to_render_string).collect();
                    Ok(JinjaValue::Str(parts.join(&sep)))
                }
                _ => Err(JinjaError::Eval("join filter expects list".into())),
            }
        }
        "default" | "d" => {
            let fallback = pos
                .first()
                .cloned()
                .unwrap_or_else(|| JinjaValue::Str(String::new()));
            let boolean = pos.get(1).is_some_and(JinjaValue::is_truthy);
            if !val.is_defined() || (boolean && !val.is_truthy()) {
                Ok(fallback)
            } else {
                Ok(val)
            }
        }
        "replace" => {
            if pos.len() < 2 {
                return Err(JinjaError::Eval("replace filter expects 2 args".into()));
            }
            let old = pos[0].to_render_string();
            let new = pos[1].to_render_string();
            Ok(JinjaValue::Str(val.to_render_string().replace(&old, &new)))
        }
        "startswith" => {
            let pref = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("startswith filter expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(val.to_render_string().starts_with(&pref)))
        }
        "endswith" => {
            let suf = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("endswith filter expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(val.to_render_string().ends_with(&suf)))
        }
        "split" => {
            let s = val.to_render_string();
            let parts: Vec<JinjaValue> = if let Some(sep_val) = pos.first() {
                let sep = sep_val.to_render_string();
                s.split(&sep)
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            } else {
                s.split_whitespace()
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            };
            Ok(JinjaValue::List(parts))
        }
        "list" => match val {
            JinjaValue::List(v) => Ok(JinjaValue::List(v)),
            JinjaValue::Str(s) => Ok(JinjaValue::List(
                s.chars().map(|c| JinjaValue::Str(c.to_string())).collect(),
            )),
            JinjaValue::Map(m) => Ok(JinjaValue::List(
                m.into_keys().map(JinjaValue::Str).collect(),
            )),
            _ => Err(JinjaError::Eval("list filter expects iterable".into())),
        },
        other => Err(JinjaError::Eval(format!("unknown filter '| {other}'"))),
    }
}
