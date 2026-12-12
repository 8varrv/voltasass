//! Pure-Rust Jinja2 subset interpreter for GGUF `tokenizer.chat_template`
//! and `tokenizer_config.json` chat template rendering.
//!
//! Zero external crate dependencies (standard library + `voltasass_engine::structured`).

use std::collections::BTreeMap;
use std::fmt;
use voltasass_engine::structured::{parse_json, JsonValue};

mod eval;
mod lexer;
mod parser;

use eval::{eval_stmts, Env};
use lexer::tokenize_template;
use parser::parse_blocks;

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
