//! Chat template rendering with per-request `enable_thinking` control,
//! automatic Jinja2 template rendering (`tokenizer_config.json` / GGUF
//! `tokenizer.chat_template`) with fallback to built-in `chatml()` / `llama3()`,
//! and automatic OpenAI `tools` / `tool_choice` prompt injection.
use crate::jinja::{
    extract_chat_template_from_tokenizer_config, render_chat_template, ChatTemplateContext,
    JinjaValue,
};
use crate::json::Json;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use voltasass_engine::{chat as engine_chat, chat::ChatMessage, model::ModelType};

/// Loaded Jinja2 chat template with optional BOS/EOS tokens from
/// `tokenizer_config.json` or GGUF `tokenizer.chat_template`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatTemplate {
    pub template: String,
    pub bos_token: String,
    pub eos_token: String,
}

fn extract_token_field(obj: &std::collections::BTreeMap<String, Json>, key: &str) -> String {
    match obj.get(key) {
        Some(Json::String(s)) => s.clone(),
        Some(Json::Object(inner)) => inner
            .get("content")
            .and_then(|v| v.text().ok())
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    }
}

impl ChatTemplate {
    /// Parses `chat_template` (plus optional `bos_token` / `eos_token`) from a
    /// `tokenizer_config.json` string.
    pub fn from_tokenizer_config_str(json_str: &str) -> Option<Self> {
        let template = extract_chat_template_from_tokenizer_config(json_str).ok()?;
        if template.trim().is_empty() {
            return None;
        }
        let (bos_token, eos_token) = match crate::json::parse(json_str).ok().and_then(|j| {
            j.object()
                .ok()
                .map(|o| (extract_token_field(o, "bos_token"), extract_token_field(o, "eos_token")))
        }) {
            Some(pair) => pair,
            None => (String::new(), String::new()),
        };
        Some(Self {
            template,
            bos_token,
            eos_token,
        })
    }

    /// Loads `tokenizer_config.json` from a model directory if present.
    pub fn load_from_model_dir(dir: &Path) -> Option<Self> {
        let path = dir.join("tokenizer_config.json");
        let text = std::fs::read_to_string(path).ok()?;
        Self::from_tokenizer_config_str(&text)
    }

    /// Extracts `tokenizer.chat_template` from a GGUF file's metadata header.
    pub fn load_from_gguf(path: &Path) -> Option<Self> {
        let file = File::open(path).ok()?;
        let mut r = BufReader::new(file);
        let template = read_gguf_chat_template(&mut r).ok()??;
        if template.trim().is_empty() {
            return None;
        }
        Some(Self {
            template,
            bos_token: String::new(),
            eos_token: String::new(),
        })
    }
}

fn read_u32_le(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut impl Read) -> io::Result<String> {
    let len = read_u64_le(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF string too large",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8"))
}

fn skip_exact(r: &mut impl Read, mut n: u64) -> io::Result<()> {
    let mut sink = [0u8; 4096];
    while n > 0 {
        let step = (n as usize).min(sink.len());
        r.read_exact(&mut sink[..step])?;
        n -= step as u64;
    }
    Ok(())
}

fn skip_gguf_value(r: &mut impl Read, val_type: u32) -> io::Result<()> {
    match val_type {
        0 | 1 | 7 => skip_exact(r, 1),       // UINT8, INT8, BOOL
        2 | 3 => skip_exact(r, 2),           // UINT16, INT16
        4 | 5 | 6 => skip_exact(r, 4),       // UINT32, INT32, FLOAT32
        8 => {
            let len = read_u64_le(r)?;
            skip_exact(r, len)
        }
        9 => {
            // ARRAY: elem_type (u32), count (u64), elems...
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            for _ in 0..count {
                skip_gguf_value(r, elem_type)?;
            }
            Ok(())
        }
        10 | 11 | 12 => skip_exact(r, 8), // UINT64, INT64, FLOAT64
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unknown GGUF value type",
        )),
    }
}

fn read_gguf_chat_template(r: &mut impl Read) -> io::Result<Option<String>> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Ok(None);
    }
    let version = read_u32_le(r)?;
    if version < 2 {
        return Ok(None);
    }
    let _tensor_count = read_u64_le(r)?;
    let kv_count = read_u64_le(r)?;
    for _ in 0..kv_count {
        let key = read_gguf_string(r)?;
        let val_type = read_u32_le(r)?;
        if key == "tokenizer.chat_template" && val_type == 8 {
            return Ok(Some(read_gguf_string(r)?));
        }
        skip_gguf_value(r, val_type)?;
    }
    Ok(None)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDefinition {
    pub name: String,
    pub raw_json: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Function(String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatRenderOptions {
    /// Per-request Qwen3 thinking switch.
    /// `None` preserves default behavior (`Some(false)` for `ModelType::Qwen3`).
    pub enable_thinking: Option<bool>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
}

pub fn parse_tools(value: &Json) -> Result<Vec<ToolDefinition>, &'static str> {
    let arr = value.array()?;
    let mut tools = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.object()?;
        let kind = obj.get("type").ok_or("missing tool type")?.text()?;
        if kind != "function" {
            return Err("unsupported tool type");
        }
        let func = obj.get("function").ok_or("missing tool function")?.object()?;
        let name = func.get("name").ok_or("missing tool function name")?.text()?;
        if name.is_empty() {
            return Err("empty tool function name");
        }
        tools.push(ToolDefinition {
            name: name.to_owned(),
            raw_json: item.to_json_string(),
        });
    }
    Ok(tools)
}

pub fn parse_tool_choice(
    value: &Json,
    tools: &[ToolDefinition],
) -> Result<ToolChoice, &'static str> {
    match value {
        Json::Null => Ok(ToolChoice::Auto),
        Json::String(s) => match s.as_str() {
            "none" => Ok(ToolChoice::None),
            "auto" => Ok(ToolChoice::Auto),
            "required" => {
                if tools.is_empty() {
                    return Err("tool_choice 'required' requires non-empty tools");
                }
                Ok(ToolChoice::Required)
            }
            _ => Err("unsupported tool_choice string"),
        },
        Json::Object(obj) => {
            let kind = obj.get("type").ok_or("missing tool_choice type")?.text()?;
            if kind != "function" {
                return Err("unsupported tool_choice type");
            }
            let name = obj
                .get("function")
                .ok_or("missing tool_choice function")?
                .object()?
                .get("name")
                .ok_or("missing tool_choice function name")?
                .text()?;
            if name.is_empty() {
                return Err("empty tool_choice function name");
            }
            if !tools.iter().any(|t| t.name == name) {
                return Err("tool_choice references unknown function");
            }
            Ok(ToolChoice::Function(name.to_owned()))
        }
        _ => Err("invalid tool_choice"),
    }
}

pub fn format_tools_block(tools: &[ToolDefinition], choice: &ToolChoice) -> Option<String> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return None;
    }
    let mut out = String::from(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for tool in tools {
        out.push_str(&tool.raw_json);
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );
    match choice {
        ToolChoice::Required => {
            out.push_str("\n\nYou must call at least one of the provided tools.");
        }
        ToolChoice::Function(name) => {
            out.push_str(&format!("\n\nYou must call the function \"{name}\"."));
        }
        ToolChoice::Auto | ToolChoice::None => {}
    }
    Some(out)
}

pub fn render_chat(
    messages: &[ChatMessage<'_>],
    kind: ModelType,
    opts: &ChatRenderOptions,
) -> String {
    render_chat_with_template(messages, kind, opts, None)
}

pub fn render_chat_with_template(
    messages: &[ChatMessage<'_>],
    kind: ModelType,
    opts: &ChatRenderOptions,
    template: Option<&ChatTemplate>,
) -> String {
    let jinja_msgs: Vec<JinjaValue> = messages
        .iter()
        .map(|m| ChatTemplateContext::message(m.role, m.content))
        .collect();
    render_chat_with_jinja_messages(messages, &jinja_msgs, kind, opts, template)
}

/// Renders chat messages using `template` with structured `jinja_messages`
/// (preserving `tool_calls` and `tool_call_id` for native Jinja tool-calling
/// templates), falling back to built-in `chatml()` / `llama3()` using `messages`.
pub fn render_chat_with_jinja_messages(
    messages: &[ChatMessage<'_>],
    jinja_messages: &[JinjaValue],
    kind: ModelType,
    opts: &ChatRenderOptions,
    template: Option<&ChatTemplate>,
) -> String {
    if let Some(tpl) = template {
        let mut ctx = ChatTemplateContext::new(jinja_messages.to_vec());
        ctx.bos_token = tpl.bos_token.clone();
        ctx.eos_token = tpl.eos_token.clone();
        ctx.add_generation_prompt = true;
        ctx.enable_thinking = match kind {
            ModelType::Qwen3 => opts.enable_thinking.or(Some(false)),
            _ => opts.enable_thinking,
        };
        if !opts.tools.is_empty() && !matches!(opts.tool_choice, ToolChoice::None) {
            let parsed_tools: Vec<JinjaValue> = opts
                .tools
                .iter()
                .filter_map(|t| JinjaValue::from_json_str(&t.raw_json).ok())
                .collect();
            if !parsed_tools.is_empty() {
                ctx.tools = Some(parsed_tools);
            }
        }
        match render_chat_template(&tpl.template, &ctx) {
            Ok(rendered) if !rendered.is_empty() => return rendered,
            Ok(_) => {}
            Err(e) => {
                eprintln!("[chat] jinja template evaluation failed, falling back: {e}");
            }
        }
    }

    let tools_block = format_tools_block(&opts.tools, &opts.tool_choice);
    let mut merged_system = String::new();
    let owned_messages: Vec<ChatMessage<'_>> = if let Some(block) = &tools_block {
        if let Some(first) = messages
            .first()
            .filter(|m| matches!(m.role, "system" | "developer"))
        {
            if first.content.is_empty() {
                merged_system.push_str(block);
            } else {
                merged_system.push_str(first.content);
                merged_system.push_str("\n\n");
                merged_system.push_str(block);
            }
            let mut v = Vec::with_capacity(messages.len());
            v.push(ChatMessage {
                role: first.role,
                content: &merged_system,
            });
            v.extend_from_slice(&messages[1..]);
            v
        } else {
            let mut v = Vec::with_capacity(messages.len() + 1);
            v.push(ChatMessage {
                role: "system",
                content: block,
            });
            v.extend_from_slice(messages);
            v
        }
    } else {
        messages.to_vec()
    };

    match kind {
        ModelType::Llama => engine_chat::llama3(&owned_messages),
        ModelType::Qwen3 => {
            engine_chat::chatml(&owned_messages, opts.enable_thinking.or(Some(false)))
        }
        _ => engine_chat::chatml(&owned_messages, opts.enable_thinking),
    }
}
