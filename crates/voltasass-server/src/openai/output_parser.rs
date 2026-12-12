use crate::json::quote;
use crate::prod_middleware::OpenAiToolCall;
use voltasass_engine::structured::{JsonValue, ParsedEvent, ParsedToolCall};

pub(super) struct Response {
    // Common fields, excluding braces.
    pub(super) metadata: String,
}
impl Response {
    pub(super) fn frame(&self, choice: &str, finish: &str, extra: &str) -> String {
        format!(
            r#"{{{},"choices":[{{"index":0,{choice},"finish_reason":{finish}}}]{extra}}}"#,
            self.metadata
        )
    }
}

/// Routes ordinary and speculative text through the same chat formatter. While
/// inside a tool block, closing delimiters are active only outside JSON strings.
#[derive(Default, Copy, Clone, PartialEq)]
enum Channel {
    #[default]
    Content,
    Reasoning,
    Tool,
}
#[derive(Default)]
pub(super) struct ChatOutputParser {
    channel: Channel,
    pending: String,
    tool_payload: String,
    in_string: bool,
    escaped: bool,
    next_tool_id: usize,
}
impl ChatOutputParser {
    pub(super) fn push(&mut self, text: &str, mut emit: impl FnMut(ParsedEvent<'_>) -> bool) -> bool {
        self.pending.push_str(text);
        let mut pos = 0;
        loop {
            let tags: &[(&str, Channel)] = match self.channel {
                Channel::Content => &[
                    ("<think>", Channel::Reasoning),
                    ("<tool_call>", Channel::Tool),
                ],
                Channel::Reasoning => &[("</think>", Channel::Content)],
                Channel::Tool => &[("</tool_call>", Channel::Content)],
            };
            let rest = &self.pending[pos..];
            let hit = if self.channel == Channel::Tool {
                let (tag, to) = tags[0];
                let first_non_ws = self
                    .tool_payload
                    .bytes()
                    .chain(rest.bytes())
                    .find(|b| !b.is_ascii_whitespace());
                if first_non_ws == Some(b'<') {
                    // Qwen3.5/3.8 XML `<function=...><parameter=...>` format: quotes inside
                    // parameter bodies are literal text, not JSON string delimiters.
                    rest.find(tag).map(|i| (i, tag, to))
                } else {
                    let mut found = None;
                    for (i, b) in rest.bytes().enumerate() {
                        if self.escaped {
                            self.escaped = false;
                        } else if self.in_string && b == b'\\' {
                            self.escaped = true;
                        } else if b == b'"' {
                            self.in_string = !self.in_string;
                        } else if !self.in_string && b == b'<' && rest[i..].starts_with(tag) {
                            found = Some((i, tag, to));
                            break;
                        }
                    }
                    found
                }
            } else {
                tags.iter()
                    .filter_map(|&(tag, to)| rest.find(tag).map(|n| (n, tag, to)))
                    .min_by_key(|h| h.0)
            };
            let cut = hit.map_or_else(
                || {
                    if self.channel == Channel::Tool && self.in_string {
                        return rest.len();
                    }
                    let hold = tags
                        .iter()
                        .map(|(tag, _)| {
                            (1..tag.len())
                                .rev()
                                .find(|&n| rest.ends_with(&tag[..n]))
                                .unwrap_or(0)
                        })
                        .max()
                        .unwrap_or(0);
                    rest.len() - hold
                },
                |h| h.0,
            );
            let piece = &rest[..cut];
            if !piece.is_empty() {
                let ok = match self.channel {
                    Channel::Content => emit(ParsedEvent::Content(piece)),
                    Channel::Reasoning => emit(ParsedEvent::Reasoning(piece)),
                    Channel::Tool => {
                        self.tool_payload.push_str(piece);
                        true
                    }
                };
                if !ok {
                    return false;
                }
            }
            pos += cut;
            let Some((_, tag, to)) = hit else { break };
            if self.channel == Channel::Tool {
                self.in_string = false;
                self.escaped = false;
                let payload = std::mem::take(&mut self.tool_payload);
                if let Some(call) = parse_tool_payload(&payload, &mut self.next_tool_id) {
                    if !emit(ParsedEvent::ToolCall(call)) {
                        return false;
                    }
                } else if !emit(ParsedEvent::Content("<tool_call>"))
                    || !emit(ParsedEvent::Content(&payload))
                    || !emit(ParsedEvent::Content(tag))
                {
                    return false;
                }
            }
            self.channel = to;
            pos += tag.len();
        }
        self.pending.drain(..pos);
        true
    }
    pub(super) fn finish(&mut self, mut emit: impl FnMut(ParsedEvent<'_>) -> bool) -> bool {
        let tail = std::mem::take(&mut self.pending);
        match self.channel {
            Channel::Content => tail.is_empty() || emit(ParsedEvent::Content(&tail)),
            Channel::Reasoning => tail.is_empty() || emit(ParsedEvent::Reasoning(&tail)),
            Channel::Tool => {
                emit(ParsedEvent::Content("<tool_call>"))
                    && emit(ParsedEvent::Content(&self.tool_payload))
                    && emit(ParsedEvent::Content(&tail))
            }
        }
    }
}

fn parse_xml_tool_payload(payload: &str, next_id: &mut usize) -> Option<ParsedToolCall> {
    let trimmed = payload.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let body = &rest[name_end + 1..];
    let body = match body.rfind("</function>") {
        Some(end) => &body[..end],
        None => body,
    };
    let mut args = std::collections::BTreeMap::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_eq = &cursor[p_start + "<parameter=".len()..];
        let key_end = after_eq.find('>')?;
        let key = after_eq[..key_end].trim().to_owned();
        let val_start = &after_eq[key_end + 1..];
        let val_end = val_start.find("</parameter>")?;
        let mut raw_val = &val_start[..val_end];
        raw_val = raw_val
            .strip_prefix("\r\n")
            .or_else(|| raw_val.strip_prefix('\n'))
            .unwrap_or(raw_val);
        raw_val = raw_val
            .strip_suffix("\r\n")
            .or_else(|| raw_val.strip_suffix('\n'))
            .unwrap_or(raw_val);
        let jval = match voltasass_engine::structured::parse_json(raw_val.trim()) {
            Ok(
                v @ (JsonValue::Bool(_)
                | JsonValue::Null
                | JsonValue::Integer(_)
                | JsonValue::Number(_)),
            ) if !raw_val.contains('\n') => v,
            _ => JsonValue::String(raw_val.to_owned()),
        };
        args.insert(key, jval);
        cursor = &val_start[val_end + "</parameter>".len()..];
    }
    let id = format!("call_{next_id}");
    *next_id += 1;
    Some(ParsedToolCall {
        id,
        name: name.to_owned(),
        arguments_json: JsonValue::Object(args).to_json_string(),
    })
}

pub(super) fn parse_tool_payload(payload: &str, next_id: &mut usize) -> Option<ParsedToolCall> {
    if let Ok(JsonValue::Object(mut object)) =
        voltasass_engine::structured::parse_json(payload.trim())
    {
        if let Some(JsonValue::String(name)) = object.remove("name") {
            let id = match object.remove("id") {
                Some(JsonValue::String(id)) if !id.is_empty() => id,
                _ => {
                    let id = format!("call_{next_id}");
                    *next_id += 1;
                    id
                }
            };
            let arguments_json = match object.remove("arguments") {
                Some(JsonValue::String(s)) => s,
                Some(value) => value.to_json_string(),
                None => "{}".into(),
            };
            return Some(ParsedToolCall {
                id,
                name,
                arguments_json,
            });
        }
    }
    parse_xml_tool_payload(payload, next_id)
}

#[derive(Default)]
pub(super) struct ChatOutput {
    pub(super) content: String,
    pub(super) reasoning: String,
    calls: Vec<String>,
    pub(super) structured_calls: Vec<OpenAiToolCall>,
    pub(super) num_calls: usize,
}
impl ChatOutput {
    pub(super) fn accept(
        &mut self,
        event: voltasass_engine::structured::ParsedEvent<'_>,
        stream: bool,
    ) -> Option<String> {
        use voltasass_engine::structured::ParsedEvent::*;
        let field = match event {
            Content(s) => {
                if !stream {
                    self.content.push_str(s);
                    return None;
                }
                format!(r#""content":{}"#, quote(s))
            }
            Reasoning(s) => {
                if !stream {
                    self.reasoning.push_str(s);
                    return None;
                }
                format!(r#""reasoning_content":{}"#, quote(s))
            }
            ToolCall(call) => {
                let index = self.num_calls;
                self.num_calls += 1;
                let fields = format!(
                    r#""id":{},"type":"function","function":{{"name":{},"arguments":{}}}"#,
                    quote(&call.id),
                    quote(&call.name),
                    quote(&call.arguments_json)
                );
                if !stream {
                    self.structured_calls.push(OpenAiToolCall {
                        id: call.id,
                        name: call.name,
                        arguments: call.arguments_json,
                    });
                    self.calls.push(format!("{{{fields}}}"));
                    return None;
                }
                format!(r#""tool_calls":[{{"index":{index},{fields}}}]"#)
            }
        };
        Some(format!(r#""delta":{{{field}}}"#))
    }
    pub(super) fn message(&self) -> String {
        let mut fields = format!(
            r#""role":"assistant","content":{}"#,
            if self.content.is_empty() && !self.calls.is_empty() {
                "null".into()
            } else {
                quote(&self.content)
            }
        );
        if !self.reasoning.is_empty() {
            fields.push_str(&format!(
                r#","reasoning_content":{}"#,
                quote(&self.reasoning)
            ));
        }
        if !self.calls.is_empty() {
            fields.push_str(&format!(r#","tool_calls":[{}]"#, self.calls.join(",")));
        }
        format!(r#""message":{{{fields}}}"#)
    }
}
