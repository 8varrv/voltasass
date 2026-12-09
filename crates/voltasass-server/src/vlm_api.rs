//! OpenAI-compatible Multimodal / VLM Chat Completions request parser,
//! pure-Rust Base64 / Data-URI decoder, and image placeholder token expansion.

use std::{error::Error, fmt};
use crate::json::{parse, Json};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VlmApiError {
    InvalidJson(String),
    InvalidMessage(String),
    InvalidImageUrl(String),
    InvalidBase64(String),
    ImageCountMismatch { expected: usize, actual: usize },
}

impl fmt::Display for VlmApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(s) => write!(f, "invalid JSON: {s}"),
            Self::InvalidMessage(s) => write!(f, "invalid message: {s}"),
            Self::InvalidImageUrl(s) => write!(f, "invalid image_url: {s}"),
            Self::InvalidBase64(s) => write!(f, "invalid base64: {s}"),
            Self::ImageCountMismatch { expected, actual } => write!(
                f,
                "image count mismatch: messages contain {expected} images, got {actual} token counts"
            ),
        }
    }
}

impl Error for VlmApiError {}

// ============================================================================
// Pure-Rust Base64 Decoder & Encoder (RFC 4648)
// ============================================================================

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// Decode standard (or URL-safe) Base64, ignoring ASCII whitespace.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, VlmApiError> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err(VlmApiError::InvalidBase64(format!(
            "base64 length {} is not a multiple of 4",
            clean.len()
        )));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let num_chunks = clean.len() / 4;
    for (idx, chunk) in clean.chunks_exact(4).enumerate() {
        let is_last = idx + 1 == num_chunks;
        let a = b64_val(chunk[0])
            .ok_or_else(|| VlmApiError::InvalidBase64("invalid base64 character".into()))?;
        let b = b64_val(chunk[1])
            .ok_or_else(|| VlmApiError::InvalidBase64("invalid base64 character".into()))?;
        match (chunk[2], chunk[3]) {
            (b'=', b'=') => {
                if !is_last {
                    return Err(VlmApiError::InvalidBase64("padding before end".into()));
                }
                out.push((a << 2) | (b >> 4));
            }
            (c_byte, b'=') => {
                if !is_last {
                    return Err(VlmApiError::InvalidBase64("padding before end".into()));
                }
                let c = b64_val(c_byte)
                    .ok_or_else(|| VlmApiError::InvalidBase64("invalid base64 character".into()))?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            }
            (b'=', _) => {
                return Err(VlmApiError::InvalidBase64("malformed base64 padding".into()));
            }
            (c_byte, d_byte) => {
                let c = b64_val(c_byte)
                    .ok_or_else(|| VlmApiError::InvalidBase64("invalid base64 character".into()))?;
                let d = b64_val(d_byte)
                    .ok_or_else(|| VlmApiError::InvalidBase64("invalid base64 character".into()))?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

/// Encode bytes as standard Base64 with `=` padding.
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

// ============================================================================
// OpenAI-Compatible Multimodal Message Parser
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageDetail {
    #[default]
    Auto,
    Low,
    High,
}

impl ImageDetail {
    fn parse(s: &str) -> Result<Self, VlmApiError> {
        match s {
            "auto" => Ok(Self::Auto),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            other => Err(VlmApiError::InvalidImageUrl(format!(
                "unsupported image_url.detail '{other}' (expected auto|low|high)"
            ))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageSource {
    DataUri { mime_type: String, bytes: Vec<u8> },
    RemoteUrl(String),
}

/// Parse an `image_url.url` string into either a decoded `data:image/...;base64,...` payload
/// or an external `http(s)://` URL reference.
pub fn parse_image_url(url: &str) -> Result<ImageSource, VlmApiError> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or_else(|| {
            VlmApiError::InvalidImageUrl("data URI missing ',' separator".into())
        })?;
        let parts: Vec<&str> = meta.split(';').collect();
        let mime = parts.first().copied().unwrap_or("");
        if !mime.starts_with("image/") {
            return Err(VlmApiError::InvalidImageUrl(format!(
                "data URI MIME type '{mime}' must start with 'image/'"
            )));
        }
        if !parts.iter().any(|&p| p.eq_ignore_ascii_case("base64")) {
            return Err(VlmApiError::InvalidImageUrl(
                "only base64-encoded image data URIs are supported".into(),
            ));
        }
        let bytes = decode_base64(payload)?;
        Ok(ImageSource::DataUri {
            mime_type: mime.to_owned(),
            bytes,
        })
    } else if url.starts_with("http://") || url.starts_with("https://") {
        Ok(ImageSource::RemoteUrl(url.to_owned()))
    } else {
        Err(VlmApiError::InvalidImageUrl(
            "image_url.url must be a data:image/...;base64,... URI or http(s):// URL".into(),
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    ImageUrl {
        source: ImageSource,
        detail: ImageDetail,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MessageToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultimodalMessage {
    pub role: String,
    pub parts: Vec<ContentPart>,
    pub tool_calls: Vec<MessageToolCall>,
    pub tool_call_id: Option<String>,
}

impl MultimodalMessage {
    pub fn image_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|p| matches!(p, ContentPart::ImageUrl { .. }))
            .count()
    }
}

/// Parse an OpenAI-compatible `messages` JSON array where each `message.content` may be
/// either a plain JSON string or a multipart array of `{"type":"text",...}` and
/// `{"type":"image_url","image_url":{"url":...,"detail":...}}` objects.
pub fn parse_multimodal_messages(messages_json: &Json) -> Result<Vec<MultimodalMessage>, VlmApiError> {
    let arr = messages_json
        .array()
        .map_err(|e| VlmApiError::InvalidMessage(e.into()))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item
            .object()
            .map_err(|e| VlmApiError::InvalidMessage(e.into()))?;
        let role = obj
            .get("role")
            .ok_or_else(|| VlmApiError::InvalidMessage("missing role".into()))?
            .text()
            .map_err(|e| VlmApiError::InvalidMessage(e.into()))?
            .to_owned();
        if role.is_empty() {
            return Err(VlmApiError::InvalidMessage("empty role".into()));
        }
        let mut tool_calls = Vec::new();
        if let Some(tc_val) = obj.get("tool_calls").filter(|v| !matches!(v, Json::Null)) {
            let tc_arr = tc_val
                .array()
                .map_err(|_| VlmApiError::InvalidMessage("tool_calls must be array".into()))?;
            for tc in tc_arr {
                let tc_obj = tc
                    .object()
                    .map_err(|_| VlmApiError::InvalidMessage("tool_call must be object".into()))?;
                let id = tc_obj
                    .get("id")
                    .and_then(|v| v.text().ok())
                    .map(str::to_owned);
                let func_obj = match tc_obj.get("function") {
                    Some(f) => f.object().map_err(|_| {
                        VlmApiError::InvalidMessage("tool_call.function must be object".into())
                    })?,
                    None => tc_obj,
                };
                let name = func_obj
                    .get("name")
                    .ok_or_else(|| {
                        VlmApiError::InvalidMessage("tool_call missing function.name".into())
                    })?
                    .text()
                    .map_err(|e| VlmApiError::InvalidMessage(e.into()))?
                    .to_owned();
                let arguments = match func_obj.get("arguments") {
                    None | Some(Json::Null) => "{}".to_owned(),
                    Some(Json::String(s)) => s.clone(),
                    Some(other) => other.to_json_string(),
                };
                tool_calls.push(MessageToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }
        let tool_call_id = obj
            .get("tool_call_id")
            .and_then(|v| v.text().ok())
            .map(str::to_owned);
        let content = match obj.get("content") {
            Some(v) => v,
            None if !tool_calls.is_empty() || role == "assistant" => &Json::Null,
            None => return Err(VlmApiError::InvalidMessage("missing content".into())),
        };
        let parts = match content {
            Json::String(s) => vec![ContentPart::Text(s.clone())],
            Json::Null => Vec::new(),
            Json::Array(elems) => {
                let mut parsed = Vec::with_capacity(elems.len());
                for elem in elems {
                    let part_obj = elem
                        .object()
                        .map_err(|e| VlmApiError::InvalidMessage(e.into()))?;
                    let kind = part_obj
                        .get("type")
                        .ok_or_else(|| VlmApiError::InvalidMessage("content part missing type".into()))?
                        .text()
                        .map_err(|e| VlmApiError::InvalidMessage(e.into()))?;
                    match kind {
                        "text" => {
                            let text = part_obj
                                .get("text")
                                .ok_or_else(|| {
                                    VlmApiError::InvalidMessage("text part missing text".into())
                                })?
                                .text()
                                .map_err(|e| VlmApiError::InvalidMessage(e.into()))?;
                            parsed.push(ContentPart::Text(text.to_owned()));
                        }
                        "image_url" => {
                            let img_val = part_obj.get("image_url").ok_or_else(|| {
                                VlmApiError::InvalidImageUrl(
                                    "image_url part missing image_url field".into(),
                                )
                            })?;
                            let (url, detail) = match img_val {
                                Json::String(s) => (s.as_str(), ImageDetail::Auto),
                                Json::Object(img_obj) => {
                                    let u = img_obj
                                        .get("url")
                                        .ok_or_else(|| {
                                            VlmApiError::InvalidImageUrl(
                                                "image_url object missing url".into(),
                                            )
                                        })?
                                        .text()
                                        .map_err(|e| VlmApiError::InvalidImageUrl(e.into()))?;
                                    let d = match img_obj.get("detail") {
                                        None | Some(Json::Null) => ImageDetail::Auto,
                                        Some(v) => ImageDetail::parse(
                                            v.text()
                                                .map_err(|e| VlmApiError::InvalidImageUrl(e.into()))?,
                                        )?,
                                    };
                                    (u, d)
                                }
                                _ => {
                                    return Err(VlmApiError::InvalidImageUrl(
                                        "image_url must be object or string".into(),
                                    ));
                                }
                            };
                            let source = parse_image_url(url)?;
                            parsed.push(ContentPart::ImageUrl { source, detail });
                        }
                        other => {
                            return Err(VlmApiError::InvalidMessage(format!(
                                "unsupported content part type '{other}'"
                            )));
                        }
                    }
                }
                parsed
            }
            _ => {
                return Err(VlmApiError::InvalidMessage(
                    "message.content must be string, array, or null".into(),
                ));
            }
        };
        out.push(MultimodalMessage {
            role,
            parts,
            tool_calls,
            tool_call_id,
        });
    }
    Ok(out)
}

/// Convenience helper to parse an entire Chat Completions JSON request string and extract
/// its `messages` array.
pub fn parse_chat_request_messages(json_body: &str) -> Result<Vec<MultimodalMessage>, VlmApiError> {
    let root = parse(json_body).map_err(|e| VlmApiError::InvalidJson(e.into()))?;
    let obj = root
        .object()
        .map_err(|e| VlmApiError::InvalidJson(e.into()))?;
    let msgs = obj
        .get("messages")
        .ok_or_else(|| VlmApiError::InvalidMessage("missing messages field".into()))?;
    parse_multimodal_messages(msgs)
}

// ============================================================================
// Image Placeholder Token Expansion
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionPlaceholderTemplate {
    pub vision_start: String,
    pub image_pad: String,
    pub vision_end: String,
}

impl Default for VisionPlaceholderTemplate {
    fn default() -> Self {
        Self::qwen_vl()
    }
}

impl VisionPlaceholderTemplate {
    pub fn qwen_vl() -> Self {
        Self {
            vision_start: "<|vision_start|>".into(),
            image_pad: "<|image_pad|>".into(),
            vision_end: "<|vision_end|>".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedImageRef {
    pub message_index: usize,
    pub image_index: usize,
    pub num_tokens: usize,
    pub detail: ImageDetail,
    pub source: ImageSource,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedMultimodalConversation {
    pub messages: Vec<ExpandedMessage>,
    pub images: Vec<ExpandedImageRef>,
}

/// Expand every `ContentPart::ImageUrl` into `<|vision_start|><|image_pad|>...<|vision_end|>`
/// using the caller-provided visual token count per image.
pub fn expand_image_placeholders(
    messages: &[MultimodalMessage],
    image_token_counts: &[usize],
    tpl: &VisionPlaceholderTemplate,
) -> Result<ExpandedMultimodalConversation, VlmApiError> {
    let total_images: usize = messages.iter().map(MultimodalMessage::image_count).sum();
    if total_images != image_token_counts.len() {
        return Err(VlmApiError::ImageCountMismatch {
            expected: total_images,
            actual: image_token_counts.len(),
        });
    }

    let mut expanded_msgs = Vec::with_capacity(messages.len());
    let mut images = Vec::with_capacity(total_images);
    let mut img_cursor = 0usize;

    for (msg_idx, msg) in messages.iter().enumerate() {
        let mut text = String::new();
        for part in &msg.parts {
            match part {
                ContentPart::Text(s) => text.push_str(s),
                ContentPart::ImageUrl { source, detail } => {
                    let count = image_token_counts[img_cursor];
                    text.push_str(&tpl.vision_start);
                    for _ in 0..count {
                        text.push_str(&tpl.image_pad);
                    }
                    text.push_str(&tpl.vision_end);
                    images.push(ExpandedImageRef {
                        message_index: msg_idx,
                        image_index: img_cursor,
                        num_tokens: count,
                        detail: *detail,
                        source: source.clone(),
                    });
                    img_cursor += 1;
                }
            }
        }
        expanded_msgs.push(ExpandedMessage {
            role: msg.role.clone(),
            content: text,
        });
    }

    Ok(ExpandedMultimodalConversation {
        messages: expanded_msgs,
        images,
    })
}

/// Render an expanded multimodal conversation in Qwen ChatML format.
pub fn render_multimodal_chatml(
    conv: &ExpandedMultimodalConversation,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    for msg in &conv.messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}
