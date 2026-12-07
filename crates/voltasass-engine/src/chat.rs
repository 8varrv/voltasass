//! Render complete tokenizable prompts, including the next assistant header.
#[derive(Clone, Debug)]
pub struct ChatMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// Pass `Some(false)` for Qwen3's empty thinking block, `None` for Qwen2.
pub fn chatml(messages: &[ChatMessage<'_>], enable_thinking: Option<bool>) -> String {
    let bytes: usize = messages
        .iter()
        .map(|m| "<|im_start|>\n<|im_end|>\n".len() + m.role.len() + m.content.len())
        .sum();
    let mut prompt =
        String::with_capacity(bytes + "<|im_start|>assistant\n<think>\n\n</think>\n\n".len());
    for m in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(m.role);
        prompt.push('\n');
        prompt.push_str(m.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    if enable_thinking == Some(false) {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    prompt
}

pub fn llama3(messages: &[ChatMessage<'_>]) -> String {
    let mut prompt = String::from("<|begin_of_text|>");
    for m in messages {
        prompt.push_str("<|start_header_id|>");
        prompt.push_str(m.role);
        prompt.push_str("<|end_header_id|>\n\n");
        prompt.push_str(m.content.trim());
        prompt.push_str("<|eot_id|>");
    }
    prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    prompt
}

#[test]
fn templates() {
    let m = [ChatMessage {
        role: "user",
        content: "こんにちは",
    }];
    assert_eq!(
        chatml(&m, Some(false)),
        "<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert!(!chatml(&m, None).contains("<think>"));
    assert_eq!(llama3(&m),"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nこんにちは<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
}
