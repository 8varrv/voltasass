#[path = "../src/jinja.rs"]
mod jinja;

use jinja::{
    extract_chat_template_from_tokenizer_config, render, render_chat_template, ChatTemplateContext,
    JinjaError, JinjaValue,
};
use std::collections::BTreeMap;

/// Authentic Qwen3 chat template (with `tools`, `enable_thinking`, and `tool` role handling).
const QWEN3_TEMPLATE: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
    {%- for tool in tools %}
        {{- '\n' }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == 'user') or (message.role == 'system' and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == 'assistant' %}
        {{- '<|im_start|>assistant\n' + message.content }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {{- '\n<tool_call>\n{\"name\": \"' ~ tool_call.function.name ~ '\", \"arguments\": ' ~ (tool_call.function.arguments | tojson) ~ '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == 'tool' %}
        {%- if loop.first or (messages[loop.index0 - 1].role != 'tool') %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != 'tool') %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}"#;

/// Authentic Llama-3 Instruct chat template.
const LLAMA3_TEMPLATE: &str = r#"{{- bos_token }}
{%- for message in messages %}
    {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}"#;

/// Standard ChatML template.
const CHATML_TEMPLATE: &str = r#"{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- endif %}"#;

/// Authentic Gemma-2 / Gemma-3 chat template with role alternation check.
const GEMMA_TEMPLATE: &str = r#"{{ bos_token }}
{%- if messages[0]['role'] == 'system' %}
    {{- raise_exception('System role not supported') }}
{%- endif %}
{%- for message in messages %}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}
        {{- raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}
    {%- endif %}
    {%- if message['role'] == 'assistant' %}
        {%- set role = 'model' %}
    {%- else %}
        {%- set role = message['role'] %}
    {%- endif %}
    {{- '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<start_of_turn>model\n' }}
{%- endif %}"#;

/// Authentic Mistral Instruct v0.3 chat template with optional system prompt and tools.
const MISTRAL_TEMPLATE: &str = r#"{{- bos_token }}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content'] | trim + '\n\n' %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set system_message = '' %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if tools is defined and tools %}
    {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
{%- endif %}
{%- for message in loop_messages %}
    {%- if message['role'] == 'user' %}
        {%- if loop.first %}
            {{- '[INST] ' + system_message + message['content'] | trim + ' [/INST]' }}
        {%- else %}
            {{- '[INST] ' + message['content'] | trim + ' [/INST]' }}
        {%- endif %}
    {%- elif message['role'] == 'assistant' %}
        {{- ' ' + message['content'] | trim + eos_token }}
    {%- endif %}
{%- endfor %}"#;

#[test]
fn qwen3_with_tools_and_thinking_toggle() {
    let tool = JinjaValue::from_json_str(
        r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#,
    )
    .unwrap();

    let mut ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("system", "You are helpful."),
        ChatTemplateContext::message("user", "Weather in Shizuoka?"),
    ]);
    ctx.tools = Some(vec![tool.clone()]);
    ctx.add_generation_prompt = true;
    ctx.enable_thinking = Some(false);

    let rendered_no_think = render_chat_template(QWEN3_TEMPLATE, &ctx).unwrap();
    let expected_no_think = format!(
        "<|im_start|>system\nYou are helpful.\n\n\
# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n{}\n</tools>\n\n\
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call><|im_end|>\n\
<|im_start|>user\nWeather in Shizuoka?<|im_end|>\n\
<|im_start|>assistant\n<think>\n\n</think>\n\n",
        tool.to_json_string()
    );
    assert_eq!(rendered_no_think, expected_no_think);

    ctx.enable_thinking = Some(true);
    let rendered_think = render_chat_template(QWEN3_TEMPLATE, &ctx).unwrap();
    assert!(rendered_think.ends_with("<|im_start|>assistant\n"));
    assert!(!rendered_think.ends_with("<think>\n\n</think>\n\n"));
}

#[test]
fn qwen3_tool_response_grouping() {
    let assistant_with_call = JinjaValue::from_json_str(
        r#"{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Tokyo"}}}]}"#,
    )
    .unwrap();
    let ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("user", "Weather in Tokyo?"),
        assistant_with_call,
        ChatTemplateContext::message("tool", r#"{"temp_c":18}"#),
    ]);
    let out = render_chat_template(QWEN3_TEMPLATE, &ctx).unwrap();
    assert_eq!(
        out,
        "<|im_start|>user\nWeather in Tokyo?<|im_end|>\n\
<|im_start|>assistant\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Tokyo\"}}\n</tool_call><|im_end|>\n\
<|im_start|>user\n<tool_response>\n{\"temp_c\":18}\n</tool_response><|im_end|>\n\
<|im_start|>assistant\n"
    );
}

#[test]
fn llama3_template_exact_match() {
    let mut ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("system", "  Be concise.  "),
        ChatTemplateContext::message("user", " こんにちは "),
    ]);
    ctx.bos_token = "<|begin_of_text|>".to_string();
    ctx.add_generation_prompt = true;

    let out = render_chat_template(LLAMA3_TEMPLATE, &ctx).unwrap();
    assert_eq!(
        out,
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>\
<|start_header_id|>user<|end_header_id|>\n\nこんにちは<|eot_id|>\
<|start_header_id|>assistant<|end_header_id|>\n\n"
    );
}

#[test]
fn chatml_template_exact_match() {
    let mut ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("system", "System prompt"),
        ChatTemplateContext::message("user", "Hi"),
        ChatTemplateContext::message("assistant", "Hello!"),
        ChatTemplateContext::message("user", "How are you?"),
    ]);
    ctx.add_generation_prompt = true;

    let out = render_chat_template(CHATML_TEMPLATE, &ctx).unwrap();
    assert_eq!(
        out,
        "<|im_start|>system\nSystem prompt<|im_end|>\n\
<|im_start|>user\nHi<|im_end|>\n\
<|im_start|>assistant\nHello!<|im_end|>\n\
<|im_start|>user\nHow are you?<|im_end|>\n\
<|im_start|>assistant\n"
    );
}

#[test]
fn gemma_template_exact_match_and_role_error() {
    let mut ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("user", "  Hello Gemma  "),
        ChatTemplateContext::message("assistant", "Hi there!"),
        ChatTemplateContext::message("user", "Explain SM70."),
    ]);
    ctx.bos_token = "<bos>".to_string();
    ctx.add_generation_prompt = true;

    let out = render_chat_template(GEMMA_TEMPLATE, &ctx).unwrap();
    assert_eq!(
        out,
        "<bos><start_of_turn>user\nHello Gemma<end_of_turn>\n\
<start_of_turn>model\nHi there!<end_of_turn>\n\
<start_of_turn>user\nExplain SM70.<end_of_turn>\n\
<start_of_turn>model\n"
    );

    let bad_ctx = ChatTemplateContext::new(vec![ChatTemplateContext::message("system", "nope")]);
    let err = render_chat_template(GEMMA_TEMPLATE, &bad_ctx).unwrap_err();
    assert_eq!(err, JinjaError::Raised("System role not supported".into()));
}

#[test]
fn mistral_template_with_system_and_tools() {
    let tool = JinjaValue::from_json_str(
        r#"{"type":"function","function":{"name":"sum","parameters":{"type":"object"}}}"#,
    )
    .unwrap();
    let mut ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("system", "You are Mistral."),
        ChatTemplateContext::message("user", "Add 1 and 2"),
        ChatTemplateContext::message("assistant", "3"),
        ChatTemplateContext::message("user", "Now add 4"),
    ]);
    ctx.bos_token = "<s>".to_string();
    ctx.eos_token = "</s>".to_string();
    ctx.tools = Some(vec![tool.clone()]);

    let out = render_chat_template(MISTRAL_TEMPLATE, &ctx).unwrap();
    assert_eq!(
        out,
        format!(
            "<s>[AVAILABLE_TOOLS][{}][/AVAILABLE_TOOLS]\
[INST] You are Mistral.\n\nAdd 1 and 2 [/INST] 3</s>\
[INST] Now add 4 [/INST]",
            tool.to_json_string()
        )
    );
}

#[test]
fn tokenizer_config_extraction_and_language_features() {
    let cfg = r#"{"bos_token":"<s>","chat_template":"{%- for m in messages %}{{ loop.index0 }}:{{ m.role | upper }}={{ m.content | trim | lower }}{% if not loop.last %}|{% endif %}{%- endfor %}"}"#;
    let tpl = extract_chat_template_from_tokenizer_config(cfg).unwrap();
    let ctx = ChatTemplateContext::new(vec![
        ChatTemplateContext::message("user", "  HeLLo  "),
        ChatTemplateContext::message("assistant", "  WoRLd "),
    ]);
    assert_eq!(
        render_chat_template(&tpl, &ctx).unwrap(),
        "0:USER=hello|1:ASSISTANT=world"
    );

    // Operators, methods, filters, slicing, namespace
    let expr_tpl = r#"{%- set ns = namespace(acc='') -%}
{%- for w in text.split(',') -%}
  {%- if w.startswith('a') and ('x' not in w) -%}
    {%- set ns.acc = ns.acc ~ w.upper() ~ ':' -%}
  {%- elif w.endswith('z') or (w in allowed) -%}
    {%- set ns.acc = ns.acc + w.lower() + ';' -%}
  {%- endif -%}
{%- endfor -%}
{{ ns.acc }}|len={{ items | length }}|slice={{ items[1:3] | join('-') }}|rev={{ 'abc'[::-1] }}"#;

    let mut vars = BTreeMap::new();
    vars.insert(
        "text".to_string(),
        JinjaValue::Str("alpha,ax,Buzz,OK,nope".to_string()),
    );
    vars.insert(
        "allowed".to_string(),
        JinjaValue::List(vec![JinjaValue::Str("OK".to_string())]),
    );
    vars.insert(
        "items".to_string(),
        JinjaValue::List(vec![
            JinjaValue::Str("p0".to_string()),
            JinjaValue::Str("p1".to_string()),
            JinjaValue::Str("p2".to_string()),
            JinjaValue::Str("p3".to_string()),
        ]),
    );
    let rendered = render(expr_tpl, &vars).unwrap();
    assert_eq!(rendered, "ALPHA:buzz;ok;|len=4|slice=p1-p2|rev=cba");
}

#[test]
fn macro_tuples_loop_neighbors_filters_and_generation() {
    let tpl = r#"{%- set counter = namespace(n=0) -%}
{%- macro fmt(val, prefix='[', suffix=']') -%}
    {%- set counter.n = counter.n + 1 -%}
    {{- prefix ~ val ~ suffix -}}
{%- endmacro -%}
{%- set effort = 'xhigh' -%}
{%- if effort not in ('xhigh', 'medium', 'low') -%}BAD{%- endif -%}
{%- set rows = [{'pos': 2, 'name': 'b'}, {'pos': 0, 'name': 'a'}, {'pos': 1, 'name': 'c'}] -%}
{%- for r in rows | sort(attribute='pos') -%}
    {%- if loop.previtem -%},{%- endif -%}
    {%- generation -%}{{- fmt(r.name) -}}{%- endgeneration -%}
    {%- if not loop.last and loop.nextitem.name == 'b' -%}->{%- endif -%}
{%- endfor -%}
|n={{ counter.n }}|kv={%- for k, v in mapping | items -%}{{ k }}={{ v | tojson | safe }};{%- endfor -%}"#;

    let mut vars = BTreeMap::new();
    let mut m = BTreeMap::new();
    m.insert("a".to_string(), JinjaValue::Int(1));
    m.insert("b".to_string(), JinjaValue::Str("ok".to_string()));
    vars.insert("mapping".to_string(), JinjaValue::Map(m));

    let rendered = render(tpl, &vars).unwrap();
    assert_eq!(rendered, "[a],[c]->,[b]|n=3|kv=a=1;b=\"ok\";");
}

#[test]
fn real_qwen38_and_qwen4_gguf_templates_if_present() {
    use voltasass_server::chat::{ChatRenderOptions, ChatTemplate, ToolChoice, ToolDefinition};
    use voltasass_server::openai::Completion;
    use voltasass_engine::model::ModelType;

    let body = r#"{
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Inspect files."},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "list_dir", "arguments": "{\"path\": \".\"}"}},
                {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"Cargo.toml\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_2", "content": "[package]\nname=\"demo\""},
            {"role": "tool", "tool_call_id": "call_1", "content": "Cargo.toml\nsrc"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "list_dir", "description": "List dir", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
        ]
    }"#;

    for (path, expect_tool_tag) in [
        (r"D:\SASS\target\qwen38_tpl.jinja", "<tool_response>"),
        (r"D:\SASS\target\qwen4_tpl.jinja", "<|im_start|>tool"),
    ] {
        let Ok(tpl_str) = std::fs::read_to_string(path) else {
            continue;
        };
        let tpl = ChatTemplate {
            template: tpl_str,
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let comp = Completion::parse_with_context(body, true, ModelType::Qwen3, Some(&tpl), None)
            .unwrap_or_else(|e| panic!("failed to parse with {path}: {e}"));
        assert!(
            comp.prompt.contains("<function=list_dir>"),
            "{path} did not render native XML tool_call: {}",
            comp.prompt
        );
        assert!(
            comp.prompt.contains("<parameter=path>\n.\n</parameter>"),
            "{path} did not render XML parameter: {}",
            comp.prompt
        );
        assert!(
            comp.prompt.contains(expect_tool_tag),
            "{path} missing {expect_tool_tag}: {}",
            comp.prompt
        );
        let _ = (ChatRenderOptions::default(), ToolChoice::Auto, ToolDefinition { name: String::new(), raw_json: String::new() });
    }
}
