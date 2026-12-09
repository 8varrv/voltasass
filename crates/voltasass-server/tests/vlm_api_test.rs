//! Unit tests for OpenAI-compatible multimodal Chat Completions parsing,
//! pure-Rust Base64 decoding, and image placeholder token expansion.
//!
//! Run with:
//!   $env:CARGO_TARGET_DIR = "D:\SASS\target-sub-vlm"
//!   cargo test -p voltasass-server --test vlm_api_test -- --nocapture

#[allow(dead_code)]
#[path = "../src/json.rs"]
mod json;
#[path = "../src/vlm_api.rs"]
mod vlm_api;

use vlm_api::*;

#[test]
fn test_base64_roundtrip_and_errors() {
    for input in [
        b"".as_slice(),
        b"f",
        b"fo",
        b"foo",
        b"foob",
        b"fooba",
        b"foobar",
        &[0u8, 1, 2, 127, 128, 254, 255],
    ] {
        let enc = encode_base64(input);
        let dec = decode_base64(&enc).unwrap();
        assert_eq!(dec, input);
    }

    // Whitespace tolerance
    let with_ws = "Zm9v\r\n  YmFy\t";
    assert_eq!(decode_base64(with_ws).unwrap(), b"foobar");

    // Invalid inputs
    assert!(matches!(
        decode_base64("abc"),
        Err(VlmApiError::InvalidBase64(_))
    ));
    assert!(matches!(
        decode_base64("ab=c"),
        Err(VlmApiError::InvalidBase64(_))
    ));
    assert!(matches!(
        decode_base64("!!!!"),
        Err(VlmApiError::InvalidBase64(_))
    ));
}

#[test]
fn test_parse_plain_and_multipart_messages() {
    let raw_ppm = b"P6\n1 1\n255\n\xff\x00\x80";
    let b64_ppm = encode_base64(raw_ppm);
    let req = format!(
        r#"{{
            "model": "qwen-vl",
            "messages": [
                {{"role": "system", "content": "You are a vision assistant."}},
                {{
                    "role": "user",
                    "content": [
                        {{"type": "text", "text": "Describe this image: "}},
                        {{
                            "type": "image_url",
                            "image_url": {{
                                "url": "data:image/x-portable-pixmap;base64,{b64_ppm}",
                                "detail": "high"
                            }}
                        }},
                        {{"type": "text", "text": " and compare with "}},
                        {{
                            "type": "image_url",
                            "image_url": {{
                                "url": "https://example.com/sample.png",
                                "detail": "low"
                            }}
                        }}
                    ]
                }}
            ]
        }}"#
    );

    let msgs = parse_chat_request_messages(&req).unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(
        msgs[0].parts,
        vec![ContentPart::Text("You are a vision assistant.".into())]
    );
    assert_eq!(msgs[1].role, "user");
    assert_eq!(msgs[1].parts.len(), 4);
    assert_eq!(msgs[1].image_count(), 2);

    match &msgs[1].parts[1] {
        ContentPart::ImageUrl {
            source: ImageSource::DataUri { mime_type, bytes },
            detail,
        } => {
            assert_eq!(mime_type, "image/x-portable-pixmap");
            assert_eq!(bytes.as_slice(), raw_ppm);
            assert_eq!(*detail, ImageDetail::High);
        }
        other => panic!("unexpected part: {other:?}"),
    }

    match &msgs[1].parts[3] {
        ContentPart::ImageUrl {
            source: ImageSource::RemoteUrl(url),
            detail,
        } => {
            assert_eq!(url, "https://example.com/sample.png");
            assert_eq!(*detail, ImageDetail::Low);
        }
        other => panic!("unexpected part: {other:?}"),
    }
}

#[test]
fn test_placeholder_expansion_and_chatml_rendering() {
    let png_stub = [0x89u8, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let b64 = encode_base64(&png_stub);
    let req = format!(
        r#"{{
            "messages": [
                {{
                    "role": "user",
                    "content": [
                        {{"type": "image_url", "image_url": {{"url": "data:image/png;base64,{b64}"}}}},
                        {{"type": "text", "text": "What is shown?"}}
                    ]
                }}
            ]
        }}"#
    );

    let msgs = parse_chat_request_messages(&req).unwrap();
    let tpl = VisionPlaceholderTemplate::qwen_vl();

    // Mismatched count fails cleanly
    assert!(matches!(
        expand_image_placeholders(&msgs, &[4, 4], &tpl),
        Err(VlmApiError::ImageCountMismatch {
            expected: 1,
            actual: 2
        })
    ));

    let expanded = expand_image_placeholders(&msgs, &[4], &tpl).unwrap();
    assert_eq!(expanded.images.len(), 1);
    assert_eq!(expanded.images[0].num_tokens, 4);
    assert_eq!(expanded.images[0].detail, ImageDetail::Auto);
    assert_eq!(
        expanded.messages[0].content,
        "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>What is shown?"
    );

    let prompt = render_multimodal_chatml(&expanded, true);
    assert!(prompt.starts_with("<|im_start|>user\n<|vision_start|><|image_pad|>"));
    assert!(prompt.ends_with("What is shown?<|im_end|>\n<|im_start|>assistant\n"));
}

#[test]
fn test_invalid_multimodal_payloads_rejected() {
    // Non-image data URI
    let bad_mime = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:text/plain;base64,SGVsbG8="}}]}]}"#;
    assert!(matches!(
        parse_chat_request_messages(bad_mime),
        Err(VlmApiError::InvalidImageUrl(_))
    ));

    // Invalid detail value
    let bad_detail = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png","detail":"ultra"}}]}]}"#;
    assert!(matches!(
        parse_chat_request_messages(bad_detail),
        Err(VlmApiError::InvalidImageUrl(_))
    ));

    // Unsupported part type
    let bad_part = r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"x"}]}]}"#;
    assert!(matches!(
        parse_chat_request_messages(bad_part),
        Err(VlmApiError::InvalidMessage(_))
    ));
}
