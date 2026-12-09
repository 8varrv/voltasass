#[path = "../src/tool_constraint.rs"]
mod tool_constraint;

use tool_constraint::{
    build_tool_constraint_from_json, ToolConstraintError, ToolConstraintPlan,
};
use voltasass_engine::structured::{parse_json, JsonValue, LogitConstraint};

const SAMPLE_TOOLS: &str = r#"[
  {
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get current weather for a city",
      "parameters": {
        "type": "object",
        "properties": {
          "city": { "type": "string", "description": "City name" },
          "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] }
        },
        "required": ["city"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "calculate",
      "description": "Evaluate arithmetic expression",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {
          "expression": { "type": "string" },
          "precision": { "type": "integer" }
        },
        "required": ["expression", "precision"]
      }
    }
  }
]"#;

#[test]
fn tool_choice_modes_and_schema_export() {
    // "none" -> Disabled
    let none_plan = build_tool_constraint_from_json(SAMPLE_TOOLS, Some(r#""none""#)).unwrap();
    assert!(matches!(none_plan, ToolConstraintPlan::Disabled));

    // "auto" -> Optional with both tools
    let auto_plan = build_tool_constraint_from_json(SAMPLE_TOOLS, Some(r#""auto""#)).unwrap();
    let ToolConstraintPlan::Optional(auto_c) = auto_plan else {
        panic!("expected Optional plan for auto");
    };
    assert_eq!(auto_c.allowed_tools(), vec!["get_weather", "calculate"]);
    assert!(auto_c.single_schema_constraint().is_none());
    assert!(auto_c.branch_constraint("get_weather").is_some());
    assert!(auto_c.branch_constraint("nonexistent").is_none());
    let exported = parse_json(&auto_c.to_json_schema_string()).unwrap();
    let JsonValue::Object(map) = exported else {
        panic!("expected object schema");
    };
    assert!(matches!(map.get("oneOf"), Some(JsonValue::Array(arr)) if arr.len() == 2));

    // "required" -> Required with both tools
    let req_plan = build_tool_constraint_from_json(SAMPLE_TOOLS, Some(r#""required""#)).unwrap();
    assert!(matches!(req_plan, ToolConstraintPlan::Required(_)));

    // Forced function -> Required with single JsonSchemaConstraint
    let forced_plan = build_tool_constraint_from_json(
        SAMPLE_TOOLS,
        Some(r#"{"type":"function","function":{"name":"get_weather"}}"#),
    )
    .unwrap();
    let ToolConstraintPlan::Required(forced_c) = forced_plan else {
        panic!("expected Required plan for forced function");
    };
    assert_eq!(forced_c.allowed_tools(), vec!["get_weather"]);
    assert!(forced_c.single_schema_constraint().is_some());

    // Unknown function in tool_choice returns error
    let err = build_tool_constraint_from_json(
        SAMPLE_TOOLS,
        Some(r#"{"type":"function","function":{"name":"does_not_exist"}}"#),
    )
    .unwrap_err();
    assert!(matches!(err, ToolConstraintError::InvalidToolChoice(_)));
}

#[test]
fn masks_invalid_function_names_missing_required_and_type_mismatches() {
    let plan = build_tool_constraint_from_json(SAMPLE_TOOLS, Some(r#""required""#)).unwrap();
    let c = plan.constraint().unwrap();

    // 1. Invalid function name is masked to -inf; valid names survive
    let vocab_names = ["get_weather", "calculate", "delete_all", "get_time"];
    let mut logits = [1.0f32; 4];
    c.mask_logits(r#"{"name":""#, &vocab_names, &mut logits);
    assert!(logits[0].is_finite(), "get_weather must be allowed");
    assert!(logits[1].is_finite(), "calculate must be allowed");
    assert!(logits[2].is_infinite() && logits[2].is_sign_negative(), "delete_all must be masked");
    assert!(logits[3].is_infinite() && logits[3].is_sign_negative(), "get_time must be masked");

    // 2. Missing required argument: closing '}' before required 'city' must be masked
    let vocab_after_args_open = ["}", r#""city""#, r#""unit""#, r#""expression""#];
    let mut logits = [1.0f32; 4];
    c.mask_logits(
        r#"{"name":"get_weather","arguments":{"#,
        &vocab_after_args_open,
        &mut logits,
    );
    assert!(logits[0].is_infinite(), "empty arguments missing required 'city' must be masked");
    assert!(logits[1].is_finite(), "'city' must be allowed");
    assert!(logits[2].is_finite(), "optional 'unit' must be allowed");
    assert!(
        logits[3].is_infinite(),
        "'expression' belongs to calculate, not get_weather"
    );

    // Also closing '}' after only optional 'unit' without required 'city' must be masked
    let vocab_after_unit = ["}", ","];
    let mut logits = [1.0f32; 2];
    c.mask_logits(
        r#"{"name":"get_weather","arguments":{"unit":"celsius""#,
        &vocab_after_unit,
        &mut logits,
    );
    assert!(logits[0].is_infinite(), "cannot close arguments without required 'city'");
    assert!(logits[1].is_finite(), "comma to continue with 'city' must be allowed");

    // 3. Invalid enum value for 'unit' must be masked
    let vocab_units = ["celsius", "fahrenheit", "kelvin"];
    let mut logits = [1.0f32; 3];
    c.mask_logits(
        r#"{"name":"get_weather","arguments":{"city":"Shizuoka","unit":""#,
        &vocab_units,
        &mut logits,
    );
    assert!(logits[0].is_finite());
    assert!(logits[1].is_finite());
    assert!(logits[2].is_infinite(), "'kelvin' is not in enum");

    // 4. Type mismatch: calculate.precision must be integer (not string, not float, not boolean)
    let vocab_prec = ["2", r#""2""#, "2.5", "true", "null"];
    let mut logits = [1.0f32; 5];
    c.mask_logits(
        r#"{"name":"calculate","arguments":{"expression":"1+1","precision":"#,
        &vocab_prec,
        &mut logits,
    );
    assert!(logits[0].is_finite(), "integer 2 must be allowed");
    assert!(logits[1].is_infinite(), "string \"2\" must be masked");
    assert!(logits[2].is_infinite(), "float 2.5 must be masked for integer field");
    assert!(logits[3].is_infinite(), "boolean true must be masked");
    assert!(logits[4].is_infinite(), "null must be masked");
}

#[test]
fn accepts_only_valid_complete_tool_call_json() {
    let plan = build_tool_constraint_from_json(SAMPLE_TOOLS, Some(r#""required""#)).unwrap();
    let c = plan.constraint().unwrap();

    // Valid calls
    assert!(c.is_complete(r#"{"name":"get_weather","arguments":{"city":"Shizuoka"}}"#));
    assert!(c.is_complete(
        r#"{"name":"get_weather","arguments":{"city":"Tokyo","unit":"celsius"}}"#
    ));
    assert!(c.is_complete(
        r#"{"name":"calculate","arguments":{"expression":"(2+3)*4","precision":2}}"#
    ));

    // Invalid calls: wrong tool name, missing required field, wrong type, extra field
    assert!(!c.is_complete(r#"{"name":"unknown_fn","arguments":{}}"#));
    assert!(!c.is_complete(r#"{"name":"get_weather","arguments":{}}"#));
    assert!(!c.is_complete(r#"{"name":"get_weather","arguments":{"city":123}}"#));
    assert!(!c.is_complete(
        r#"{"name":"get_weather","arguments":{"city":"Tokyo","extra":"nope"}}"#
    ));
    assert!(!c.is_complete(r#"{"name":"calculate","arguments":{"expression":"1+1"}}"#));
    assert!(!c.is_complete(
        r#"{"name":"calculate","arguments":{"expression":"1+1","precision":"high"}}"#
    ));

    // Forced function rejects the other valid tool
    let forced = build_tool_constraint_from_json(
        SAMPLE_TOOLS,
        Some(r#"{"type":"function","function":{"name":"calculate"}}"#),
    )
    .unwrap();
    let fc = forced.constraint().unwrap();
    assert!(fc.is_complete(
        r#"{"name":"calculate","arguments":{"expression":"6*7","precision":0}}"#
    ));
    assert!(!fc.is_complete(r#"{"name":"get_weather","arguments":{"city":"Shizuoka"}}"#));
}
