//! Automatic JSON Schema & `LogitConstraint` generator for OpenAI Tool Calling.
//!
//! Translates OpenAI `tools` (`type: "function"`) and `tool_choice`
//! (`"auto"`, `"none"`, `"required"`, `{"type":"function","function":{"name":"..."}}`)
//! into strict per-tool `JsonSchema` / `JsonSchemaConstraint` validators that only
//! permit valid `{"name": "<fn>", "arguments": { ... }}` payloads.
//!
//! Zero external crate dependencies (uses `voltasass_engine::structured`).

use std::collections::BTreeMap;
use std::fmt;
use voltasass_engine::structured::{
    parse_json, JsonSchema, JsonSchemaConstraint, JsonValue, LogitConstraint,
};

/// Errors produced when parsing tool definitions or generating constraints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolConstraintError {
    InvalidJson(String),
    InvalidTool(String),
    InvalidToolChoice(String),
    UnsupportedSchema(String),
}

impl fmt::Display for ToolConstraintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(m) => write!(f, "invalid JSON: {m}"),
            Self::InvalidTool(m) => write!(f, "invalid tool definition: {m}"),
            Self::InvalidToolChoice(m) => write!(f, "invalid tool_choice: {m}"),
            Self::UnsupportedSchema(m) => write!(f, "unsupported parameter schema: {m}"),
        }
    }
}

impl std::error::Error for ToolConstraintError {}

/// Parsed OpenAI function tool specification.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: Option<String>,
    pub parameters: JsonSchema,
    pub raw_parameters: Option<JsonValue>,
    pub strict: bool,
}

/// Parsed OpenAI `tool_choice` directive.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoiceSpec {
    #[default]
    Auto,
    None,
    Required,
    Function(String),
}

/// Resulting constraint policy for the decoding engine.
#[derive(Debug, Clone)]
pub enum ToolConstraintPlan {
    /// Tool calling is disabled (`tool_choice: "none"` or empty `tools`).
    Disabled,
    /// Model may emit plain text or enter tool-calling mode (`tool_choice: "auto"`).
    /// When a `<tool_call>` tag is opened, apply the enclosed constraint.
    Optional(ToolCallConstraint),
    /// Model must emit a valid tool call JSON (`tool_choice: "required"` or forced function).
    Required(ToolCallConstraint),
}

impl ToolConstraintPlan {
    pub fn constraint(&self) -> Option<&ToolCallConstraint> {
        match self {
            Self::Disabled => None,
            Self::Optional(c) | Self::Required(c) => Some(c),
        }
    }
}

#[derive(Debug, Clone)]
struct ToolBranch {
    tool_name: String,
    constraint: JsonSchemaConstraint,
    raw_parameters: Option<JsonValue>,
}

/// Constrained-decoding validator for `{"name": "<tool>", "arguments": { ... }}`.
///
/// Supports both single-tool (forced or 1-tool catalog) and multi-tool catalogs by
/// evaluating the disjunction of per-tool `JsonSchemaConstraint` branches, ensuring
/// `"arguments"` is always validated against the exact schema of the chosen `"name"`.
#[derive(Debug, Clone)]
pub struct ToolCallConstraint {
    branches: Vec<ToolBranch>,
}

impl ToolCallConstraint {
    /// Allowed tool names under this constraint.
    pub fn allowed_tools(&self) -> Vec<&str> {
        self.branches.iter().map(|b| b.tool_name.as_str()).collect()
    }

    /// Returns the underlying `JsonSchemaConstraint` directly when exactly one
    /// tool is active (e.g. `tool_choice: {"type":"function","function":{"name":...}}`).
    pub fn single_schema_constraint(&self) -> Option<&JsonSchemaConstraint> {
        if self.branches.len() == 1 {
            Some(&self.branches[0].constraint)
        } else {
            None
        }
    }

    /// Returns the per-tool `JsonSchemaConstraint` for a specific function name.
    pub fn branch_constraint(&self, name: &str) -> Option<&JsonSchemaConstraint> {
        self.branches
            .iter()
            .find(|b| b.tool_name == name)
            .map(|b| &b.constraint)
    }

    /// Exports a standard JSON Schema document (`JsonValue`) describing all valid
    /// tool call payloads (single object schema or `oneOf` across tools).
    pub fn to_json_schema_value(&self) -> JsonValue {
        if self.branches.len() == 1 {
            return branch_to_json_schema_value(&self.branches[0]);
        }
        let mut root = BTreeMap::new();
        root.insert(
            "oneOf".to_string(),
            JsonValue::Array(
                self.branches
                    .iter()
                    .map(branch_to_json_schema_value)
                    .collect(),
            ),
        );
        JsonValue::Object(root)
    }

    /// Serializes `to_json_schema_value()` into compact JSON.
    pub fn to_json_schema_string(&self) -> String {
        self.to_json_schema_value().to_json_string()
    }
}

impl LogitConstraint for ToolCallConstraint {
    fn is_prefix_valid(&self, text: &str) -> bool {
        self.branches
            .iter()
            .any(|b| b.constraint.is_prefix_valid(text))
    }

    fn is_complete(&self, text: &str) -> bool {
        self.branches.iter().any(|b| b.constraint.is_complete(text))
    }

    fn non_ascii_boundaries(&self) -> Option<Vec<u32>> {
        let mut bounds = Vec::new();
        for b in &self.branches {
            if let Some(sub) = b.constraint.non_ascii_boundaries() {
                bounds.extend(sub);
            }
        }
        Some(bounds)
    }

    fn mask_logits(&self, prefix: &str, vocab_tokens: &[&str], logits: &mut [f32]) {
        if self.branches.len() == 1 {
            self.branches[0]
                .constraint
                .mask_logits(prefix, vocab_tokens, logits);
            return;
        }
        let mut ascii = [None; 128];
        let mut buf = String::with_capacity(prefix.len() + 32);
        buf.push_str(prefix);
        for (token, logit) in vocab_tokens.iter().zip(logits.iter_mut()) {
            if !logit.is_finite() {
                continue;
            }
            buf.truncate(prefix.len());
            if let Some(&first) = token.as_bytes().first().filter(|b| b.is_ascii()) {
                let valid = *ascii[first as usize].get_or_insert_with(|| {
                    buf.push(char::from(first));
                    self.is_prefix_valid(&buf)
                });
                if !valid {
                    *logit = f32::NEG_INFINITY;
                    continue;
                }
                if token.len() == 1 {
                    continue;
                }
                buf.truncate(prefix.len());
            }
            buf.push_str(token);
            if !self.is_prefix_valid(&buf) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

/// Parses an OpenAI `tools` JSON array string.
pub fn parse_tools_json(tools_json: &str) -> Result<Vec<ToolSpec>, ToolConstraintError> {
    let val = parse_json(tools_json).map_err(ToolConstraintError::InvalidJson)?;
    parse_tools_value(&val)
}

/// Parses an OpenAI `tools` `JsonValue` array.
pub fn parse_tools_value(val: &JsonValue) -> Result<Vec<ToolSpec>, ToolConstraintError> {
    let JsonValue::Array(items) = val else {
        return Err(ToolConstraintError::InvalidTool(
            "tools must be a JSON array".into(),
        ));
    };
    let mut specs = Vec::with_capacity(items.len());
    for item in items {
        let JsonValue::Object(obj) = item else {
            return Err(ToolConstraintError::InvalidTool(
                "tool entry must be an object".into(),
            ));
        };
        match obj.get("type") {
            Some(JsonValue::String(t)) if t == "function" => {}
            _ => {
                return Err(ToolConstraintError::InvalidTool(
                    "tool.type must be \"function\"".into(),
                ))
            }
        }
        let Some(JsonValue::Object(func)) = obj.get("function") else {
            return Err(ToolConstraintError::InvalidTool(
                "missing tool.function object".into(),
            ));
        };
        let name = match func.get("name") {
            Some(JsonValue::String(s)) if !s.is_empty() => s.clone(),
            _ => {
                return Err(ToolConstraintError::InvalidTool(
                    "tool.function.name must be a non-empty string".into(),
                ))
            }
        };
        let description = match func.get("description") {
            Some(JsonValue::String(s)) => Some(s.clone()),
            None | Some(JsonValue::Null) => None,
            _ => {
                return Err(ToolConstraintError::InvalidTool(
                    "tool.function.description must be a string".into(),
                ))
            }
        };
        let strict = match func.get("strict") {
            Some(JsonValue::Bool(b)) => *b,
            None | Some(JsonValue::Null) => false,
            _ => {
                return Err(ToolConstraintError::InvalidTool(
                    "tool.function.strict must be a boolean".into(),
                ))
            }
        };
        let (parameters, raw_parameters) = match func.get("parameters") {
            Some(p) => (json_value_to_schema(p, strict)?, Some(p.clone())),
            None => (
                JsonSchema::Object {
                    properties: BTreeMap::new(),
                    required: Vec::new(),
                    additional_properties: !strict,
                },
                None,
            ),
        };
        specs.push(ToolSpec {
            name,
            description,
            parameters,
            raw_parameters,
            strict,
        });
    }
    Ok(specs)
}

/// Parses an OpenAI `tool_choice` JSON string (`"auto"`, `"none"`, `"required"`,
/// or `{"type":"function","function":{"name":"..."}}`).
pub fn parse_tool_choice_json(
    choice_json: &str,
    tools: &[ToolSpec],
) -> Result<ToolChoiceSpec, ToolConstraintError> {
    let val = parse_json(choice_json).map_err(ToolConstraintError::InvalidJson)?;
    parse_tool_choice_value(&val, tools)
}

/// Parses an OpenAI `tool_choice` `JsonValue`.
pub fn parse_tool_choice_value(
    val: &JsonValue,
    tools: &[ToolSpec],
) -> Result<ToolChoiceSpec, ToolConstraintError> {
    match val {
        JsonValue::Null => Ok(ToolChoiceSpec::Auto),
        JsonValue::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoiceSpec::Auto),
            "none" => Ok(ToolChoiceSpec::None),
            "required" => {
                if tools.is_empty() {
                    return Err(ToolConstraintError::InvalidToolChoice(
                        "tool_choice 'required' requires non-empty tools".into(),
                    ));
                }
                Ok(ToolChoiceSpec::Required)
            }
            other => Err(ToolConstraintError::InvalidToolChoice(format!(
                "unsupported tool_choice string '{other}'"
            ))),
        },
        JsonValue::Object(obj) => {
            match obj.get("type") {
                Some(JsonValue::String(t)) if t == "function" => {}
                _ => {
                    return Err(ToolConstraintError::InvalidToolChoice(
                        "tool_choice.type must be \"function\"".into(),
                    ))
                }
            }
            let Some(JsonValue::Object(func)) = obj.get("function") else {
                return Err(ToolConstraintError::InvalidToolChoice(
                    "missing tool_choice.function object".into(),
                ));
            };
            let name = match func.get("name") {
                Some(JsonValue::String(s)) if !s.is_empty() => s.clone(),
                _ => {
                    return Err(ToolConstraintError::InvalidToolChoice(
                        "tool_choice.function.name must be a non-empty string".into(),
                    ))
                }
            };
            if !tools.iter().any(|t| t.name == name) {
                return Err(ToolConstraintError::InvalidToolChoice(format!(
                    "tool_choice references unknown function '{name}'"
                )));
            }
            Ok(ToolChoiceSpec::Function(name))
        }
        _ => Err(ToolConstraintError::InvalidToolChoice(
            "tool_choice must be string, object, or null".into(),
        )),
    }
}

/// Builds a `ToolConstraintPlan` from parsed `tools` and `tool_choice`.
pub fn build_tool_constraint_plan(
    tools: &[ToolSpec],
    choice: &ToolChoiceSpec,
) -> Result<ToolConstraintPlan, ToolConstraintError> {
    if tools.is_empty() || matches!(choice, ToolChoiceSpec::None) {
        return Ok(ToolConstraintPlan::Disabled);
    }

    let active_tools: Vec<&ToolSpec> = match choice {
        ToolChoiceSpec::Function(target) => {
            let found = tools.iter().find(|t| t.name == *target).ok_or_else(|| {
                ToolConstraintError::InvalidToolChoice(format!(
                    "unknown function '{target}' in tool_choice"
                ))
            })?;
            vec![found]
        }
        ToolChoiceSpec::Auto | ToolChoiceSpec::Required => tools.iter().collect(),
        ToolChoiceSpec::None => unreachable!(),
    };

    let branches = active_tools
        .into_iter()
        .map(|tool| {
            let mut props = BTreeMap::new();
            props.insert(
                "name".to_string(),
                JsonSchema::Enum(vec![JsonValue::String(tool.name.clone())]),
            );
            props.insert("arguments".to_string(), tool.parameters.clone());
            let envelope = JsonSchema::Object {
                properties: props,
                required: vec!["name".to_string(), "arguments".to_string()],
                additional_properties: false,
            };
            ToolBranch {
                tool_name: tool.name.clone(),
                constraint: JsonSchemaConstraint::new(envelope),
                raw_parameters: tool.raw_parameters.clone(),
            }
        })
        .collect();

    let constraint = ToolCallConstraint { branches };
    match choice {
        ToolChoiceSpec::Auto => Ok(ToolConstraintPlan::Optional(constraint)),
        ToolChoiceSpec::Required | ToolChoiceSpec::Function(_) => {
            Ok(ToolConstraintPlan::Required(constraint))
        }
        ToolChoiceSpec::None => unreachable!(),
    }
}

/// Convenience entry point parsing raw JSON strings for `tools` and optional `tool_choice`.
pub fn build_tool_constraint_from_json(
    tools_json: &str,
    tool_choice_json: Option<&str>,
) -> Result<ToolConstraintPlan, ToolConstraintError> {
    let tools = parse_tools_json(tools_json)?;
    let choice = match tool_choice_json {
        Some(s) => parse_tool_choice_json(s, &tools)?,
        None => ToolChoiceSpec::Auto,
    };
    build_tool_constraint_plan(&tools, &choice)
}

/// Converts a JSON Schema object (`JsonValue`) into `voltasass_engine::structured::JsonSchema`.
pub fn json_value_to_schema(
    value: &JsonValue,
    default_strict: bool,
) -> Result<JsonSchema, ToolConstraintError> {
    let JsonValue::Object(obj) = value else {
        return Err(ToolConstraintError::UnsupportedSchema(
            "schema must be a JSON object".into(),
        ));
    };

    let ty = match obj.get("type") {
        None => None,
        Some(JsonValue::String(s)) => Some(s.as_str()),
        Some(_) => {
            return Err(ToolConstraintError::UnsupportedSchema(
                "schema.type must be a string".into(),
            ))
        }
    };

    let base = match ty {
        Some("object") => {
            let mut properties = BTreeMap::new();
            if let Some(p) = obj.get("properties") {
                let JsonValue::Object(pmap) = p else {
                    return Err(ToolConstraintError::UnsupportedSchema(
                        "properties must be an object".into(),
                    ));
                };
                for (k, v) in pmap {
                    properties.insert(k.clone(), json_value_to_schema(v, default_strict)?);
                }
            }
            let mut required = Vec::new();
            if let Some(r) = obj.get("required") {
                let JsonValue::Array(rarr) = r else {
                    return Err(ToolConstraintError::UnsupportedSchema(
                        "required must be an array".into(),
                    ));
                };
                for item in rarr {
                    let JsonValue::String(s) = item else {
                        return Err(ToolConstraintError::UnsupportedSchema(
                            "required entries must be strings".into(),
                        ));
                    };
                    required.push(s.clone());
                }
            }
            let additional_properties = match obj.get("additionalProperties") {
                None => !default_strict,
                Some(JsonValue::Bool(b)) => *b,
                Some(_) => {
                    return Err(ToolConstraintError::UnsupportedSchema(
                        "additionalProperties must be a boolean".into(),
                    ))
                }
            };
            JsonSchema::Object {
                properties,
                required,
                additional_properties,
            }
        }
        Some("array") => {
            let items = match obj.get("items") {
                Some(it) => Box::new(json_value_to_schema(it, default_strict)?),
                None => Box::new(JsonSchema::Any),
            };
            let min_items = parse_opt_usize(obj.get("minItems"), "minItems")?;
            let max_items = parse_opt_usize(obj.get("maxItems"), "maxItems")?;
            if let (Some(lo), Some(hi)) = (min_items, max_items) {
                if lo > hi {
                    return Err(ToolConstraintError::UnsupportedSchema(
                        "minItems cannot exceed maxItems".into(),
                    ));
                }
            }
            JsonSchema::Array {
                items,
                min_items,
                max_items,
            }
        }
        Some("string") => JsonSchema::String,
        Some("integer") => JsonSchema::Integer,
        Some("number") => JsonSchema::Number,
        Some("boolean") => JsonSchema::Boolean,
        Some("null") => JsonSchema::Null,
        None => JsonSchema::Any,
        Some(other) => {
            return Err(ToolConstraintError::UnsupportedSchema(format!(
                "unsupported JSON Schema type '{other}'"
            )))
        }
    };

    if let Some(enum_val) = obj.get("enum") {
        let JsonValue::Array(values) = enum_val else {
            return Err(ToolConstraintError::UnsupportedSchema(
                "enum must be an array".into(),
            ));
        };
        let checker = JsonSchemaConstraint::new(base);
        let filtered: Vec<JsonValue> = values
            .iter()
            .filter(|v| checker.is_complete(&v.to_json_string()))
            .cloned()
            .collect();
        if filtered.is_empty() {
            return Err(ToolConstraintError::UnsupportedSchema(
                "enum has no values matching schema type".into(),
            ));
        }
        return Ok(JsonSchema::Enum(filtered));
    }

    Ok(base)
}

fn parse_opt_usize(
    v: Option<&JsonValue>,
    field: &str,
) -> Result<Option<usize>, ToolConstraintError> {
    match v {
        None => Ok(None),
        Some(JsonValue::Integer(n)) if *n >= 0 => Ok(Some(*n as usize)),
        _ => Err(ToolConstraintError::UnsupportedSchema(format!(
            "{field} must be a non-negative integer"
        ))),
    }
}

fn branch_to_json_schema_value(branch: &ToolBranch) -> JsonValue {
    let mut name_prop = BTreeMap::new();
    name_prop.insert("type".to_string(), JsonValue::String("string".to_string()));
    name_prop.insert(
        "enum".to_string(),
        JsonValue::Array(vec![JsonValue::String(branch.tool_name.clone())]),
    );

    let args_val = branch
        .raw_parameters
        .clone()
        .unwrap_or_else(|| schema_to_json_value(branch.constraint.schema()));

    let mut props = BTreeMap::new();
    props.insert("name".to_string(), JsonValue::Object(name_prop));
    props.insert("arguments".to_string(), args_val);

    let mut obj = BTreeMap::new();
    obj.insert("type".to_string(), JsonValue::String("object".to_string()));
    obj.insert("properties".to_string(), JsonValue::Object(props));
    obj.insert(
        "required".to_string(),
        JsonValue::Array(vec![
            JsonValue::String("name".to_string()),
            JsonValue::String("arguments".to_string()),
        ]),
    );
    obj.insert(
        "additionalProperties".to_string(),
        JsonValue::Bool(false),
    );
    JsonValue::Object(obj)
}

fn schema_to_json_value(schema: &JsonSchema) -> JsonValue {
    let mut obj = BTreeMap::new();
    match schema {
        JsonSchema::Object {
            properties,
            required,
            additional_properties,
        } => {
            obj.insert("type".to_string(), JsonValue::String("object".to_string()));
            let props = properties
                .iter()
                .map(|(k, v)| (k.clone(), schema_to_json_value(v)))
                .collect();
            obj.insert("properties".to_string(), JsonValue::Object(props));
            if !required.is_empty() {
                obj.insert(
                    "required".to_string(),
                    JsonValue::Array(
                        required
                            .iter()
                            .map(|r| JsonValue::String(r.clone()))
                            .collect(),
                    ),
                );
            }
            obj.insert(
                "additionalProperties".to_string(),
                JsonValue::Bool(*additional_properties),
            );
        }
        JsonSchema::String => {
            obj.insert("type".to_string(), JsonValue::String("string".to_string()));
        }
        JsonSchema::Integer => {
            obj.insert("type".to_string(), JsonValue::String("integer".to_string()));
        }
        JsonSchema::Number => {
            obj.insert("type".to_string(), JsonValue::String("number".to_string()));
        }
        JsonSchema::Boolean => {
            obj.insert("type".to_string(), JsonValue::String("boolean".to_string()));
        }
        JsonSchema::Null => {
            obj.insert("type".to_string(), JsonValue::String("null".to_string()));
        }
        JsonSchema::Array {
            items,
            min_items,
            max_items,
        } => {
            obj.insert("type".to_string(), JsonValue::String("array".to_string()));
            obj.insert("items".to_string(), schema_to_json_value(items));
            if let Some(n) = min_items {
                obj.insert("minItems".to_string(), JsonValue::Integer(*n as i64));
            }
            if let Some(n) = max_items {
                obj.insert("maxItems".to_string(), JsonValue::Integer(*n as i64));
            }
        }
        JsonSchema::Enum(vals) => {
            obj.insert("enum".to_string(), JsonValue::Array(vals.clone()));
        }
        JsonSchema::Any => {}
    }
    JsonValue::Object(obj)
}
