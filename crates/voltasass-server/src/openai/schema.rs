use crate::json::Json;
use voltasass_engine::structured::{JsonSchema, JsonSchemaConstraint, JsonValue, LogitConstraint};

fn enum_value(value: &Json) -> Result<JsonValue, &'static str> {
    Ok(match value {
        Json::Null => JsonValue::Null,
        Json::Bool(b) => JsonValue::Bool(*b),
        Json::String(s) => JsonValue::String(s.clone()),
        Json::Number(n) => {
            voltasass_engine::structured::parse_json(n).map_err(|_| "invalid enum number")?
        }
        Json::Array(a) => JsonValue::Array(a.iter().map(enum_value).collect::<Result<_, _>>()?),
        Json::Object(o) => JsonValue::Object(
            o.iter()
                .map(|(k, v)| Ok((k.clone(), enum_value(v)?)))
                .collect::<Result<_, &'static str>>()?,
        ),
    })
}

fn schema(value: &Json) -> Result<JsonSchema, &'static str> {
    let o = value.object()?;
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "type"
                | "properties"
                | "required"
                | "additionalProperties"
                | "items"
                | "minItems"
                | "maxItems"
                | "enum"
                | "description"
                | "title"
                | "$schema"
        )
    }) {
        return Err("unsupported JSON schema keyword");
    }
    let ty = o.get("type").map(Json::text).transpose()?;
    let base = match ty {
        Some("object") => {
            let mut properties = std::collections::BTreeMap::new();
            if let Some(p) = o.get("properties") {
                for (k, v) in p.object()? {
                    properties.insert(k.clone(), schema(v)?);
                }
            }
            let mut required = Vec::new();
            if let Some(r) = o.get("required") {
                for v in r.array()? {
                    required.push(v.text()?.to_owned());
                }
            }
            let additional_properties = match o.get("additionalProperties") {
                None => true,
                Some(Json::Bool(b)) => *b,
                _ => return Err("additionalProperties must be boolean"),
            };
            if !additional_properties && required.iter().any(|k| !properties.contains_key(k)) {
                return Err("unknown required property");
            }
            JsonSchema::Object {
                properties,
                required,
                additional_properties,
            }
        }
        Some("array") => {
            let bound = |key| {
                o.get(key)
                    .map(|v| {
                        v.number()?
                            .parse::<usize>()
                            .map_err(|_| "invalid array bound")
                    })
                    .transpose()
            };
            let min_items = bound("minItems")?;
            let max_items = bound("maxItems")?;
            if min_items.zip(max_items).is_some_and(|(min, max)| min > max) {
                return Err("invalid array bounds");
            }
            let items = Box::new(
                o.get("items")
                    .map(schema)
                    .transpose()?
                    .unwrap_or(JsonSchema::Any),
            );
            JsonSchema::Array {
                items,
                min_items,
                max_items,
            }
        }
        Some("integer") => JsonSchema::Integer,
        Some("number") => JsonSchema::Number,
        Some("boolean") => JsonSchema::Boolean,
        Some("string") => JsonSchema::String,
        Some("null") => JsonSchema::Null,
        None if o
            .keys()
            .all(|k| matches!(k.as_str(), "enum" | "description" | "title" | "$schema")) =>
        {
            JsonSchema::Any
        }
        _ => return Err("unsupported or missing schema type"),
    };
    if let Some(v) = o.get("enum") {
        let accepts = JsonSchemaConstraint::new(base);
        let values = v
            .array()?
            .iter()
            .map(enum_value)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|v| accepts.is_complete(&v.to_json_string()))
            .collect::<Vec<_>>();
        if values.is_empty() {
            return Err("empty enum");
        }
        return Ok(JsonSchema::Enum(values));
    }
    Ok(base)
}

pub(super) fn response_format(v: &Json) -> Result<Option<JsonSchemaConstraint>, &'static str> {
    let obj = v.object()?;
    let s = match obj
        .get("type")
        .ok_or("missing response_format type")?
        .text()?
    {
        "text" => return Ok(None),
        "json_object" => JsonSchema::Object {
            properties: Default::default(),
            required: vec![],
            additional_properties: true,
        },
        "json_schema" => schema(
            obj.get("json_schema")
                .ok_or("missing json_schema")?
                .object()?
                .get("schema")
                .ok_or("missing schema")?,
        )?,
        _ => return Err("unsupported response_format"),
    };
    Ok(Some(JsonSchemaConstraint::new(s)))
}
pub(super) fn parse_f32_field(obj: &std::collections::BTreeMap<String, Json>, key: &str, err: &'static str) -> Result<Option<f32>, &'static str> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.number()?.parse::<f32>().map(Some).map_err(|_| err),
    }
}

pub(super) fn parse_usize_field(obj: &std::collections::BTreeMap<String, Json>, key: &str, err: &'static str) -> Result<Option<usize>, &'static str> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.number()?.parse::<usize>().map(Some).map_err(|_| err),
    }
}

