//! The strict compiler.

use serde_json::{Map, Number, Value};

use super::*;

const MAX_DEPTH: usize = 32;
const MAX_SUBSCHEMAS: usize = 10_000;

pub(super) fn root(schema: &Value) -> Result<Node, SchemaError> {
    let Value::Object(map) = schema else {
        return fail(
            "",
            "the root schema must be an object with `type` set to \"object\"",
        );
    };
    match map.get("type") {
        Some(Value::String(name)) if name == "object" => {}
        Some(_) => {
            return fail(
                "/type",
                "the root schema must set `type` to exactly \"object\"",
            );
        }
        None => {
            return fail(
                "",
                "the root schema must be an object with `type` set to \"object\"",
            );
        }
    }
    let mut compiler = Compiler { count: 0 };
    compiler.node(schema, "", 1, true)
}

const DEFERRED: &[&str] = &[
    "pattern",
    "patternProperties",
    "multipleOf",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "dependentRequired",
    "dependentSchemas",
    "prefixItems",
    "contains",
    "propertyNames",
    "if",
    "then",
    "else",
];

const ANNOTATIONS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "format",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$comment",
];

struct Compiler {
    count: usize,
}

impl Compiler {
    fn node(
        &mut self,
        value: &Value,
        path: &str,
        depth: usize,
        root: bool,
    ) -> Result<Node, SchemaError> {
        if depth > MAX_DEPTH {
            return fail(path, "schemas nest deeper than 32 levels");
        }
        self.count += 1;
        if self.count > MAX_SUBSCHEMAS {
            return fail(path, "a schema may have at most 10000 subschemas");
        }
        match value {
            Value::Bool(true) => Ok(Node::Always),
            Value::Bool(false) => Ok(Node::Never),
            Value::Object(map) => self.rules(map, path, depth, root),
            _ => fail(path, "a schema must be true, false or an object"),
        }
    }

    fn rules(
        &mut self,
        map: &Map<String, Value>,
        path: &str,
        depth: usize,
        root: bool,
    ) -> Result<Node, SchemaError> {
        let mut r = Rules::default();
        let sub = |c: &mut Compiler, v: &Value, at: &str| -> Result<Box<Node>, SchemaError> {
            Ok(Box::new(c.node(v, at, depth + 1, false)?))
        };
        for (key, v) in map {
            let at = child(path, key);
            match key.as_str() {
                "type" => r.types = types(v, &at)?,
                "properties" => {
                    let Value::Object(props) = v else {
                        return fail(&at, "`properties` must be an object");
                    };
                    for (name, schema) in props {
                        let inner = child(&at, name);
                        let node = self.node(schema, &inner, depth + 1, false)?;
                        r.properties.push((name.clone(), node));
                    }
                }
                "required" => r.required = names(v, &at)?,
                "additionalProperties" => r.additional = Some(sub(self, v, &at)?),
                "items" => {
                    if v.is_array() {
                        return fail(
                            &at,
                            "`items` must be one schema; the array form is not supported",
                        );
                    }
                    r.items = Some(sub(self, v, &at)?);
                }
                "minItems" => r.min_items = Some(count(v, &at, "minItems")?),
                "maxItems" => r.max_items = Some(count(v, &at, "maxItems")?),
                "minLength" => r.min_length = Some(count(v, &at, "minLength")?),
                "maxLength" => r.max_length = Some(count(v, &at, "maxLength")?),
                "enum" => match v {
                    Value::Array(values) if !values.is_empty() => {
                        r.enumeration = Some(values.clone());
                    }
                    _ => return fail(&at, "`enum` must be a non-empty array"),
                },
                "const" => r.constant = Some(v.clone()),
                "minimum" => r.minimum = Some(number(v, &at, "minimum")?),
                "maximum" => r.maximum = Some(number(v, &at, "maximum")?),
                "exclusiveMinimum" => {
                    r.exclusive_minimum = Some(number(v, &at, "exclusiveMinimum")?);
                }
                "exclusiveMaximum" => {
                    r.exclusive_maximum = Some(number(v, &at, "exclusiveMaximum")?);
                }
                "anyOf" => r.any_of = self.list(v, &at, depth, "anyOf")?,
                "oneOf" => r.one_of = self.list(v, &at, depth, "oneOf")?,
                "allOf" => r.all_of = self.list(v, &at, depth, "allOf")?,
                "not" => r.not = Some(sub(self, v, &at)?),
                "$schema" => {
                    if !root {
                        return fail(&at, "`$schema` is only allowed at the root");
                    }
                    let known = [
                        "https://json-schema.org/draft/2020-12/schema",
                        "http://json-schema.org/draft-07/schema#",
                        "http://json-schema.org/draft-07/schema",
                    ];
                    match v {
                        Value::String(s) if known.contains(&s.as_str()) => {}
                        _ => {
                            return fail(
                                &at,
                                "`$schema` must be the 2020-12 or draft-07 meta-schema",
                            );
                        }
                    }
                }
                k if ANNOTATIONS.contains(&k) || k.starts_with("x-") => {}
                k if DEFERRED.contains(&k) || k.starts_with("unevaluated") => {
                    return fail(&at, format!("`{k}` is not supported yet"));
                }
                k => return fail(&at, format!("unknown keyword `{k}`")),
            }
        }
        let open = matches!(r.additional.as_deref(), None | Some(Node::Always));
        if r.types.contains(&Ty::Object) && open {
            return fail(path, "objects must set additionalProperties");
        }
        if matches!(r.additional.as_deref(), Some(Node::Never)) {
            for name in &r.required {
                if !r.properties.iter().any(|(p, _)| p == name) {
                    return fail(
                        &child(path, "required"),
                        format!(
                            "required property \"{name}\" is not in `properties`, so the tool could never be called"
                        ),
                    );
                }
            }
        }
        pair(r.min_items, r.max_items, path, "minItems", "maxItems")?;
        pair(r.min_length, r.max_length, path, "minLength", "maxLength")?;
        if let (Some(lo), Some(hi)) = (&r.minimum, &r.maximum)
            && cmp_numbers(lo, hi) == Ordering::Greater
        {
            return fail(path, "`minimum` is greater than `maximum`");
        }
        if let (Some(lo), Some(hi)) = (&r.exclusive_minimum, &r.exclusive_maximum)
            && cmp_numbers(lo, hi) == Ordering::Greater
        {
            return fail(
                path,
                "`exclusiveMinimum` is greater than `exclusiveMaximum`",
            );
        }
        Ok(Node::Rules(Box::new(r)))
    }

    fn list(
        &mut self,
        value: &Value,
        at: &str,
        depth: usize,
        keyword: &str,
    ) -> Result<Vec<Node>, SchemaError> {
        let Value::Array(items) = value else {
            return fail(
                at,
                format!("`{keyword}` must be a non-empty array of schemas"),
            );
        };
        if items.is_empty() {
            return fail(
                at,
                format!("`{keyword}` must be a non-empty array of schemas"),
            );
        }
        let mut out = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            out.push(self.node(item, &format!("{at}/{index}"), depth + 1, false)?);
        }
        Ok(out)
    }
}

fn pair(
    lo: Option<u64>,
    hi: Option<u64>,
    path: &str,
    lo_name: &str,
    hi_name: &str,
) -> Result<(), SchemaError> {
    match (lo, hi) {
        (Some(lo), Some(hi)) if lo > hi => {
            fail(path, format!("`{lo_name}` is greater than `{hi_name}`"))
        }
        _ => Ok(()),
    }
}

fn types(value: &Value, at: &str) -> Result<Vec<Ty>, SchemaError> {
    let bad = || {
        fail(
            at,
            "`type` must be a type name or a non-empty array of distinct type names",
        )
    };
    let one = |v: &Value| match v {
        Value::String(s) => Ty::parse(s),
        _ => None,
    };
    match value {
        Value::String(_) => match one(value) {
            Some(ty) => Ok(vec![ty]),
            None => bad(),
        },
        Value::Array(items) if !items.is_empty() => {
            let mut out: Vec<Ty> = Vec::new();
            for item in items {
                match one(item) {
                    Some(ty) if !out.contains(&ty) => out.push(ty),
                    _ => return bad(),
                }
            }
            Ok(out)
        }
        _ => bad(),
    }
}

fn names(value: &Value, at: &str) -> Result<Vec<String>, SchemaError> {
    let bad = || fail(at, "`required` must be an array of distinct strings");
    let Value::Array(items) = value else {
        return bad();
    };
    let mut out: Vec<String> = Vec::new();
    for item in items {
        match item {
            Value::String(s) if !out.contains(s) => out.push(s.clone()),
            _ => return bad(),
        }
    }
    Ok(out)
}

fn count(value: &Value, at: &str, keyword: &str) -> Result<u64, SchemaError> {
    let found = match value {
        Value::Number(n) => n.as_u64().or_else(|| {
            let f = n.as_f64()?;
            (f.fract() == 0.0 && (0.0..=9_007_199_254_740_992.0).contains(&f)).then_some(f as u64)
        }),
        _ => None,
    };
    match found {
        Some(n) => Ok(n),
        None => fail(at, format!("`{keyword}` must be a non-negative integer")),
    }
}

fn number(value: &Value, at: &str, keyword: &str) -> Result<Number, SchemaError> {
    match value {
        Value::Number(n) => Ok(n.clone()),
        _ => fail(at, format!("`{keyword}` must be a number")),
    }
}
