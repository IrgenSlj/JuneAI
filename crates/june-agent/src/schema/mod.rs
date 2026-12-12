//! June's JSON Schema subset: a strict compiler for June's own tool schemas
//! and a checker that reports every problem with arguments.
//!
//! The compiled tree is plain data. Bounds, `enum` and `const` are kept as
//! `serde_json` values so a schema can be compared and cloned.

use std::cmp::Ordering;
use std::fmt;

use serde_json::{Number, Value};

mod check;
mod compile;

const TWO_POW_53: u128 = 1 << 53;

/// A schema that June refuses to compile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaError {
    /// JSON Pointer into the schema; empty for the root.
    pub path: String,
    pub message: String,
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = if self.path.is_empty() {
            "(root)"
        } else {
            &self.path
        };
        write!(f, "{path}: {}", self.message)
    }
}

impl std::error::Error for SchemaError {}

/// One way the arguments do not fit the schema.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Problem {
    /// JSON Pointer into the arguments; empty for the root.
    pub path: String,
    pub message: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Ty {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Array,
    Object,
}

impl Ty {
    fn parse(name: &str) -> Option<Ty> {
        Some(match name {
            "null" => Ty::Null,
            "boolean" => Ty::Boolean,
            "integer" => Ty::Integer,
            "number" => Ty::Number,
            "string" => Ty::String,
            "array" => Ty::Array,
            "object" => Ty::Object,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Ty::Null => "null",
            Ty::Boolean => "boolean",
            Ty::Integer => "integer",
            Ty::Number => "number",
            Ty::String => "string",
            Ty::Array => "array",
            Ty::Object => "object",
        }
    }

    fn accepts(self, value: &Value) -> bool {
        match (self, value) {
            (Ty::Null, Value::Null)
            | (Ty::Boolean, Value::Bool(_))
            | (Ty::Number, Value::Number(_))
            | (Ty::String, Value::String(_))
            | (Ty::Array, Value::Array(_))
            | (Ty::Object, Value::Object(_)) => true,
            (Ty::Integer, Value::Number(n)) => is_integer(n),
            _ => false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Node {
    Always,
    Never,
    Rules(Box<Rules>),
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Rules {
    types: Vec<Ty>,
    properties: Vec<(String, Node)>,
    required: Vec<String>,
    additional: Option<Box<Node>>,
    items: Option<Box<Node>>,
    min_items: Option<u64>,
    max_items: Option<u64>,
    min_length: Option<u64>,
    max_length: Option<u64>,
    enumeration: Option<Vec<Value>>,
    constant: Option<Value>,
    minimum: Option<Number>,
    maximum: Option<Number>,
    exclusive_minimum: Option<Number>,
    exclusive_maximum: Option<Number>,
    any_of: Vec<Node>,
    one_of: Vec<Node>,
    all_of: Vec<Node>,
    not: Option<Box<Node>>,
}

/// A compiled schema.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Schema {
    root: Node,
}

impl Schema {
    /// Strict compile for June's own tools. Unknown or unsupported keywords,
    /// open objects and over-large schemas are errors.
    pub fn compile(schema: &Value) -> Result<Schema, SchemaError> {
        Ok(Schema {
            root: compile::root(schema)?,
        })
    }

    /// Every problem, sorted by path then message, without duplicates. Empty
    /// means the value is valid.
    pub fn check(&self, value: &Value) -> Vec<Problem> {
        let mut out = Vec::new();
        let mut budget = check::MAX_SEARCHES;
        check::check_node(&self.root, value, "", &mut out, &mut budget);
        out.sort();
        out.dedup();
        out
    }
}

fn fail<T>(path: &str, message: impl Into<String>) -> Result<T, SchemaError> {
    Err(SchemaError {
        path: path.to_owned(),
        message: message.into(),
    })
}

fn escape(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

fn child(path: &str, segment: &str) -> String {
    format!("{path}/{}", escape(segment))
}

fn is_integer(n: &Number) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

enum Repr {
    Int(i128),
    Float(f64),
}

fn repr(n: &Number) -> Repr {
    if let Some(i) = n.as_i64() {
        Repr::Int(i128::from(i))
    } else if let Some(u) = n.as_u64() {
        Repr::Int(i128::from(u))
    } else {
        Repr::Float(n.as_f64().unwrap_or(0.0))
    }
}

fn cmp_int_float(i: i128, f: f64) -> Ordering {
    if i.unsigned_abs() <= TWO_POW_53 {
        return (i as f64).partial_cmp(&f).unwrap_or(Ordering::Equal);
    }
    if f >= 1.9e19 {
        return Ordering::Less;
    }
    if f <= -1.9e19 {
        return Ordering::Greater;
    }
    let whole = f.trunc();
    match i.cmp(&(whole as i128)) {
        Ordering::Equal => 0.0_f64.partial_cmp(&(f - whole)).unwrap_or(Ordering::Equal),
        other => other,
    }
}

fn cmp_numbers(a: &Number, b: &Number) -> Ordering {
    match (repr(a), repr(b)) {
        (Repr::Int(x), Repr::Int(y)) => x.cmp(&y),
        (Repr::Float(x), Repr::Float(y)) => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
        (Repr::Int(x), Repr::Float(y)) => cmp_int_float(x, y),
        (Repr::Float(x), Repr::Int(y)) => cmp_int_float(y, x).reverse(),
    }
}

/// Escapes every control character so model-sent text cannot start a new
/// line: `\n`, `\r` and `\t` become those two characters, any other control
/// character becomes `\u{XXXX}`.
pub(crate) fn escape_controls(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{{{:04X}}}", u32::from(c))),
            c => out.push(c),
        }
    }
    out
}

/// Cuts to `max` characters, appending `...` when it cuts.
pub(crate) fn cut(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((index, _)) => format!("{}...", &text[..index]),
        None => text.to_owned(),
    }
}

/// Escapes control characters, then cuts to `max` characters. For text the
/// model sent.
pub(crate) fn clean(text: &str, max: usize) -> String {
    cut(&escape_controls(text), max)
}
