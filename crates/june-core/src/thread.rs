use serde::Serialize;
use serde_json::{Map, Value};
use std::fmt;

const MARKER: &str = "<!-- june:turn ";
const MARKER_END: &str = " -->";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    System,
    Tool,
}

impl Role {
    fn parse(value: &Value) -> Option<Self> {
        match value.as_str()? {
            "user" => Some(Self::User),
            "assistant" => Some(Self::Assistant),
            "system" => Some(Self::System),
            "tool" => Some(Self::Tool),
            _ => None,
        }
    }
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Turn {
    pub id: String,
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
    pub text: String,
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Thread {
    pub id: String,
    pub title: String,
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lane: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub turns: Vec<Turn>,
}

#[derive(Debug, Eq, PartialEq)]
pub enum ThreadFormatError {
    MissingFrontmatter,
    UnterminatedFrontmatter,
    InvalidFrontmatter { line: usize },
    MissingField(&'static str),
    InvalidField(&'static str),
    InvalidTurn { line: usize },
}

impl fmt::Display for ThreadFormatError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFrontmatter => out.write_str("missing frontmatter"),
            Self::UnterminatedFrontmatter => out.write_str("unterminated frontmatter"),
            Self::InvalidFrontmatter { line } => write!(out, "invalid frontmatter at line {line}"),
            Self::MissingField(key) => write!(out, "missing frontmatter field {key}"),
            Self::InvalidField(key) => write!(out, "frontmatter field {key} must be a string"),
            Self::InvalidTurn { line } => write!(out, "invalid turn marker at line {line}"),
        }
    }
}

impl std::error::Error for ThreadFormatError {}

/// Read the Markdown format used by existing June vaults.
pub fn parse_thread(markdown: &str) -> Result<Thread, ThreadFormatError> {
    let mut lines = markdown.split_terminator('\n').enumerate();
    if lines.next() != Some((0, "---")) {
        return Err(ThreadFormatError::MissingFrontmatter);
    }
    let mut frontmatter = Map::new();
    loop {
        let (index, line) = lines
            .next()
            .ok_or(ThreadFormatError::UnterminatedFrontmatter)?;
        if line == "---" {
            break;
        }
        let invalid = || ThreadFormatError::InvalidFrontmatter { line: index + 1 };
        let (key, json) = line.split_once(": ").ok_or_else(invalid)?;
        let value = serde_json::from_str(json).map_err(|_| invalid())?;
        frontmatter.insert(key.into(), value);
    }
    let mut field = |key| match frontmatter.remove(key) {
        Some(Value::String(value)) => Ok(Some(value)),
        None => Ok(None),
        _ => Err(ThreadFormatError::InvalidField(key)),
    };
    let mut thread = Thread {
        id: field("id")?.ok_or(ThreadFormatError::MissingField("id"))?,
        title: field("title")?.ok_or(ThreadFormatError::MissingField("title"))?,
        source: field("source")?.ok_or(ThreadFormatError::MissingField("source"))?,
        source_id: field("sourceId")?,
        lane: field("lane")?,
        started: field("started")?,
        updated: field("updated")?,
        parent: field("parent")?,
        turns: Vec::new(),
    };
    let mut current = None;
    let mut body = Vec::new();
    for (index, line) in lines {
        if let Some(marker) = line
            .strip_prefix(MARKER)
            .and_then(|line| line.strip_suffix(MARKER_END))
        {
            if let Some(turn) = current.take() {
                thread.turns.push(with_body(turn, &body));
                body.clear();
            }
            current = Some(parse_marker(marker, index + 1)?);
        } else if current.is_some() {
            body.push(line);
        }
    }
    if let Some(turn) = current {
        thread.turns.push(with_body(turn, &body));
    }
    Ok(thread)
}

fn parse_marker(json: &str, line: usize) -> Result<Turn, ThreadFormatError> {
    let invalid = || ThreadFormatError::InvalidTurn { line };
    let mut data: Map<String, Value> = serde_json::from_str(json).map_err(|_| invalid())?;
    let role = data.get("role").and_then(Role::parse).ok_or_else(invalid)?;
    let mut string = |key| match data.remove(key) {
        Some(Value::String(value)) => Some(value),
        _ => None,
    };
    let id = string("id").ok_or_else(invalid)?;
    let at = string("at");
    let model = string("model");
    let meta = match data.remove("meta") {
        Some(Value::Object(map)) => Some(map),
        _ => None,
    };
    Ok(Turn {
        id,
        role,
        at,
        model,
        meta,
        text: String::new(),
    })
}

fn with_body(mut turn: Turn, body: &[&str]) -> Turn {
    let body = match body {
        ["## User" | "## Assistant" | "## System" | "## Tool", "", rest @ ..] => rest,
        _ => body,
    };
    let body = body.strip_suffix(&[""]).unwrap_or(body);
    turn.text = body
        .iter()
        .map(|line| unescape(line))
        .collect::<Vec<_>>()
        .join("\n");
    turn
}

fn unescape(line: &str) -> &str {
    if line.starts_with('\\') && line.trim_start_matches('\\').starts_with(MARKER) {
        &line[1..]
    } else {
        line
    }
}
