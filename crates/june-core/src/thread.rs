use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fmt;
use unicode_normalization::UnicodeNormalization;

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

#[derive(Clone, Debug, PartialEq, Serialize)]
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

#[derive(Clone, Debug, PartialEq, Serialize)]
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
    /// How many journal records the turns were last written from. A turn
    /// of one of them that the thread lacks was removed by the person.
    /// Bookkeeping for the owner: not shown to clients.
    #[serde(skip)]
    pub projected: Option<u64>,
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
        projected: match frontmatter.remove("projected") {
            None => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .ok_or(ThreadFormatError::InvalidField("projected"))?,
            ),
        },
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
        [
            "## User" | "## Assistant" | "## System" | "## Tool",
            "",
            rest @ ..,
        ] => rest,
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

#[derive(Serialize)]
struct TurnHead<'a> {
    id: &'a str,
    role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    at: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<&'a Map<String, Value>>,
}

/// Write the Markdown format back exactly as `parse_thread` reads it. `>` in a
/// marker is escaped so a value containing `-->` cannot close the comment.
pub fn serialize_thread(thread: &Thread) -> String {
    let mut out = String::from("---\n");
    push_frontmatter(&mut out, "id", &thread.id);
    push_frontmatter(&mut out, "title", &thread.title);
    push_frontmatter(&mut out, "source", &thread.source);
    for (key, value) in [
        ("sourceId", &thread.source_id),
        ("lane", &thread.lane),
        ("started", &thread.started),
        ("updated", &thread.updated),
        ("parent", &thread.parent),
    ] {
        if let Some(value) = value {
            push_frontmatter(&mut out, key, value);
        }
    }
    if let Some(records) = thread.projected {
        out.push_str(&format!("projected: {records}\n"));
    }
    out.push_str("---\n\n");

    for turn in &thread.turns {
        let head = TurnHead {
            id: &turn.id,
            role: turn.role,
            at: turn.at.as_deref(),
            model: turn.model.as_deref(),
            meta: turn.meta.as_ref(),
        };
        let json = serde_json::to_string(&head).expect("turn heads serialize");
        out.push_str(MARKER);
        out.push_str(&json.replace('>', "\\u003e"));
        out.push_str(MARKER_END);
        out.push('\n');
        out.push_str("## ");
        out.push_str(heading(turn.role));
        out.push_str("\n\n");
        for line in turn.text.split('\n') {
            if line.trim_start_matches('\\').starts_with(MARKER) {
                out.push('\\');
            }
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

fn push_frontmatter(out: &mut String, key: &str, value: &str) {
    out.push_str(key);
    out.push_str(": ");
    out.push_str(&serde_json::to_string(value).expect("strings serialize"));
    out.push('\n');
}

fn heading(role: Role) -> &'static str {
    match role {
        Role::User => "User",
        Role::Assistant => "Assistant",
        Role::System => "System",
        Role::Tool => "Tool",
    }
}

/// ASCII filename slug for a thread title; the real title lives in frontmatter.
pub fn slugify(title: &str) -> String {
    let normalized = title.nfkd().collect::<String>();
    let mut slug = String::new();
    let mut pending_dash = false;
    for character in normalized
        .chars()
        .filter(|character| !('\u{0300}'..='\u{036f}').contains(character))
        .collect::<String>()
        .to_lowercase()
        .chars()
    {
        if character.is_ascii_lowercase() || character.is_ascii_digit() {
            if pending_dash && !slug.is_empty() {
                slug.push('-');
            }
            pending_dash = false;
            slug.push(character);
        } else {
            pending_dash = true;
        }
    }
    slug.truncate(60);
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "untitled".to_owned()
    } else {
        slug
    }
}

/// `threads/2026/09/2026-09-02-kitchen-quotes-5t1wb.md`; the id tail keeps
/// same-day, same-title threads apart.
pub fn thread_path(thread: &Thread) -> String {
    let day = thread
        .started
        .as_deref()
        .and_then(|started| started.get(..10))
        .filter(|day| {
            let bytes = day.as_bytes();
            bytes[..4].iter().all(u8::is_ascii_digit)
                && bytes[4] == b'-'
                && bytes[5..7].iter().all(u8::is_ascii_digit)
                && bytes[7] == b'-'
                && bytes[8..].iter().all(u8::is_ascii_digit)
        })
        .unwrap_or("undated");
    let (year, month) = if day == "undated" {
        ("undated", "00")
    } else {
        (&day[..4], &day[5..7])
    };
    let tail: String = thread
        .id
        .chars()
        .rev()
        .take(5)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!(
        "threads/{year}/{month}/{day}-{}-{}.md",
        slugify(&thread.title),
        tail.to_lowercase()
    )
}

/// The next free turn id in this thread: m1, m2, ... skipping ids an import kept.
pub fn next_turn_id(thread: &Thread) -> String {
    let used: HashSet<&str> = thread.turns.iter().map(|turn| turn.id.as_str()).collect();
    let mut number = thread.turns.len() + 1;
    loop {
        let id = format!("m{number}");
        if !used.contains(id.as_str()) {
            return id;
        }
        number += 1;
    }
}

/// A turn that came from a provider export, here or in a branch's copy.
pub fn is_imported(turn: &Turn) -> bool {
    matches!(
        turn.meta.as_ref().and_then(|meta| meta.get("sourceId")),
        Some(Value::String(_))
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Thread {
        Thread {
            id: "th_01JD3K9V2Q8XN4M6P0R7S5T1WB".into(),
            title: "Kitchen quotes".into(),
            source: "june".into(),
            source_id: Some("src-1".into()),
            lane: Some("home".into()),
            started: Some("2026-09-02T18:04:11.123Z".into()),
            updated: Some("2026-09-02T18:05:00.000Z".into()),
            parent: Some("th_01JD3K9V2Q8XN4M6P0R7S5T1WA#m2".into()),
            projected: None,
            turns: vec![
                Turn {
                    id: "m1".into(),
                    role: Role::User,
                    at: Some("2026-09-02T18:04:11Z".into()),
                    model: None,
                    meta: None,
                    text: "What should a 12 m2 kitchen cost?".into(),
                },
                Turn {
                    id: "m2".into(),
                    role: Role::Assistant,
                    at: None,
                    model: Some("llama3".into()),
                    meta: Some(
                        [("route".to_owned(), Value::String("ollama".into()))]
                            .into_iter()
                            .collect(),
                    ),
                    text: "<!-- june:turn not a marker\nsecond line\n".into(),
                },
            ],
        }
    }

    #[test]
    fn serializes_the_reference_format() {
        let markdown = serialize_thread(&sample());
        assert!(markdown.starts_with("---\nid: \"th_"));
        assert!(markdown.contains("\nparent: \"th_01JD3K9V2Q8XN4M6P0R7S5T1WA#m2\"\n"));
        assert!(markdown.contains("<!-- june:turn {\"id\":\"m2\",\"role\":\"assistant\",\"model\":\"llama3\",\"meta\":{\"route\":\"ollama\"}} -->\n## Assistant\n\n"));
        assert!(markdown.contains("\\<!-- june:turn not a marker\nsecond line\n\n"));
        let parsed = parse_thread(&markdown).expect("round trip");
        assert_eq!(parsed, sample());
    }

    #[test]
    fn projection_progress_round_trips_and_stays_out_of_the_client_view() {
        let mut thread = sample();
        thread.projected = Some(12);
        let markdown = serialize_thread(&thread);
        assert!(markdown.contains("\nprojected: 12\n---\n"));
        assert_eq!(parse_thread(&markdown).expect("round trip"), thread);
        let shown = serde_json::to_value(&thread).expect("threads serialize");
        assert!(shown.get("projected").is_none());

        let text = markdown.replace("projected: 12", "projected: \"12\"");
        assert_eq!(
            parse_thread(&text),
            Err(ThreadFormatError::InvalidField("projected"))
        );
    }

    #[test]
    fn escapes_marker_values_that_could_close_the_comment() {
        let mut thread = sample();
        thread.turns.truncate(1);
        thread.turns[0].meta = Some(
            [("note".to_owned(), Value::String("a-->b".into()))]
                .into_iter()
                .collect(),
        );
        let markdown = serialize_thread(&thread);
        assert!(markdown.contains("\\u003e"));
        assert!(!markdown.contains("a-->b"));
        assert_eq!(
            parse_thread(&markdown).unwrap().turns[0].meta,
            thread.turns[0].meta
        );
    }

    #[test]
    fn slugifies_like_the_reference() {
        assert_eq!(slugify("Kitchen quotes"), "kitchen-quotes");
        assert_eq!(slugify("  Café  au lait! "), "cafe-au-lait");
        assert_eq!(slugify("---"), "untitled");
        assert_eq!(
            slugify(&"a".repeat(70)),
            "a".repeat(60),
            "truncates to sixty"
        );
        assert_eq!(slugify("a--b__c"), "a-b-c");
    }

    #[test]
    fn builds_the_dated_path_with_the_id_tail() {
        let thread = sample();
        assert_eq!(
            thread_path(&thread),
            "threads/2026/09/2026-09-02-kitchen-quotes-5t1wb.md"
        );
        let mut undated = thread.clone();
        undated.started = None;
        assert_eq!(
            thread_path(&undated),
            "threads/undated/00/undated-kitchen-quotes-5t1wb.md"
        );
    }

    #[test]
    fn picks_the_next_free_turn_id() {
        let mut thread = sample();
        thread.turns[0].id = "m1".into();
        thread.turns[1].id = "m3".into();
        assert_eq!(next_turn_id(&thread), "m4");
        thread.turns.push(Turn {
            id: "m4".into(),
            role: Role::User,
            at: None,
            model: None,
            meta: None,
            text: String::new(),
        });
        assert_eq!(next_turn_id(&thread), "m5");
    }

    #[test]
    fn spots_imported_turns() {
        let mut turn = sample().turns[0].clone();
        assert!(!is_imported(&turn));
        turn.meta = Some(
            [("sourceId".to_owned(), Value::Number(1.into()))]
                .into_iter()
                .collect(),
        );
        assert!(!is_imported(&turn));
        turn.meta = Some(
            [("sourceId".to_owned(), Value::String("x".into()))]
                .into_iter()
                .collect(),
        );
        assert!(is_imported(&turn));
    }
}
