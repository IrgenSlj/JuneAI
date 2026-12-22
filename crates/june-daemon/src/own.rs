//! June's own tools: what June does itself, as code in the daemon.
//!
//! A tool has MCP's shape: a name in lower case and `_`, a description that
//! says when to call it, and a flat JSON Schema for its arguments. Its data
//! are Markdown files in the vault that any editor opens. A family has two
//! tools, one that writes and one that reads, and a need in
//! [`readiness`](crate::readiness). What a call did is told by its result
//! and shown to the person in words from here, never from the model.

use std::path::Path;

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use june_core::parse_date;
use june_llm::ToolSpec;
use serde_json::{Value, json};

use crate::clock::weekday;

pub(crate) mod habits;

/// What performs a call on the vault at a folder.
pub(crate) type Run = fn(&Path, &Call) -> ToolResult;

/// Every tool June ships. The core June writes into a new vault allows
/// these names, and a test holds the two together.
pub(crate) fn tools() -> Vec<(ToolDef, Run)> {
    habits::tools().into()
}

/// The tool `name`, with its arguments as JSON Schema properties.
fn tool(
    name: &str,
    description: &str,
    effect: ToolEffect,
    properties: Value,
    required: &[&str],
) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters: json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        }),
    };
    ToolDef::new(spec, vec![effect]).expect("June's own schemas compile")
}

/// The day that `text` names, looking back from `today`: an ISO date,
/// `today`, `yesterday` or a weekday, which is the last one. A small model
/// gets the date of a weekday wrong, so it hands over the person's word.
fn past_day(text: &str, today: Option<i64>) -> Result<i64, String> {
    let word = text.trim().to_lowercase();
    let word = word.strip_prefix("last ").unwrap_or(&word);
    if let Some(day) = parse_date(word) {
        return Ok(day);
    }
    let ago = |ago: &i64| {
        let named = today.is_some_and(|today| weekday(today - ago).to_lowercase() == word);
        named || ["today", "yesterday"].get(*ago as usize) == Some(&word)
    };
    let Some(ago) = (0..7).find(ago) else {
        return Err(format!(
            "`{text}` is no day. Write it as 2026-12-21, yesterday or Sunday."
        ));
    };
    let today = today.ok_or("June does not know today's date. Ask which date it was.")?;
    Ok(today - ago)
}

/// A result that also tells the person, in `said`, what June's code did.
fn done(content: &str, said: String) -> ToolResult {
    ToolResult {
        details: Some(json!({ "said": said })),
        ..ToolResult::ok(content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_persons_word_for_a_day_is_the_last_such_day() {
        let tuesday = parse_date("2026-12-22");
        for (word, date) in [
            ("2026-11-30", "2026-11-30"),
            ("today", "2026-12-22"),
            ("Tuesday", "2026-12-22"),
            ("yesterday", "2026-12-21"),
            ("last Sunday", "2026-12-20"),
            (" wednesday ", "2026-12-16"),
        ] {
            assert_eq!(past_day(word, tuesday).ok(), parse_date(date), "{word}");
        }
        assert!(
            past_day("someday", tuesday)
                .unwrap_err()
                .contains("is no day")
        );
        for word in ["today", "yesterday", "Sunday"] {
            assert!(past_day(word, None).is_err(), "{word}");
        }
    }

    #[test]
    fn a_new_vaults_core_allows_every_tool_june_ships_and_no_other() {
        let core: Value = serde_json::from_str(crate::console::CORE[1].1).unwrap();
        let mut names: Vec<String> = Vec::new();
        for (def, _) in tools() {
            let name = &def.spec().name;
            assert!(name.bytes().all(|b| b == b'_' || b.is_ascii_lowercase()));
            assert!(!def.acts_outside(), "{name}");
            names.push(name.clone());
        }
        names.sort();
        assert_eq!(core["tools"]["allow"], json!(names));
    }
}
