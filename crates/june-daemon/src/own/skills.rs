//! The person's own skills: each is a text in the vault that says how they
//! want a thing done. A skill gives June no tool.
//!
//! A model elsewhere reads the name of each and what it is for, and opens the
//! one that fits. A small model on this computer does not choose well, and with
//! the list before it, it stops answering from what it knows. There June's own
//! code opens the one the message asks for, and the model never sees the list.

use std::collections::BTreeSet;

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use serde_json::json;

use super::notes::{is_common, is_same, plain};
use super::{Moment, done, tool};

pub(crate) const READ: &str = "read_skill";
/// The most letters of one skill that the model reads.
const TEXT: usize = 20_000;
/// The most letters of what a skill is for, in the list.
const FOR: usize = 200;
/// The most skills in the list.
pub(super) const LISTED: usize = 30;

/// How a sentence begins that asks for something to be made or told.
const ASKING: &str = "write draft make give help plan prepare tell show explain use do start create \
    list summarise summarize translate check cook suggest follow open run lets how what which \
    describe compose rewrite answer reply build pack design sketch teach review go need want could \
    can would will please";
/// What a question about the person's own past holds: that is for their notes.
const PAST: [&str; 4] = ["did i", "have i", "was i", "do i have"];

/// A skill as it was when the task began.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Skill {
    pub(crate) name: String,
    /// What it is for, on one line.
    pub(crate) description: String,
    pub(crate) text: String,
}

pub(super) fn def() -> ToolDef {
    tool(
        READ,
        "Open one of the person's skills: their own text on how a thing is to be done. When what \
         they ask for fits a skill in the list, call this first, before any words, and then do as \
         the text says.",
        ToolEffect::Read,
        json!({
            "skill": { "type": "string", "description": "The skill's name, as in the list" },
        }),
        &["skill"],
    )
}

/// The first `most` letters of `text`, and whether that is all of it.
fn cut(text: &str, most: usize) -> (&str, bool) {
    let end = text.char_indices().nth(most).map(|(at, _)| at);
    (&text[..end.unwrap_or(text.len())], end.is_none())
}

/// What a request says of `skills`; nothing where there are none.
pub(crate) fn list(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut list = format!(
        "The person wrote down how they want some things done. When the message asks for one of \
         these, call {READ} with its name first, and do as its text says. For anything else answer \
         as always, from what you know, and do not mention this list:"
    );
    for skill in skills.iter().take(LISTED) {
        let (what, is_whole) = cut(&skill.description, FOR);
        let more = if is_whole { "" } else { "…" };
        list.push_str(&format!("\n- {}: {what}{more}", skill.name));
    }
    let more = skills.len().saturating_sub(LISTED);
    if more > 0 {
        list.push_str(&format!(
            "\n- and {more} more, each to open when the person names it"
        ));
    }
    list
}

/// The skill that `message` asks for: it says each word of the name, or two
/// words of the name and of what the skill is for. English only, but for a
/// message that says "skill" beside the name.
fn wanted<'a>(message: &str, skills: &'a [Skill]) -> Option<&'a Skill> {
    let said = plain(&message.replace('-', " "));
    let said: Vec<&str> = said.split(' ').collect();
    let says = |word: &str| said.iter().any(|said| is_same(root(said), root(word)));
    let of = |text: &str| -> BTreeSet<String> {
        let words = plain(&text.replace('-', " "));
        let words = words.split(' ').filter(|word| word.chars().count() > 2);
        words.map(str::to_owned).collect()
    };
    let is_asked = asks(message);
    let fits = skills.iter().filter_map(|skill| {
        let name = of(&skill.name);
        let is_named = !name.is_empty() && name.iter().all(|word| says(word));
        let mut words = of(&skill.description);
        words.extend(name);
        let telling = words
            .iter()
            .filter(|word| word.len() > 3 && !is_common(word));
        let shared = telling.filter(|word| says(word)).count();
        let fits = match said.contains(&"skill") {
            true => is_named,
            false => is_asked && (is_named || shared > 1),
        };
        fits.then_some((is_named, shared, skill))
    });
    // Of two that fit as well, the first in the list.
    let best = fits
        .rev()
        .max_by_key(|(is_named, shared, _)| (*is_named, *shared));
    best.map(|(_, _, skill)| skill)
}

/// Whether a sentence of `message` asks for something that is not in the past.
fn asks(message: &str) -> bool {
    let sentences = message.split_inclusive(['.', '!', '?', '\n']);
    sentences.into_iter().any(|sentence| {
        let words = format!(" {} ", plain(sentence));
        let mut first = words.split_whitespace().take(2);
        let begins = match first.next() {
            Some("i" | "id" | "we") => first.next(),
            first => first,
        };
        let asks = begins.is_some_and(|word| ASKING.split_whitespace().any(|one| one == word));
        let is_past = PAST.iter().any(|past| words.contains(&format!(" {past} ")));
        (asks || sentence.contains('?')) && !is_past
    })
}

/// "Packing" as "pack".
fn root(word: &str) -> &str {
    let root = word.strip_suffix("ing").filter(|root| root.len() > 2);
    root.unwrap_or(word)
}

/// The look into the skill that `message` asks for, if there is one.
pub(crate) fn first_look(message: &str, skills: &[Skill]) -> Option<Call> {
    wanted(message, skills).map(|skill| Call {
        id: String::new(),
        name: READ.to_owned(),
        arguments: json!({ "skill": skill.name }),
    })
}

/// Performs `call` for a task that runs with `now`.
pub(crate) fn tell(now: &Moment, call: &Call) -> ToolResult {
    let asked = call.arguments["skill"].as_str().unwrap_or_default();
    // A model may write "Tea time" for `tea-time`.
    let words: Vec<_> = asked.split([' ', '_', '`']).collect();
    let name = words.join("-").trim_matches('-').to_lowercase();
    let Some(skill) = now.skills.iter().find(|skill| skill.name == name) else {
        let names: Vec<_> = now.skills.iter().map(|skill| &skill.name[..]).collect();
        return ToolResult::error(&format!(
            "There is no skill `{asked}`. The skills are: {}.",
            names.join(", ")
        ));
    };
    let (text, is_whole) = cut(skill.text.trim(), TEXT);
    let rest = match is_whole {
        true => String::new(),
        false => format!(
            "\n\n(The text goes on. You read its first {TEXT} letters; tell the person so.)"
        ),
    };
    done(
        &format!(
            "The person's skill `{}`. Do now what they asked, as this text says, and give them \
             the result itself. It gives you no tool that you do not have.\n\n{text}{rest}",
            skill.name
        ),
        format!("opened the skill {}", skill.name),
    )
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Vault, moment};
    use super::*;

    fn skill(name: &str, description: &str, text: &str) -> Skill {
        Skill {
            name: name.into(),
            description: description.into(),
            text: text.into(),
        }
    }

    fn opened(skills: Vec<Skill>, asked: &str) -> ToolResult {
        let vault = Vault::new();
        let mut presets = crate::providers::presets(None).into_iter();
        let mut now = moment(&vault.0, "", presets.next().unwrap().route);
        now.skills = skills;
        let call = Call {
            id: "c1".into(),
            name: READ.into(),
            arguments: json!({ "skill": asked }),
        };
        tell(&now, &call)
    }

    #[test]
    fn a_skill_opens_by_its_name_as_a_model_may_write_it() {
        let skills = || {
            vec![
                skill("tea-time", "Tea.", "Three minutes."),
                skill("zen", "Z", "Sit."),
            ]
        };
        for name in ["tea-time", "Tea time", "`tea-time`", " tea_time "] {
            let result = opened(skills(), name);
            assert!(!result.is_error, "{name}");
            assert!(result.content.ends_with("\n\nThree minutes."), "{name}");
        }
        for name in ["", "tea", "../core"] {
            let result = opened(skills(), name);
            assert!(result.is_error, "{name}");
            assert!(result.content.contains("tea-time, zen"), "{name}");
        }
    }

    #[test]
    fn the_skill_that_a_message_asks_for_is_found_and_no_other() {
        let skills = [
            skill("packing", "What to put on a packing list for a trip.", ""),
            skill(
                "standup",
                "The form of the daily work update for the team.",
                "",
            ),
            skill("tea", "How they like their tea.", ""),
            skill("thank-you-note", "How they write a thank-you note.", ""),
        ];
        for (message, name) in [
            (
                "Write a thank-you note to Marta for the plant.",
                "thank-you-note",
            ),
            ("I am going to Oslo. What should I pack?", "packing"),
            ("Please make a list for my trip to Rome.", "packing"),
            ("I need a packing list.", "packing"),
            ("Write my daily update: I fixed the page.", "standup"),
            ("Standup, with my skill: page fixed.", "standup"),
            ("How do I make tea?", "tea"),
            ("Mein skill tea, bitte.", "tea"),
        ] {
            let found = wanted(message, &skills).map(|skill| &skill.name[..]);
            assert_eq!(found, Some(name), "{message}");
        }
        for message in [
            "Thank you, that is kind.",
            "How long do I boil an egg?",
            "I drank two cups of tea.",
            "How much tea did I drink this week?",
            "Remind me to pack my bag tomorrow at 9.",
            "Note that the tea is in the blue box.",
            "How was your day?",
            "What skill should I learn next?",
            "",
        ] {
            assert_eq!(wanted(message, &skills), None, "{message}");
        }
    }

    #[test]
    fn a_long_skill_is_read_from_its_start_and_says_so() {
        let result = opened(vec![skill("long", "", &"é".repeat(TEXT + 1))], "long");
        assert_eq!(result.content.matches('é').count(), TEXT);
        assert!(result.content.contains("The text goes on."));
        let result = opened(vec![skill("whole", "", &"é".repeat(TEXT))], "whole");
        assert!(!result.content.contains("The text goes on."));
    }

    #[test]
    fn the_list_stays_short_however_many_skills_there_are() {
        assert_eq!(list(&[]), "");
        let many: Vec<_> = (0..LISTED + 5)
            .map(|n| skill(&format!("s{n}"), &"a".repeat(1_000), "Secret text."))
            .collect();
        let list = list(&many);
        assert_eq!(list.matches("…").count(), LISTED);
        assert!(list.ends_with("and 5 more, each to open when the person names it"));
        assert!(!list.contains("Secret"));
        assert!(list.len() < LISTED * (FOR + 20) + 400, "{}", list.len());
    }
}
