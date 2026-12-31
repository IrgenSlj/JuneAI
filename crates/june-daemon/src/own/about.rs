//! June on itself: one read-only tool, answered from what the running task was
//! given, so an answer cannot go out of date. It tells no key, no account and
//! nothing of another conversation.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use june_agent::{Call, Entry, Origin, ToolDef, ToolEffect, ToolResult};
use serde_json::json;

use super::notes::plain;
use super::skills::{self, Skill};
use super::{done, habits, notes, out, reminders, tool};
use crate::part::Line;
use crate::route::{Route, short};

pub(super) const ABOUT: &str = "about_june";
/// The most reasons one answer gives, the newest last.
const REASONS: usize = 3;
/// How many words a question may have beside the ones that name its subject:
/// "What can you do about a leaking tap?" is not about June.
const BESIDE: usize = 3;

/// The subjects, and how a person asks for each. The first that fits wins.
const SUBJECTS: [(&str, &[&str]); 5] = [
    (
        "refusal",
        &[
            "why did you refuse",
            "why did you say no",
            "why didnt you",
            "why cant you",
            "why couldnt you",
            "why wont you",
            "why not",
        ],
    ),
    (
        "model",
        &[
            "model are you",
            "model do you",
            "model is this",
            "ai are you",
            "llm are you",
            "who made you",
            "are you chatgpt",
            "are you gpt",
            "are you claude",
            "are you gemini",
            "are you qwen",
            "how much can you read",
            "how much can you remember",
        ],
    ),
    (
        "files",
        &[
            "where do you keep",
            "where do you save",
            "where do you store",
            "where are my notes",
            "where are my habits",
            "where are my reminders",
            "where is my data",
        ],
    ),
    (
        "work",
        &[
            "how do you work",
            "leave this computer",
            "write here leave this computer",
            "say here leave this computer",
            "tell you leave this computer",
            "leave my computer",
            "leave this mac",
            "leave my mac",
            "are you private",
            "is this private",
        ],
    ),
    (
        "abilities",
        &[
            "what can you do",
            "what else can you do",
            "what are you able to do",
            "what do you do",
            "how can you help",
            "what can you help",
            "what are your tools",
            "what are your abilities",
            "which tools do you have",
            "what tools do you have",
        ],
    ),
];

/// What a task runs with, as far as June's own tools may know it.
pub(crate) struct Moment {
    /// The vault.
    pub(crate) root: PathBuf,
    /// Where June's settings are.
    pub(crate) config_dir: PathBuf,
    /// The person's message.
    pub(crate) said: String,
    pub(crate) route: Route,
    pub(crate) model: String,
    /// The most tokens a request may take, if June knows.
    pub(crate) context: Option<u32>,
    /// What the model reads as the task starts.
    pub(crate) reads: Vec<Line>,
    pub(crate) offered: Vec<ToolDef>,
    /// The person's skills that the task may open.
    pub(crate) skills: Vec<Skill>,
    /// Why calls of the answer before this one did not go through.
    pub(crate) refused: Vec<String>,
    /// Whether the person lets June ask to search the web.
    pub(crate) searches: bool,
    /// What a search of the web brought, in the turn that reads it.
    pub(crate) found: Option<crate::search::Found>,
    /// The call that waited for the person's yes to an address.
    pub(crate) again: Option<Call>,
    /// The way to the internet for the programs that the person added.
    pub(crate) way: Option<Arc<crate::added::Way>>,
}

pub(super) fn def() -> ToolDef {
    tool(
        ABOUT,
        "Read the facts about June, which is you: what you can do, which model you are and what it \
         can read at once, where files are kept, how you work and what leaves this computer, and why \
         you refused something or did not do it. The only way to know this. Call it first for any \
         question about yourself.",
        ToolEffect::Read,
        json!({
            "subject": {
                "type": "string",
                "enum": ["abilities", "model", "files", "work", "refusal"],
                "description": "What the question is about",
            },
        }),
        &["subject"],
    )
}

/// The look at itself that answers `message`, if it asks for one. Only a short
/// "why not?" also needs something that did not go through.
pub(super) fn first_look(message: &str, refused: &[String]) -> Option<Call> {
    let parts = message.split_inclusive(['.', '!', '?', '\n']);
    let subject = parts.into_iter().find_map(|part| subject(part, refused))?;
    Some(Call {
        id: String::new(),
        name: ABOUT.to_owned(),
        arguments: json!({ "subject": subject }),
    })
}

fn subject(sentence: &str, refused: &[String]) -> Option<&'static str> {
    let words = plain(sentence);
    let count = |text: &str| text.split(' ').count();
    let fits = |phrase: &&&str| {
        format!(" {words} ").contains(&format!(" {phrase} "))
            && count(&words) <= count(phrase) + BESIDE
            && (**phrase != "why not" || !refused.is_empty())
    };
    let named = |(_, phrases): &&(&str, &[&str])| phrases.iter().any(|phrase| fits(&phrase));
    SUBJECTS.iter().find(named).map(|(subject, _)| *subject)
}

/// Why calls in the last exchange of `history` did not go through, in the words
/// the model read then.
pub(crate) fn refused(history: &[Entry]) -> Vec<String> {
    let asks = |entry: &Entry| {
        matches!(
            entry,
            Entry::User {
                origin: Origin::Prompt,
                ..
            }
        )
    };
    let last = history.iter().rposition(asks).unwrap_or(0);
    let reasons = history[last..].iter().filter_map(|entry| match entry {
        Entry::Result { result, .. } if result.is_error => Some(result.content.clone()),
        _ => None,
    });
    let reasons: Vec<String> = reasons.collect();
    reasons[reasons.len().saturating_sub(REASONS)..].to_vec()
}

/// Performs `call` for a task that runs with `now`.
pub(crate) fn tell(now: &Moment, call: &Call) -> ToolResult {
    let (looked, facts) = match call.arguments["subject"].as_str().unwrap_or_default() {
        "model" => ("which model June uses", model(now)),
        "files" => ("where June keeps files", files(now)),
        "work" => ("how June works", work(now)),
        "refusal" => ("why June did not do it", refusal(now)),
        _ => ("what June can do", abilities(now)),
    };
    done(
        &format!(
            "What is true of you, June, as you would tell the person:\n{facts}\nAnswer their question \
             from this in a few words. Add nothing about yourself that is not here."
        ),
        format!("looked up {looked}"),
    )
}

/// What each of June's own tools does, as June says it to the person. The model
/// copies these words, so "their notes" would reach the person too.
fn does(tool: &str) -> Option<&'static str> {
    Some(match tool {
        ABOUT => "tell you how I work",
        habits::SAVE => "keep count of your habits, such as sleep, walks, meals and water",
        habits::READ => "tell you what you did, how much and when last, from those habits",
        notes::SAVE => "save a note when you ask for it",
        notes::FIND => "find what is in your notes",
        reminders::SET => {
            "remind you once at a time you name, in this window while it is open, or else when \
             it opens next"
        }
        reminders::LIST => "tell you which reminders are set",
        out::TAKE_OUT => "change or take out one of these when you ask, and you can undo it",
        _ => return None,
    })
}

fn abilities(now: &Moment) -> String {
    let mut lines = vec![
        "- I can talk: answer questions, explain, and write or translate a text here.".to_owned(),
    ];
    let mut own = true;
    let offered = now.offered.iter().map(ToolDef::spec);
    for spec in offered.filter(|spec| spec.name != skills::READ) {
        let line = match does(&spec.name) {
            Some(does) => format!("- I can {does}."),
            None => {
                own = false;
                format!("- {}: {}", spec.name, spec.description)
            }
        };
        lines.push(line);
    }
    if !now.route.is_visitor() {
        lines.push(
            "- I can keep my answers short, usual or long: choose it in the settings, or tell me \
             \"answer shorter from now on\"."
                .to_owned(),
        );
    }
    if !now.skills.is_empty() {
        lines.push(
            "- I can follow your own skills, the texts in `skills` in my folder, when you ask for \
             what one is for or say its name:"
                .to_owned(),
        );
    }
    for skill in now.skills.iter().take(skills::LISTED) {
        lines.push(format!("  - {}: {}", skill.name, skill.description));
    }
    if own && !now.route.is_visitor() {
        lines.push(if now.searches {
            "- When you ask me to search the web, I show you the exact words, and only after your \
             yes they go to Wikipedia and Marginalia. I read what they answer, and open no page."
                .to_owned()
        } else {
            "- I could search the web, which is switched off: you find it in the settings, under \
             Skills and tools."
                .to_owned()
        });
    }
    lines.push(if own {
        "- I can do nothing else yet: not send messages or mail, not open a web page, not see a calendar, and not open other files or apps."
            .to_owned()
    } else {
        "- I can do nothing else yet.".to_owned()
    });
    lines.join("\n")
}

fn model(now: &Moment) -> String {
    let Moment { route, model, .. } = now;
    if route.is_visitor() {
        return format!(
            "- June is the program. No model of June's writes here: {model}, a program that \
             visits, calls June's tools.\n- June cannot see where that program runs its model, \
             nor where it takes what it reads."
        );
    }
    let runs = if route.is_signed_in() {
        format!(
            "It runs on {}, not on this one, and you are signed in there.",
            route.name
        )
    } else if route.leaves_device {
        format!(
            "It runs at {}, not on this computer, with your own key.",
            route.name
        )
    } else {
        format!("It runs on this computer, in {}.", short(route.name))
    };
    let reads = now.context.map_or_else(
        || {
            "I do not know how much it can read at once, so I cannot say if a long text fits."
                .to_owned()
        },
        |context| {
            format!(
                "It can read about {context} tokens at once; a token is a short word or a part of \
                 one. In a long conversation the old results of my tools go first, then its oldest \
                 part. I say so, and on this computer I go by a short summary of it; the \
                 vault keeps every word."
            )
        },
    );
    let total: u32 = now.reads.iter().map(Line::tokens).sum();
    let parts = now.reads.iter();
    let parts: Vec<String> = parts
        .map(|line| format!("{} ({})", line.what(), line.tokens()))
        .collect();
    let given = if parts.is_empty() {
        String::new()
    } else {
        let parts = parts.join(", ");
        format!("- For this answer it was given about {total} tokens: {parts}.\n")
    };
    format!(
        "- June is the program, and the model that writes my words is {model}. {runs}\n- {reads}\n\
         {given}- I do not know more about how the model was made."
    )
}

fn files(now: &Moment) -> String {
    // The full path names the person's account on this computer.
    let vault = if now.route.leaves_device {
        now.root.file_name().unwrap_or_default().to_string_lossy()
    } else {
        now.root.to_string_lossy()
    };
    let offered: BTreeSet<&str> = now
        .offered
        .iter()
        .map(|def| def.spec().name.as_str())
        .collect();
    let mut kept = vec!["conversations in `threads`"];
    for (tool, place) in [
        (habits::SAVE, "habits in `habits`, one file a year"),
        (notes::SAVE, "notes in `notes`, one file each"),
        (reminders::SET, "reminders in `reminders`, one file a year"),
    ] {
        if offered.contains(tool) {
            kept.push(place);
        }
    }
    format!(
        "- Everything I keep for you is in your vault, the folder {vault} on this computer: {}.\n\
         - They are plain text files. You can open, change or delete them with any editor.",
        kept.join("; ")
    )
}

fn work(now: &Moment) -> String {
    let unless = if cfg!(target_os = "macos") {
        ", unless you let me run in the background: the switch is in the window, in the list of \
         models"
    } else {
        ""
    };
    let leaves = if now.route.is_visitor() {
        format!(
            "{}, a program that visits, calls June's tools. What they give it may leave this \
             computer; the files stay.",
            now.model
        )
    } else if now.route.leaves_device {
        format!(
            "Each message goes to {} over the internet, with this conversation, for the model runs \
             there. The files stay on this computer.",
            now.route.name
        )
    } else {
        "The model runs on this computer, so nothing you write to it leaves.".to_owned()
    };
    let searches = match now.searches {
        true => "- A search of the web sends the words you said yes to, and nothing else.\n",
        false => "",
    };
    format!(
        "- {leaves}\n{searches}\
         - June's code hands the message to the model. The model can only ask for a tool; June's code \
         checks the call and does it, or refuses.\n\
         - Each request to a model leaves a receipt, which you can open in the window.\n\
         - I see this conversation only, and no key or password.\n\
         - With my window closed I do nothing{unless}."
    )
}

fn refusal(now: &Moment) -> String {
    if now.refused.is_empty() {
        return format!(
            "- No rule of mine stopped anything in the answer before this one. If I said there \
             that I cannot do something, the reason is that I have no tool for it.\n{}",
            abilities(now)
        );
    }
    let reasons = now.refused.iter().map(|why| format!("- {why}"));
    format!(
        "In the answer before this one something was not done. June's code gave you, the model, this reason:\n{}",
        reasons.collect::<Vec<_>>().join("\n")
    )
}

#[cfg(test)]
mod tests {
    use june_llm::{StopReason, Usage};

    use super::super::tests::{Vault, moment};
    use super::*;
    use crate::providers::presets;

    fn local() -> Route {
        let mut presets = presets(None).into_iter().map(|preset| preset.route);
        presets.find(|route| !route.leaves_device).unwrap()
    }

    fn told(now: &Moment, subject: &str) -> String {
        let call = Call {
            id: "c1".into(),
            name: ABOUT.into(),
            arguments: json!({ "subject": subject }),
        };
        let result = tell(now, &call);
        assert!(!result.is_error);
        result.content
    }

    #[test]
    fn a_question_about_june_is_known_from_one_about_the_world() {
        let refused = ["No reminder was set.".to_owned()];
        for (message, about) in [
            ("What can you do?", "abilities"),
            ("Hi June! What can you do for me?", "abilities"),
            ("Which model are you?", "model"),
            ("Are you ChatGPT?", "model"),
            ("How much can you read at once?", "model"),
            ("Where do you keep my notes?", "files"),
            ("Does what I write here leave this computer?", "work"),
            ("Why did you refuse that?", "refusal"),
            ("Why didn't you save that?", "refusal"),
            ("Why not?", "refusal"),
        ] {
            let call = first_look(message, &refused).unwrap_or_else(|| panic!("{message}"));
            assert_eq!(call.arguments["subject"], about, "{message}");
        }
        for message in [
            "What can you do about a leaking tap in an old kitchen?",
            "Which model should I buy?",
            "Where are my keys?",
            "Why did the king refuse the crown?",
            "I walked 30 minutes.",
        ] {
            assert!(first_look(message, &refused).is_none(), "{message}");
        }
        // It may also follow plain talk.
        assert!(first_look("Why not?", &[]).is_none());
    }

    #[test]
    fn june_names_each_tool_it_was_offered_and_no_other() {
        let vault = Vault::new();
        let mut now = moment(&vault.0, "", local());
        let all = told(&now, "abilities");
        for def in &now.offered {
            let name = &def.spec().name;
            assert!(all.contains(does(name).unwrap()), "{name}");
        }
        now.offered.retain(|def| def.spec().name == notes::FIND);
        let one = told(&now, "abilities");
        assert!(one.contains(does(notes::FIND).unwrap()));
        assert!(!one.contains(does(notes::SAVE).unwrap()));
        assert!(!told(&now, "files").contains("reminders"));
        assert!(!one.contains("skill"));
        now.skills.push(Skill {
            name: "tea".into(),
            description: "How they like it.".into(),
            text: String::new(),
        });
        assert!(told(&now, "abilities").contains("- tea: How they like it."));
    }

    #[test]
    fn a_visiting_program_is_told_that_june_does_not_know_where_its_model_runs() {
        let vault = Vault::new();
        let now = Moment {
            model: "Big model".into(),
            ..moment(&vault.0, "", Route::visitor())
        };
        for subject in ["model", "work"] {
            let words = told(&now, subject);
            assert!(words.contains("Big model, a program that visits, calls June's tools"));
            for wrong in ["your own key", "over the internet", "A visiting program"] {
                assert!(!words.contains(wrong), "{subject}: {words}");
            }
        }
    }

    #[test]
    fn june_tells_a_remote_model_where_words_go_and_no_path() {
        let vault = Vault::new();
        let folder = vault.0.parent().unwrap().to_string_lossy().into_owned();
        for route in presets(None).into_iter().map(|preset| preset.route) {
            let (away, name) = (route.leaves_device, route.name);
            let now = moment(&vault.0, "", route);
            assert!(told(&now, "model").contains("36864 tokens"));
            assert_eq!(told(&now, "files").contains(&folder), !away, "{name}");
            let work = told(&now, "work");
            assert!(work.contains("With my window closed I do nothing"));
            let can = cfg!(target_os = "macos");
            assert_eq!(work.contains("run in the background"), can);
            assert_eq!(work.contains(name) && work.contains("internet"), away);
        }
    }

    #[test]
    fn a_reason_is_from_the_last_exchange_alone() {
        let asks = |text: &str| Entry::User {
            text: text.into(),
            origin: Origin::Prompt,
        };
        let result = |result: ToolResult| Entry::Result {
            call_id: "c1".into(),
            name: "save_note".into(),
            result,
            reason: None,
        };
        let says = Entry::Assistant {
            parts: Vec::new(),
            stop: StopReason::Stop,
            usage: Usage::default(),
        };
        let mut history = vec![
            asks("One"),
            result(ToolResult::error("old")),
            says.clone(),
            asks("Two"),
            result(ToolResult::ok("done")),
            result(ToolResult::error("new")),
            says.clone(),
        ];
        assert_eq!(refused(&history), ["new"]);
        history.extend([asks("Three"), says]);
        assert!(refused(&history).is_empty());
        assert!(refused(&[]).is_empty());

        let vault = Vault::new();
        let now = moment(&vault.0, "", local());
        assert!(told(&now, "refusal").contains("no tool for it"));
    }
}
