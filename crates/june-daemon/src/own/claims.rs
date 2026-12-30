//! Catches a reply that says June saved something when no tool did. A small
//! model writes "I've saved it" after it has read that a few times, and the
//! person would believe it. English only, like June's other words.

use std::collections::BTreeSet;

use june_agent::Entry;
use june_llm::Part;

use super::change;
use super::notes::{ASKING, plain, telling};
use super::reminders::SET;

/// What the person reads under such a reply.
const UNSAVED: &str = "Nothing was saved with this answer.";
const UNSET: &str = "No reminder was set with this answer.";
const UNCHANGED: &str = "Nothing was changed with this answer.";

/// First words of a question that a true "I've saved it" can answer, beside
/// [`ASKING`].
const LOOKS_BACK: &str = "are did do does had has have is was were";
/// First words that ask for a text, in which "I" is the person.
const ASKS_FOR_TEXT: &str = "draft rewrite summarise summarize translate write";
/// Words of an answer to what June said or did, which name no new thing.
const NODS: &str = "alright awesome cool fine great nice okay perfect right super wonderful";
/// First words that take up an offer.
pub(super) const TAKES: &str = "yes yeah yep yup sure please do go";

const DONE: &str = "saved noted recorded logged stored";
const DOING: &str = "saving noting recording logging storing";
const TO_DO: &str = "save note record log store";
/// The same of a change, which a reply claims only where one was asked for.
const CHANGED: &str = "cancelled canceled changed corrected deleted edited erased fixed moved \
     postponed removed replaced rescheduled taken ticked updated";
const CHANGING: &str = "cancelling canceling changing correcting deleting moving removing taking \
     updating";
const TO_CHANGE: &str = "cancel change correct delete move remove take update";
const BETWEEN: &str = "just also now then successfully";

/// Looks at a run's own entries, and returns what the person reads under the
/// last reply when it is not true.
pub(super) type Untrue = Box<dyn Fn(&[Entry]) -> Option<String> + Send>;

/// What finds a false claim in a reply to `message`, given the tools that
/// `write`. A claim is false when none that could make it true has written in
/// this run.
pub(super) fn refute(message: &str, write: BTreeSet<String>) -> Option<Untrue> {
    let changes = change::wish(message, true).is_some();
    let saves = changes || may_ask_to_save(message);
    // "Done." alone says that something was, also where no word asks for it.
    if !saves && !says_something(message) {
        return None;
    }
    Some(Box::new(move |entries| {
        // A reminder is set by its own tool alone.
        let wrote = |claim: &str| {
            entries.iter().any(|entry| {
                matches!(entry, Entry::Result { name, result, .. }
                    if !result.is_error && write.contains(name) && (claim != UNSET || name == SET))
            })
        };
        let Some(Entry::Assistant { parts, .. }) = entries.last() else {
            return None;
        };
        let mut said = parts.iter().filter_map(|part| match part {
            Part::Text(text) if !saves && plain(text) != "done" => None,
            Part::Text(text) => claimed(text, changes).filter(|claim| !wrote(claim)),
            _ => None,
        });
        said.next().map(str::to_owned)
    }))
}

/// Has the model read `Done.` where June said that it saved something, in the
/// `entries` of an earlier exchange. Its call and the result stay. A small
/// model that reads four such sentences writes the fifth without a call: 5 of
/// 10 times, and never with this. A long reply says more than that, and stays.
pub(super) fn quiet(entries: &mut [Entry]) {
    const LONG: usize = 400;
    for entry in entries {
        let Entry::Assistant { parts, .. } = entry else {
            continue;
        };
        for part in parts {
            if let Part::Text(text) = part
                && text.chars().count() <= LONG
                && claimed(text, true).is_some()
            {
                "Done.".clone_into(text);
            }
        }
    }
}

pub(super) fn is_in(word: &str, list: &str) -> bool {
    list.split(' ').any(|other| other == word)
}

/// Whether a reply that claims to have saved something can only mean what
/// `message` says: not what was saved before it, nor a text that the person
/// wants written.
fn may_ask_to_save(message: &str) -> bool {
    let words = plain(message);
    let first = words.split(' ').next().unwrap_or_default();
    if !says_something(message) {
        return false;
    }
    let names = telling(message).iter().any(|word| !is_in(word, NODS));
    (names || is_in(first, TAKES)) && claimed(message, false).is_none()
}

/// Whether `message` is more than a question, thanks, a nod or a text to write.
fn says_something(message: &str) -> bool {
    let words = plain(message);
    let first = words.split(' ').next().unwrap_or_default();
    let elsewhere = [ASKING, LOOKS_BACK, ASKS_FOR_TEXT];
    !first.starts_with("thank")
        && !elsewhere.iter().any(|list| is_in(first, list))
        && !words
            .split(' ')
            .all(|word| is_in(word, NODS) || is_in(word, "bye no ok"))
}

/// What to tell the person if `reply` says that June has saved something, or
/// does it now; or, with `changes`, that it has changed something.
fn claimed(reply: &str, changes: bool) -> Option<&'static str> {
    if plain(reply) == "done" {
        return Some(UNSAVED);
    }
    let ends = |c: char| matches!(c, '.' | '!' | '\n');
    reply.split_inclusive(ends).find_map(|sentence| {
        // An offer is no claim.
        let words = plain(sentence);
        let words: Vec<&str> = words.split(' ').collect();
        let offers = ["if", "once", "when", "whenever"];
        if sentence.contains('?') || words.iter().any(|word| offers.contains(word)) {
            return None;
        }
        (0..words.len()).find_map(|at| claim_at(&words[at..], at == 0, changes))
    })
}

/// The claim that `words` begin with, at the `start` of a sentence or not.
fn claim_at(words: &[&str], start: bool, changes: bool) -> Option<&'static str> {
    let (said, rest) = match words {
        ["ive", rest @ ..] | ["i" | "has" | "have", "have" | "been", rest @ ..] => (DONE, rest),
        ["ill", rest @ ..] | ["i", "will", rest @ ..] | ["let", "me", rest @ ..] => (TO_DO, rest),
        ["im", rest @ ..] | ["i", "am", rest @ ..] => (DOING, rest),
        ["i", rest @ ..] => (DONE, rest),
        _ if start => (DONE, words),
        _ => return None,
    };
    let skipped = rest.iter().take_while(|word| is_in(word, BETWEEN)).count();
    match &rest[skipped..] {
        [_, "nothing" | "no", ..] => None,
        [verb, ..] if is_in(verb, said) => Some(UNSAVED),
        [verb, ..] if changes && is_in(verb, change_of(said)) => Some(UNCHANGED),
        ["remind", "you", ..] if said == TO_DO => Some(UNSET),
        // June remembers nothing by itself, only what a tool wrote.
        ["remember", ..]
        | ["keep", _, "in", "mind", ..]
        | ["keep", "that" | "this" | "your", "idea" | "note", ..]
            if said == TO_DO =>
        {
            Some(UNSAVED)
        }
        ["set", rest @ ..] if rest.iter().take(3).any(|word| *word == "reminder") => Some(UNSET),
        _ => None,
    }
}

fn change_of(said: &str) -> &'static str {
    match said {
        DONE => CHANGED,
        DOING => CHANGING,
        _ => TO_CHANGE,
    }
}

#[cfg(test)]
mod tests {
    use june_agent::ToolResult;
    use june_llm::{StopReason, Usage};

    use super::*;

    fn reply(text: &str) -> Entry {
        Entry::Assistant {
            parts: vec![Part::Text(text.into())],
            stop: StopReason::Stop,
            usage: Usage::default(),
        }
    }

    fn wrote(is_error: bool) -> Entry {
        Entry::Result {
            call_id: "c1".into(),
            name: "save_note".into(),
            result: ToolResult {
                is_error,
                ..ToolResult::ok("")
            },
            reason: None,
        }
    }

    #[test]
    fn a_reminder_is_only_set_by_its_own_tool() {
        let tools = ["save_note", SET].map(str::to_owned);
        let refute = refute("Remind me at 9 to call Ana.", tools.into()).unwrap();
        let by = |name: &str| {
            let mut entry = wrote(false);
            if let Entry::Result { name: tool, .. } = &mut entry {
                name.clone_into(tool);
            }
            entry
        };
        let said = |tool, text| refute(&[by(tool), reply(text)]);
        let set = "I've set a reminder for 9.";
        assert_eq!(said("save_note", set).as_deref(), Some(UNSET));
        assert_eq!(said(SET, set), None);
        assert_eq!(said(SET, "I've saved the reminder."), None);
        assert_eq!(said("save_note", "I've saved it."), None);
    }

    #[test]
    fn a_bare_done_is_untrue_when_nothing_was_done() {
        let done = [reply("Done.")];
        for message in ["I did not run yesterday.", "Go dark please."] {
            let refute = refute(message, ["save_note".to_owned()].into()).unwrap();
            assert_eq!(refute(&done).as_deref(), Some(UNSAVED), "{message}");
            assert_eq!(refute(&[wrote(false), reply("Done.")]), None);
            assert_eq!(refute(&[reply("That is all right.")]), None);
        }
        assert!(refute("Is it done?", BTreeSet::new()).is_none());
    }

    #[test]
    fn a_reply_that_says_it_saved_something_is_a_claim() {
        for said in [
            "I've saved your walk and sleep for today. Anything else?",
            "I saved the note about your sister's new job in your vault.",
            "Well done! I have also recorded it.",
            "I'll save that you meditated today.",
            "Sure. Let me note that down for you.",
            "Your walk has been logged.",
            "Noted! The bins go out on Thursday.",
            "I'll remember that Ana prefers tea. Would you like me to save this as a note?",
            "I will keep that idea for you.",
            "I'll keep this in mind.",
            "Done.",
        ] {
            assert_eq!(claimed(said, false), Some(UNSAVED), "{said}");
        }
        for said in [
            "I'll remind you tomorrow at 9.",
            "I've set a reminder for tomorrow.",
        ] {
            assert_eq!(claimed(said, false), Some(UNSET), "{said}");
        }
        for said in [
            "I have not saved anything.",
            "I've saved nothing.",
            "I can save it as a note. Would you like me to?",
            "If you tell me how long, I'll save it.",
            "This conversation is saved as a file on this computer.",
            "I can't set reminders yet.",
            "Would you like me to save this?",
            "I'll keep it short.",
            "I'll keep that in English.",
            "I remember nothing after this conversation.",
            "I can remember it if you want a note.",
        ] {
            assert_eq!(claimed(said, false), None, "{said}");
        }
    }

    #[test]
    fn a_model_does_not_read_its_own_claims_again() {
        let long = format!("I've saved it. {}", "More of it. ".repeat(40));
        let mut entries = [reply("I've saved it! Bye."), reply("Hi."), reply(&long)];
        quiet(&mut entries);
        assert_eq!(entries, [reply("Done."), reply("Hi."), reply(&long)]);
    }

    #[test]
    fn a_claim_is_false_only_when_nothing_was_written_for_this_message() {
        let write = || BTreeSet::from(["save_note".to_owned()]);
        let claim = || reply("I've saved it.");
        for message in [
            "My sister has a new job.",
            "Yes please",
            "OK, I walked home.",
        ] {
            let refute = refute(message, write()).unwrap();
            assert_eq!(refute(&[claim()]).as_deref(), Some(UNSAVED));
            assert!(refute(&[wrote(true), claim()]).is_some());
            assert!(refute(&[wrote(false), claim()]).is_none());
            assert!(refute(&[reply("How nice.")]).is_none());
        }
        // It may well be true of what was saved before.
        for message in [
            "Did you save my walk?",
            "What did I tell you about the boiler?",
            "Thanks for saving my walk!",
            "OK great",
            "Write to Tom that I've saved the file.",
        ] {
            assert!(refute(message, write()).is_none(), "{message}");
        }
    }

    #[test]
    fn a_claimed_change_counts_only_where_one_was_asked_for() {
        for said in [
            "I've changed your walk to 45 minutes.",
            "Your dentist reminder has been moved to 10:00.",
            "Deleted!",
            "I'll remove that note.",
        ] {
            assert_eq!(claimed(said, true), Some(UNCHANGED), "{said}");
            assert_eq!(claimed(said, false), None, "{said}");
        }
        for said in ["I couldn't change it.", "Shall I delete it?", "Which walk?"] {
            assert_eq!(claimed(said, true), None, "{said}");
        }
        for asked in ["Delete it", "Change my walk to 45 minutes"] {
            assert!(refute(asked, BTreeSet::new()).is_some(), "{asked}");
        }
    }
}
