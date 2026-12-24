//! Finds a reply that refuses. A small model that is offered tools takes a
//! question for a task that lacks one: "How long do I boil an egg?", "I do
//! not have a tool for that". June then asks once more without tools, and the
//! person sees only what comes of it. English only, like June's other words.

use june_agent::Entry;
use june_llm::Part;

use super::notes::plain;

/// First words of a reply that may refuse, as [`plain`] writes them.
const OPENS: &str = "i im no sorry unfortunately while as";
/// What a refusal says in its first sentence.
const REFUSES: [&str; 10] = [
    "cannot",
    "cant",
    "can not",
    "do not have",
    "dont have",
    "not able to",
    "unable to",
    "do not know",
    "dont know",
    "not sure",
];
/// A first sentence longer than this is judged by what is there, in bytes.
const LONG: usize = 300;

/// Whether `reply` refuses in its first sentence.
fn refuses(reply: &str) -> bool {
    let first = plain(first_sentence(reply).unwrap_or(reply));
    let words = format!(" {first} ");
    let opens = first.split(' ').next().unwrap_or_default();
    super::claims::is_in(opens, OPENS)
        && REFUSES
            .iter()
            .any(|refusal| words.contains(&format!(" {refusal} ")))
}

/// Whether the last of a run's `entries` is a refusal to which no tool led.
pub(super) fn refused(entries: &[Entry]) -> bool {
    let looked = |entry: &Entry| matches!(entry, Entry::Result { .. });
    let Some(Entry::Assistant { parts, .. }) = entries.last() else {
        return false;
    };
    !entries.iter().any(looked) && refuses(&text(parts))
}

/// The first sentence of `reply`, once it has ended.
fn first_sentence(reply: &str) -> Option<&str> {
    let ends = reply.char_indices().find(|(at, c)| match c {
        '\n' => !reply[..*at].trim().is_empty(),
        '.' | '!' | '?' => reply[at + 1..].starts_with(char::is_whitespace),
        _ => false,
    });
    ends.map(|(at, _)| &reply[..at])
}

fn text(parts: &[Part]) -> String {
    let texts = parts.iter().filter_map(|part| match part {
        Part::Text(text) => Some(text.as_str()),
        _ => None,
    });
    texts.collect()
}

/// Keeps a reply from the person while it may be a refusal: until its first
/// word shows that it is none, or its first sentence has ended.
#[derive(Default)]
pub(crate) struct Hold {
    held: String,
    shows: bool,
}

impl Hold {
    /// What the person may see now that `delta` has come.
    pub(crate) fn pass<'a>(&mut self, delta: &'a str) -> std::borrow::Cow<'a, str> {
        if self.shows {
            return delta.into();
        }
        self.held.push_str(delta);
        let begun = self.held.trim_start();
        let first = begun.split_once(char::is_whitespace);
        self.shows = match first {
            Some((word, _)) if !super::claims::is_in(&plain(word), OPENS) => true,
            _ => {
                let judged = first_sentence(begun).is_some() || begun.len() > LONG;
                judged && !refuses(begun)
            }
        };
        match self.shows {
            true => std::mem::take(&mut self.held).into(),
            false => "".into(),
        }
    }

    /// What was kept of a whole reply with these `parts` that stands: it
    /// calls a tool, or is no refusal.
    pub(crate) fn rest(self, parts: &[Part]) -> Option<String> {
        let calls = parts
            .iter()
            .any(|part| matches!(part, Part::ToolCall { .. }));
        let stands = !self.shows && !self.held.is_empty() && (calls || !refuses(&self.held));
        stands.then_some(self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_refuses_in_its_first_sentence_or_not_at_all() {
        for reply in [
            "I do not have a tool that can tell you who wrote Dracula. However, I can help.",
            "I can't tell you what to cook, since I don't have recipes.",
            "I'm sorry, I cannot answer that question.",
            "I\u{2019}m not able to give instructions",
            "Unfortunately, I don't know that. Shall I look?",
            "No, I cannot see your screen.",
            "I can write one, but I can't send it. Shall I?",
        ] {
            assert!(refuses(reply), "{reply}");
        }
        for reply in [
            "Boil it for 7.5 minutes. I cannot say more without its size.",
            "You cannot fold it flat without its corners.",
            "I would simmer it for ten minutes.",
            "I noted it.",
            "",
        ] {
            assert!(!refuses(reply), "{reply}");
        }
    }

    #[test]
    fn a_refusal_is_kept_from_the_person_and_any_other_reply_is_not() {
        let stream = |reply: &str| {
            let mut hold = Hold::default();
            let mut seen = Vec::new();
            for word in reply.split_inclusive(' ') {
                seen.push(hold.pass(word).into_owned());
            }
            (seen, hold.rest(&[Part::Text(reply.to_owned())]))
        };
        let (seen, rest) = stream("I do not have a tool for that. However, I can help you.");
        assert!(seen.concat().is_empty() && rest.is_none());
        // Another first word: it streams from there.
        let (seen, rest) = stream("Bram Stoker wrote it.");
        assert_eq!(seen, ["Bram ", "Stoker ", "wrote ", "it."]);
        assert!(rest.is_none());
        // One that might have refused waits for its first sentence.
        let (seen, rest) = stream("I would boil it. Then cool it.");
        assert_eq!(seen[..3].concat(), "");
        assert_eq!(seen.concat(), "I would boil it. Then cool it.");
        assert!(rest.is_none());
        // It ends before its first sentence is known to have ended.
        let (seen, rest) = stream("I would boil it.");
        assert_eq!(
            (seen.concat().as_str(), rest.as_deref()),
            ("", Some("I would boil it."))
        );
    }

    #[test]
    fn a_refusal_after_a_tool_has_looked_stands() {
        let reply = Entry::Assistant {
            parts: vec![Part::Text("I do not have a note on that.".to_owned())],
            stop: june_llm::StopReason::Stop,
            usage: Default::default(),
        };
        assert!(refused(std::slice::from_ref(&reply)));
        let result = Entry::Result {
            call_id: "c1".to_owned(),
            name: "find_notes".to_owned(),
            result: june_agent::ToolResult::ok("nothing"),
            reason: None,
        };
        assert!(!refused(&[result, reply]));
    }
}
