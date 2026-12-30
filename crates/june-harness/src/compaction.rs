//! A summary of the older half of a long conversation, written once an
//! answer is out and read in place of what later requests leave out.
//!
//! The conversation stays the record. A summary holds the mark of the words
//! it was made from, so one whose words were edited, erased or run under
//! another scope since is not read again.

use june_agent::{Config, Entry, Origin, cut_ahead};
use june_core::sha256_hex;
use june_llm::{Input, Message, Part, Request, StopReason};

/// Most tokens one summary may take; it is asked for in fewer.
const MOST: u32 = 400;
/// Bytes of a token, as the agent's own estimate counts them.
const BYTES: usize = 3;
const SYSTEM: &str = "You are June, a personal assistant.";
const ASK: &str = "Summarise the conversation above for your own later use: every fact the person \
    told, with exact names, numbers and dates, and what was decided. Plain text, at most 150 \
    words.";

/// What stands for the first entries of a conversation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Summary {
    pub text: String,
    /// How many entries it covers.
    pub covers: usize,
    /// The mark of their words.
    pub mark: String,
}

impl Summary {
    /// Whether it was made from the first of these `entries`, as they are now.
    pub fn is_of(&self, entries: &[Entry]) -> bool {
        let covered = entries.get(..self.covers);
        covered.is_some_and(|covered| mark(covered) == self.mark)
    }
}

/// One request for a summary, and what it will cover.
#[derive(Debug)]
pub struct Step {
    pub request: Request,
    covers: usize,
    mark: String,
}

impl Step {
    /// The summary in the model's `reply`; none if there is none to use. One
    /// that ran out of room ends with its last whole sentence.
    pub fn finish(self, reply: &Message) -> Option<Summary> {
        let text = reply.text();
        let text = match reply.stop {
            StopReason::Stop => text.trim(),
            StopReason::Length => text.rfind(['.', '\n']).map(|end| text[..=end].trim())?,
            _ => return None,
        };
        (!text.is_empty()).then(|| Summary {
            text: text.to_owned(),
            covers: self.covers,
            mark: self.mark,
        })
    }
}

/// The next request on the way to a summary of all that the next message may
/// push out of `entries`; none once `had` covers that. It reads the summary
/// before, and as many whole exchanges after it as fit.
pub fn next(config: &Config, entries: &[Entry], had: Option<&Summary>) -> Option<Step> {
    let had = had.filter(|had| had.is_of(entries));
    let from = had.map_or(0, |had| had.covers);
    let goal = cut_ahead(config, entries);
    if from >= goal {
        return None;
    }
    let limit = usize::try_from(config.context?.saturating_sub(MOST)).ok()? * BYTES;
    let before = had.map(|had| format!("What was said before, in short:\n{}\n\n", had.text));
    let before = before.unwrap_or_default();
    let room = limit.checked_sub(SYSTEM.len() + before.len() + ASK.len() + 2)?;
    let ends = (from + 1..=goal).filter(|&at| at == goal || begins(&entries[at]));
    let ends: Vec<usize> = ends.collect();
    let fits = |at: &&usize| said(&entries[from..**at]).len() <= room;
    // An exchange that is too long by itself goes in as far as it fits.
    let covers = *ends.iter().rev().find(fits).or(ends.first())?;
    let mut talk = said(&entries[from..covers]);
    talk.truncate(talk.floor_char_boundary(room));
    Some(Step {
        request: Request {
            model: config.model.clone(),
            system: Some(SYSTEM.to_owned()),
            messages: vec![Input::User(format!("{before}{talk}\n\n{ASK}"))],
            tools: Vec::new(),
            max_tokens: Some(MOST),
            disable_thinking: config.disable_thinking,
        },
        covers,
        mark: mark(&entries[..covers]),
    })
}

fn begins(entry: &Entry) -> bool {
    matches!(entry, Entry::User { origin, .. } if *origin == Origin::Prompt)
}

fn mark(entries: &[Entry]) -> String {
    sha256_hex(&said(entries))
}

/// What the person and June said, without calls, results and replies that
/// were taken back.
fn said(entries: &[Entry]) -> String {
    let mut lines = Vec::new();
    for (at, entry) in entries.iter().enumerate() {
        let back = matches!(
            entries.get(at + 1),
            Some(Entry::Refuted { .. } | Entry::Withdrawn)
        );
        match entry {
            Entry::User { text, .. } => lines.push(format!("The person: {}", text.trim())),
            Entry::Assistant { parts, .. } if !back => {
                let texts = parts.iter().filter_map(|part| match part {
                    Part::Text(text) if !text.trim().is_empty() => Some(text.trim()),
                    _ => None,
                });
                lines.extend(texts.map(|text| format!("You: {text}")));
            }
            _ => {}
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use june_agent::Outcome;
    use june_llm::Usage;

    use super::*;

    fn exchange(asked: &str, answer: &str) -> [Entry; 3] {
        [
            Entry::User {
                text: asked.to_owned(),
                origin: Origin::Prompt,
            },
            Entry::Assistant {
                parts: vec![Part::Text(answer.to_owned())],
                stop: StopReason::Stop,
                usage: Usage::default(),
            },
            Entry::End(Outcome::Answered),
        ]
    }

    /// `count` exchanges of about 100 tokens each.
    fn talk(count: usize) -> Vec<Entry> {
        let long = "It goes on. ".repeat(20);
        let one = |at| exchange(&format!("Question {at}. {long}"), "Answer.");
        (0..count).flat_map(one).collect()
    }

    fn config(context: Option<u32>) -> Config {
        Config {
            model: "m".into(),
            system: None,
            tools: Vec::new(),
            max_tokens: None,
            disable_thinking: true,
            turn_limit: None,
            context,
            earlier: None,
        }
    }

    fn reply(text: &str, stop: StopReason) -> Message {
        Message {
            parts: vec![Part::Text(text.to_owned())],
            stop,
            usage: Usage::default(),
            failure: None,
        }
    }

    fn asked(step: &Step) -> &str {
        match &step.request.messages[..] {
            [Input::User(text)] => text,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn it_covers_what_the_next_message_may_push_out_and_reads_the_one_before() {
        let limit = config(Some(1_200));
        assert!(next(&limit, &talk(4), None).is_none(), "all of it fits");
        assert!(next(&config(None), &talk(40), None).is_none(), "no limit");

        let entries = talk(12);
        let step = next(&limit, &entries, None).unwrap();
        assert!(asked(&step).starts_with("The person: Question 0."));
        assert!(asked(&step).ends_with(ASK));
        assert!(june_agent::estimate(&step.request) <= 1_200 - MOST + 1);
        let mut had = step.finish(&reply("Zero.", StopReason::Stop)).unwrap();
        assert!(had.covers.is_multiple_of(3), "whole exchanges");
        while let Some(step) = next(&limit, &entries, Some(&had)) {
            assert!(asked(&step).starts_with("What was said before, in short:\n"));
            assert!(!asked(&step).contains("Question 0."));
            let more = step.finish(&reply("More.", StopReason::Stop)).unwrap();
            assert!(more.covers > had.covers);
            had = more;
        }
        assert_eq!(had.covers, cut_ahead(&limit, &entries));
        assert!(
            had.covers < entries.len(),
            "the latest exchange stays whole"
        );
    }

    #[test]
    fn a_summary_of_words_that_changed_is_not_read_and_not_built_on() {
        let limit = config(Some(1_200));
        let mut entries = talk(12);
        let step = next(&limit, &entries, None).unwrap();
        let had = step.finish(&reply("Zero.", StopReason::Stop)).unwrap();
        assert!(had.is_of(&entries));
        assert!(!had.is_of(&entries[..had.covers - 1]), "some are gone");
        entries.extend(talk(1));
        assert!(had.is_of(&entries), "more was said after it");
        entries[0] = exchange("Another question", "")[0].clone();
        assert!(!had.is_of(&entries));
        let again = next(&limit, &entries, Some(&had)).unwrap();
        assert!(asked(&again).starts_with("The person: Another question"));
    }

    #[test]
    fn an_exchange_too_long_for_one_request_goes_in_as_far_as_it_fits() {
        let mut entries = exchange(&"é".repeat(9_000), "Yes.").to_vec();
        entries.extend(talk(3));
        let step = next(&config(Some(1_200)), &entries, None).unwrap();
        assert_eq!(step.covers, 3);
        assert!(june_agent::estimate(&step.request) <= 1_200);
        // No room for any question.
        assert!(next(&config(Some(MOST)), &entries, None).is_none());
    }

    #[test]
    fn half_a_sentence_and_a_failed_reply_are_no_summary() {
        let step = || next(&config(Some(1_200)), &talk(12), None).unwrap();
        let cut = reply("Eva comes. She likes te", StopReason::Length);
        assert_eq!(step().finish(&cut).unwrap().text, "Eva comes.");
        for (text, stop) in [
            ("no whole sentence", StopReason::Length),
            (" ", StopReason::Stop),
            ("Eva comes.", StopReason::Error),
            ("Eva comes.", StopReason::Aborted),
        ] {
            assert!(step().finish(&reply(text, stop)).is_none(), "{text}");
        }
    }

    #[test]
    fn what_was_taken_back_is_not_summed_up() {
        let mut entries = exchange("Can you fly?", "I can fly.").to_vec();
        entries.insert(2, Entry::Withdrawn);
        entries.insert(3, exchange("", "I cannot.")[1].clone());
        assert_eq!(said(&entries), "The person: Can you fly?\nYou: I cannot.");
    }
}
