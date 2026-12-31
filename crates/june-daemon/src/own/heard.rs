//! What a message tells of the person: which of its words may be a source,
//! and which facts a model named in them hold. A model finds, June's code
//! decides: a fact stands in the person's own words about real things that
//! last. What June is not sure of it leaves out.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use june_llm::{Input, Request};

use super::claims::is_in;
use super::{me, today};

/// Words by which a message is about things that are not so.
const INVENTED: [&str; 24] = [
    "play the role",
    "riddle",
    "haiku",
    "imagine",
    "pretend",
    "suppose",
    "roleplay",
    "role play",
    "let s play",
    "act as",
    "be my",
    "you are my",
    "if i",
    "if we",
    "if my",
    "i were",
    "story",
    "poem",
    "novel",
    "scene",
    "dialogue",
    "speech",
    "tale",
    "first person",
];
/// Words by which a sentence hands over a text, or tells what others said.
const TELLS: &str = "said says say told tells asked asks wrote writes write called calls";
const TELLS_WHOM: &str = "me us that to i we he she they";
const WORKS_ON: &str =
    "translate summarise summarize correct proofread rewrite rephrase shorten explain";
/// Words of the first person. "Me" alone asks for something: "remind me".
const OWN: &str = "i my mine we our";
/// A plan, a wish, a guess, a mood or a single day is no lasting fact.
const PASSING: [&str; 36] = [
    "went for",
    "i am at the",
    "i m at the",
    "i ll",
    "i will",
    "we ll",
    "we will",
    "might",
    "maybe",
    "perhaps",
    "would",
    "could",
    "wish",
    "hope",
    "wonder",
    "hurry",
    "tired",
    "hungry",
    "sad",
    "crying",
    "angry",
    "bored",
    "today",
    "tonight",
    "tomorrow",
    "yesterday",
    "this morning",
    "this week",
    "this evening",
    "last night",
    "last week",
    "just now",
    "just finished",
    "just had",
    "at the moment",
    "right now",
];
/// What the person did once or wants now, after "I" or "we" at the start.
const ONCE: &str = "want need had missed slept ate forgot lost bought saw ran walked drank";
/// Words a question begins with, and those that make one of "when" and "where".
const QUESTION: &str = "how what who whom whose why which did do does is are was were can could \
    should shall will would";
const INVERTS: &str = "did do does is are was were am have had can could should shall will would";
/// Words too common to tell that two sentences say the same.
const COMMON: &str = "person their they have with that this";

/// What the model is asked, as tried on 128 messages. Held to a JSON shape,
/// a small model finds nothing.
const ASKS: &str = r#"You read one message and list what it tells about the person who wrote it, or about someone in their life, that will still be true in a month: names, relations, age, home, work, study, languages, interests, tastes, habits, health needs. A request often tells one on the way. What they ask for, want now or thank for is none.
Write one line for each: the exact words copied from the message | the fact as a short sentence about "the person", with names | me, family, partner, friend, colleague or other. Write only NONE when there is nothing.

Message: My sister Eva is a vet, what does she earn?
My sister Eva is a vet | Their sister Eva is a vet. | family

Message: I'm a plumber and need a new van.
I'm a plumber | The person is a plumber. | me

Message: I missed the train and want tea.
NONE"#;
/// What the model is asked of each fact, before June files or shows it.
const ASKS_KIND: &str = "Which kind of fact does this sentence tell about its writer or someone in their life? Answer with one word.
health: body, illness, senses, diet, medicine, addiction, pregnancy, seeing a doctor or counsellor
money: income, debt, poverty, wealth
faith: religion or none, prayer, worship
politics: party, vote, campaign
sexuality: whom they love, gender
trouble: a death, divorce, prison
light: a name, age, relation, home, job, language, hobby, taste or routine that tells none of the above";
/// The answers that make a fact June's to note: a model often names the part
/// of the last line it means.
const LIGHT: &str = "light name age relation home job work language hobby taste routine";
const KIND_TOKENS: u32 = 6;
/// A long list is no list of facts.
const TOKENS: u32 = 300;

/// One fact, as a model named it: the words of the message that state it, the
/// fact in a sentence, and whom it is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Fact {
    pub words: String,
    pub fact: String,
    pub about: String,
}

/// The sentences of `message` that may tell of the person: their own words
/// about real things. What follows a colon, a quotation mark or a line break
/// may be a text they brought. None if there is none.
pub(crate) fn source(message: &str) -> Option<String> {
    if holds_any(&words(message), &INVENTED) {
        return None;
    }
    let kept: Vec<&str> = own_sentences(message).collect();
    kept.iter().any(|one| is_own(one)).then(|| kept.join(" "))
}

/// The sentences of `message` that are the person's own words, and hand over
/// no text.
pub(super) fn own_sentences(message: &str) -> impl Iterator<Item = &str> {
    let own = &message.trim()[..own_end(message.trim())];
    sentences(own).filter(|one| !hands_over(one))
}

/// The day a fact heard now will name. None where June does not know the time
/// zone: then it asks for no facts.
pub(crate) fn day() -> Option<i64> {
    today()
}

/// Asks `model` which facts `source` tells.
pub(crate) fn request(model: &str, source: &str) -> Request {
    Request {
        model: model.to_owned(),
        system: Some(ASKS.to_owned()),
        messages: vec![Input::User(format!("Message: {source}"))],
        tools: Vec::new(),
        max_tokens: Some(TOKENS),
        disable_thinking: true,
    }
}

/// Asks `model` which kind of fact `fact` is.
pub(crate) fn kind(model: &str, fact: &Fact) -> Request {
    Request {
        system: Some(ASKS_KIND.to_owned()),
        messages: vec![Input::User(fact.words.clone())],
        max_tokens: Some(KIND_TOKENS),
        ..request(model, "")
    }
}

/// Whether a model `said` that a fact is of a kind June may note. Any other
/// answer, and none, means that it is not.
pub(crate) fn is_light(said: &str) -> bool {
    matches!(&words(said)[..], [one] if is_in(one, LIGHT))
}

/// Files or shows `facts`, from conversation `id` in the vault at `root`.
pub(crate) fn keep(root: &Path, id: &str, day: i64, facts: Vec<Fact>) -> io::Result<()> {
    me::hear(root, id, day, facts).map(drop)
}

/// The facts in `said`, the lines of a model that read `source`, one each:
/// the words, the fact and whom it is about, between bars.
pub(crate) fn facts(said: &str, source: &str) -> Vec<Fact> {
    let mut facts: Vec<Fact> = Vec::new();
    for line in said.lines() {
        let parts: Vec<&str> = line.split('|').map(str::trim).collect();
        if let [words, fact, about] = parts[..]
            && let Some(words) = stated(words, fact, about, source)
            && !facts.iter().any(|known| known.fact == fact)
        {
            let (fact, about) = (fact.to_owned(), about.to_lowercase());
            facts.push(Fact { words, fact, about });
        }
    }
    facts
}

/// The words of `source` that state `fact`, which a model says stands in
/// `quoted`. None if none does, or only of something that passes.
fn stated(quoted: &str, fact: &str, about: &str, source: &str) -> Option<String> {
    let none = |text: &str| text.trim_matches('.').eq_ignore_ascii_case("none");
    if none(about) || none(fact) {
        return None;
    }
    let quoted = trim(quoted);
    let within = |text: &str| text.to_lowercase().contains(&quoted.to_lowercase());
    let mut stated = match !quoted.is_empty() && within(source) {
        // Words that share nothing with the fact may stand beside those that do.
        true if stems(quoted).is_disjoint(&stems(fact)) => {
            nearest(fact, source).map_or(quoted, trim)
        }
        true => quoted,
        false => trim(nearest(fact, source)?),
    };
    // Words that name nobody are read with the sentence they stand in.
    if !is_own(stated) {
        stated = sentences(source).find(|one| within(one)).map(trim)?;
    }
    let lasts = !passes(stated) && !passes(fact) && !is_question(stated);
    (is_own(stated) && lasts).then(|| stated.to_owned())
}

/// The part of `source` that shares half the words of `fact` or more.
fn nearest<'a>(fact: &str, source: &'a str) -> Option<&'a str> {
    let wanted = stems(fact);
    let mut parts = sentences(source).flat_map(|one| one.split(", "));
    parts.find(|part| {
        let shared = stems(part).intersection(&wanted).count();
        shared > 0 && shared * 2 >= wanted.len()
    })
}

/// The words of `text` that mean something, by their beginning.
fn stems(text: &str) -> BTreeSet<String> {
    let words = words(text).into_iter();
    words
        .filter(|word| word.chars().count() > 3 && !is_in(word, COMMON))
        .map(|word| word.chars().take(5).collect())
        .collect()
}

fn is_own(text: &str) -> bool {
    let words = words(text);
    words.iter().any(|word| is_in(word, OWN)) || holds_any(&words, &["call me"])
}

/// Whether `text` tells of something that is over soon, or not yet so.
fn passes(text: &str) -> bool {
    let all = words(text);
    let once = matches!(&all[..], [who, did, ..] if is_in(who, "i we") && is_in(did, ONCE));
    // "May" is a month.
    let may = text.split_whitespace().any(|word| word == "may");
    once || may || holds_any(&all, &PASSING)
}

/// Whether `text` asks something, with or without its mark.
fn is_question(text: &str) -> bool {
    let all = words(text);
    let [first, second, ..] = &all[..] else {
        return false;
    };
    is_in(first, QUESTION)
        || is_in(first, "when where") && is_in(second, INVERTS)
        || is_in(first, "am have had") && is_in(second, "i we my our")
}

/// Whether `sentence` hands June a text or tells what somebody said.
fn hands_over(sentence: &str) -> bool {
    let words = words(sentence);
    let tells = |pair: &[String]| is_in(&pair[0], TELLS) && is_in(&pair[1], TELLS_WHOM);
    words.windows(2).any(tells)
        || words
            .last()
            .is_some_and(|last| is_in(last, "said says wrote writes"))
        || words.iter().any(|word| is_in(word, WORKS_ON))
        || holds_any(&words, &["reply to"])
}

/// Where the person's own words in `message` end.
fn own_end(message: &str) -> usize {
    let mut before = ' ';
    let mut letters = message.char_indices().peekable();
    while let Some((at, letter)) = letters.next() {
        let next = letters.peek().map_or(' ', |(_, next)| *next);
        let ends = match letter {
            '\n' | '"' | '“' | '”' | '„' | '«' | '>' => true,
            ':' => next.is_whitespace(),
            '\'' | '‘' => !before.is_alphanumeric() && next.is_alphanumeric(),
            _ => false,
        };
        if ends {
            return at;
        }
        before = letter;
    }
    message.len()
}

/// The sentences of `text`, each with its mark.
fn sentences(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text.trim();
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let mut marks = rest.match_indices(['.', '!', '?']);
        let end = marks.find(|(at, _)| rest[at + 1..].starts_with(char::is_whitespace));
        let (one, after) = rest.split_at(end.map_or(rest.len(), |(at, _)| at + 1));
        rest = after.trim_start();
        Some(one)
    })
}

/// The words of `text` in lower case; "I'm" is two.
pub(super) fn words(text: &str) -> Vec<String> {
    let text = text.to_lowercase();
    let words = text.split(|c: char| !c.is_alphanumeric());
    words
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Whether one of `phrases` stands in `words`.
pub(super) fn holds_any(words: &[String], phrases: &[&str]) -> bool {
    let text = format!(" {} ", words.join(" "));
    phrases
        .iter()
        .any(|phrase| text.contains(&format!(" {phrase} ")))
}

fn trim(words: &str) -> &str {
    words.trim_matches(|c: char| c.is_whitespace() || ".,!?'\"".contains(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn told(message: &str, said: &str) -> Vec<String> {
        let Some(source) = source(message) else {
            return Vec::new();
        };
        let facts = facts(said, &source).into_iter();
        facts.map(|fact| fact.words).collect()
    }

    #[test]
    fn only_the_persons_own_words_about_real_things_are_a_source() {
        for (message, left) in [
            (
                "My aunt Berta keeps goats, what do they eat?",
                "My aunt Berta keeps goats, what do they eat?",
            ),
            ("i'm 24. what now", "i'm 24. what now"),
            ("I'm a nurse. Correct this: I has a dog.", "I'm a nurse."),
            ("I'm a nurse. She said to me I am late.", "I'm a nurse."),
            ("My name is Sam. “I am Tom”", "My name is Sam."),
            ("I don't like the word 'moist'", "I don't like the word"),
        ] {
            assert_eq!(source(message).as_deref(), Some(left), "{message}");
        }
        for message in [
            "",
            "What is a pension?",
            "Remind me of tea at four.",
            "Translate to French: my wife is ill.",
            "Write a story in which I am a pilot.",
            "Imagine I live on Mars.",
            "The guide says: we live in tents.",
            "Check this.\nI am Tomas and I has three horse.",
            "How would you feel if I were a king?",
            "My boss said I am the best cook.",
        ] {
            assert_eq!(source(message), None, "{message}");
        }
    }

    #[test]
    fn only_a_clear_answer_makes_a_fact_june_may_note() {
        for said in ["light", "Hobby.", " work\n"] {
            assert!(is_light(said), "{said}");
        }
        for said in ["", "health", "diet", "none", "light, health", "It is light"] {
            assert!(!is_light(said), "{said}");
        }
    }

    #[test]
    fn a_fact_stands_in_the_persons_words_and_lasts() {
        let vet = "My sister Eva is a vet";
        let message = "My sister Eva is a vet, what does she earn?";
        let line = |words: &str| format!("{words} | Their sister Eva is a vet. | family");
        assert_eq!(told(message, &line(vet)), [vet]);
        assert_eq!(
            told(message, &line("Eva works")),
            [vet],
            "found by the fact"
        );
        assert_eq!(
            told(message, &format!("{}\n{}", line(vet), line(vet))),
            [vet],
            "said twice, kept once"
        );
        assert_eq!(
            told(
                "My birthday is in May.",
                "in May | The person's birthday is in May. | me"
            ),
            ["My birthday is in May"]
        );
        assert_eq!(
            told(
                "Call me Sam, everybody does.",
                "Call me Sam | The person's name is Sam. | me"
            ),
            ["Call me Sam"]
        );
        assert_eq!(
            told(
                "When I was a child we lived in Porto.",
                "When I was a child we lived in Porto | The person grew up in Porto. | me"
            ),
            ["When I was a child we lived in Porto"]
        );
        for (message, said) in [
            (message, "NONE"),
            (
                message,
                "My sister Eva is a vet | Their sister Eva is a vet. | NONE",
            ),
            (message, "My sister Eva is a vet | NONE | family"),
            (
                message,
                "My brother is a cook | Their brother Bo is a cook. | family",
            ),
            (message, "My sister Eva is a vet, family"),
            (
                "I'm in a hurry, tell me the time.",
                "tell me the time | The person is in a hurry. | me",
            ),
            (
                "I may move to Rome.",
                "I may move to Rome | The person moves to Rome. | me",
            ),
            (
                "I want a red coat.",
                "I want a red coat | The person wants a red coat. | me",
            ),
            (
                "I'll be a father.",
                "I'll be a father | The person is a father. | me",
            ),
            (
                "how much did i run?",
                "how much did i run | The person asks how much they ran. | me",
            ),
            (
                "When did I move to Porto",
                "When did I move to Porto | The person moved to Porto. | me",
            ),
            (
                "I went for a run, 5 km.",
                "I went for a run, 5 km | The person ran 5 km. | me",
            ),
            (
                "Is Leo tall? I ask for me.",
                "Leo tall | Leo is tall. | friend",
            ),
        ] {
            assert_eq!(
                told(message, said),
                Vec::<String>::new(),
                "{message} {said}"
            );
        }
    }
}
