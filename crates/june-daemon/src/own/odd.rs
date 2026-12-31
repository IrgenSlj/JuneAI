//! Odd words, dates, numbers and files, thrown at June's own tools: the
//! release build ends on any panic, so none may come of what a person or a
//! model writes. A second in every run and a minute each night (`ODD_SECS`);
//! `ODD_SEED` makes a failing run again.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use june_agent::{Call, Entry};
use june_llm::{Part, StopReason};
use serde_json::{Map, Value, json};

use super::tests::Vault;
use super::{
    about, answers, change, claims, habits, heard, me, notes, out, refusals, reminders, undo, web,
    when,
};

const WORDS: &str = "1 2 30 0 99999999999999999999 -1 1,000 1.5 1,5 9.30 9:30 25:61 2026-12-24 2026-02-30 \
    9999-12-31 0000-01-01 T09:00 am pm 1am é 🙂 İ ß ﬀ ’ ' - – : , . ! ? ( [ - [x] # \\ in at on next last every \
    two hours minutes half an a past to quarter noon midnight tomorrow Sunday march 3rd the walk slept ran my \
    sister remind me save note that I saved it cups of tea ½ ٣ １ undated year weeks days months 4294967296 \
    9223372036854775807 18446744073709551615 1e308 NaN inf";
const MARKS: [&str; 11] = [
    "- [ ] ", "- [x] ", "\u{200d}", "\u{301}", "\u{a0}", "\u{2028}", "\n", "\r\n", "\t", " ", "",
];
const FILES: [&str; 5] = [
    "habits/2026.md",
    "notes/2026-12-22-a.md",
    "reminders/2026-12.md",
    "reminders/2026.md",
    "rung.json",
];

struct Odd {
    state: u64,
    words: Vec<&'static str>,
    ends: Instant,
    /// Each kind of panic, by where it came from, with the first input.
    seen: BTreeMap<String, String>,
}

impl Odd {
    fn new() -> Self {
        let told = |name: &str| std::env::var(name).ok().and_then(|text| text.parse().ok());
        let secs = told("ODD_SECS").unwrap_or(1);
        let seed: u64 = told("ODD_SEED").unwrap_or(2026);
        println!("ODD_SECS={secs} ODD_SEED={seed}");
        Self {
            state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
            words: WORDS.split_whitespace().chain(MARKS).collect(),
            ends: Instant::now() + Duration::from_secs(secs),
            seen: BTreeMap::new(),
        }
    }

    fn goes_on(&self) -> bool {
        Instant::now() < self.ends
    }

    fn below(&mut self, most: usize) -> usize {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state % most as u64) as usize
    }

    fn text(&mut self) -> String {
        let mut text = String::new();
        for _ in 0..=self.below(9) {
            let word = self.below(self.words.len());
            text.push_str(self.words[word]);
            if self.below(3) > 0 {
                text.push(' ');
            }
        }
        text
    }

    fn value(&mut self) -> Value {
        match self.below(12) {
            0 => Value::Null,
            1 => json!(self.state as f64),
            2 => json!(-1),
            3 => json!(f64::MAX),
            4 => json!(i64::MIN),
            5 => json!([self.text()]),
            6 => json!(u64::MAX),
            7 => json!(0),
            8 => json!(self.below(200)),
            _ => json!(self.text()),
        }
    }

    fn line(&mut self) -> String {
        let text = self.text();
        match self.below(4) {
            0 => format!("- 2026-12-22 {text}\n"),
            1 => format!("- [ ] 2026-12-24 09:00 {text}\n"),
            2 => format!("- [ ] {text}\n"),
            _ => format!("{text}\n"),
        }
    }

    fn holds<T>(&mut self, what: &str, input: &str, run: impl FnOnce() -> T) {
        if let Err(why) = catch_unwind(AssertUnwindSafe(run)) {
            let why = why
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| why.downcast_ref::<&str>().map(|why| (*why).to_owned()))
                .unwrap_or_default();
            let why: String = why.chars().take(60).collect();
            let kind = format!("{what}: {why}");
            self.seen.entry(kind).or_insert_with(|| input.to_owned());
        }
    }

    fn end(self) {
        assert!(self.seen.is_empty(), "{:#?}", self.seen);
    }
}

#[test]
fn odd_words_end_nothing() {
    let mut odd = Odd::new();
    while odd.goes_on() {
        for _ in 0..200 {
            let (text, other) = (odd.text(), odd.text());
            let now = [0, 29_830_000, -5, 1_000_000_000][odd.below(4)];
            odd.holds("when", &text, || when::when(&text, now));
            odd.holds("moved", &text, || when::moved(&text, now + 900, now));
            odd.holds("wish", &text, || change::wish(&text, true));
            let others = [other.clone()];
            odd.holds("about", &text, || about::first_look(&text, &others));
            let input = format!("{text:?} answered {other:?}");
            let said = Entry::Assistant {
                parts: vec![Part::Text(other)],
                stop: StopReason::Stop,
                usage: Default::default(),
            };
            odd.holds("claims", &input, || {
                claims::refute(&text, Default::default()).map(|refute| refute(&[said]))
            });
        }
    }
    odd.end();
}

#[test]
fn odd_messages_and_replies_end_nothing() {
    let mut odd = Odd::new();
    while odd.goes_on() {
        for _ in 0..200 {
            let (text, other) = (odd.text(), odd.text());
            let today = Some([0, 20_715, -400, 2_932_896][odd.below(4)]);
            odd.holds("search", &text, || web::asked(&text));
            odd.holds("answers", &text, || answers::asked(&text));
            odd.holds("fixed", &text, || me::fixed(&text));
            odd.holds("source", &text, || heard::source(&text));
            odd.holds("written", &text, || when::written_day(&text, today));
            odd.holds("names", &text, || when::names_time(&text));
            let input = format!("{text:?} and {other:?}");
            let line = format!("{other} | {text} | {other}");
            odd.holds("facts", &input, || heard::facts(&line, &text));
            odd.holds("as said", &input, || {
                when::as_said(&other, &text, 29_830_000)
            });
            let asked = json!({
                "habit": odd.value(), "amount": odd.value(), "unit": odd.value(),
                "day": odd.value(), "detail": odd.value(),
            });
            let told = format!("{text:?} with {asked}");
            odd.holds("entry", &told, || habits::entry(&text, &asked, today));
            // Whatever the pieces, the person loses nothing of a reply.
            odd.holds("reply", &input, || {
                let mut hold = refusals::Hold::default();
                let pieces = [&text[..], &other[..], &text[..]];
                let mut shown: String = pieces.map(|piece| hold.pass(piece).into_owned()).concat();
                let call = Part::ToolCall {
                    id: String::new(),
                    name: String::new(),
                    arguments: Value::Null,
                    malformed: None,
                };
                shown.extend(hold.rest(&[call]));
                assert_eq!(shown, pieces.concat());
            });
        }
    }
    odd.end();
}

#[test]
fn odd_files_and_arguments_end_nothing() {
    let mut odd = Odd::new();
    let mut vault = Vault::new();
    let tools: Vec<_> = habits::tools()
        .into_iter()
        .chain(notes::tools())
        .chain(reminders::tools())
        .chain([out::tool()])
        .collect();
    let mut round = 0;
    while odd.goes_on() {
        if round % 50 == 0 {
            vault = Vault::new();
            for folder in ["habits", "notes", "reminders"] {
                std::fs::create_dir(vault.0.join(folder)).unwrap();
            }
        }
        round += 1;
        let root = &vault.0;
        let lines: String = (0..odd.below(8)).map(|_| odd.line()).collect();
        let file = FILES[odd.below(FILES.len())];
        std::fs::write(root.join(file), &lines).unwrap();
        let said = odd.text();
        let (def, run) = &tools[odd.below(tools.len())];
        let spec = def.spec();
        let mut arguments = Map::new();
        for key in spec.parameters["properties"].as_object().unwrap().keys() {
            if odd.below(5) > 0 {
                arguments.insert(key.clone(), odd.value());
            }
        }
        let call = Call {
            id: "c".into(),
            name: spec.name.clone(),
            arguments: Value::Object(arguments),
        };
        let input = format!("{file} holds {lines:?}, said {said:?}, {}", call.arguments);
        odd.holds(&call.name, &input, || run(root, &said, &call));
        odd.holds("notes", &input, || {
            notes::first_look(root, &said, &habits::names(root))
        });
        odd.holds("reminders", &input, || {
            let rung = reminders::ring(root, 29_830_000);
            (rung, reminders::told(root), reminders::tick(root, &said))
        });
        let taken = json!({ "file": file, "line": said });
        odd.holds("undo", &input, || undo::take_back(root, &taken));
        let was = json!({ "file": file, "line": said, "after": odd.value(), "left": 0 });
        odd.holds("undo", &input, || {
            undo::take_back(root, &json!({ "was": was }))
        });
    }
    drop(vault);
    odd.end();
}
