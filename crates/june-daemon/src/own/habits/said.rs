//! What a message says of a habit: whose it is, and which numbers it gives.

use super::*;

/// Whether `unit` makes its number a time of day, which does not add up.
pub(super) fn is_time(unit: &str) -> bool {
    ["am", "pm", "a.m.", "p.m."].contains(&unit.to_lowercase().as_str())
}

/// Words for a day that name none.
pub(super) const ANY_DAY: &str = "all always any ever first last latest";
/// Words that say a zero.
pub(super) const NONE: &str = "0 didnt no none not without zero";
/// First words of a sentence about someone or something else, unless it goes
/// on with an I.
const OTHERS: &str = "he her his it my our she that the their there they this your";
const BEING: &str = "are got had has is was were will";
const OWN: &str = "i id im ive we weve";
/// Habits that also stand after such a word, as in "my lunch was soup".
const USUAL: &str = "bed breakfast coffee cycle dinner drink exercise focus gym lunch meal medicine \
     nap read reading run sleep snack stretch study swim training walk water weight work workout \
     yoga";
/// What the model reads then. It asks nothing: habits are the person's own.
pub(super) const ANOTHERS: &str = "Nothing was saved, since this is not something they did. They only tell you \
     about it. Say in one short sentence what you think of it, or ask about it.";

/// People that a sentence can be about, after "my" or "his".
const PEOPLE: &str = "aunt boss boyfriend brother child colleague cousin dad daughter father friend \
     girlfriend grandfather grandma grandmother grandpa husband kid mom mother mum neighbor \
     neighbour nephew niece partner sister son uncle wife";
const THEY_DID: &str = "he she";
const WHOSE: &str = "her his my our the their your";

/// Whether `said` tells what another person did: the number in it is theirs
/// then, however usual the habit. With an I or a me in it, it may be both.
pub(super) fn is_by_another(said: &str) -> bool {
    let words = plain(said);
    let words: Vec<&str> = words.split(' ').collect();
    let other = match words[..] {
        [first, next, ..] => is_in(first, THEY_DID) || is_in(first, WHOSE) && is_in(next, PEOPLE),
        _ => false,
    };
    other
        && !words
            .iter()
            .any(|word| is_in(word, OWN) || is_in(word, "me us"))
}

/// Whether `said` tells of another person or of a thing, so that `habit` is no
/// habit of theirs. After a few saves a small model writes "my sister has a new
/// job" into their habits. One of the usual habits, or one they have saved
/// before, is theirs.
pub(super) fn is_of_another(root: &Path, said: &str, habit: &str) -> bool {
    let words = plain(said);
    let words: Vec<&str> = words.split(' ').collect();
    let told = match words[..] {
        [first, next, ..] => is_in(first, OTHERS) || is_in(next, BEING),
        _ => false,
    };
    let usual = |word: &str| USUAL.split(' ').any(|usual| is_same(usual, word));
    told && !words.iter().any(|word| is_in(word, OWN))
        && !habit.split(' ').any(usual)
        && !names(root).contains(habit)
}

/// The time of day in what the person `said` that `amount` was taken from, as
/// they wrote it: a small model saves "slept at 1am" as one hour. None when
/// they also said that number as an amount, or did not say it at all.
pub(super) fn time_of_day(said: &str, amount: f64, unit: &str) -> Option<String> {
    let words: Vec<&str> = said.split_whitespace().collect();
    let bare = |word: &str| {
        let word = word.trim_matches(|c: char| !c.is_alphanumeric());
        word.to_lowercase().replace('.', "")
    };
    let mut time = None;
    for (at, word) in words.iter().enumerate() {
        let next = words.get(at + 1).map(|word| bare(word)).unwrap_or_default();
        let word = word.trim_matches(|c: char| !c.is_alphanumeric());
        let digits = word.trim_start_matches(|c: char| c.is_ascii_digit() || ".,:".contains(c));
        let number = word[..word.len() - digits.len()].trim_end_matches(['.', ',']);
        let (hour, minutes) = number.split_once(':').unwrap_or((number, ""));
        let (is_clock, after) = (number.contains(':'), bare(digits));
        let value = |text: &str| text.replace(',', ".").parse::<f64>().ok();
        let Some(hour) = value(hour) else {
            // "an hour" is one of them.
            let one = ["a", "an", "one"].contains(&bare(word).as_str());
            if one
                && amount == 1.0
                && !unit.is_empty()
                && next.starts_with(unit.trim_end_matches('s'))
            {
                return None;
            }
            continue;
        };
        let minutes = value(minutes).unwrap_or(0.0);
        if ![hour, hour + minutes / 60.0, hour + minutes / 100.0].contains(&amount) {
            continue;
        }
        let before = at.checked_sub(1).map(|at| words[at].to_lowercase());
        let led = before.filter(|word| ["at", "until", "till"].contains(&word.as_str()));
        let spaced = after.is_empty() && (is_time(&next) || next == "oclock" || next == "o'clock");
        let ends = after.is_empty() && ["", "and", "but", "then"].contains(&next.as_str());
        if !(is_clock || is_time(&after) || spaced || (led.is_some() && ends)) {
            return None;
        }
        let tail = if spaced {
            format!(" {}", bare(words[at + 1]))
        } else {
            String::new()
        };
        let led = led.map(|word| format!("{word} ")).unwrap_or_default();
        time = Some(format!("{led}{word}{tail}"));
    }
    time
}

/// Words that stand for a number.
const IN_WORDS: &str = "one two three four five six seven eight nine ten eleven twelve \
    fifteen twenty thirty forty fifty sixty ninety hundred thousand dozen couple few half \
    quarter twice double both an none no nothing";

/// The length of time that `said` gives, in hours or minutes as they said it,
/// when it is the only number in it.
pub(super) fn length_said(said: &str) -> Option<(f64, &'static str)> {
    const COUNTED: [(&str, f64); 18] = [
        ("an", 1.0),
        ("one", 1.0),
        ("two", 2.0),
        ("three", 3.0),
        ("four", 4.0),
        ("five", 5.0),
        ("six", 6.0),
        ("seven", 7.0),
        ("eight", 8.0),
        ("nine", 9.0),
        ("ten", 10.0),
        ("eleven", 11.0),
        ("twelve", 12.0),
        ("fifteen", 15.0),
        ("twenty", 20.0),
        ("thirty", 30.0),
        ("forty", 40.0),
        ("fifty", 50.0),
    ];
    let said = plain(said);
    let words: Vec<&str> = said.split(' ').collect();
    let numbers =
        |word: &&str| is_in(word, IN_WORDS) || word.contains(|c: char| c.is_ascii_digit());
    let mut found = (0..words.len()).filter(|at| numbers(&words[*at]));
    let at = found.next().filter(|_| found.next().is_none())?;
    let counted = COUNTED.iter().find(|(word, _)| *word == words[at]);
    let long = counted
        .map(|(_, long)| *long)
        .or_else(|| words[at].parse().ok())?;
    match &same_unit(words.get(at + 1)?)[..] {
        "minutes" => Some((long, "minutes")),
        "hours" => Some((long, "hours")),
        _ => None,
    }
}

/// The one number the person `said`, where `amount` is neither that nor the
/// same in another unit. None when they said more than one or any in words:
/// the amount may be worked out from those.
pub(super) fn not_said(said: &str, amount: f64) -> Option<&str> {
    if plain(said).split(' ').any(|word| is_in(word, IN_WORDS)) {
        return None;
    }
    let mut numbers = said
        .split(|c: char| !(c.is_ascii_digit() || ".,:/-".contains(c)))
        .map(|number| number.trim_matches(|c: char| !c.is_ascii_digit()))
        .filter(|number| !number.is_empty());
    let number = numbers.next().filter(|_| numbers.next().is_none())?;
    // With a comma it is 1,200 or 7,5.
    let read = [number.replace(',', ""), number.replace(',', ".")];
    let values = read.iter().filter_map(|text| text.parse::<f64>().ok());
    let values: Vec<f64> = values.collect();
    let same = |value: &f64| {
        let units = [1.0, 60.0, 1000.0, 1.0 / 60.0, 1.0 / 1000.0];
        units.iter().any(|by| (value * by - amount).abs() < 0.01)
    };
    (!values.is_empty() && !values.iter().any(same)).then_some(number)
}
