//! What is true of June as a task starts, told to the model: the date, what
//! June can do, what does not work and where the words go. June's own code
//! writes it, so no skill file can leave it out or get it wrong.

use june_core::civil_date;

use crate::clock::{self, weekday};
use crate::need::Need;

/// Heads the facts of the person that June has filed.
const KNOWN: &str = "\n- What the person told you of themselves before. Use a fact only where it changes the \
    answer, and say nothing of it elsewhere:";
const DAY_MS: i64 = 86_400_000;
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// The facts of now for a task offered tools or none, with the needs not met
/// that leave June able to answer, what June has `known` of the person, and
/// the `rule` they gave for its answers.
pub(super) fn now(tools: bool, limits: &[Need], known: &[String], rule: Option<&str>) -> String {
    let mut now = text(clock::local_ms(), tools, limits);
    if let Some(rule) = rule {
        now.push_str("\n- ");
        now.push_str(rule);
    }
    if !known.is_empty() {
        now.push_str(KNOWN);
    }
    for fact in known {
        now.push_str("\n  - ");
        now.push_str(fact);
    }
    now
}

/// The facts at `local_ms`, the local wall clock's reading; without one
/// June says that it does not know the date.
fn text(local_ms: Option<i64>, tools: bool, limits: &[Need]) -> String {
    let today = local_ms.map_or_else(
        || "You do not know today's date.".to_owned(),
        |ms| format!("Today is {}.", date(ms.div_euclid(DAY_MS))),
    );
    let able = if tools {
        "You know a great deal about the world, how things work and how to do them. Answer such \
         questions from what you know, without a tool.\n- You can act only through the tools listed \
         here. When the person asks you to do something else, say first that you cannot do it yet, \
         then offer what you can do in words.\n- When a tool here fits, call it in this same reply, before any words. Never write \
         that you saved, noted, set or checked something, or that you will, unless you call the \
         tool: words alone do nothing. Do not call a tool for something the person only plans, \
         wishes or asks about in general."
    } else {
        "You have no tools here. You cannot set reminders, keep count or lists, send messages, \
         open files or look things up. When the person asks for such a thing, say first that you \
         cannot do it yet, then offer what you can do in words. Never offer to remind, note \
         down, save or repeat something later: you cannot."
    };
    let lacks: String = limits
        .iter()
        .filter_map(Need::words)
        .map(|words| {
            format!("\n- Something of yours does not work now. Say so when it matters: \"{words}\"")
        })
        .collect();
    format!(
        "What is true now:\n- {today}\n- {able}{lacks}\n- This conversation is saved as a file in the \
         person's vault, a folder on this computer. You see only this conversation, and nothing \
         from others."
    )
}

/// `days` after 1970-01-01, as `Tuesday, 22 December 2026`.
fn date(days: i64) -> String {
    let (year, month, day) = civil_date(days);
    let month = usize::try_from(month - 1).expect("a month has a number");
    format!("{}, {day} {} {year}", weekday(days), MONTHS[month])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::readiness::date as date_need;

    #[test]
    fn a_date_is_the_local_day_in_words() {
        assert_eq!(date(0), "Thursday, 1 January 1970");
        assert_eq!(date(-1), "Wednesday, 31 December 1969");
        assert_eq!(date(11_016), "Tuesday, 29 February 2000");
        // One millisecond before midnight, and midnight.
        let midnight = 20_809 * DAY_MS;
        let says = |ms, day: &str| assert!(text(Some(ms), false, &[]).contains(day), "{day}");
        says(midnight - 1, "Today is Monday, 21 December 2026.");
        says(midnight, "Today is Tuesday, 22 December 2026.");
    }

    #[test]
    fn june_claims_no_date_and_no_tool_it_lacks() {
        let bare = text(None, false, &[]);
        assert!(bare.contains("You do not know today's date."));
        assert!(bare.contains("You have no tools here."));
        let able = text(Some(20_809 * DAY_MS), true, &[]);
        assert!(!able.contains("You have no tools here."));
        assert!(able.contains("words alone do nothing"));
        assert!(able.contains("from what you know, without a tool"));
        assert!(!bare.contains("does not work"));
    }

    #[test]
    fn the_model_is_told_what_june_lacks_in_the_words_the_person_reads() {
        let limits = [date_need(false)];
        let words = limits[0].words().unwrap();
        let told = text(None, false, &limits);
        assert!(told.contains(&words), "{told}");
        assert!(!text(None, false, &[date_need(true)]).contains("does not work"));
    }
}
