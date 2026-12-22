//! What is true of June as a task starts, told to the model: the date, what
//! June can do and where the words go. June's own code writes it, so no
//! skill file can leave it out or get it wrong.

use june_core::civil_date;

use crate::clock::{self, TimeZone};

const DAY_MS: i64 = 86_400_000;
/// From 1970-01-01, which was a Thursday.
const DAYS: [&str; 7] = [
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
];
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

/// The facts of now for a task offered tools or none.
pub(super) fn now(tools: bool) -> String {
    let zone = TimeZone::load_local().ok();
    let clock = zone.and_then(|zone| zone.clock(clock::now_ms()));
    text(clock.map(|clock| clock.local_ms), tools)
}

/// The facts at `local_ms`, the local wall clock's reading; without one
/// June says that it does not know the date.
fn text(local_ms: Option<i64>, tools: bool) -> String {
    let today = local_ms.map_or_else(
        || "You do not know today's date.".to_owned(),
        |ms| format!("Today is {}.", date(ms.div_euclid(DAY_MS))),
    );
    let able = if tools {
        "You can act only through the tools listed here. When the person asks for something \
         they do not do, say first that you cannot do it yet, then offer what you can do in words."
    } else {
        "You have no tools here. You cannot set reminders, keep count or lists, send messages, \
         open files or look things up. When the person asks for such a thing, say first that you \
         cannot do it yet, then offer what you can do in words. Never offer to remind, note \
         down, save or repeat something later: you cannot."
    };
    format!(
        "What is true now:\n- {today}\n- {able}\n- This conversation is saved as a file in the \
         person's vault, a folder on this computer. You see only this conversation, and nothing \
         from others."
    )
}

/// `days` after 1970-01-01, as `Tuesday, 22 December 2026`.
fn date(days: i64) -> String {
    let (year, month, day) = civil_date(days);
    let index = |n: i64| usize::try_from(n).expect("a calendar index");
    let weekday = DAYS[index(days.rem_euclid(7))];
    format!("{weekday}, {day} {} {year}", MONTHS[index(month - 1)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_date_is_the_local_day_in_words() {
        assert_eq!(date(0), "Thursday, 1 January 1970");
        assert_eq!(date(-1), "Wednesday, 31 December 1969");
        assert_eq!(date(11_016), "Tuesday, 29 February 2000");
        // One millisecond before midnight, and midnight.
        let midnight = 20_809 * DAY_MS;
        let says = |ms, day: &str| assert!(text(Some(ms), false).contains(day), "{day}");
        says(midnight - 1, "Today is Monday, 21 December 2026.");
        says(midnight, "Today is Tuesday, 22 December 2026.");
    }

    #[test]
    fn june_claims_no_date_and_no_tool_it_lacks() {
        let bare = text(None, false);
        assert!(bare.contains("You do not know today's date."));
        assert!(bare.contains("You have no tools here."));
        assert!(!text(None, true).contains("You have no tools here."));
    }
}
