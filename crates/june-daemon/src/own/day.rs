//! The day as the window's bar shows it: the reminders of today and the week
//! after it, and what the person did in the last seven days. No model reads
//! it, and nothing is written.

use std::io;
use std::path::Path;

use serde_json::{Value, json};

use super::when::{DAY, Minute, time};
use super::{habits, iso, reminders};
use crate::clock::weekday;

/// The days the bar looks ahead, and the days it looks back, with today.
const DAYS: i64 = 7;
/// The most lines of each kind.
const LINES: usize = 40;

/// The open reminders, soonest first: those that have passed and are not
/// ticked, today's and the next days'.
pub(crate) fn ahead(root: &Path, now: Minute) -> io::Result<Vec<Value>> {
    let today = now.div_euclid(DAY);
    let (open, _) = reminders::open(root)?;
    let mut open: Vec<_> = open.into_iter().map(|(_, reminder)| reminder).collect();
    open.retain(|reminder| reminder.at < (today + DAYS) * DAY);
    open.sort_by_key(|reminder| reminder.at);
    let line = |reminder: reminders::Reminder| {
        let day = reminder.at.div_euclid(DAY);
        json!({
            "day": iso(day),
            "name": name(day, today),
            "in": day - today,
            "time": time(reminder.at),
            "text": reminder.text,
            "passed": reminder.at <= now,
        })
    };
    Ok(open.into_iter().take(LINES).map(line).collect())
}

/// What the person did on `today` and the six days before, the newest first.
pub(crate) fn done(root: &Path, today: i64) -> io::Result<Vec<Value>> {
    let (entries, _) = habits::lines(root)?;
    // The last line written of a day is the newest.
    let entries = entries.into_iter().rev().map(|(_, entry)| entry);
    let mut done: Vec<_> = entries
        .filter(|entry| (0..DAYS).contains(&(today - entry.day)))
        .collect();
    done.sort_by_key(|entry| -entry.day);
    let line = |entry: habits::Entry| {
        let whole = entry.to_string();
        // Without its day: "run: 6 km".
        let text = whole.split_once(' ').map_or("", |(_, text)| text);
        json!({
            "day": iso(entry.day),
            "name": name(entry.day, today),
            "in": entry.day - today,
            "text": text,
        })
    };
    Ok(done.into_iter().take(LINES).map(line).collect())
}

/// `day` as the person calls it on `today`.
fn name(day: i64, today: i64) -> String {
    match day - today {
        0 => "Today".to_owned(),
        1 => "Tomorrow".to_owned(),
        -1 => "Yesterday".to_owned(),
        -6..7 => weekday(day).to_owned(),
        _ => iso(day),
    }
}

/// The routine `title`, and the minute `next` where the person is at which it
/// comes, if any follows.
pub(crate) fn routine(title: &str, next: Option<Minute>, now: Minute) -> Value {
    let mut routine = json!({ "routine": title });
    if let Some(next) = next {
        routine["name"] = name(next.div_euclid(DAY), now.div_euclid(DAY)).into();
        routine["time"] = time(next).into();
    }
    routine
}

#[cfg(test)]
mod tests {
    use june_core::parse_date;

    use super::super::tests::Vault;
    use super::*;

    fn write(vault: &Vault, folder: &str, lines: &str) {
        std::fs::create_dir(vault.0.join(folder)).unwrap();
        std::fs::write(vault.0.join(folder).join("2026.md"), lines).unwrap();
    }

    fn texts(lines: &[Value]) -> Vec<&str> {
        let text = |line: &Value| line["text"].as_str().unwrap().to_owned();
        let texts = lines.iter().map(|line| line["text"].as_str().unwrap());
        assert!(lines.iter().all(|line| !text(line).is_empty()));
        texts.collect()
    }

    #[test]
    fn the_day_holds_what_is_still_to_come_and_what_was_not_ticked() {
        let vault = Vault::new();
        write(
            &vault,
            "reminders",
            "- [ ] 2026-12-31 18:00 call Ana\n- [ ] 2026-12-31 09:00 dentist\n\
             - [x] 2026-12-31 10:00 bread\n- [ ] 2027-01-06 08:00 bins\n\
             - [ ] 2027-01-07 08:00 a week from now\n- [ ] 2026-12-29 08:00 rent\n",
        );
        let now = parse_date("2026-12-31").unwrap() * DAY + 10 * 60;
        let ahead = ahead(&vault.0, now).unwrap();
        assert_eq!(texts(&ahead), ["rent", "dentist", "call Ana", "bins"]);
        assert_eq!(ahead[0]["name"], "Tuesday");
        assert_eq!(ahead[1]["name"], "Today");
        let passed: Vec<_> = ahead.iter().map(|line| &line["passed"]).collect();
        assert_eq!(passed, [true, true, false, false]);
        let bins = json!({
            "day": "2027-01-06", "name": "Wednesday", "in": 6, "time": "08:00", "text": "bins", "passed": false,
        });
        assert_eq!(ahead[3], bins);
    }

    #[test]
    fn the_last_seven_days_are_there_the_newest_first() {
        let vault = Vault::new();
        write(
            &vault,
            "habits",
            "- 2026-12-24 run: 3 km\n- 2026-12-25 swim\n- 2026-12-31 run: 5 km, in the park\n\
             - 2026-12-30 coffee: 2 cups\n- 2026-12-31 gym: 1 hour\nmy own words\n",
        );
        let done = done(&vault.0, parse_date("2026-12-31").unwrap()).unwrap();
        let said = [
            "gym: 1 hour",
            "run: 5 km, in the park",
            "coffee: 2 cups",
            "swim",
        ];
        assert_eq!(texts(&done), said);
        assert_eq!(done[3]["in"], -6);
    }

    #[test]
    fn a_new_vault_has_an_empty_day() {
        let vault = Vault::new();
        assert!(ahead(&vault.0, 0).unwrap().is_empty());
        assert!(done(&vault.0, 0).unwrap().is_empty());
    }
}
