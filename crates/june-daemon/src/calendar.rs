//! The appointments in the computer's own calendar, for the window's bar. A
//! small helper beside June reads them once the person allowed it; June keeps
//! them in memory, writes none down and gives none to a model.

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::random;

/// After this they are read again, while a window asks.
const OLD: Duration = Duration::from_secs(5 * 60);
/// The longest name of an appointment, in characters.
const LONG: usize = 120;
const HELPER: &str = "June Calendar.app";
const MISSING: &str =
    "This June came without its calendar helper, so it cannot read your calendar.";
const NOT_ALLOWED: &str = "macOS does not let June read your calendar. Allow “June Calendar” in System Settings, Privacy & Security, Calendars; then stop showing the calendar in June's settings and show it again.";
const UNANSWERED: &str = "macOS asked whether “June Calendar” may read your calendar, and had no answer. June tries again in five minutes.";
const NO_ANSWER: &str = "June's calendar helper gave no answer.";

/// Minutes since 1970 on the person's own clock, as [`crate::own`] counts.
type Minute = i64;

/// One entry of the calendar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Appointment {
    pub from: Minute,
    pub to: Minute,
    pub all_day: bool,
    pub text: String,
}

/// Those of the next seven days, or why there are none to show.
pub type Appointments = Result<Vec<Appointment>, String>;

#[derive(Default)]
struct Kept {
    read: Option<Appointments>,
    /// When the last reading ended.
    at: Option<Instant>,
    reading: bool,
}

/// What June knows of the calendar.
pub(crate) struct Calendar {
    /// It may take until the person has answered the system's question.
    ask: Box<dyn Fn() -> Appointments + Send + Sync>,
    kept: Mutex<Kept>,
}

impl Calendar {
    pub fn new(ask: impl Fn() -> Appointments + Send + Sync + 'static) -> Self {
        let (ask, kept) = (Box::new(ask), Mutex::default());
        Self { ask, kept }
    }

    fn kept(&self) -> std::sync::MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The appointments as last read, none before the first reading, and
    /// whether newer ones are coming. Nothing waits for a reading: the person
    /// may be answering the system's question.
    pub fn look(self: &Arc<Self>) -> (Option<Appointments>, bool) {
        let begins = {
            let mut kept = self.kept();
            let old = kept.at.is_none_or(|at| at.elapsed() > OLD);
            let begins = old && !kept.reading;
            kept.reading |= begins;
            begins
        };
        if begins {
            let this = Arc::clone(self);
            tokio::task::spawn_blocking(move || {
                let read = (this.ask)();
                let mut kept = this.kept();
                // Forgotten meanwhile, it is not kept after all.
                if std::mem::take(&mut kept.reading) {
                    (kept.read, kept.at) = (Some(read), Some(Instant::now()));
                }
            });
        }
        let kept = self.kept();
        (kept.read.clone(), kept.reading)
    }

    /// Keeps nothing of it any longer.
    pub fn forget(&self) {
        *self.kept() = Kept::default();
    }
}

/// Has the helper in the folder `beside` read the calendar. It is opened as an
/// app, or the system would ask on behalf of the program that started June.
pub(crate) fn ask(beside: &Path) -> Appointments {
    let helper = beside.join(HELPER);
    if !helper.exists() {
        return Err(MISSING.to_owned());
    }
    // The person's own temporary folder; the name cannot be guessed.
    let name = format!("june-calendar-{}", random::hex::<16>());
    let file = std::env::temp_dir().join(name);
    let ran = Command::new("/usr/bin/open")
        .args(["-n", "-g", "-W"])
        .arg(&helper)
        .arg("--args")
        .arg(&file)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let told = std::fs::read(&file);
    let _ = std::fs::remove_file(&file);
    match (ran, told) {
        (Ok(_), Ok(told)) => read(&told),
        _ => Err(NO_ANSWER.to_owned()),
    }
}

/// What the helper told.
fn read(told: &[u8]) -> Appointments {
    let told: Value = serde_json::from_slice(told).map_err(|_| NO_ANSWER.to_owned())?;
    if told["unanswered"] == true {
        return Err(UNANSWERED.to_owned());
    }
    if told["allowed"] != true {
        return Err(NOT_ALLOWED.to_owned());
    }
    let one = |event: &Value| {
        let minute = |name: &str| minute(event[name].as_str()?);
        let words = event["text"].as_str().unwrap_or_default();
        // One line, whatever another person's invitation holds.
        let words = words.split(|c: char| c.is_whitespace() || c.is_control());
        let words: Vec<_> = words.filter(|word| !word.is_empty()).collect();
        let text: String = words.join(" ").chars().take(LONG).collect();
        Some(Appointment {
            from: minute("from")?,
            to: minute("to")?,
            all_day: event["allDay"] == true,
            text: match text.is_empty() {
                true => "Appointment".to_owned(),
                false => text,
            },
        })
    };
    let events = told["events"].as_array().into_iter().flatten();
    Ok(events.filter_map(one).collect())
}

/// "2026-12-31 09:00" as a minute.
fn minute(text: &str) -> Option<Minute> {
    let (day, time) = text.split_once(' ')?;
    let (hour, minute) = time.split_once(':')?;
    let (hour, minute): (i64, i64) = (hour.parse().ok()?, minute.parse().ok()?);
    let day = june_core::parse_date(day)?;
    ((0..24).contains(&hour) && (0..60).contains(&minute)).then(|| (day * 24 + hour) * 60 + minute)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_helper_tells_is_read_and_a_strange_entry_left_out() {
        let told = br#"{"allowed":true,"events":[
            {"from":"2026-12-31 09:00","to":"2026-12-31 10:30","allDay":false,"text":"Dentist\n  <b>now</b>"},
            {"from":"2027-01-01 00:00","to":"2027-01-01 23:59","allDay":true,"text":""},
            {"from":"tomorrow","to":"2027-01-01 23:59","allDay":true,"text":"odd"}]}"#;
        let told = read(told).unwrap();
        assert_eq!(told.len(), 2);
        assert_eq!(told[0].text, "Dentist <b>now</b>");
        assert_eq!(told[0].to - told[0].from, 90);
        assert_eq!((told[1].all_day, &told[1].text[..]), (true, "Appointment"));
    }

    #[test]
    fn a_refusal_says_where_to_allow_it() {
        let why = read(br#"{"allowed":false}"#).unwrap_err();
        assert!(why.contains("System Settings"), "{why}");
        assert_eq!(read(br#"{"unanswered":true}"#).unwrap_err(), UNANSWERED);
        assert_eq!(read(b"half a li").unwrap_err(), NO_ANSWER);
        assert_eq!(ask(Path::new("/nowhere")).unwrap_err(), MISSING);
    }
}
