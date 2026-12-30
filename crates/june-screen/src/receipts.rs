//! The receipts of one conversation in words: where each request went, how
//! many left the computer, and whether June's record holds together.

use std::collections::BTreeSet;
use std::time::Duration;

use serde_json::Value;

/// What the drawer shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// How many requests left the computer, and where they went.
    pub sum: String,
    /// The requests, the newest first.
    pub lines: Vec<Line>,
    pub proof: Proof,
}

/// One request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// The receipt's place in June's record.
    pub seq: u64,
    /// When its receipt was written, in milliseconds since the Unix epoch.
    pub at: i64,
    /// Where it went, and the model it asked.
    pub to: String,
    pub away: bool,
    pub size: String,
}

/// Whether each receipt of the vault still ties to the one before.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub holds: bool,
    pub words: String,
}

impl Record {
    /// Reads a conversation's `receipts`, oldest first, and the daemon's
    /// answer on the whole chain.
    pub fn read(receipts: &[Value], verified: &Value) -> Self {
        let held_back: BTreeSet<u64> = receipts
            .iter()
            .filter(|receipt| receipt["kind"] == "send-aborted")
            .filter_map(|receipt| receipt["meta"]["preflightReceipt"].as_u64())
            .collect();
        let (mut here, mut never) = (0, 0);
        let mut away: Vec<&str> = Vec::new();
        let mut lines = Vec::new();
        for receipt in receipts {
            let meta = &receipt["meta"];
            // Only a request names a host.
            let Some(host) = meta["host"].as_str() else {
                continue;
            };
            if receipt["kind"] == "send-aborted" {
                continue;
            }
            let sent = !receipt["seq"]
                .as_u64()
                .is_some_and(|seq| held_back.contains(&seq));
            // Unknown is said as the graver of the two.
            let leaves = meta["leavesDevice"].as_bool().unwrap_or(true);
            let place = match (sent, leaves) {
                (false, _) => {
                    never += 1;
                    "never sent"
                }
                (true, true) => {
                    away.push(host);
                    host
                }
                (true, false) => {
                    here += 1;
                    "this computer"
                }
            };
            lines.push(Line {
                seq: receipt["seq"].as_u64().unwrap_or(0),
                at: receipt["at"].as_str().and_then(millis).unwrap_or(0),
                to: match meta["model"].as_str() {
                    Some(model) => format!("{place} · {model}"),
                    None => place.to_owned(),
                },
                away: sent && leaves,
                size: size(meta["bytes"].as_u64().unwrap_or(0)),
            });
        }
        lines.reverse();
        Self {
            sum: sum(here, &away, never),
            lines,
            proof: proof(verified),
        }
    }
}

fn sum(here: usize, away: &[&str], never: usize) -> String {
    let left = away.len();
    let sent = match (left, here + left) {
        (_, 0) => "June has sent no request for this conversation".to_owned(),
        (0, 1) => "The one request stayed on this computer".to_owned(),
        (0, all) => format!("All {all} requests stayed on this computer"),
        (_, all) => {
            let of = match all {
                1 => "The one request".to_owned(),
                all if all == left => format!("All {all} requests"),
                all => format!("{left} of {all} requests"),
            };
            format!("{of} left this computer, to {}", places(away))
        }
    };
    match never {
        0 => sent,
        1 => format!("{sent}; 1 more was never sent"),
        n => format!("{sent}; {n} more were never sent"),
    }
}

/// Each host once, in the order June first asked them.
fn places(hosts: &[&str]) -> String {
    let mut once: Vec<&str> = Vec::new();
    for host in hosts {
        if !once.contains(host) {
            once.push(host);
        }
    }
    match once.split_last() {
        Some((last, [])) => (*last).to_owned(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        None => String::new(),
    }
}

fn proof(verified: &Value) -> Proof {
    let holds = verified["ok"].as_bool().unwrap_or(false);
    let words = if holds {
        // The chain cannot show a record cut at its end or written anew.
        let count = match verified["count"].as_u64().unwrap_or(0) {
            1 => "1 receipt".to_owned(),
            count => format!("{count} receipts, each tied to the one before"),
        };
        format!("June's whole record holds together: {count}")
    } else {
        let broken = &verified["brokenAt"];
        format!(
            "June's record was changed or damaged at line {} of {}: {}",
            broken["line"].as_u64().unwrap_or(0),
            broken["file"].as_str().unwrap_or("an unknown file"),
            broken["reason"].as_str().unwrap_or("no reason given"),
        )
    };
    Proof { holds, words }
}

fn size(bytes: u64) -> String {
    match bytes {
        1 => "1 byte".to_owned(),
        0..1_000 => format!("{bytes} bytes"),
        1_000..999_950 => format!("{:.1} kB", bytes as f64 / 1e3),
        _ => format!("{:.1} MB", bytes as f64 / 1e6),
    }
}

/// How long before `now` something was, both in milliseconds since the Unix
/// epoch, and how long those words stay true.
pub fn age(at: i64, now: i64) -> (String, Duration) {
    const MINUTE: i64 = 60_000;
    const HOUR: i64 = 60 * MINUTE;
    const DAY: i64 = 24 * HOUR;
    let ago = now.saturating_sub(at);
    let (words, unit) = match ago {
        ..MINUTE => return ("just now".to_owned(), span(MINUTE.saturating_sub(ago))),
        MINUTE..HOUR => (format!("{} min ago", ago / MINUTE), MINUTE),
        HOUR..DAY => (format!("{} h ago", ago / HOUR), HOUR),
        _ if ago < 2 * DAY => ("1 day ago".to_owned(), DAY),
        _ => (format!("{} days ago", ago / DAY), DAY),
    };
    (words, span(unit - ago % unit))
}

fn span(ms: i64) -> Duration {
    Duration::from_millis(ms.unsigned_abs())
}

/// The milliseconds since the Unix epoch of a receipt's `at`, such as
/// `2026-12-22T13:05:11.123Z`, by Howard Hinnant's `days_from_civil`.
fn millis(at: &str) -> Option<i64> {
    let part = |from: usize, to: usize| at.get(from..to)?.parse::<i64>().ok();
    let (year, month, day) = (part(0, 4)?, part(5, 7)?, part(8, 10)?);
    let (hour, minute, second) = (part(11, 13)?, part(14, 16)?, part(17, 19)?);
    // Years begin in March, so that the leap day falls last.
    let (year, month) = match month {
        ..=2 => (year - 1, month + 9),
        _ => (year, month - 3),
    };
    let leaps = year / 4 - year / 100 + year / 400;
    let days = 365 * year + leaps + (153 * month + 2) / 5 + day - 1 - 719_468;
    let seconds = ((days * 24 + hour) * 60 + minute) * 60 + second;
    Some(seconds * 1_000 + part(20, 23).unwrap_or(0))
}
