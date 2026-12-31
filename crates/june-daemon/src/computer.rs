//! What this computer can bear now, and every number June goes by to spare
//! it. A model fills its memory, warms it and empties its battery, so a
//! routine waits for a better moment and a model that does not fit is not
//! loaded. What a computer does not tell stops nothing.

use std::process::{Command, Stdio};

use crate::calendar::{self, Appointments};

/// A model takes at most this part of the memory, as measured or else by its
/// size on the disk: the rest is for the system and what the person has open.
const PART: (u64, u64) = (3, 4);
/// macOS calls 1 normal, 2 a warning and 4 critical.
const SHORT: u32 = 2;
/// macOS calls 0 normal, 1 moderate, which a long reply alone can bring, 2
/// heavy, 3 trapping and 4 sleeping.
const HOT: u32 = 2;
/// A routine leaves a battery with less than this percentage alone.
const BATTERY: u32 = 50;

/// What one look at the computer found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// The bytes of memory it has.
    pub memory: Option<u64>,
    /// How short of memory it is, as macOS counts.
    pub pressure: Option<u32>,
    /// How hot it is, as macOS counts.
    pub heat: Option<u32>,
    /// The percentage left, while it runs on its battery.
    pub battery: Option<u32>,
}

impl Facts {
    pub(crate) fn is_short(&self) -> bool {
        self.pressure.is_some_and(|level| level >= SHORT)
    }

    /// Why work that nobody waits for does not go ahead now, as said later.
    pub(crate) fn strain(&self) -> Option<&'static str> {
        if self.heat.is_some_and(|level| level >= HOT) {
            Some("the computer was too hot")
        } else if self.is_short() {
            Some("the computer was short of memory")
        } else if self.battery.is_some_and(|left| left < BATTERY) {
            Some("the battery was low")
        } else {
            None
        }
    }

    /// Whether a model of `size` bytes fits.
    pub(crate) fn fits(&self, size: u64) -> bool {
        let (part, whole) = PART;
        self.memory
            .is_none_or(|memory| size <= memory / whole * part)
    }
}

/// Looks at the computer June runs on; tests supply another.
pub trait Computer: Send + Sync {
    /// It may take some tens of milliseconds.
    fn look(&self) -> Facts;

    /// The appointments in its own calendar. It may take until the person has
    /// answered the system's question.
    fn appointments(&self) -> Appointments {
        Ok(Vec::new())
    }
}

/// One that stays as these say.
impl Computer for Facts {
    fn look(&self) -> Facts {
        *self
    }
}

/// This computer. Only macOS tells so far.
pub struct System;

impl Computer for System {
    fn look(&self) -> Facts {
        if !cfg!(target_os = "macos") {
            return Facts::default();
        }
        let sysctl = |name| said("/usr/sbin/sysctl", &["-n", name]);
        let heat = "com.apple.system.thermalpressurelevel";
        Facts {
            memory: sysctl("hw.memsize").and_then(|text| last(&text)),
            pressure: sysctl("kern.memorystatus_vm_pressure_level").and_then(|text| last(&text)),
            heat: said("/usr/bin/notifyutil", &["-g", heat]).and_then(|text| last(&text)),
            battery: said("/usr/bin/pmset", &["-g", "batt"]).and_then(|text| battery(&text)),
        }
    }

    fn appointments(&self) -> Appointments {
        let june = std::env::current_exe().unwrap_or_default();
        calendar::ask(june.parent().unwrap_or(&june))
    }
}

fn said(program: &str, args: &[&str]) -> Option<String> {
    let ran = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    ran.status.success().then_some(())?;
    String::from_utf8(ran.stdout).ok()
}

/// The number that ends `text`.
fn last<N: std::str::FromStr>(text: &str) -> Option<N> {
    text.split_whitespace().next_back()?.parse().ok()
}

/// The percentage left in what `pmset -g batt` says; none on mains power.
fn battery(text: &str) -> Option<u32> {
    text.contains("'Battery Power'").then_some(())?;
    let (before, _) = text.split_once('%')?;
    last(before)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_battery_counts_only_while_the_computer_runs_on_it() {
        let told = |from: &str| {
            format!(
                "Now drawing from '{from}'\n -InternalBattery-0 (id=1)\t48%; discharging; 3:10 \
                 remaining present: true\n"
            )
        };
        assert_eq!(battery(&told("Battery Power")), Some(48));
        assert_eq!(battery(&told("AC Power")), None);
        assert_eq!(battery("Now drawing from 'Battery Power'\n"), None);
        assert_eq!(last("com.apple.system.thermalpressurelevel 2\n"), Some(2));
        assert_eq!(last::<u32>("No such name\n"), None);
    }

    #[test]
    fn heat_little_memory_and_a_low_battery_each_make_a_routine_wait() {
        let calm = Facts {
            memory: Some(16 << 30),
            pressure: Some(1),
            heat: Some(1),
            battery: Some(50),
        };
        let strained = [
            Facts {
                pressure: Some(2),
                ..calm
            },
            Facts {
                heat: Some(2),
                ..calm
            },
            Facts {
                battery: Some(49),
                ..calm
            },
        ];
        assert!(calm.strain().is_none() && Facts::default().strain().is_none());
        assert!(strained.iter().all(|facts| facts.strain().is_some()));
        assert!(calm.fits(12 << 30) && !calm.fits((12 << 30) + 1));
        assert!(
            Facts::default().fits(u64::MAX),
            "nothing known stops nothing"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_mac_tells_its_memory_its_pressure_and_its_heat() {
        let facts = System.look();
        assert!(
            facts.memory.is_some_and(|bytes| bytes >= 1 << 30),
            "{facts:?}"
        );
        assert!(
            facts.pressure.is_some() && facts.heat.is_some(),
            "{facts:?}"
        );
    }
}
