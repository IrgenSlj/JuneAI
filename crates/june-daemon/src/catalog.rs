//! The host's capabilities: each tool's definition with the factory that
//! makes its handler, each named check, the sources the person authorised
//! and the agent profiles. Task start derives the compiler's view and each
//! task's router from this one catalog, and runs the task's checks through
//! it. Every tool starts granted; a revoke leaves later compilations and
//! refuses the next call of a task already running. Each handler is made
//! with its task's sources and serves no other. The routines it holds wake
//! on their slots. The daemon's own catalog is empty, so a vault gets no
//! tool from it and nothing wakes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use june_agent::{Call, ToolDef};
use june_harness::node::Host;
use june_harness::profile::Profile;
use june_harness::schedule::{Cron, Schedule, Slot};
use june_harness::task::Checks;
use june_runtime::{Tool, Tools};
use serde_json::Value;

use crate::clock::TimeZone;

type Factory = Box<dyn Fn(&BTreeSet<String>) -> Box<dyn Tool> + Send + Sync>;
type Check = Box<dyn Fn(&Checks) -> bool + Send + Sync>;

#[derive(Default)]
pub struct Catalog {
    tools: BTreeMap<String, (ToolDef, Factory)>,
    checks: BTreeMap<String, Check>,
    sources: BTreeSet<String>,
    profiles: BTreeMap<String, Profile>,
    routines: BTreeMap<String, Routine>,
    granted: Arc<Mutex<BTreeSet<String>>>,
}

/// A routine the person approved: when it wakes and the task each of its
/// slots starts.
pub struct Routine {
    pub id: String,
    pub when: When,
    /// Where its local minutes are read.
    pub zone: TimeZone,
    pub route: String,
    pub model: String,
    pub target: String,
    pub profile: Option<String>,
    pub variables: BTreeMap<String, Value>,
}

/// What wakes a routine.
pub enum When {
    Schedule(Schedule),
    Cron(Cron),
}

impl Routine {
    /// The slot open at `now_ms`; none while the zone has no local time
    /// for that instant.
    pub(crate) fn due(&self, now_ms: i64) -> Option<Slot> {
        let clock = self.zone.clock(now_ms)?;
        match &self.when {
            When::Schedule(schedule) => {
                let minute = clock.local_ms.rem_euclid(86_400_000) / 60_000;
                let minute = u16::try_from(minute).expect("a day has 1,440 minutes");
                schedule.due(&self.id, now_ms, minute)
            }
            When::Cron(cron) => cron.due(&self.id, clock),
        }
    }

    /// When the wake loop should look again after `now_ms`.
    pub(crate) fn next(&self, now_ms: i64) -> Option<i64> {
        match &self.when {
            When::Schedule(schedule) => schedule.next(&self.id, now_ms),
            When::Cron(cron) => cron.next(&self.id, self.zone.clock(now_ms)?),
        }
    }
}

/// A name the catalog already holds.
#[derive(Debug, PartialEq, Eq)]
pub struct Duplicate(pub String);

impl fmt::Display for Duplicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the catalog already holds `{}`", self.0)
    }
}

impl std::error::Error for Duplicate {}

impl Catalog {
    /// Adds `def`, granted, with the factory that makes its handler for
    /// each task offered it, given the sources that task may read.
    pub fn tool<T: Tool + 'static>(
        &mut self,
        def: ToolDef,
        factory: impl Fn(&BTreeSet<String>) -> T + Send + Sync + 'static,
    ) -> Result<(), Duplicate> {
        let name = def.spec().name.clone();
        if self.tools.contains_key(&name) {
            return Err(Duplicate(name));
        }
        let factory: Factory = Box::new(move |sources| Box::new(factory(sources)));
        grants(&self.granted).insert(name.clone());
        self.tools.insert(name, (def, factory));
        Ok(())
    }

    /// Adds the check `name`.
    pub fn check(
        &mut self,
        name: &str,
        check: impl Fn(&Checks) -> bool + Send + Sync + 'static,
    ) -> Result<(), Duplicate> {
        if self.checks.contains_key(name) {
            return Err(Duplicate(name.to_owned()));
        }
        self.checks.insert(name.to_owned(), Box::new(check));
        Ok(())
    }

    /// Adds the source `name`, such as a calendar, as authorised by the
    /// person.
    pub fn source(&mut self, name: &str) -> Result<(), Duplicate> {
        if !self.sources.insert(name.to_owned()) {
            return Err(Duplicate(name.to_owned()));
        }
        Ok(())
    }

    /// Adds `profile`, which a start may then name.
    pub fn profile(&mut self, profile: Profile) -> Result<(), Duplicate> {
        if self.profiles.contains_key(&profile.id) {
            return Err(Duplicate(profile.id));
        }
        self.profiles.insert(profile.id.clone(), profile);
        Ok(())
    }

    pub(crate) fn find_profile(&self, id: &str) -> Option<&Profile> {
        self.profiles.get(id)
    }

    /// Adds `routine`, which then wakes on its slots.
    pub fn routine(&mut self, routine: Routine) -> Result<(), Duplicate> {
        if self.routines.contains_key(&routine.id) {
            return Err(Duplicate(routine.id));
        }
        self.routines.insert(routine.id.clone(), routine);
        Ok(())
    }

    pub(crate) fn routines(&self) -> impl Iterator<Item = &Routine> {
        self.routines.values()
    }

    /// Withdraws the grant of tool `name`.
    pub fn revoke(&self, name: &str) {
        grants(&self.granted).remove(name);
    }

    /// Calls `compile` with the host's view: every definition, the tools
    /// granted now, the check names, the authorised sources and the run's
    /// `variables`.
    pub(crate) fn compile<R>(
        &self,
        variables: &BTreeSet<String>,
        compile: impl FnOnce(Host<'_>) -> R,
    ) -> R {
        let registry: Vec<ToolDef> = self.tools.values().map(|(def, _)| def.clone()).collect();
        let granted = grants(&self.granted).clone();
        let checks = self.checks.keys().cloned().collect();
        compile(Host {
            registry: &registry,
            granted: &granted,
            variables,
            checks: &checks,
            sources: &self.sources,
        })
    }

    /// A router for one task with a new handler for each tool it was
    /// offered, made with the task's `sources`. Each call asks the live
    /// grants first.
    pub(crate) fn router(&self, offered: &[ToolDef], sources: &BTreeSet<String>) -> Tools {
        let mut tools = Tools::new();
        for def in offered {
            let name = &def.spec().name;
            if let Some((_, factory)) = self.tools.get(name) {
                let mut handler = factory(sources);
                tools.add(name, move |call: &Call| handler.call(call));
            }
        }
        let granted = Arc::clone(&self.granted);
        tools.follow(move |name| grants(&granted).contains(name));
        tools
    }

    /// The result of each check `checks` names; one the catalog lacks fails.
    pub(crate) fn run(&self, checks: &Checks) -> BTreeMap<String, bool> {
        let result = |name: &String| self.checks.get(name).is_some_and(|check| check(checks));
        checks
            .names
            .iter()
            .map(|name| (name.clone(), result(name)))
            .collect()
    }
}

fn grants(granted: &Mutex<BTreeSet<String>>) -> MutexGuard<'_, BTreeSet<String>> {
    granted
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
