//! The host's capabilities: each tool's definition with the factory that
//! makes its handler, each named check, the sources the person authorised
//! and the agent profiles. Task start derives the compiler's view and each
//! task's router from this one catalog, and runs the task's checks through
//! it. Every tool starts granted; a revoke leaves later compilations and
//! refuses the next call of a task already running and the commit of a
//! preview the tool made. Each handler is made
//! with its task's sources and serves no other. What a tool would do outside
//! June has no handler, only a writer that acts once the person approves.
//! The routines it holds wake
//! on their slots, some only after a source has changed. The daemon serves
//! [`Catalog::shipped`]: June's own tools, and no routine. Beside them stand
//! the programs the person [added](crate::added), which may change at any
//! time.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use june_agent::{Call, ToolDef, ToolResult};
use june_harness::node::Host;
use june_harness::node::profile::Profile;
use june_harness::schedule::{Attention, Cron, Schedule, Slot, Spent};
use june_harness::task::{Approval, Checks, Commit};
use june_runtime::{Answer, Found, Tool, Tools, Writer};
use serde_json::Value;
use tokio::sync::Notify;

use crate::added::{self, Program, Reader, Stop};
use crate::clock::TimeZone;
use crate::own::{self, Moment};
use crate::search::{Places, WHOM};

/// Makes a handler for the sources a task may read and what it runs with.
type Factory = Box<dyn Fn(&BTreeSet<String>, &Arc<Moment>) -> Box<dyn Tool> + Send + Sync>;
type Check = Box<dyn Fn(&Checks) -> bool + Send + Sync>;

/// The code of a commit refused because its tool's grant was withdrawn.
const NOT_GRANTED: &str = "not_granted";
/// The code of a commit no host here can perform.
const NO_WRITER: &str = "no_writer";

#[derive(Default)]
pub struct Catalog {
    /// Each tool with what makes its handler; none when its calls are held.
    tools: BTreeMap<String, (ToolDef, Option<Factory>)>,
    writers: BTreeMap<String, Box<dyn Writer>>,
    checks: BTreeMap<String, Check>,
    sources: BTreeSet<String>,
    profiles: BTreeMap<String, Profile>,
    routines: BTreeMap<String, Routine>,
    /// When each source last changed, as far as it has said.
    changes: Mutex<BTreeMap<String, i64>>,
    /// Wakes the loop that starts routines and tells what came of them.
    nudged: Notify,
    attention: Option<(Attention, TimeZone)>,
    granted: Arc<Mutex<BTreeSet<String>>>,
    /// The programs the person added. Their tools are granted while they
    /// are here.
    added: Arc<Mutex<Vec<Arc<Program>>>>,
    /// Where a search of the web goes.
    pub(crate) places: Places,
    /// Where all that an added program asks for goes instead, in tests.
    pub(crate) instead: Option<String>,
}

/// The search was made before the person's yes was recorded: one that fails
/// leaves the call waiting, so that they can try once more.
struct Searched;

impl Writer for Searched {
    fn commit(&self, _: &str, approval: &Approval) -> Commit {
        Commit::Done {
            revision: approval.revision + 1,
        }
    }
}

/// A routine the person approved: when it wakes and the task each of its
/// slots starts.
pub struct Routine {
    pub id: String,
    /// What its conversations are called.
    pub title: String,
    /// The source whose changes it waits for; none starts it in every slot.
    /// Changes start at most one task in a slot, and one that finds no slot
    /// open waits for the next.
    pub on: Option<String>,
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
    /// June's own tools, all granted. A vault's core still says which of
    /// them a task may use.
    pub fn shipped() -> Self {
        let mut catalog = Self::default();
        for (def, run) in own::tools() {
            catalog.own(def, move |now, call| run(&now.root, &now.said, call));
        }
        for (def, tell) in [
            own::about_june(),
            own::set_answers(),
            own::read_skill(),
            own::read_search(),
        ] {
            catalog.own(def, tell);
        }
        catalog
            .action(own::search_web(), Searched)
            .expect("June's own tools have names of their own");
        catalog
    }

    /// Adds June's own `def`, whose calls `run` performs.
    fn own(
        &mut self,
        def: ToolDef,
        run: impl Fn(&Moment, &Call) -> ToolResult + Copy + Send + Sync + 'static,
    ) {
        let factory: Factory = Box::new(move |_, now| {
            let now = Arc::clone(now);
            Box::new(move |call: &Call| Answer::Done(run(&now, call)))
        });
        self.define(def, Some(factory))
            .expect("June's own tools have names of their own");
    }

    /// Adds `def`, granted, with the factory that makes its handler for
    /// each task offered it, given the sources that task may read. The
    /// handler of a tool that acts outside June never runs: use
    /// [`action`](Self::action).
    pub fn tool<T: Tool + 'static>(
        &mut self,
        def: ToolDef,
        factory: impl Fn(&BTreeSet<String>) -> T + Send + Sync + 'static,
    ) -> Result<(), Duplicate> {
        self.define(
            def,
            Some(Box::new(move |sources, _| Box::new(factory(sources)))),
        )
    }

    /// Adds `def`, granted, for something done outside June. A call to it
    /// waits for the person; once they approve, `writer` acts on the call's
    /// arguments, which are the approval's proposal as JSON.
    pub fn action(&mut self, def: ToolDef, writer: impl Writer + 'static) -> Result<(), Duplicate> {
        let name = def.spec().name.clone();
        self.define(def, None)?;
        self.writer(&name, writer)
    }

    fn define(&mut self, def: ToolDef, factory: Option<Factory>) -> Result<(), Duplicate> {
        let name = def.spec().name.clone();
        if self.tools.contains_key(&name) {
            return Err(Duplicate(name));
        }
        locked(&self.granted).insert(name.clone());
        self.tools.insert(name, (def, factory));
        Ok(())
    }

    /// Adds the writer that applies what `tool`'s previews change, once the
    /// person approves one.
    pub fn writer(&mut self, tool: &str, writer: impl Writer + 'static) -> Result<(), Duplicate> {
        if self.writers.contains_key(tool) {
            return Err(Duplicate(tool.to_owned()));
        }
        self.writers.insert(tool.to_owned(), Box::new(writer));
        Ok(())
    }

    /// Whether the person may put `arguments` in the place of those that a
    /// waiting call to `tool` has; if not, why. A preview's change is the
    /// host's own, which nobody can edit here.
    pub(crate) fn fits(&self, tool: &str, arguments: &Value) -> Result<(), String> {
        let def = match self.tools.get(tool) {
            Some((def, None)) => Some(def.clone()),
            Some(_) => None,
            None => self
                .added(tool)
                .and_then(|(_, def)| def)
                .filter(ToolDef::acts_outside),
        };
        let Some(def) = def else {
            return Err("this change cannot be edited".to_owned());
        };
        match def.schema().check(arguments).first() {
            Some(problem) => Err(format!("{}: {}", problem.path, problem.message)),
            None => Ok(()),
        }
    }

    /// Has `tool`'s writer apply an approved preview, if the tool is still
    /// granted now.
    pub(crate) fn commit(&self, tool: &str, request: &str, approval: &Approval) -> Commit {
        let refused = |code: &str| Commit::Refused { code: code.into() };
        if !locked(&self.granted).contains(tool) {
            return refused(NOT_GRANTED);
        }
        match (self.writers.get(tool), self.added(tool)) {
            (Some(writer), _) => writer.commit(request, approval),
            // The yes was to an address, which June noted before this.
            (None, Some((_, Some(def)))) if !def.acts_outside() => Commit::Done {
                revision: approval.revision + 1,
            },
            (None, Some((program, _))) => added::act(&program, tool, approval),
            (None, None) => refused(NO_WRITER),
        }
    }

    /// What `tool`'s writer knows of `request`.
    pub(crate) fn find(&self, tool: &str, request: &str) -> Found {
        let writer = self.writers.get(tool);
        writer.map_or(Found::Unknown, |writer| writer.find(request))
    }

    /// Has June search the web at `places`, for tests.
    pub fn search_at(&mut self, places: Places) {
        self.places = places;
    }

    /// Has what added programs ask for go to `base`, for tests.
    pub fn answer_for_programs_at(&mut self, base: &str) {
        self.instead = Some(base.to_owned());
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

    /// Tells June that `source` changed at `at_ms`, by the clock June read
    /// when it saved the change. A source says so once it has saved a whole
    /// round of changes, and says its last change again when June starts.
    /// It never says what changed: the task reads that through its tools,
    /// as data. A source the person did not authorise is not heard.
    pub fn changed(&self, source: &str, at_ms: i64) {
        if self.sources.contains(source) {
            locked(&self.changes).insert(source.to_owned(), at_ms);
            self.nudge();
        }
    }

    /// The start that `source`'s last change gives `routine`; none until the
    /// source has said that it changed.
    pub(crate) fn change(&self, source: &str, routine: &str) -> Option<Slot> {
        let at_ms = locked(&self.changes).get(source).copied()?;
        Slot::changed(routine, source, at_ms)
    }

    /// Whether a task here can set a reminder, which the wake loop tells.
    pub(crate) fn reminds(&self) -> bool {
        self.tools.contains_key(own::reminders::SET)
    }

    /// Has the wake loop look again now.
    pub(crate) fn nudge(&self) {
        self.nudged.notify_one();
    }

    /// Returns once there is something new to look at since the last call.
    pub(crate) async fn nudged(&self) {
        self.nudged.notified().await;
    }

    /// Lets June speak first as often as `attention` allows, by the clock
    /// of `zone`. Until the person says so, what June has to say waits to
    /// be asked for.
    pub fn attention(&mut self, attention: Attention, zone: TimeZone) {
        self.attention = Some((attention, zone));
    }

    /// The tellings counted once June speaks at `now_ms`; none while it may
    /// not.
    pub(crate) fn spend(&self, spent: Option<Spent>, now_ms: i64) -> Option<Spent> {
        let (attention, zone) = self.attention.as_ref()?;
        attention.spend(spent, zone.clock(now_ms)?)
    }

    /// Offers the tools of `programs`, and of no other that was added before.
    /// June's own tools keep their names whatever a program calls its own.
    pub(crate) fn add_all(&self, programs: Vec<Program>) {
        let mut added = locked(&self.added);
        let mut granted = locked(&self.granted);
        for tool in added.iter().flat_map(|program| &program.tools) {
            granted.remove(&tool.name);
        }
        let programs = programs.into_iter().map(|mut program| {
            program
                .tools
                .retain(|tool| !self.tools.contains_key(&tool.name));
            Arc::new(program)
        });
        *added = programs.collect();
        let tools = added.iter().flat_map(|program| &program.tools);
        granted.extend(tools.map(|tool| tool.name.clone()));
    }

    /// The names of the tools of added programs.
    pub(crate) fn added_names(&self) -> BTreeSet<String> {
        let added = locked(&self.added);
        let tools = added.iter().flat_map(|program| &program.tools);
        tools.map(|tool| tool.name.clone()).collect()
    }

    /// The program that brought `tool`, with its definition.
    fn added(&self, tool: &str) -> Option<(Arc<Program>, Option<ToolDef>)> {
        let added = locked(&self.added);
        added.iter().find_map(|program| {
            let tool = program.tools.iter().find(|one| one.name == tool)?;
            Some((Arc::clone(program), tool.definition()))
        })
    }

    /// Whether `tool` is one of an added program that only looks something up:
    /// what waits of it is a yes to an address.
    pub(crate) fn reads_for_program(&self, tool: &str) -> bool {
        let def = self.added(tool).and_then(|(_, def)| def);
        def.is_some_and(|def| !def.acts_outside())
    }

    /// Withdraws the grant of tool `name`.
    pub fn revoke(&self, name: &str) {
        locked(&self.granted).remove(name);
    }

    /// Calls `compile` with the host's view: every definition, the tools
    /// granted now, the check names, the authorised sources and the run's
    /// `variables`.
    pub(crate) fn compile<R>(
        &self,
        variables: &BTreeSet<String>,
        compile: impl FnOnce(Host<'_>) -> R,
    ) -> R {
        let mut registry: Vec<ToolDef> = self.tools.values().map(|(def, _)| def.clone()).collect();
        for program in locked(&self.added).iter() {
            registry.extend(program.tools.iter().filter_map(added::Tool::definition));
        }
        let granted = locked(&self.granted).clone();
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
    /// offered, made with the task's `sources` and what it runs with `now`;
    /// calls to one that acts outside June are held. Each call asks the live
    /// grants first. An added program at work ends once `stop` is on.
    pub(crate) fn router(
        &self,
        sources: &BTreeSet<String>,
        now: &Arc<Moment>,
        stop: &Stop,
    ) -> Tools {
        let mut tools = Tools::new();
        let mut readers: BTreeMap<String, Arc<Mutex<Reader>>> = BTreeMap::new();
        for def in &now.offered {
            let name = &def.spec().name;
            match self.tools.get(name) {
                Some((_, Some(factory))) if !def.acts_outside() => {
                    let mut handler = factory(sources, now);
                    tools.add(name, move |call: &Call| handler.call(call));
                }
                Some(_) => {
                    tools.hold(name);
                    if name == own::web::SEARCH {
                        tools.say(
                            name,
                            &format!("Search the web? Only these words go to {WHOM}:"),
                        );
                    }
                }
                None if def.acts_outside() => tools.hold(name),
                None => {
                    let Some((program, _)) = self.added(name) else {
                        continue;
                    };
                    // One start serves all the tools of a program.
                    let reader = readers.entry(program.name.clone());
                    let reader = reader.or_insert_with(|| {
                        let (added, name) = (Arc::clone(&self.added), program.name.clone());
                        // The person may take a yes back while it works.
                        let allows = move |host: &str| {
                            let added = locked(&added);
                            let mut added = added.iter();
                            added.any(|one| one.name == name && one.allowed.contains(host))
                        };
                        let way = now.way.clone();
                        let reader = Reader::new(program, stop.clone(), way, allows);
                        Arc::new(Mutex::new(reader))
                    });
                    let reader = Arc::clone(reader);
                    tools.add(name, move |call: &Call| locked(&reader).call(call));
                }
            }
        }
        let granted = Arc::clone(&self.granted);
        tools.follow(move |name| locked(&granted).contains(name));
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

fn locked<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use june_agent::{ToolEffect, ToolResult};
    use june_llm::ToolSpec;
    use serde_json::json;

    use super::*;

    struct Always;

    impl Writer for Always {
        fn commit(&self, _: &str, approval: &Approval) -> Commit {
            Commit::Done {
                revision: approval.revision + 1,
            }
        }
    }

    #[test]
    fn a_commit_needs_its_tools_grant_and_writer_at_that_moment() {
        let mut catalog = Catalog::default();
        for name in ["note.edit", "note.view"] {
            let spec = ToolSpec {
                name: name.into(),
                description: String::new(),
                parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
            };
            let def = ToolDef::new(spec, vec![ToolEffect::Write]).unwrap();
            let handler = |_: &BTreeSet<String>| |_: &Call| Answer::Done(ToolResult::ok(""));
            catalog.tool(def, handler).unwrap();
        }
        catalog.writer("note.edit", Always).unwrap();
        let approval = Approval {
            call_id: "c1".into(),
            proposal: "p1".into(),
            target: "week".into(),
            revision: 4,
        };
        let commit = |tool: &str| catalog.commit(tool, "t:1", &approval);
        let refused = |code: &str| Commit::Refused { code: code.into() };
        assert_eq!(commit("note.edit"), Commit::Done { revision: 5 });
        assert_eq!(commit("note.view"), refused(NO_WRITER));
        assert_eq!(catalog.find("note.edit", "t:1"), Found::Unknown);
        catalog.revoke("note.edit");
        assert_eq!(commit("note.edit"), refused(NOT_GRANTED));
    }
}
