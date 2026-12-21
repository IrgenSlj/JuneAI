//! The host's capabilities: each tool's definition with the factory that
//! makes its handler, and each named check. Task start derives the
//! compiler's view and each task's router from this one catalog, and runs
//! the task's checks through it. Every tool starts granted; a revoke leaves
//! later compilations and refuses the next call of a task already running.
//! The daemon's own catalog is empty, so a vault gets no tool from it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use june_agent::{Call, ToolDef};
use june_harness::node::Host;
use june_harness::task::Checks;
use june_runtime::{Tool, Tools};

type Factory = Box<dyn Fn() -> Box<dyn Tool> + Send + Sync>;
type Check = Box<dyn Fn(&Checks) -> bool + Send + Sync>;

#[derive(Default)]
pub struct Catalog {
    tools: BTreeMap<String, (ToolDef, Factory)>,
    checks: BTreeMap<String, Check>,
    granted: Arc<Mutex<BTreeSet<String>>>,
}

/// A tool or check name the catalog already holds.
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
    /// each task offered it.
    pub fn tool<T: Tool + 'static>(
        &mut self,
        def: ToolDef,
        factory: impl Fn() -> T + Send + Sync + 'static,
    ) -> Result<(), Duplicate> {
        let name = def.spec().name.clone();
        if self.tools.contains_key(&name) {
            return Err(Duplicate(name));
        }
        let factory: Factory = Box::new(move || Box::new(factory()));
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

    /// Withdraws the grant of tool `name`.
    pub fn revoke(&self, name: &str) {
        grants(&self.granted).remove(name);
    }

    /// Calls `compile` with the host's view: every definition, the tools
    /// granted now, the check names and the run's `variables`.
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
            sources: &BTreeSet::new(),
        })
    }

    /// A router for one task with a new handler for each tool it was
    /// offered. Each call asks the live grants first.
    pub(crate) fn router(&self, offered: &[ToolDef]) -> Tools {
        let mut tools = Tools::new();
        for def in offered {
            let name = &def.spec().name;
            if let Some((_, factory)) = self.tools.get(name) {
                let mut handler = factory();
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
