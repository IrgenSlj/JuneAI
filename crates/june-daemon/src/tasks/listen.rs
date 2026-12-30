//! What a message told of the person, looked for once June has answered it:
//! one more small request to the same model, and one for each fact that asks
//! its kind, on the same turn of the computer and each with its receipt. Only
//! a model on this computer is asked, and only of the person's own message,
//! never of a routine's.

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use june_llm::{Message, Request, StopReason};
use june_runtime::Gate;
use tokio::runtime::Handle;

use crate::own::{asks, heard, me};
use crate::owner::{Model, ProviderModel, ReceiptLog};
use crate::providers::Provider;

/// The person may wait for the next answer meanwhile.
const MOST: Duration = Duration::from_secs(20);

/// Files or shows what `message` of conversation `id` tells of the person.
pub(super) fn listen(
    root: &Path,
    id: &str,
    message: &str,
    handle: &Handle,
    mut asked: ProviderModel,
    provider: &Provider,
    model: &str,
) -> io::Result<()> {
    me::pass(root, id)?;
    let (Some(day), Some(source)) = (heard::day(), heard::source(message)) else {
        return Ok(());
    };
    let end = Instant::now() + MOST;
    let mut log = ReceiptLog::new(root, handle.clone(), id, provider);
    let mut ask = |request: Request| -> io::Result<Message> {
        log.admit(&request)?;
        Ok(asked.complete(&request, Some(end), None))
    };
    let said = ask(heard::request(model, &source))?;
    // A list that was cut off may tell half a fact.
    if said.stop != StopReason::Stop {
        return Ok(());
    }
    let mut light = Vec::new();
    for fact in heard::facts(&said.text(), &source) {
        let kind = ask(heard::kind(model, &fact))?;
        // One word tells, and a model may go on after it.
        let told = matches!(kind.stop, StopReason::Stop | StopReason::Length);
        if told && heard::is_light(&kind.text()) {
            light.push(fact);
        }
    }
    heard::keep(root, id, day, light)
}

/// May ask about what was just noted in conversation `id`, if the person is
/// `free`. What was noted before is shown no longer.
pub(super) fn ask(root: &Path, id: &str, free: impl FnOnce() -> bool) -> io::Result<()> {
    let Some(day) = heard::day() else {
        return Ok(());
    };
    let noted = me::shown(root)?;
    let noted = noted
        .iter()
        .filter(|it| it["heard"] == id && it["waits"] == false);
    let words = noted.filter_map(|it| it["words"].as_str().map(str::to_owned));
    asks::ask(root, id, day, &words.collect::<Vec<_>>(), free).map(drop)
}
