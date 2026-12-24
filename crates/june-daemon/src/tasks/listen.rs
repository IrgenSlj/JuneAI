//! What a message told of the person, looked for once June has answered it:
//! one more small request to the same model, and one for each fact that asks
//! its kind, on the same turn of the computer and each with its receipt. Only a model on this computer is asked, and
//! only of the person's own message, never of a routine's.

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use june_llm::Request;
use june_runtime::Gate;
use tokio::runtime::Handle;

use crate::own::{heard, me};
use crate::owner::{Model, ProviderModel, ReceiptLog};
use crate::providers::{HttpClient, Provider};

/// The person may wait for the next answer meanwhile.
const MOST: Duration = Duration::from_secs(20);

/// Files or shows what `message` of conversation `id` tells of the person.
pub(super) fn listen(
    root: &Path,
    id: &str,
    message: &str,
    handle: &Handle,
    http: HttpClient,
    provider: Provider,
    model: &str,
) -> io::Result<()> {
    me::pass(root, id)?;
    let (Some(day), Some(source)) = (heard::day(), heard::source(message)) else {
        return Ok(());
    };
    let end = Instant::now() + MOST;
    let mut log = ReceiptLog::new(root, handle.clone(), id, &provider);
    let mut asked = ProviderModel::new(handle.clone(), http, provider);
    // An answer that was cut off may tell half a fact.
    let mut ask = |request: Request| -> io::Result<Option<String>> {
        log.admit(&request)?;
        let reply = asked.complete(&request, Some(end), None);
        Ok(reply.failure.is_none().then(|| reply.text()))
    };
    let Some(said) = ask(heard::request(model, &source))? else {
        return Ok(());
    };
    let mut light = Vec::new();
    for fact in heard::facts(&said, &source) {
        if ask(heard::kind(model, &fact))?.is_some_and(|said| heard::is_light(&said)) {
            light.push(fact);
        }
    }
    heard::keep(root, id, day, light)
}
