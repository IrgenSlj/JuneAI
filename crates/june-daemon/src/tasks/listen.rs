//! What a message told of the person, looked for once June has answered it:
//! one more small request to the same model, on the same turn of the computer
//! and with a receipt of its own. Only a model on this computer is asked, and
//! only of the person's own message, never of a routine's.

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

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
    let request = heard::request(model, &source);
    ReceiptLog::new(root, handle.clone(), id, &provider).admit(&request)?;
    let mut asked = ProviderModel::new(handle.clone(), http, provider);
    let reply = asked.complete(&request, Some(Instant::now() + MOST), None);
    // A line that was cut off may tell half a fact.
    if reply.failure.is_some() {
        return Ok(());
    }
    heard::keep(root, id, day, &reply.text(), &source)
}
