//! What a message told of the person, looked for once June has answered it:
//! one more small request to the same model, and one for each fact that asks
//! its kind, on the same turn of the computer and each with its receipt. Only
//! a model on this computer is asked, and only of the person's own message,
//! never of a routine's. A message that June's closing or a crash kept her
//! from hearing out waits in `unheard/` for her next start.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use june_llm::{Message, Request, StopReason};
use june_runtime::Gate;
use tokio::runtime::Handle;
use tokio::sync::watch;

use super::run::Place;
use super::{Running, held, sum};
use crate::chat::Chat;
use crate::config;
use crate::own::{asks, heard, me};
use crate::owner::{Model, ProviderModel};
use crate::unheard::{self, Unheard};

/// The person may wait for the next answer meanwhile.
const MOST: Duration = Duration::from_secs(20);
/// How many days a message waits to be heard.
const DAYS: i64 = 7;

/// Keeps the `message` that was answered at `place` until June has heard it,
/// if it may tell of the person.
pub(super) fn keep(place: &Place, message: String) -> Option<Unheard> {
    let (day, _) = heard::day().zip(heard::source(&message))?;
    let (route, model) = (place.provider.route.id.to_owned(), place.model.clone());
    let one = Unheard {
        message,
        day,
        route,
        model,
    };
    if let Err(error) = unheard::add(&place.root, &place.id, &one) {
        let id = &place.id;
        crate::note!("june: a message of conversation {id} is not kept to be heard: {error}");
    }
    Some(one)
}

/// `one` waits no longer.
pub(super) fn done(place: &Place, one: &Unheard) {
    if let Err(error) = unheard::done(&place.root, &place.id, one) {
        let id = &place.id;
        crate::note!("june: a message of conversation {id} may be heard twice: {error}");
    }
}

/// Files or shows what `one` tells of the person. Returns whether the model
/// `asked` answered.
pub(super) fn listen(place: &Place, one: &Unheard, mut asked: ProviderModel) -> io::Result<bool> {
    let (root, id, model) = (&place.root, &place.id, &place.model);
    me::pass(root, id)?;
    let Some(source) = heard::source(&one.message) else {
        return Ok(true);
    };
    let end = Instant::now() + MOST;
    let mut log = place.log();
    let answered = |said: &Message| !matches!(said.stop, StopReason::Error | StopReason::Aborted);
    let mut ask = |request: Request| -> io::Result<Message> {
        log.admit(&request)?;
        Ok(asked.complete(&request, Some(end), None))
    };
    let said = ask(heard::request(model, &source))?;
    // A list that was cut off may tell half a fact.
    if said.stop != StopReason::Stop {
        return Ok(answered(&said));
    }
    let mut light = Vec::new();
    for fact in heard::facts(&said.text(), &source) {
        let kind = ask(heard::kind(model, &fact))?;
        if !answered(&kind) {
            return Ok(false);
        }
        // One word tells, and a model may go on after it.
        let told = matches!(kind.stop, StopReason::Stop | StopReason::Length);
        if told && heard::is_light(&kind.text()) {
            light.push(fact);
        }
    }
    heard::keep(root, id, one.day, light)?;
    Ok(true)
}

/// Hears what June had not when she closed the vault at `root`, one message
/// after the other. A task that wants the computer goes first, and a message
/// no model answers waits on.
pub(crate) async fn resume(chat: Arc<Chat>, running: Arc<Running>, root: PathBuf) {
    let Some(listening) = running.listen() else {
        return;
    };
    let closing = || listening.0.closing.subscribe();
    for id in unheard::ids(&root) {
        for one in unheard::read(&root, &id) {
            while let Some(turn) = chat.load.turn(closing()).await {
                let stop = sum::wanted(&Handle::current(), closing(), chat.load.waiting());
                let done = again(&chat, &root, &id, &one, stop.clone()).await;
                drop(turn);
                if done {
                    chat.catalog.nudge();
                }
                if done || !*stop.borrow() {
                    break;
                }
            }
            if *listening.0.closing.borrow() {
                return;
            }
        }
    }
}

/// Hears `one` of conversation `id`, unless `stop` turns on first. Returns
/// whether it waits no longer.
async fn again(
    chat: &Arc<Chat>,
    root: &Path,
    id: &str,
    one: &Unheard,
    stop: watch::Receiver<bool>,
) -> bool {
    // Erased, or in a vault that is no longer open.
    if !unheard::read(root, id).contains(one) || chat.root().ok().as_deref() != Some(root) {
        return true;
    }
    let Some(today) = heard::day() else {
        return false;
    };
    let Ok((provider, _, http)) = chat.task_model(&one.route, &one.model).await else {
        return false;
    };
    let place = Place {
        chat: Arc::clone(chat),
        root: root.to_owned(),
        id: id.to_owned(),
        http,
        provider,
        model: one.model.clone(),
        handle: Handle::current(),
    };
    let known = config::knows(&chat.config_dir).await;
    let hears = known && place.provider.route.is_local() && today - one.day <= DAYS;
    if hears && !answers(&place, stop.clone()).await {
        return false;
    }
    let one = one.clone();
    let heard = tokio::task::spawn_blocking(move || {
        let heard = !hears || listen(&place, &one, place.asker(stop))?;
        if heard {
            done(&place, &one);
        }
        Ok(heard)
    });
    match heard.await.map_err(io::Error::other).flatten() {
        Ok(heard) => heard,
        Err(error) => {
            crate::note!("june: a fact from conversation {id} was not kept: {error}");
            false
        }
    }
}

/// Whether the model of `place` may be asked now, and is loaded.
async fn answers(place: &Place, stop: watch::Receiver<bool>) -> bool {
    let (chat, provider, model) = (&place.chat, &place.provider, &place.model);
    let Ok(preset) = chat.preset(provider.route.id) else {
        return false;
    };
    if chat.look().await.strain().is_some() || chat.unfit(provider.route.id, model).await.is_some()
    {
        return false;
    }
    let root = &place.root;
    !preset.tells_window
        || held::window(&place.http, provider, model, root, &chat.load, stop)
            .await
            .is_some()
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
