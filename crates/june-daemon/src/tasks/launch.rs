//! A task made ready: the checks before it takes the conversation, what it
//! may read and call, and its place among the running ones.

use std::path::Path;

use june_agent::Call;
use june_core::Thread;

use super::run::{Place, Ready};
use super::*;
use crate::added;
use crate::load::Turn;
use crate::net::HttpClient;
use crate::providers::Provider;

/// Opens conversation `id` for the person, or by claiming a routine's slot;
/// none when the slot was claimed before.
pub(super) async fn open(
    root: &Path,
    id: &str,
    slot: Option<Slot>,
) -> Result<Option<Conversation>, HttpError> {
    let (root, id) = (root.to_owned(), id.to_owned());
    tokio::task::spawn_blocking(move || match slot {
        None => Conversation::open(&root, &id).map(Some),
        Some(slot) => Conversation::claim_slot(&root, &slot),
    })
    .await
    .map_err(HttpError::internal)?
    .map_err(not_opened)
}

/// Refuses a model that was found not to run here, in the readiness list's
/// words.
async fn fits(chat: &Chat, start: &Start) -> Result<(), HttpError> {
    let Some(fault) = chat.unfit(&start.route, &start.model).await else {
        return Ok(());
    };
    let status = match fault {
        Fault::Elsewhere => ELSEWHERE,
        _ => TOO_BIG,
    };
    let words = readiness::failed(&start.model, fault).words();
    Err(HttpError::new(status, words.unwrap_or_default()))
}

/// The file of thread `id`, its text and what it says, if there is one. A
/// message `sent` to it needs one, and only June's own threads go on here.
pub(super) async fn thread_file(
    root: &Path,
    id: &str,
    sent: bool,
) -> Result<Option<(String, String, Thread)>, HttpError> {
    let file = vault::find_thread_file(root, id).await;
    match &file {
        None if sent => Err(HttpError::new(404, "no such thread")),
        Some((_, _, thread)) if thread.source != "june" => Err(HttpError::new(
            409,
            "Continue this imported conversation as a new branch.",
        )),
        _ => Ok(file),
    }
}

/// Waits for the computer's turn when the model runs on it, and loads the
/// model for a task that asks it. Returns the turn, and the tokens the model
/// was found to hold.
async fn load(
    chat: &Chat,
    start: &Start,
    provider: &Provider,
    http: &HttpClient,
    root: &Path,
    interrupt: &watch::Receiver<bool>,
) -> Result<(Option<Turn>, Option<u32>), HttpError> {
    let turn_here = match provider.route.is_local() {
        true => chat.load.turn(interrupt.clone()).await,
        false => None,
    };
    // A routine may need no model, and loads none before its first request.
    let asks = start.request.is_some() && chat.preset(&start.route)?.tells_window;
    let window = match asks {
        true => {
            let (model, stop) = (&start.model, interrupt.clone());
            held::window(http, provider, model, root, &chat.load, stop).await
        }
        false => None,
    };
    Ok((turn_here, window))
}

/// Closes what June asked on her own, now that the person does something else.
async fn pass_what_june_asked(chat: &Chat, root: &Path) {
    let asked = root.to_owned();
    let passed = tokio::task::spawn_blocking(move || own::asks::pass(&asked)).await;
    match passed.map_err(io::Error::other).flatten() {
        Ok(true) => chat.catalog.nudge(),
        Ok(false) => {}
        Err(error) => crate::note!("june: what June asked was not closed: {error}"),
    }
}

/// The way to the internet for the programs that the person added, in the
/// task that `said` starts, and the call that waited for their yes to an
/// address, when `said` is that yes.
fn way_out(
    chat: &Chat,
    http: &HttpClient,
    root: &Path,
    id: &str,
    said: &str,
    stop: &watch::Receiver<bool>,
) -> (Option<Call>, Arc<added::Way>) {
    let yes = said.trim() == june_protocol::ASK_THERE;
    let again = yes.then(|| chat.again.take(id)).flatten();
    let (again, asked) = again.map(|again| (again.call, again.words)).unzip();
    let way = added::Way {
        http: http.clone(),
        handle: Handle::current(),
        root: root.to_owned(),
        thread: id.to_owned(),
        words: asked.unwrap_or_else(|| said.to_owned()),
        instead: chat.catalog.instead.clone(),
        stop: stop.clone(),
        read: Mutex::default(),
    };
    (again, Arc::new(way))
}

/// Starts a task and returns how many earlier exchanges it leaves out; none
/// when its slot was claimed before.
pub(super) async fn launch(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    hub: Arc<Hub>,
    root: PathBuf,
    id: String,
    mut start: Start,
    frames: Option<Frames>,
) -> Result<Option<LeftOut>, HttpError> {
    let reservation = chat.reserve_turn(&id)?;
    start.heed(&chat.config_dir).await;
    let (provider, mut limits, http) = chat.task_model(&start.route, &start.model).await?;
    let mut reads = start
        .compile(Some(&root), &provider.route, limits, &chat.catalog)
        .await?;
    fits(chat, &start).await?;
    let file = thread_file(&root, &id, frames.is_some()).await?;
    let slot = start.slot.take();
    let routine = slot.is_some();
    let Some(conversation) = open(&root, &id, slot).await? else {
        return Ok(None);
    };

    // Registered before the model loads, so that the person can stop it.
    let (switch, interrupt) = watch::channel(false);
    let (steers, said) = channel();
    let conversation = conversation.steered(said);
    let steers = Some(steers);
    running.tasks().insert(id.clone(), Reach { switch, steers });
    let starting = Starting(Some((Arc::clone(&running), id.clone())));
    // Registered first, so that June asks nothing new beside the task.
    pass_what_june_asked(chat, &root).await;
    let (turn_here, window) = load(chat, &start, &provider, &http, &root, &interrupt).await?;
    if let Some(window) = window {
        limits = limits.holding(window);
        reads.spec.config.context = limits.context;
    }

    let new = file.is_none().then(|| start.title.clone());
    let skills = std::mem::take(&mut reads.skills);
    let (offered, sources) = (reads.spec.config.tools.clone(), reads.spec.sources.clone());
    let message = start.request.as_deref();
    let refute = message.map(|message| own::refute(&offered, message));
    let asks_again = reads.bare.is_some();
    // Only the person tells June of themselves, and a fact is a thing saved.
    let told = message.filter(|_| !routine && start.hears(&offered));
    let told = told.map(str::to_owned);
    let sum = start.sums_up(&provider.route).then(|| sum::Sum {
        config: reads.spec.config.clone(),
        target: start.target.clone(),
        scope: start.scope(&provider.route, None),
    });
    reads.summary = sum.as_ref().and_then(|_| summaries::read(&root, &id));
    let (task, lines, left_out) = start.task(
        reads,
        provider.protocol,
        conversation.records(),
        file.as_ref().map(|(_, _, thread)| thread),
        &provider.route,
        provider.key_id.as_deref(),
    );
    let said = start.request.clone().unwrap_or_default();
    let (again, way) = way_out(chat, &http, &root, &id, &said, &interrupt);
    let now = Arc::new(own::Moment {
        root: root.clone(),
        config_dir: chat.config_dir.clone(),
        said,
        route: provider.route.clone(),
        model: start.model.clone(),
        context: limits.context,
        reads: lines.clone(),
        offered,
        skills,
        // Taken from what this task may read, so nothing crosses a scope.
        refused: own::refused(task.history()),
        searches: start.searches,
        found: message
            .filter(|message| own::web::goes_on(message))
            .and_then(|_| chat.found.take(&id)),
        again,
        way: Some(way),
    });
    let tools = chat.catalog.router(&sources, &now, &interrupt);
    let mut task = reads::look(task, &now).await;
    if let Some(refute) = refute {
        task = task.refute(refute);
    }
    let turn = frames.zip(file).map(|(frames, file)| {
        turn::Turn::new(
            frames,
            file,
            conversation.records().len(),
            chat.config_dir.clone(),
            start.request.clone().unwrap_or_default(),
            (lines, left_out),
        )
    });
    let ready = Ready {
        place: Place {
            chat: Arc::clone(chat),
            root,
            id,
            http,
            provider,
            model: start.model,
            handle: Handle::current(),
        },
        running,
        hub,
        interrupt,
        conversation,
        task,
        tools,
        variables: start.variables,
        request: start.request,
        turn,
        window,
        asks_again,
        new,
        routine,
        told,
        sum,
        turn_here,
        reservation,
    };
    starting.runs();
    tokio::task::spawn_blocking(move || ready.run());
    Ok(Some(left_out))
}
