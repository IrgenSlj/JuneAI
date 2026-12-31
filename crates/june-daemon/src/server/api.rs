//! What each route under `/api/` does.

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use http::{HeaderMap, Method, StatusCode};
use hyper::body::Incoming;
use june_core::is_thread_id;
use june_runtime::rights;
use percent_encoding::percent_decode_str;
use serde_json::{Value, json};

use super::routes::{self, OnThread, Route};
use super::{App, greet, renew};
use crate::carry::{self, served};
use crate::clock;
use crate::lock::{LockError, VaultLock};
use crate::own::{self, reminders};
use crate::{config, events, news, paths, readiness, receipts, tasks, today, vault, visits, web};

type Answer = Result<web::Resp, web::HttpError>;

fn ok(body: &Value) -> Answer {
    Ok(web::json_response(StatusCode::OK, body))
}

impl App {
    pub(super) async fn handle_api(
        &self,
        method: &Method,
        path: &str,
        query: Option<&str>,
        headers: &HeaderMap,
        body: Incoming,
    ) -> Answer {
        let found = routes::find(method.as_str(), path);
        if let Some((Route::Health, _)) = found {
            return ok(&json!({ "ok": true, "name": "june", "version": self.version }));
        }
        if !web::same_secret(headers.get("x-june-token"), &self.token) {
            return Err(web::HttpError::new(401, "missing or wrong token"));
        }
        let Some((route, parts)) = found else {
            return Err(web::HttpError::new(404, "not found"));
        };
        let part = |at: usize| parts.get(at).map_or("", String::as_str);
        match route {
            Route::Health | Route::Vault => ok(&self.vault_info()),
            Route::OpenVault => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                ok(&self.open_vault(request).await?)
            }
            Route::CloseFolders => {
                self.close_folders().map_err(web::HttpError::internal)?;
                ok(&self.vault_info())
            }
            Route::Settings => self.settings().await,
            Route::PutSettings => self.put_settings(body).await,
            Route::Receipts => self.list_receipts(query).await,
            Route::VerifyReceipts => {
                let result = receipts::verify(&self.root()?).await;
                ok(&json!(result.map_err(web::HttpError::internal)?))
            }
            Route::Label => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let root = self.vault.get();
                ok(&tasks::preview(&self.chat, root.as_deref(), None, &request).await?)
            }
            Route::Readiness => {
                let asked = web::read_json(body, web::MAX_BODY).await?;
                let root = self.vault.get();
                let needs = readiness::needs(&self.chat, &self.config_dir, root, &asked).await?;
                ok(&json!(needs))
            }
            Route::Providers => ok(&Value::Array(self.chat.provider_infos(None).await)),
            Route::Provider => {
                let infos = self.chat.provider_infos(Some(part(0))).await;
                let info = infos.first();
                ok(info.ok_or_else(|| web::HttpError::new(404, "no such route"))?)
            }
            Route::Models => ok(&self.chat.models(part(0)).await?),
            Route::OpenProvider => {
                self.chat.open(part(0)).await?;
                ok(&json!({}))
            }
            Route::Fetched => ok(&self.chat.fetching.tell()),
            Route::Fetch => {
                let asked = web::read_json(body, web::MAX_BODY).await?;
                let model = asked["model"].as_str().unwrap_or_default();
                self.chat.fetch(part(0), model).await?;
                ok(&self.chat.fetching.tell())
            }
            Route::StopFetch => {
                self.chat.fetching.stop();
                ok(&self.chat.fetching.tell())
            }
            Route::Threads => self.list_threads(query).await,
            Route::NewThread => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let thread = self.chat.create_thread(&request).await?;
                Ok(web::json_response(StatusCode::CREATED, &thread))
            }
            Route::Today => {
                let root = self.root()?;
                let mut agents = self.visits.signs();
                let running = self.running.ids().into_iter();
                agents.extend(running.map(|id| json!({ "running": id })));
                let now = clock::now_ms();
                agents.extend(today::routines(&self.chat.catalog, now));
                let read = today::read(&root, now, agents).await;
                let mut day = read.map_err(web::HttpError::internal)?;
                if config::calendar(&self.config_dir).await {
                    today::add(&mut day, self.calendar.look(), now);
                } else {
                    self.calendar.forget();
                }
                ok(&day)
            }
            Route::News => {
                let knows = config::knows(&self.config_dir).await;
                let news = news::list(&self.root()?, knows).await;
                let mut news = news.map_err(web::HttpError::internal)?;
                news.extend(self.visits.signs());
                ok(&Value::from(news))
            }
            Route::NewsEvents => {
                self.root()?;
                let (vault, changed) = (Arc::clone(&self.vault), self.news.subscribe());
                let visits = Arc::clone(&self.visits);
                let told = news::stream(vault, self.config_dir.clone(), visits, changed);
                Ok(web::sse_response(told))
            }
            Route::ReminderDone => self.reminder_done(body).await,
            Route::Fact => self.fact(body).await,
            Route::Asked => self.asked().await,
            Route::Undo => self.undo(body).await,
            Route::Tools => self.added().await,
            Route::LookAtTools => self.look_at_tools(body).await,
            Route::AddTools => self.add_tools(body).await,
            Route::RemoveTools => self.remove_tools(body).await,
            Route::VisitTools => {
                visits::may_enter(&self.config_dir).await?;
                ok(&tasks::visitor_tools(&self.chat, self.vault.get().as_deref()).await?)
            }
            Route::Carry
            | Route::CarryFile
            | Route::LockedFile
            | Route::LookIntoFile
            | Route::OpenFile
            | Route::UndoFile
            | Route::SwitchSkill => self.carry(route, query, body).await,
            Route::Erase => {
                let id = thread_id(part(0))?;
                let request = web::read_json(body, web::MAX_BODY).await?;
                self.erase(id, &request).await
            }
            Route::Thread(act) => {
                let id = thread_id(part(0))?;
                let _admitted = self.erasing.read().await;
                if let Some(root) = self.vault.get() {
                    refuse_fenced(&root, id).await?;
                }
                self.on_thread(act, id, part(1), headers, body).await
            }
        }
    }

    /// `call` is the waiting call that is decided, and empty for the rest.
    async fn on_thread(
        &self,
        act: OnThread,
        id: &str,
        call: &str,
        headers: &HeaderMap,
        body: Incoming,
    ) -> Answer {
        match act {
            OnThread::Detail => self.thread_detail(id).await,
            OnThread::ErasurePreview => {
                let conversations = crate::erasure::preview(self.root()?, id.to_owned()).await?;
                ok(&json!({ "conversations": conversations }))
            }
            OnThread::Events => {
                let path = vault::journal_path(&self.root()?, id);
                let last = headers.get("last-event-id");
                let hub = Arc::clone(&self.live);
                Ok(web::sse_response(
                    events::stream(path, id, last, hub).await?,
                ))
            }
            OnThread::StartTask => {
                let root = self.root()?;
                let request = web::read_json(body, web::MAX_BODY).await?;
                let running = Arc::clone(&self.running);
                let hub = Arc::clone(&self.live);
                let left_out =
                    tasks::start(&self.chat, running, hub, root, id.to_owned(), &request).await?;
                let started = json!({
                    "thread": id,
                    "withheld": left_out.withheld,
                    "shortened": left_out.shortened,
                    "summed": left_out.summed,
                });
                Ok(web::json_response(StatusCode::ACCEPTED, &started))
            }
            OnThread::Seen => {
                let seen = news::seen(&self.root()?, id).await;
                seen.map_err(web::HttpError::internal)?;
                self.news.send_replace(());
                ok(&json!({ "thread": id }))
            }
            OnThread::Run => {
                let running = Arc::clone(&self.running);
                let hub = Arc::clone(&self.live);
                tasks::run_skipped(&self.chat, running, hub, self.root()?, id).await?;
                self.news.send_replace(());
                let started = json!({ "thread": id });
                Ok(web::json_response(StatusCode::ACCEPTED, &started))
            }
            OnThread::Interrupt => {
                self.running.interrupt(id)?;
                let asked = json!({ "thread": id });
                Ok(web::json_response(StatusCode::ACCEPTED, &asked))
            }
            OnThread::Steer => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let text = request["text"].as_str().unwrap_or_default();
                let read = self.running.steer(id, text).await?;
                ok(&json!({ "thread": id, "read": read }))
            }
            OnThread::Turn => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let root = self.root()?;
                let running = Arc::clone(&self.running);
                let hub = Arc::clone(&self.live);
                let id = id.to_owned();
                let stream = tasks::send_turn(&self.chat, running, hub, root, id, &request).await?;
                Ok(web::sse_response(stream))
            }
            OnThread::Label => {
                let root = self.root()?;
                let Some((_, _, thread)) = vault::find_thread_file(&root, id).await else {
                    return Err(web::HttpError::new(404, "no such thread"));
                };
                let request = web::read_json(body, web::MAX_BODY).await?;
                ok(&tasks::preview(&self.chat, Some(&root), Some(&thread), &request).await?)
            }
            OnThread::Branch => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let thread = self.chat.branch_thread(id, &request).await?;
                Ok(web::json_response(StatusCode::CREATED, &thread))
            }
            OnThread::Decide => {
                let root = self.root()?;
                let request = web::read_json(body, web::MAX_BODY).await?;
                let running = Arc::clone(&self.running);
                let id = id.to_owned();
                ok(&tasks::decide(&self.chat, running, root, id, call, &request).await?)
            }
            OnThread::Visit => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                visits::may_enter(&self.config_dir).await?;
                let who = request["who"].as_str().unwrap_or_default();
                let root = self.root()?;
                let visit = self.visits.enter(&root, id, who, &self.news).await?;
                let stream = visits::stream(visit, self.config_dir.clone());
                Ok(web::sse_response(stream))
            }
            OnThread::VisitCall => {
                let request = web::read_json(body, web::MAX_BODY).await?;
                self.visit_call(id, &request).await
            }
        }
    }

    /// One call of the visiting program in conversation `id`.
    async fn visit_call(&self, id: &str, request: &Value) -> Answer {
        visits::may_enter(&self.config_dir).await?;
        let (root, who) = (self.root()?, self.visits.who(id)?);
        let Some(name) = request["name"].as_str() else {
            return Err(web::HttpError::new(400, "`name` must name a tool"));
        };
        let result = if name == visits::UNDO {
            let undo = self.visits.take_undo(id);
            let undone = tokio::task::spawn_blocking(move || visits::undo(&root, undo)).await;
            undone.map_err(web::HttpError::internal)?
        } else {
            match tasks::visitor_call(name, &request["arguments"], who) {
                Err(wrong) => wrong,
                Ok(call) => {
                    let running = Arc::clone(&self.running);
                    let id = id.to_owned();
                    tasks::visit(&self.chat, running, root, id, call).await?
                }
            }
        };
        self.visits.may_undo(id, result.details.as_ref());
        self.chat.catalog.nudge();
        self.news.send_replace(());
        ok(&json!({ "text": result.content, "isError": result.is_error }))
    }

    async fn reminder_done(&self, body: Incoming) -> Answer {
        let root = self.root()?;
        let request = web::read_json(body, web::MAX_BODY).await?;
        let Some(key) = request["reminder"].as_str().map(str::to_owned) else {
            return Err(web::HttpError::new(400, "`reminder` must name one"));
        };
        let tick = move || reminders::tick(&root, &key);
        let ticked = tokio::task::spawn_blocking(tick).await;
        let ticked = ticked.map_err(web::HttpError::internal)?;
        let ticked = ticked.map_err(web::HttpError::internal)?;
        self.news.send_replace(());
        ok(&json!({ "done": ticked }))
    }

    /// The person's word on a fact that June has shown them.
    async fn fact(&self, body: Incoming) -> Answer {
        let root = self.root()?;
        let request = web::read_json(body, web::MAX_BODY).await?;
        let id = thread_id(request["heard"].as_str().unwrap_or_default())?.to_owned();
        let (Some(line), Some(keep)) = (request["line"].as_str(), request["keep"].as_bool()) else {
            return Err(web::HttpError::new(
                400,
                "`line` and `keep` must say which and what",
            ));
        };
        let word = match (keep, &request["fact"]) {
            (false, _) => own::me::Word::Forget,
            (true, Value::Null) => own::me::Word::Keep,
            (true, text) => {
                let fixed = own::me::fixed(text.as_str().unwrap_or_default());
                own::me::Word::Fix(fixed.map_err(|why| web::HttpError::new(400, why))?)
            }
        };
        let line = line.to_owned();
        // An erasure of the conversation waits until this is done.
        let _admitted = self.erasing.read().await;
        let decide = move || own::me::decide(&root, &id, &line, &word);
        let done = tokio::task::spawn_blocking(decide).await;
        let done = done.map_err(web::HttpError::internal)?;
        let done = done.map_err(web::HttpError::internal)?;
        self.news.send_replace(());
        ok(&json!({ "done": done }))
    }

    /// The person answers what June asks, or goes on without.
    async fn asked(&self) -> Answer {
        let root = self.root()?;
        let done = tokio::task::spawn_blocking(move || own::asks::pass(&root)).await;
        let done = done.map_err(web::HttpError::internal)?;
        let done = done.map_err(web::HttpError::internal)?;
        self.news.send_replace(());
        ok(&json!({ "done": done }))
    }

    async fn undo(&self, body: Incoming) -> Answer {
        let root = self.root()?;
        let undo = web::read_json(body, web::MAX_BODY).await?;
        let config_dir = self.config_dir.clone();
        let undo = move || {
            let setting = own::answers::take_back(&config_dir, &undo);
            setting.unwrap_or_else(|| own::take_back(&root, &undo))
        };
        let undone = tokio::task::spawn_blocking(undo).await;
        let undone = undone.map_err(web::HttpError::internal)?;
        let undone = undone.map_err(|error| match error.kind() {
            io::ErrorKind::InvalidInput => web::HttpError::new(400, error.to_string()),
            _ => web::HttpError::internal(error),
        })?;
        // It may have been a reminder.
        self.news.send_replace(());
        ok(&json!({ "undone": undone }))
    }

    /// The `.june` file and the skills it brings. A refusal is a sentence for
    /// the person.
    async fn carry(&self, route: Route, query: Option<&str>, body: Incoming) -> Answer {
        let (root, config_dir) = (self.root()?, &self.config_dir);
        let refused = |why: String| web::HttpError::new(409, why);
        let params = parse_query(query.unwrap_or(""));
        let param = |name: &str| params.get(name).map_or("", String::as_str);
        let wrong = |why: String| web::HttpError::new(400, why);
        // The pass phrase of a file comes before it, in a line of its own.
        let most = carry::LARGEST_LOCKED as usize + 4_096;
        let with_phrase = param("phrase") == "first";
        let busy = |ids: &[String]| self.chat.any_reserved(ids.iter());
        let done = match route {
            Route::Carry => served::mine(root, config_dir).await,
            Route::CarryFile => {
                let parts = served::parts(param("parts"), false).map_err(wrong)?;
                let made = served::file(root, config_dir, self.home.clone(), parts, None).await;
                return Ok(web::bytes_response(made.map_err(refused)?));
            }
            Route::LockedFile => {
                let asked = web::read_json(body, web::MAX_BODY).await?;
                let (Some(names), Some(phrase)) =
                    (asked["parts"].as_str(), asked["phrase"].as_str())
                else {
                    return Err(wrong("`parts` and `phrase` are required".to_owned()));
                };
                let parts = served::parts(names, true).map_err(wrong)?;
                let (home, phrase) = (self.home.clone(), Some(phrase.to_owned()));
                let made = served::file(root, config_dir, home, parts, phrase).await;
                return Ok(web::bytes_response(made.map_err(refused)?));
            }
            Route::LookIntoFile => {
                let body = web::read_body(body, most).await?;
                let given = served::given(body, with_phrase).await.map_err(refused)?;
                served::look(root, config_dir, given).await
            }
            Route::OpenFile => {
                let parts = served::parts(param("parts"), with_phrase).map_err(wrong)?;
                let body = web::read_body(body, most).await?;
                let given = served::given(body, with_phrase).await.map_err(refused)?;
                let given = given.ok_or_else(|| wrong("the pass phrase is missing".to_owned()))?;
                let wanted = served::Wanted {
                    seen: param("seen"),
                    parts: &parts,
                    use_settings: param("settings") == "file",
                    compact: param("compact") == "yes",
                };
                let _alone = self.erasing.write().await;
                let opened = served::open_seen(root, config_dir, given, wanted, busy).await;
                self.news.send_replace(());
                opened
            }
            Route::UndoFile => {
                let undo = web::read_json(body, most).await?;
                let _alone = self.erasing.write().await;
                let undone = served::take_back(root, config_dir, &undo, busy).await;
                self.news.send_replace(());
                undone
            }
            _ => {
                let asked = web::read_json(body, web::MAX_BODY).await?;
                let (Some(name), Some(on)) = (asked["name"].as_str(), asked["on"].as_bool()) else {
                    return Err(web::HttpError::new(400, "`name` and `on` are required"));
                };
                let switched = served::switch(root, name.to_owned(), on).await;
                switched.map(|()| json!({}))
            }
        };
        ok(&done.map_err(refused)?)
    }

    async fn put_settings(&self, body: Incoming) -> Result<web::Resp, web::HttpError> {
        let request = web::read_json(body, web::MAX_BODY).await?;
        let mut changes = Vec::new();
        for (name, takes) in config::NAMED {
            let Some(set) = request.get(name) else {
                continue;
            };
            if !takes.iter().any(|one| set == one) {
                let (last, first) = takes.split_last().unwrap_or((&"", &[]));
                let why = format!("{name} must be {} or {last}", first.join(", "));
                return Err(web::HttpError::new(400, why));
            }
            changes.push((name, set));
        }
        for switch in config::SWITCHES {
            let Some(set) = request.get(switch) else {
                continue;
            };
            if !set.is_boolean() {
                let why = format!("{switch} must be true or false");
                return Err(web::HttpError::new(400, why));
            }
            changes.push((switch, set));
        }
        config::update_config(&self.config_dir, |config| {
            for (name, set) in changes {
                config.insert(name.to_owned(), set.clone());
            }
        })
        .await
        .map_err(web::HttpError::internal)?;
        // June may ask something, or no longer, and visitors may have to go.
        self.news.send_replace(());
        self.settings().await
    }

    /// The settings, and the `offset` of the wall clock from UTC in minutes,
    /// by which the window keeps the hours of its colours.
    async fn settings(&self) -> Result<web::Resp, web::HttpError> {
        let mut settings = config::settings(&self.config_dir).await;
        let now = clock::now_ms();
        if let Some(local) = clock::local_at(now) {
            settings["offset"] = ((local - now) / 60_000).into();
        }
        Ok(web::json_response(StatusCode::OK, &settings))
    }

    async fn list_receipts(&self, query: Option<&str>) -> Result<web::Resp, web::HttpError> {
        let root = self.root()?;
        let params = parse_query(query.unwrap_or(""));
        let after = match params.get("after").map(String::as_str).unwrap_or("0") {
            "" => 0,
            raw => {
                let value = raw
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| web::HttpError::new(400, "after must be a whole number"))?;
                if !value.is_finite() || value.fract() != 0.0 || value < 0.0 {
                    return Err(web::HttpError::new(400, "after must be a whole number"));
                }
                value.min(u64::MAX as f64) as u64
            }
        };
        let listed = match params.get("thread") {
            Some(id) if is_thread_id(id) => receipts::list_of(&root, id, after, 500).await,
            Some(_) => return Err(web::HttpError::new(400, "thread must be a thread id")),
            None => receipts::list(&root, after, 500).await,
        };
        let receipts = listed.map_err(web::HttpError::internal)?;
        Ok(web::json_response(StatusCode::OK, &Value::Array(receipts)))
    }

    /// Erases the conversations a preview listed, if they are still all of
    /// its scope and none is in use.
    async fn erase(&self, id: &str, request: &Value) -> Result<web::Resp, web::HttpError> {
        let confirmed = request
            .get("conversations")
            .and_then(Value::as_array)
            .and_then(|ids| {
                ids.iter()
                    .map(|id| id.as_str().filter(|id| is_thread_id(id)).map(str::to_owned))
                    .collect::<Option<BTreeSet<_>>>()
            })
            .ok_or_else(|| {
                web::HttpError::new(400, "conversations must list the ids the preview gave")
            })?;
        let _alone = self.erasing.write().await;
        let root = self.root()?;
        refuse_fenced(&root, id).await?;
        if self.chat.any_reserved(confirmed.iter()) {
            return Err(web::HttpError::new(
                409,
                "a reply or task is still running in a conversation to erase; stop it first",
            ));
        }
        let scope = crate::erasure::preview(root.clone(), id.to_owned()).await?;
        if scope != confirmed {
            return Err(web::HttpError::new(
                409,
                "the conversations to erase have changed; preview again",
            ));
        }
        crate::fence::Fence::add(&root, id, &scope)
            .await
            .map_err(web::HttpError::internal)?;
        self.live.close(&scope);
        let complete = crate::erasure::erase(&root, id, &scope).await;
        self.news.send_replace(());
        let erased = json!({ "conversations": scope, "complete": complete });
        Ok(web::json_response(StatusCode::OK, &erased))
    }

    /// The open vault, which every vault route needs.
    fn root(&self) -> Result<PathBuf, web::HttpError> {
        self.vault
            .get()
            .ok_or_else(|| web::HttpError::new(409, "open a vault first"))
    }

    fn vault_info(&self) -> Value {
        let path = self
            .vault
            .get()
            .map(|path| path.to_string_lossy().into_owned());
        json!({
            "path": path,
            "defaultPath": self.home.join("June").to_string_lossy(),
        })
    }

    /// Lets no other account on this computer into the vault and June's own
    /// folder. Nothing but the person's press comes here.
    fn close_folders(&self) -> io::Result<()> {
        for folder in readiness::open_folders(&self.config_dir, self.vault.get().as_deref()) {
            rights::close(&folder)?;
        }
        Ok(())
    }

    async fn open_vault(&self, request: Value) -> Result<Value, web::HttpError> {
        let raw = request
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if raw.is_empty() {
            return Err(web::HttpError::new(400, "path is required"));
        }
        let expanded = paths::expand_home(&self.home, raw);
        if !expanded.is_absolute() {
            return Err(web::HttpError::new(
                400,
                "path must be absolute or start with ~/",
            ));
        }
        let target = paths::normalize(&expanded);
        let unfit = |error: std::io::Error| {
            let why = format!(
                "June cannot use {} as its folder: {error}",
                target.display()
            );
            web::HttpError::new(400, why)
        };
        match tokio::fs::metadata(&target).await {
            Ok(metadata) if !metadata.is_dir() => {
                return Err(web::HttpError::new(
                    400,
                    format!("not a folder: {}", target.display()),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                rights::make_folder(&target).map_err(unfit)?;
            }
            Err(error) => return Err(unfit(error)),
        }
        // Lock before remembering, so the config only names a vault this
        // daemon holds; the vault it served before is freed on the switch.
        let lock = if self.vault.get().as_ref() == Some(&target) {
            None
        } else {
            Some(VaultLock::acquire(&target).map_err(|error| match error {
                LockError::Busy(_) => web::HttpError::new(409, error.to_string()),
                LockError::Io(error) => unfit(error),
            })?)
        };
        config::update_vault(&self.config_dir, &target)
            .await
            .map_err(web::HttpError::internal)?;
        if let Some(lock) = lock {
            // Not when reopening the vault already served: its writes are in flight.
            crate::erasure::recover(&target).await;
            renew(&target).await;
            greet(&target).await;
            self.vault.set(target, lock);
            self.news.send_replace(());
            // Its reminders may have come due.
            self.chat.catalog.nudge();
        }
        Ok(self.vault_info())
    }

    async fn list_threads(&self, query: Option<&str>) -> Result<web::Resp, web::HttpError> {
        let params = parse_query(query.unwrap_or(""));
        let limit = params
            .get("limit")
            .map(|value| value.trim())
            .unwrap_or("200")
            .parse::<i64>()
            .ok()
            .filter(|value| *value >= 1)
            .ok_or_else(|| web::HttpError::new(400, "limit must be a whole number"))?
            .min(1000) as usize;
        let q = params.get("q").map(|value| value.trim()).unwrap_or("");
        if !q.is_empty() {
            return Err(web::HttpError::new(
                501,
                "search is not available in the Rust daemon yet",
            ));
        }
        let root = self.root()?;
        let threads = vault::read_threads(&root)
            .await
            .map_err(web::HttpError::internal)?;
        let summaries = vault::list(
            &threads,
            limit,
            params.get("before").map(String::as_str),
            params.get("beforeId").map(String::as_str),
            params.get("lane").map(String::as_str),
        );
        let values: Vec<Value> = summaries.iter().map(vault::summary_json).collect();
        Ok(web::json_response(StatusCode::OK, &Value::Array(values)))
    }

    async fn thread_detail(&self, id: &str) -> Result<web::Resp, web::HttpError> {
        let root = self.root()?;
        match vault::find_thread(&root, id).await {
            Some(thread) => Ok(web::json_response(
                StatusCode::OK,
                &vault::detail_json(&thread),
            )),
            None => Err(web::HttpError::new(404, "no such thread")),
        }
    }
}

fn thread_id(id: &str) -> Result<&str, web::HttpError> {
    if is_thread_id(id) {
        Ok(id)
    } else {
        Err(web::HttpError::new(404, "no such thread"))
    }
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut params = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = match pair.split_once('=') {
            Some((key, value)) => (key, value),
            None => (pair, ""),
        };
        let key = decode_component(key);
        if params.contains_key(&key) {
            continue;
        }
        params.insert(key, decode_component(value));
    }
    params
}

fn decode_component(raw: &str) -> String {
    let spaced = raw.replace('+', " ");
    percent_decode_str(&spaced).decode_utf8_lossy().into_owned()
}

/// A conversation fenced for erasure is gone to every thread request.
async fn refuse_fenced(root: &Path, id: &str) -> Result<(), web::HttpError> {
    let fence = crate::fence::Fence::read(root)
        .await
        .map_err(web::HttpError::internal)?;
    if fence.contains(id) {
        return Err(web::HttpError::new(
            410,
            "conversation has been fenced for erasure",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_query;

    #[test]
    fn query_decoding_prefers_the_first_key() {
        let params = parse_query("q=caf%C3%A9+au+lait&q=second&empty");
        assert_eq!(params.get("q").map(String::as_str), Some("café au lait"));
        assert_eq!(params.get("empty").map(String::as_str), Some(""));
    }

    #[test]
    fn provider_presets_are_available() {
        assert!(
            crate::providers::presets(None)
                .iter()
                .any(|preset| preset.route.id == "ollama")
        );
    }
}
