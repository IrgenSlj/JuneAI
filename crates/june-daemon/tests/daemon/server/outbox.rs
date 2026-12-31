//! The person's decision on a change that waits, for a conversation's task
//! and for a routine's: after a restart, and after a crash on either side
//! of the host's write. A fake host keeps its note in a file, so it
//! outlives the daemon as a real one would.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use june_agent::{Call, ToolResult};
use june_core::{IdKind, format_id};
use june_daemon::catalog::When;
use june_daemon::console::{self, Console};
use june_harness::schedule::{Cron, LocalClock};
use june_harness::task::{Approval, Commit, Open, Outcome, Record};
use june_runtime::{Answer, Found, Writer};
use serde_json::json;
use tokio::sync::mpsc;

use crate::faults;

use super::brief;
use super::catalog::{catalog, receipts};
use super::console::lines;
use super::routines::{FIRST_MS, Home, Wall, calling, routine};
use super::*;

const TOOL: &str = "notes.search";

/// A host that owns one note.
#[derive(Clone)]
struct Note {
    file: PathBuf,
    /// Whether it keeps the requests it answered.
    remembers: bool,
    /// Where the process dies during a commit.
    dies: Option<&'static str>,
}

impl Note {
    fn at(root: &Path) -> Self {
        let note = Self {
            file: root.join("note.json"),
            remembers: true,
            dies: None,
        };
        if !note.file.exists() {
            note.write(1, &[]);
        }
        note
    }

    fn write(&self, revision: u64, applied: &[String]) {
        let text = json!({"revision": revision, "applied": applied}).to_string();
        std::fs::write(&self.file, text).unwrap();
    }

    /// The note's revision and every request applied to it.
    fn read(&self) -> (u64, Vec<String>) {
        let text = std::fs::read_to_string(&self.file).unwrap();
        let note: Value = serde_json::from_str(&text).unwrap();
        let applied = serde_json::from_value(note["applied"].clone()).unwrap();
        (note["revision"].as_u64().unwrap(), applied)
    }

    fn die(&self, point: &'static str) {
        if self.dies == Some(point) {
            faults::reach(self.file.parent().unwrap(), point);
        }
    }
}

impl Writer for Note {
    fn commit(&self, request: &str, approval: &Approval) -> Commit {
        self.die("asked");
        let (revision, mut applied) = self.read();
        if approval.revision != revision {
            return Commit::Stale { revision };
        }
        applied.push(request.to_owned());
        self.write(revision + 1, &applied);
        self.die("applied");
        Commit::Done {
            revision: revision + 1,
        }
    }

    fn find(&self, request: &str) -> Found {
        let (revision, applied) = self.read();
        match applied.iter().any(|known| known == request) {
            _ if !self.remembers => Found::Unknown,
            true => Found::Answered(Commit::Done { revision }),
            false => Found::Never,
        }
    }
}

/// Who started the task whose change waits.
#[derive(Clone, Copy, Debug)]
enum From {
    Chat,
    Routine,
}

const BOTH: [From; 2] = [From::Chat, From::Routine];

/// The catalog whose one tool previews a change to `note`, and the weekly
/// review as a routine.
fn host(note: &Note) -> Arc<Catalog> {
    let mut catalog = catalog(
        Arc::new(Mutex::new(brief::events())),
        Arc::new(AtomicUsize::new(0)),
    );
    let read = note.clone();
    let preview = move |_: &BTreeSet<String>| {
        let note = read.clone();
        move |_: &Call| Answer::Proposed {
            result: ToolResult::ok("Move the review to Friday."),
            proposal: "plan@1".into(),
            target: "note:week".into(),
            revision: note.read().0,
        }
    };
    catalog.tool(brief::tool(TOOL, json!({})), preview).unwrap();
    catalog.writer(TOOL, note.clone()).unwrap();
    let duplicate = catalog.writer(TOOL, note.clone());
    assert_eq!(duplicate.unwrap_err().0, TOOL);
    let plan = routine("plan", "week-review", When::Cron(cron()));
    catalog.routine(plan).unwrap();
    Arc::new(catalog)
}

fn cron() -> Cron {
    Cron::parse("30 7 * * *", 60_000, 0, None).unwrap()
}

/// The conversation the task runs in.
fn conversation(from: From) -> String {
    let clock = LocalClock {
        utc_ms: FIRST_MS,
        local_ms: FIRST_MS,
        repeated: false,
    };
    match from {
        From::Chat => format_id(IdKind::Thread, 1_765_000_000_000, 7),
        From::Routine => {
            let slot = cron().due("plan", clock).unwrap();
            slot.conversation().to_owned()
        }
    }
}

/// A daemon on `home` whose task, begun by `from`, waits on its preview.
async fn parked(home: &Home, note: &Note, from: From) -> RunningServer {
    home.week_review();
    let (url, _upstream) = calling(TOOL).await;
    let mut wall = Wall::at(match from {
        From::Chat => FIRST_MS - 3_600_000,
        From::Routine => FIRST_MS,
    });
    let server = home.start(&url, host(note), &wall).await;
    wall.slept().await;
    let id = conversation(from);
    if let From::Chat = from {
        let started = ask(server.port, &id, "Plan my week.").await;
        assert_eq!(started.status, 202, "{}", started.body);
    }
    wait_until("the task never parked", Duration::from_secs(5), || async {
        let records = home.journal(&id)?;
        matches!(records.last(), Some(Record::Parked(_))).then_some(())
    })
    .await;
    server
}

/// Starts the weekly review in conversation `id` with `request`.
async fn ask(port: u16, id: &str, request: &str) -> HttpResponse {
    let body = json!({
        "route": "ollama",
        "model": "m",
        "target": "week-review",
        "request": request,
        "variables": {"home_city": "Lisbon", "today": "2026-12-14"},
    });
    post(port, &format!("/api/threads/{id}/tasks"), &body.to_string()).await
}

/// A daemon that finds `home` as another left it. Its upstream takes no
/// request.
async fn restarted(home: &Home, note: &Note) -> (RunningServer, Arc<Catalog>) {
    let catalog = host(note);
    let mut wall = Wall::at(FIRST_MS + 3_600_000);
    let server = home
        .start("http://127.0.0.1:9/v1", Arc::clone(&catalog), &wall)
        .await;
    wall.slept().await;
    (server, catalog)
}

/// The outbox id of the change that waits in `id`.
pub(super) fn waiting(home: &Home, id: &str) -> usize {
    let records = home.journal(id).unwrap();
    let parked = records
        .iter()
        .rposition(|record| matches!(record, Record::Parked(_)));
    parked.unwrap() + 1
}

pub(super) async fn decide(port: u16, id: &str, outbox: usize, approved: bool) -> HttpResponse {
    let path = format!("/api/threads/{id}/outbox/{outbox}");
    let body = json!({ "approved": approved }).to_string();
    // The daemon may still be letting go of the task that parked, or of the
    // decision before this one.
    let busy = ["still arriving", "a task is running"];
    wait_until(
        "the conversation stayed busy",
        Duration::from_secs(5),
        || async {
            let answer = post(port, &path, &body).await;
            (!busy.iter().any(|busy| answer.body.contains(busy))).then_some(answer)
        },
    )
    .await
}

async fn outcome(port: u16, id: &str, outbox: usize, approved: bool) -> String {
    let answer = decide(port, id, outbox, approved).await;
    assert_eq!(answer.status, 200, "{}", answer.body);
    json(&answer)["outcome"].as_str().unwrap().to_owned()
}

/// The records after the preview.
fn after(home: &Home, id: &str) -> Vec<Record> {
    let records = home.journal(id).unwrap();
    let from = waiting(home, id);
    records[from..]
        .iter()
        .filter(|record| !matches!(record, Record::Checked { passed: true, .. }))
        .cloned()
        .collect()
}

fn preview() -> Approval {
    Approval {
        call_id: "c1".into(),
        proposal: "plan@1".into(),
        target: "note:week".into(),
        revision: 1,
    }
}

fn reopened(outbox: usize) -> Record {
    Record::Reopened {
        preview: outbox as u64,
    }
}

fn ended(open: Open) -> Record {
    Record::End(Outcome::Open(open))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_approved_after_a_restart_is_applied_once_and_sends_nothing() {
    for from in BOTH {
        let home = Home::new("outbox");
        let note = Note::at(&home.vault);
        parked(&home, &note, from).await.close().await;
        let id = conversation(from);
        assert!(note.read().1.is_empty(), "{from:?}");

        let (server, _) = restarted(&home, &note).await;
        let port = server.port;
        let outbox = waiting(&home, &id);
        let unseen = decide(port, &id, outbox + 1, true).await;
        assert_eq!(unseen.status, 410, "another change: {}", unseen.body);
        assert_eq!(outcome(port, &id, outbox, true).await, "complete");
        assert_eq!(note.read(), (2, vec![format!("{id}:{outbox}")]));
        assert_eq!(
            after(&home, &id),
            [
                ended(Open::Awaiting(preview())),
                reopened(outbox),
                Record::Decided { approved: true },
                Record::Committed(Commit::Done { revision: 2 }),
                Record::End(Outcome::Complete),
            ],
            "{from:?}"
        );

        let again = decide(port, &id, outbox, true).await;
        assert_eq!(again.status, 410, "{}", again.body);
        assert_eq!(note.read().1.len(), 1);
        assert_eq!(receipts(port).await, 1, "only the task asked a model");
        server.close().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_day_names_the_conversation_whose_change_waits_until_it_is_decided() {
    let home = Home::new("outbox");
    let note = Note::at(&home.vault);
    let server = parked(&home, &note, From::Routine).await;
    let id = conversation(From::Routine);
    let today = || async { json(&get(server.port, "/api/today").await) };
    // The task lets go of the conversation a moment after it parked.
    let day = wait_until("no change waits", Duration::from_secs(5), || async {
        let day = today().await;
        (day["waiting"] != json!([])).then_some(day)
    })
    .await;
    assert_eq!(day["waiting"][0]["thread"], json!(id));
    assert_eq!(day["waiting"][0]["count"], 1);
    assert_eq!(day["waiting"].as_array().unwrap().len(), 1);
    // On Windows June does not know the hour yet, and tells of no routine.
    if june_daemon::clock::local_ms().is_some() {
        let agents = day["agents"].as_array().unwrap();
        let routine = agents.iter().find(|agent| agent["routine"].is_string());
        assert!(routine.unwrap()["time"].is_string(), "{agents:?}");
    }

    decide(server.port, &id, waiting(&home, &id), false).await;
    assert_eq!(today().await["waiting"], json!([]));
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_waits_while_the_person_asks_about_it() {
    let home = Home::new("outbox");
    let note = Note::at(&home.vault);
    parked(&home, &note, From::Chat).await.close().await;
    let id = conversation(From::Chat);
    let outbox = waiting(&home, &id);

    let answer = ScriptedTurn {
        chunks: vec!["It moves the review to Friday.".into()],
        complete: true,
    };
    let (url, _upstream) = fake_provider_scripted(vec![answer]).await;
    let mut wall = Wall::at(FIRST_MS + 3_600_000);
    let server = home.start(&url, host(&note), &wall).await;
    wall.slept().await;
    let asked = ask(server.port, &id, "What does this change?").await;
    assert_eq!(asked.status, 202, "{}", asked.body);
    let settled = Some(Record::End(Outcome::Complete));
    wait_until("no answer came", Duration::from_secs(5), || async {
        (home.journal(&id)?.last() == settled.as_ref()).then_some(())
    })
    .await;
    assert_eq!(waiting(&home, &id), outbox, "the answer made no change");

    assert_eq!(outcome(server.port, &id, outbox, true).await, "complete");
    assert_eq!(note.read(), (2, vec![format!("{id}:{outbox}")]));
    assert_eq!(decide(server.port, &id, outbox, true).await.status, 410);
    assert_eq!(receipts(server.port).await, 2, "one per question");
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_terminal_chat_goes_on_while_a_change_waits_and_decides_it() {
    let home = Home::new("outbox");
    let note = Note::at(&home.vault);
    let node = home.vault.join("skills/chat");
    std::fs::create_dir_all(&node).unwrap();
    let text = r#"{"schema": 1, "kind": "task", "parents": ["core"], "tools": {"allow": ["notes.search"]}}"#;
    std::fs::write(node.join("node.json"), text).unwrap();
    let skill = "---\nname: chat\ndescription: A conversation.\n---\nTalk.\n";
    std::fs::write(node.join("SKILL.md"), skill).unwrap();

    let id = conversation(From::Chat);
    let talk = async |url: &str, said: &[&str]| {
        let mut wall = Wall::at(FIRST_MS + 3_600_000);
        let server = home.start(url, host(&note), &wall).await;
        wall.slept().await;
        let chat = Console {
            http: HttpClient::new(),
            port: server.port,
            token: TOKEN.to_owned(),
            thread: id.clone(),
            route: "ollama".to_owned(),
            model: "m".to_owned(),
            disable_thinking: None,
            after: console::last_seq(&home.vault, &id).await.unwrap_or(None),
        };
        let (send, mut said) = lines(said).await;
        drop(send);
        let (_stop, mut stops) = mpsc::channel(1);
        let mut out = Vec::new();
        let talk = chat.talk(&mut said, &mut stops, &mut out);
        let ended = tokio::time::timeout(Duration::from_secs(5), talk).await;
        ended.expect("the chat never came back").unwrap();
        server.close().await;
        String::from_utf8(out).unwrap()
    };
    let (url, _upstream) = calling(TOOL).await;
    let shown = talk(&url, &["Move the review."]).await;
    let n = waiting(&home, &id);
    let held = format!("held for you: Move the review to Friday. (/approve {n} or /decline {n})");
    assert!(shown.contains(&held), "{shown}");
    assert!(shown.ends_with("· waiting for you\nyou> \n"), "{shown}");

    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.into()],
        complete: true,
    };
    let (url, _upstream) = fake_provider_scripted(vec![reply("One day."), reply("Good.")]).await;
    let approve = format!("/approve {n}");
    let said = [
        "What moves?",
        "/approve",
        approve.as_str(),
        "Thanks.",
        approve.as_str(),
    ];
    let shown = talk(&url, &said).await;
    let expected = "you> · thinking\njune> One day.\n· waiting for you\n\
        you> · name the change: /approve 3\n\
        you> · applied\n\
        you> · thinking\njune> Good.\n\
        you> · this change no longer waits for a decision\nyou> \n";
    assert_eq!(shown, expected);
    assert_eq!(note.read(), (2, vec![format!("{id}:{n}")]));
}

/// Parks a task in `root`, approves its change and dies at `point`.
async fn approve_and_die(root: PathBuf, from: From, point: &'static str) {
    let home = Home::at(root.clone(), "outbox");
    let note = Note {
        dies: Some(point),
        ..Note::at(&root)
    };
    let server = parked(&home, &note, from).await;
    let id = conversation(from);
    let outbox = waiting(&home, &id);
    decide(server.port, &id, outbox, true).await;
    unreachable!("the host never died");
}

/// Kills a daemon at `point` of the commit, then runs `check` on what it
/// left, for each way a task starts.
async fn killed(
    test: &str,
    point: &'static str,
    check: impl AsyncFn(Home, Note, String, usize, From),
) {
    if let Some(root) = faults::doomed() {
        let from = match root.ends_with("chat") {
            true => From::Chat,
            false => From::Routine,
        };
        return approve_and_die(root, from, point).await;
    }
    for (from, name) in BOTH.into_iter().zip(["chat", "routine"]) {
        let temp = TempDir::new();
        let root = temp.path.join(name);
        std::fs::create_dir_all(&root).unwrap();
        faults::kill_at(&format!("server::outbox::{test}"), &root, point);
        let home = Home::at(root.clone(), "outbox");
        let id = conversation(from);
        let outbox = waiting(&home, &id);
        let left = [Record::Decided { approved: true }];
        assert!(after(&home, &id).ends_with(&left), "{from:?}");
        check(home, Note::at(&root), id, outbox, from).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_applied_before_a_crash_is_found_and_not_applied_twice() {
    let test = "a_change_applied_before_a_crash_is_found_and_not_applied_twice";
    killed(test, "applied", async |home, note, id, outbox, from| {
        // A host that keeps no requests cannot tell, so nothing is guessed,
        // whatever the person says.
        let forgetful = Note {
            remembers: false,
            ..note.clone()
        };
        let (server, _) = restarted(&home, &forgetful).await;
        for approved in [true, false] {
            let told = outcome(server.port, &id, outbox, approved).await;
            assert_eq!(told, "unsettled", "{from:?}");
        }
        server.close().await;
        assert!(after(&home, &id).ends_with(&[
            Record::Decided { approved: true },
            ended(Open::Unsettled(preview())),
        ]));

        // One that keeps them answers as it did, and it is too late to
        // decline.
        let (server, _) = restarted(&home, &note).await;
        assert_eq!(outcome(server.port, &id, outbox, false).await, "complete");
        server.close().await;
        assert_eq!(note.read(), (2, vec![format!("{id}:{outbox}")]));
        assert!(after(&home, &id).ends_with(&[
            ended(Open::Unsettled(preview())),
            reopened(outbox),
            Record::Committed(Commit::Done { revision: 2 }),
            Record::End(Outcome::Complete),
        ]));
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_lost_before_the_host_wrote_it_waits_for_the_person_again() {
    let test = "a_change_lost_before_the_host_wrote_it_waits_for_the_person_again";
    killed(test, "asked", async |home, note, id, outbox, from| {
        let (server, _) = restarted(&home, &note).await;
        assert!(note.read().1.is_empty());
        let (approved, told) = match from {
            From::Chat => (true, "complete"),
            From::Routine => (false, "declined"),
        };
        assert_eq!(outcome(server.port, &id, outbox, approved).await, told);
        assert_eq!(note.read().1.len(), usize::from(approved));
        server.close().await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_is_void_once_its_target_moved_and_waits_while_its_tool_is_revoked() {
    let home = Home::new("outbox");
    let note = Note::at(&home.vault);
    let id = conversation(From::Chat);
    parked(&home, &note, From::Chat).await.close().await;
    let (server, catalog) = restarted(&home, &note).await;
    let outbox = waiting(&home, &id);
    let malformed = format!("/api/threads/{id}/outbox/{outbox}");
    assert_eq!(post(server.port, &malformed, "{}").await.status, 400);
    let unknown = format_id(IdKind::Thread, 1_765_000_000_000, 8);
    assert_eq!(decide(server.port, &unknown, 1, true).await.status, 404);
    assert_eq!(home.journal(&unknown), None);

    catalog.revoke(TOOL);
    let refused = decide(server.port, &id, outbox, true).await;
    assert_eq!(refused.status, 403, "{}", refused.body);
    assert_eq!(after(&home, &id), [ended(Open::Awaiting(preview()))]);
    server.close().await;

    let (server, _) = restarted(&home, &note).await;
    note.write(7, &[]);
    assert_eq!(outcome(server.port, &id, outbox, true).await, "stale");
    assert_eq!(note.read(), (7, Vec::new()));
    assert_eq!(receipts(server.port).await, 1, "no second look on its own");
    server.close().await;

    let home = Home::new("outbox");
    let note = Note::at(&home.vault);
    let server = parked(&home, &note, From::Routine).await;
    let id = conversation(From::Routine);
    let outbox = waiting(&home, &id);
    assert_eq!(outcome(server.port, &id, outbox, false).await, "declined");
    assert_eq!(decide(server.port, &id, outbox, true).await.status, 410);
    assert!(note.read().1.is_empty());
    server.close().await;
}
