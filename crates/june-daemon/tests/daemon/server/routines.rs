//! Routines wake through the daemon's loop on a clock the test moves. Each
//! slot starts at most once through the shared task path, a quiet week
//! reaches no model, a refusal claims nothing, and a proposal waits in the
//! outbox.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicUsize};

use june_agent::{Call, ToolResult};
use june_daemon::catalog::{Routine, When};
use june_daemon::clock::{Clock, TimeZone};
use june_daemon::computer::{Computer, Facts};
use june_daemon::owner::journal_path;
use june_daemon::vault::thread_files;
use june_harness::schedule::{Cron, LocalClock, Schedule};
use june_harness::task::{Outcome, Record};
use june_runtime::{Answer, Follow};
use serde_json::json;
use tokio::sync::{Semaphore, mpsc};

use super::brief;
use super::catalog::{catalog, ended, receipts};
use super::held;
use super::*;

const DAY_MS: i64 = 86_400_000;
/// 2026-12-14T07:30:00Z, the first slot.
pub(super) const FIRST_MS: i64 = 1_797_233_400_000;
const WINDOW_MS: u32 = 1_800_000;

/// The wall clock the test sets, and a sleep that lasts until the test
/// ends it.
struct Hands {
    now: AtomicI64,
    asked: mpsc::UnboundedSender<u64>,
    release: Semaphore,
}

impl Clock for Hands {
    fn now_ms(&self) -> i64 {
        self.now.load(Ordering::SeqCst)
    }

    fn sleep(&self, ms: u64) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        let _ = self.asked.send(ms);
        Box::pin(async move { self.release.acquire().await.unwrap().forget() })
    }
}

/// The test's side of the clock.
pub(super) struct Wall {
    hands: Arc<Hands>,
    asked: mpsc::UnboundedReceiver<u64>,
}

impl Wall {
    pub(super) fn at(now: i64) -> Self {
        let (asked, receiver) = mpsc::unbounded_channel();
        let hands = Hands {
            now: AtomicI64::new(now),
            asked,
            release: Semaphore::new(0),
        };
        Self {
            hands: Arc::new(hands),
            asked: receiver,
        }
    }

    fn set(&self, now: i64) {
        self.hands.now.store(now, Ordering::SeqCst);
    }

    /// The sleep the loop asks for once it has looked.
    pub(super) async fn slept(&mut self) -> u64 {
        let asked = tokio::time::timeout(Duration::from_secs(5), self.asked.recv());
        asked.await.expect("the wake loop never slept").unwrap()
    }

    /// Ends the loop's sleep at `now` and returns the next sleep it asks for.
    pub(super) async fn wake_at(&mut self, now: i64) -> u64 {
        self.set(now);
        self.hands.release.add_permits(1);
        self.slept().await
    }
}

/// One vault and config that daemons start on in turn; each opens the
/// vault as the remembered one.
pub(super) struct Home {
    root: PathBuf,
    pub(super) vault: PathBuf,
    _temp: Option<TempDir>,
}

impl Home {
    /// A vault holding the brief's library, its core raised to `autonomy`.
    pub(super) fn new(autonomy: &str) -> Self {
        let temp = TempDir::new();
        let home = Self::at(temp.path.clone(), autonomy);
        Self {
            _temp: Some(temp),
            ..home
        }
    }

    /// The same in the folder `root`, which outlives it.
    pub(super) fn at(root: PathBuf, autonomy: &str) -> Self {
        let vault = root.join("vault");
        library(&vault, autonomy);
        let config = root.join("config");
        std::fs::create_dir_all(&config).unwrap();
        let remembered = json!({ "vault": vault.to_string_lossy() }).to_string();
        std::fs::write(config.join("config.json"), remembered).unwrap();
        Self {
            root,
            vault,
            _temp: None,
        }
    }

    pub(super) async fn start(
        &self,
        url: &str,
        catalog: Arc<Catalog>,
        wall: &Wall,
    ) -> RunningServer {
        self.start_on(url, catalog, wall, Arc::new(Facts::default()))
            .await
    }

    pub(super) async fn start_on(
        &self,
        url: &str,
        catalog: Arc<Catalog>,
        wall: &Wall,
        computer: Arc<dyn Computer>,
    ) -> RunningServer {
        let server = start(ServerOptions {
            token: TOKEN.to_string(),
            static_dir: None,
            config_dir: self.root.join("config"),
            home: self.root.join("home"),
            version: "test".to_string(),
            port: 0,
            ollama_url: None,
            secrets: Arc::new(MemorySecrets::new()),
            http: HttpClient::new(),
            presets: Some(chats_at(url)),
            catalog,
            clock: Arc::clone(&wall.hands) as Arc<dyn Clock>,
            computer,
        })
        .await
        .unwrap();
        assert!(server.busy_vault.is_none());
        server
    }

    /// Raises the library's core to `autonomy`.
    pub(super) fn raise(&self, autonomy: &str) {
        library(&self.vault, autonomy);
    }

    /// Adds the week review to the vault's library.
    pub(super) fn week_review(&self) {
        let node = self.vault.join("skills/week-review");
        std::fs::create_dir_all(&node).unwrap();
        std::fs::write(node.join("node.json"), WEEK_REVIEW).unwrap();
        let skill = "---\nname: week-review\ndescription: Note what today's events change in the week.\n---\n";
        std::fs::write(node.join("SKILL.md"), skill).unwrap();
    }

    pub(super) fn journal(&self, id: &str) -> Option<Vec<Record>> {
        let path = journal_path(&self.vault, id);
        path.exists()
            .then(|| Follow::open(&path).unwrap().read().unwrap())
    }
}

fn library(vault: &Path, autonomy: &str) {
    for (path, text) in brief::FILES {
        let file = vault.join("skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let text = match *path {
            "core/node.json" => {
                assert!(text.contains(r#""autonomy": "ask""#));
                text.replace(r#""ask""#, &format!("{autonomy:?}"))
            }
            _ => text.to_string(),
        };
        std::fs::write(file, text).unwrap();
    }
}

/// UTC as a TZif file: one zone type at offset zero, no transitions.
pub(super) fn utc() -> TimeZone {
    let mut bytes = b"TZif".to_vec();
    bytes.extend([0; 16]);
    for count in [0_u32, 0, 0, 0, 1, 4] {
        bytes.extend(count.to_be_bytes());
    }
    bytes.extend([0; 6]);
    bytes.extend(b"UTC\0");
    TimeZone::from_tzif(&bytes).unwrap()
}

pub(super) fn routine(id: &str, target: &str, when: When) -> Routine {
    let variables = [("home_city", "Lisbon"), ("today", "2026-12-14")];
    Routine {
        id: id.into(),
        title: "Morning brief".into(),
        on: None,
        when,
        zone: utc(),
        route: "ollama".into(),
        model: "m".into(),
        target: target.into(),
        profile: None,
        variables: BTreeMap::from(variables.map(|(k, v)| (k.to_owned(), json!(v)))),
    }
}

/// Daily at 07:30 UTC from the first slot, with a 30-minute window.
fn daily() -> Schedule {
    Schedule::every(FIRST_MS, DAY_MS, WINDOW_MS, 0, None).unwrap()
}

/// The brief's conversation in the daily slot open at `now_ms`.
fn slot(now_ms: i64) -> String {
    let slot = daily().due("brief", now_ms, 0).unwrap();
    slot.conversation().to_owned()
}

/// The brief catalog on an empty agenda, with the daily brief routine.
fn quiet(calls: &Arc<AtomicUsize>) -> Catalog {
    let mut catalog = catalog(Arc::new(Mutex::new(json!([]))), Arc::clone(calls));
    let brief = routine("brief", "morning-brief", When::Schedule(daily()));
    catalog.routine(brief).unwrap();
    catalog
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_quiet_week_wakes_on_time_and_reaches_no_model() {
    let (url, upstream) = fake_provider_scripted(Vec::new()).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, Arc::new(quiet(&calls)), &wall).await;
    // A window shorter than a minute's sleep is not stepped over.
    assert_eq!(wall.slept().await, 10_000);
    for day in 0..7 {
        let now = FIRST_MS + day * DAY_MS + 1_000;
        assert_eq!(wall.wake_at(now).await, 60_000);
        let records = ended(&home.vault, &slot(now)).await;
        assert_eq!(records.last(), Some(&Record::End(Outcome::Silent)));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 7);
    assert_eq!(receipts(server.port).await, 0, "no model request");
    // A clock set back still looks again within a minute.
    assert_eq!(wall.wake_at(FIRST_MS - DAY_MS).await, 60_000);
    server.close().await;
    assert!(upstream.await.unwrap().is_empty());
    assert!(thread_files(&home.vault).is_empty(), "silent slots");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slot_starts_once_across_a_restart_and_a_missed_one_stays_missed() {
    let (url, _upstream) = fake_provider_scripted(Vec::new()).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = Arc::new(quiet(&calls));
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, Arc::clone(&catalog), &wall).await;
    wall.slept().await;
    wall.wake_at(FIRST_MS + 1_000).await;
    let first = ended(&home.vault, &slot(FIRST_MS)).await;
    server.close().await;

    // The next daemon looks while the same slot's window is still open.
    let later = FIRST_MS + 120_000;
    assert_eq!(slot(later), slot(FIRST_MS));
    wall.set(later);
    let server = home.start(&url, catalog, &wall).await;
    wall.slept().await;
    assert_eq!(home.journal(&slot(FIRST_MS)), Some(first));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // A machine asleep through the second window does not catch it up.
    let missed = slot(FIRST_MS + DAY_MS);
    wall.wake_at(FIRST_MS + DAY_MS + i64::from(WINDOW_MS)).await;
    let third = FIRST_MS + 2 * DAY_MS + 1_000;
    wall.wake_at(third).await;
    ended(&home.vault, &slot(third)).await;
    assert_eq!(home.journal(&missed), None);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_slot_claims_nothing_and_grants_are_read_per_slot() {
    let (url, _upstream) = fake_provider_scripted(Vec::new()).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = Arc::new(quiet(&calls));
    // The fixture core asks the person, so no routine may start the brief.
    let home = Home::new("ask");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, Arc::clone(&catalog), &wall).await;
    wall.slept().await;
    wall.wake_at(FIRST_MS + 1_000).await;
    assert_eq!(home.journal(&slot(FIRST_MS)), None);

    // Once the person raises the core, the next look in the window starts it.
    home.raise("outbox");
    wall.wake_at(FIRST_MS + 60_000).await;
    let records = ended(&home.vault, &slot(FIRST_MS)).await;
    assert_eq!(records.last(), Some(&Record::End(Outcome::Silent)));

    catalog.revoke("calendar.list");
    let next = FIRST_MS + DAY_MS + 1_000;
    wall.wake_at(next).await;
    assert_eq!(home.journal(&slot(next)), None);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routine_gives_way_to_the_persons_message_and_starts_after_it() {
    let (url, saw) = held::ollama(32_768, Duration::ZERO).await;
    held::hold(&saw, true);
    let calls = Arc::new(AtomicUsize::new(0));
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, Arc::new(quiet(&calls)), &wall).await;
    wall.slept().await;
    let made = post(server.port, "/api/threads", r#"{"title":"Hello"}"#).await;
    let thread = json(&made)["id"].as_str().unwrap().to_owned();
    let path = format!("/api/threads/{thread}/turns");
    let body = json!({ "route": "ollama", "model": "m", "text": "Hello" }).to_string();
    let wake = async {
        held::replying(&saw).await;
        wall.wake_at(FIRST_MS + 1_000).await;
        assert_eq!(home.journal(&slot(FIRST_MS)), None, "it claims nothing");
        held::hold(&saw, false);
    };
    let (said, ()) = tokio::join!(post(server.port, &path, &body), wake);
    assert_eq!(said.status, 200, "{}", said.body);
    // The clock stands still: the end of the message's task wakes it.
    let records = ended(&home.vault, &slot(FIRST_MS)).await;
    assert_eq!(records.last(), Some(&Record::End(Outcome::Silent)));
    server.close().await;
}

/// A computer whose state the test changes.
#[derive(Default)]
pub(super) struct Told(Mutex<Facts>);

impl Told {
    pub(super) fn set(&self, facts: Facts) {
        *self.0.lock().unwrap() = facts;
    }
}

impl Computer for Told {
    fn look(&self) -> Facts {
        *self.0.lock().unwrap()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routine_waits_while_the_computer_is_hot_and_starts_once_it_has_cooled() {
    let calls = Arc::new(AtomicUsize::new(0));
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let told = Arc::new(Told::default());
    told.0.lock().unwrap().heat = Some(2);
    let computer = Arc::clone(&told) as Arc<dyn Computer>;
    let catalog = Arc::new(quiet(&calls));
    let nowhere = "http://127.0.0.1:9/v1";
    let server = home.start_on(nowhere, catalog, &wall, computer).await;
    wall.slept().await;
    let slept = wall.wake_at(FIRST_MS + 1_000).await;
    assert!(slept <= 60_000, "June looks again within a minute: {slept}");
    assert_eq!(home.journal(&slot(FIRST_MS)), None, "it claims nothing");
    told.0.lock().unwrap().heat = Some(0);
    wall.wake_at(FIRST_MS + 61_000).await;
    let records = ended(&home.vault, &slot(FIRST_MS)).await;
    assert_eq!(records.last(), Some(&Record::End(Outcome::Silent)));
    server.close().await;
}

/// A procedure whose model step may change a note: the change it proposes
/// is a preview until the person approves it.
const WEEK_REVIEW: &str = r#"{
  "schema": 1,
  "kind": "procedure",
  "parents": ["days"],
  "tools": {"allow": ["calendar.list", "notes.search"]},
  "caveats": {"autonomy": "unattended"},
  "budget": {"turns": 4, "tokens": 8000, "wall_s": 60},
  "steps": [
    {"id": "events", "tool": "calendar.list", "args": {"from": "{today}", "to": "{today}"}, "bind": "events"},
    {"id": "plan", "model": true, "inputs": ["events"], "when": "events"}
  ]
}"#;

/// A model upstream that answers its one request with a call to `tool`.
pub(super) async fn calling(tool: &str) -> (String, tokio::task::JoinHandle<Value>) {
    calling_with(tool, &json!({})).await
}

/// The same with `arguments`.
pub(super) async fn calling_with(
    tool: &str,
    arguments: &Value,
) -> (String, tokio::task::JoinHandle<Value>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let call = json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
        "type": "function", "function": {"name": tool, "arguments": arguments.to_string()}}]}}]});
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let end = json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
        let sse = format!("data: {call}\n\ndata: {end}\n\ndata: [DONE]\n\n");
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{sse}",
            sse.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        request
    });
    (format!("http://127.0.0.1:{port}/v1"), handle)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unattended_proposal_waits_in_the_outbox() {
    let (url, upstream) = calling("notes.search").await;
    let calls = Arc::new(AtomicUsize::new(0));
    let mut catalog = catalog(Arc::new(Mutex::new(brief::events())), calls);
    let notes = brief::tool("notes.search", json!({}));
    let preview = |_: &BTreeSet<String>| {
        |_: &Call| Answer::Proposed {
            result: ToolResult::ok("Previewed the plan; nothing is applied yet."),
            proposal: "plan@1".into(),
            target: "note:week".into(),
            revision: 1,
        }
    };
    catalog.tool(notes, preview).unwrap();
    let cron = Cron::parse("30 7 * * *", 60_000, 0, None).unwrap();
    let plan = routine("plan", "week-review", When::Cron(cron.clone()));
    catalog.routine(plan).unwrap();

    let home = Home::new("outbox");
    home.week_review();
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, Arc::new(catalog), &wall).await;
    wall.slept().await;
    let now = FIRST_MS + 1_000;
    wall.wake_at(now).await;
    let clock = LocalClock {
        utc_ms: now,
        local_ms: now,
        repeated: false,
    };
    let id = cron.due("plan", clock).unwrap().conversation().to_owned();
    let what = "the routine never parked";
    let records = wait_until(what, Duration::from_secs(5), || async {
        let records = home.journal(&id)?;
        records
            .iter()
            .any(|record| matches!(record, Record::Parked(_)))
            .then_some(records)
    })
    .await;
    let Some(Record::Parked(approval)) = records.last() else {
        panic!("the routine went on past its proposal: {records:?}");
    };
    assert_eq!(approval.target, "note:week");
    let request = upstream.await.unwrap();
    assert!(request.to_string().contains("notes.search"));
    assert_eq!(receipts(server.port).await, 1);
    server.close().await;
    assert_eq!(thread_files(&home.vault).len(), 1, "a waiting slot shows");
}
