//! A real daemon for the link's tests, in this process, with a scripted
//! model, a wire that cuts every stream, and a daemon in a child process.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use june_daemon::catalog::{Catalog, Routine, When};
use june_daemon::clock::TimeZone;
use june_daemon::computer::{Computer, Facts};
use june_daemon::endpoint::Place;
use june_daemon::net::HttpClient;
use june_daemon::opening::Opener;
use june_daemon::providers::{self, Preset};
use june_daemon::secrets::{Account, Secret, Secrets, SecretsError};
use june_daemon::{RunningServer, ServerOptions, clock, random, start};
use june_desk::link::http;
use june_harness::schedule::{Attention, Schedule};
use june_harness::task::{Approval, Commit};
use june_llm::ToolSpec;
use june_protocol::{Endpoint, VERSION};
use june_runtime::{Answer, Found, Writer};
use serde_json::{Value, json};
use tokio::runtime::Runtime;

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A folder of its own, removed at the end.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("june-desk-{}-{}-{n}", std::process::id(), clock::now_ms());
        let path = std::env::temp_dir().join(name);
        // As a person's own folder: where others can look in, June says so.
        june_daemon::rights::make_folder(&path).unwrap();
        std::fs::create_dir_all(path.join("vault")).unwrap();
        Self(path)
    }

    pub fn config(&self) -> PathBuf {
        self.0.join("config")
    }

    /// Where the desk looks for the program `june`; see [`install`].
    pub fn june(&self) -> PathBuf {
        self.0.join("june")
    }

    pub fn journal(&self, thread: &str) -> PathBuf {
        let dir = self.0.join("vault/journals");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("{thread}.jsonl"))
    }

    /// A core that allows `tool` and asks the person first, and a chat node
    /// under it.
    pub fn skills(&self, tool: &str) {
        self.library(tool, "ask");
    }

    /// The same with the core's `autonomy`; a routine needs "outbox".
    pub fn library(&self, tool: &str, autonomy: &str) {
        self.skill(
            "core/SKILL.md",
            "---\nname: core\ndescription: The rules every run keeps.\n---\n\nKeep replies short.\n",
        );
        let core = json!({"schema": 1, "kind": "core", "tools": {"allow": [tool]},
            "caveats": {"effects": ["read"], "data": [], "autonomy": autonomy, "egress": ["local"]},
            "budget": {"turns": 4, "tokens": 4000, "usd_micros": 0, "wall_s": 60}});
        self.skill("core/node.json", &core.to_string());
        self.skill(
            "chat/SKILL.md",
            "---\nname: chat\ndescription: A conversation.\n---\n\nTalk.\n",
        );
        self.skill(
            "chat/node.json",
            r#"{"schema": 1, "kind": "task", "parents": ["core"]}"#,
        );
    }

    /// A node a routine runs, under the core of [`library`](Self::library):
    /// it calls `tool`, then asks the model about the result.
    pub fn brief(&self, tool: &str) {
        self.skill(
            "brief/SKILL.md",
            "---\nname: brief\ndescription: A short report.\n---\n\nReport it.\n",
        );
        let steps = json!([{"id": "look", "tool": tool, "args": {}, "bind": "found"},
            {"id": "write", "model": true, "inputs": ["found"]}]);
        let node = json!({"schema": 1, "kind": "procedure", "parents": ["core"], "steps": steps});
        self.skill("brief/node.json", &node.to_string());
    }

    fn skill(&self, path: &str, text: &str) {
        let file = self.0.join("vault/skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A daemon that serves `root`'s vault and can be found in its config.
pub struct Host {
    runtime: Runtime,
    server: Option<RunningServer>,
    place: Place,
    #[cfg_attr(not(unix), allow(dead_code))] // Only `keys` reads it.
    pub secrets: Arc<Folder>,
    pub endpoint: Endpoint,
    pub catalog: Arc<Catalog>,
}

impl Host {
    pub fn new(root: &TempDir, model: Option<String>, catalog: Catalog) -> Self {
        Self::opening(root, model, catalog, Vec::new())
    }

    /// One that can start its model's program through `openers`.
    pub fn opening(
        root: &TempDir,
        model: Option<String>,
        catalog: Catalog,
        openers: Vec<Opener>,
    ) -> Self {
        Self::start(root, model, catalog, openers, Arc::new(Facts::default())).open(root)
    }

    /// One on this `computer`, with a model that has nothing to say.
    pub fn on(root: &TempDir, computer: Arc<dyn Computer>) -> Self {
        let model = Some(scripted(vec![]));
        Self::start(root, model, Catalog::default(), Vec::new(), computer).open(root)
    }

    fn open(self, root: &TempDir) -> Self {
        let vault = json!({ "path": root.0.join("vault") });
        http::call(&self.endpoint, "/api/vault/open", Some(&vault)).unwrap();
        self
    }

    /// One that has no vault open yet.
    pub fn closed(root: &TempDir, model: Option<String>, catalog: Catalog) -> Self {
        Self::start(root, model, catalog, Vec::new(), Arc::new(Facts::default()))
    }

    fn start(
        root: &TempDir,
        model: Option<String>,
        catalog: Catalog,
        openers: Vec<Opener>,
        computer: Arc<dyn Computer>,
    ) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let token = random::hex::<32>();
        let catalog = Arc::new(catalog);
        let secrets = Arc::new(Folder(root.0.clone()));
        let server = runtime
            .block_on(start(ServerOptions {
                token: token.clone(),
                static_dir: None,
                config_dir: root.config(),
                home: root.0.join("home"),
                version: "test".to_owned(),
                port: 0,
                ollama_url: None,
                secrets: secrets.clone(),
                http: HttpClient::new(),
                presets: Some(presets(model.as_deref(), openers)),
                catalog: Arc::clone(&catalog),
                clock: Arc::new(clock::System),
                computer,
            }))
            .unwrap();
        let endpoint = Endpoint {
            version: VERSION,
            port: server.port,
            token,
            built: None,
        };
        let place = Place::take(&root.config()).unwrap();
        place.publish(&endpoint).unwrap();
        Self {
            runtime,
            server: Some(server),
            place,
            secrets,
            endpoint,
            catalog,
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.place.withdraw();
        if let Some(server) = self.server.take() {
            self.runtime.block_on(server.close());
        }
    }
}

/// A catalog with a calendar that holds one event.
pub fn calendar() -> Catalog {
    let spec = ToolSpec {
        name: "calendar.list".into(),
        description: "Synthetic calendar.".into(),
        parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
    };
    let tool = ToolDef::new(spec, vec![ToolEffect::Read]).unwrap();
    let mut catalog = Catalog::default();
    catalog
        .tool(tool, |_: &BTreeSet<String>| {
            |_: &Call| {
                Answer::Done(ToolResult {
                    details: Some(json!({"card": "events"})),
                    ..ToolResult::ok("09:00 Stand-up")
                })
            }
        })
        .unwrap();
    catalog
}

/// A catalog whose `notes.add` proposes a change to a note that `note`
/// writes once the person approves it.
pub fn notes(note: Note) -> Catalog {
    let spec = ToolSpec {
        name: "notes.add".into(),
        description: "Synthetic notes.".into(),
        parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
    };
    let tool = ToolDef::new(spec, vec![ToolEffect::Read]).unwrap();
    let mut catalog = Catalog::default();
    let read = note.clone();
    let propose = move |_: &BTreeSet<String>| {
        let note = read.clone();
        move |_: &Call| Answer::Proposed {
            result: ToolResult::ok("Add milk to the list."),
            proposal: "list@1".into(),
            target: "note:list".into(),
            revision: note.revision(),
        }
    };
    catalog.tool(tool, propose).unwrap();
    catalog.writer("notes.add", note).unwrap();
    catalog
}

/// A catalog whose `mail.send` acts outside June: `sent` keeps the arguments
/// of each call that the person approves.
pub fn mail(sent: Sent) -> Catalog {
    let words = json!({"type": "string"});
    let properties = json!({"to": words, "text": words, "copies": {"type": "integer"}});
    let spec = ToolSpec {
        name: "mail.send".into(),
        description: "Synthetic mail.".into(),
        parameters: json!({"type": "object", "properties": properties, "additionalProperties": false}),
    };
    let mut catalog = Catalog::default();
    let tool = ToolDef::new(spec, vec![ToolEffect::Send]).unwrap();
    catalog.action(tool, sent).unwrap();
    catalog
}

/// What was sent.
#[derive(Clone, Default)]
pub struct Sent(pub Arc<Mutex<Vec<Value>>>);

impl Writer for Sent {
    fn commit(&self, _: &str, approval: &Approval) -> Commit {
        let arguments = serde_json::from_str(&approval.proposal).unwrap();
        self.0.lock().unwrap().push(arguments);
        Commit::Done { revision: 1 }
    }
}

/// `catalog` with two routines that run the brief node, each once its source
/// says that it changed: "Morning brief" on "calendar" and "Evening notes"
/// on "mail". June may speak first `daily` times a day.
pub fn routines(mut catalog: Catalog, daily: u32) -> Catalog {
    let zone = || {
        let mut file = b"TZif".to_vec();
        file.extend([0; 16]);
        for count in [0_u32, 0, 0, 0, 1, 4] {
            file.extend(count.to_be_bytes());
        }
        file.extend([0; 6]);
        file.extend(b"UTC\0");
        TimeZone::from_tzif(&file).unwrap()
    };
    for (source, title) in [("calendar", "Morning brief"), ("mail", "Evening notes")] {
        catalog.source(source).unwrap();
        let hour = 3_600_000;
        let open = Schedule::every(clock::now_ms(), hour, hour as u32, 0, None).unwrap();
        let routine = Routine {
            id: source.to_owned(),
            title: title.to_owned(),
            on: Some(source.to_owned()),
            when: When::Schedule(open),
            zone: zone(),
            route: "ollama".to_owned(),
            model: "qwen3:8b".to_owned(),
            target: "brief".to_owned(),
            profile: None,
            variables: BTreeMap::new(),
        };
        catalog.routine(routine).unwrap();
    }
    catalog.attention(Attention { daily, quiet: None }, zone());
    catalog
}

/// A note that counts its revisions.
#[derive(Clone, Default)]
pub struct Note(Arc<AtomicU64>);

impl Note {
    pub fn revision(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

impl Writer for Note {
    fn commit(&self, _: &str, approval: &Approval) -> Commit {
        let revision = approval.revision + 1;
        let old = approval.revision;
        match self
            .0
            .compare_exchange(old, revision, Ordering::SeqCst, Ordering::SeqCst)
        {
            Ok(_) => Commit::Done { revision },
            Err(revision) => Commit::Stale { revision },
        }
    }

    fn find(&self, _: &str) -> Found {
        Found::Never
    }
}

/// One answer of a scripted model: its deltas and why it stops.
pub type Reply = (Vec<serde_json::Value>, &'static str);

/// A model that calls the calendar, then answers with `words`, one at a
/// time so that the reply is seen to grow.
pub fn model(words: &'static [&'static str]) -> String {
    scripted(vec![calls("calendar.list"), says(words)])
}

pub fn calls(tool: &str) -> Reply {
    let call = json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
        "function": {"name": tool, "arguments": "{}"}}]});
    (vec![call], "tool_calls")
}

pub fn says(words: &[&str]) -> Reply {
    let words = words.iter().map(|word| json!({ "content": word }));
    (words.collect(), "stop")
}

/// A local provider with two models that gives `replies` in order.
pub fn scripted(replies: Vec<Reply>) -> String {
    provider(&["a-model", "qwen3:8b"], replies)
}

pub fn provider(models: &[&str], replies: Vec<Reply>) -> String {
    provider_at(0, models, replies)
}

/// A port that nothing listens at, for a program that starts later. It lies
/// below those the system hands out, or another test could be given it
/// meanwhile, and each call gives another one.
pub fn free_port() -> u16 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let first = u64::from(std::process::id()) * 37;
    loop {
        let step = first + NEXT.fetch_add(1, Ordering::SeqCst);
        let port = 20_000 + u16::try_from(step % 10_000).unwrap();
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

/// One that listens at `port`, or at any free one for 0.
pub fn provider_at(port: u16, models: &[&str], replies: Vec<Reply>) -> String {
    let models: Vec<_> = models.iter().map(|id| json!({ "id": id })).collect();
    let list = json!({ "data": models }).to_string();
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let mut replies = replies.into_iter();
        for socket in listener.incoming() {
            let mut socket = socket.unwrap();
            let asked = request(&socket);
            // June looks whether something listens, and sends nothing.
            if asked.is_empty() {
                continue;
            }
            if asked.starts_with("GET ") {
                let head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close";
                let length = list.len();
                let answer = format!("{head}\r\nContent-Length: {length}\r\n\r\n{list}");
                socket.write_all(answer.as_bytes()).unwrap();
                continue;
            }
            // What a message told of the person is no turn of the talk.
            if asked.contains("You read one message and list") {
                let _ = stream(&mut socket, says(&["NONE"]));
                continue;
            }
            let Some(reply) = replies.next() else { return };
            // It lists its models while it replies, as a real one does. A
            // stopped task closes its side first.
            std::thread::spawn(move || stream(&mut socket, reply));
        }
    });
    format!("http://127.0.0.1:{port}/v1")
}

/// The end of a reply that a model which cannot run gives.
pub const CANNOT_RUN: &str = "cannot run";

pub fn stream(socket: &mut TcpStream, (deltas, stop): Reply) -> std::io::Result<()> {
    if stop == CANNOT_RUN {
        let head = "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 0";
        return socket.write_all(format!("{head}\r\n\r\n").as_bytes());
    }
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
    socket.write_all(head.as_bytes())?;
    for delta in deltas {
        let chunk = json!({"choices": [{"delta": delta}]});
        socket.write_all(format!("data: {chunk}\n\n").as_bytes())?;
        std::thread::sleep(Duration::from_millis(30));
    }
    let end = json!({"choices": [{"delta": {}, "finish_reason": stop}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
    socket.write_all(format!("data: {end}\n\ndata: [DONE]\n\n").as_bytes())
}

/// Reads one request whole.
pub fn request(socket: &TcpStream) -> String {
    let mut reader = BufReader::new(socket);
    let (mut head, mut length) = (String::new(), 0);
    loop {
        let from = head.len();
        if reader.read_line(&mut head).unwrap() == 0 {
            break;
        }
        let line = head[from..].trim_end().to_ascii_lowercase();
        if let Some(value) = line.strip_prefix("content-length: ") {
            length = value.parse().unwrap();
        }
        if line.is_empty() {
            break;
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    head + &String::from_utf8_lossy(&body)
}

/// A wire to the daemon at `to` that passes `events` events of each stream
/// and cuts it in the middle of the next. Counts its connections.
pub fn cutting(to: &Endpoint, events: usize) -> (Endpoint, Arc<AtomicUsize>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let here = listener.local_addr().unwrap().port();
    let (there, count) = (to.port, Arc::new(AtomicUsize::new(0)));
    let connections = Arc::clone(&count);
    std::thread::spawn(move || {
        for client in listener.incoming() {
            let Ok(mut client) = client else { return };
            connections.fetch_add(1, Ordering::SeqCst);
            // The daemon answers only to its own address.
            let asked = request(&client).replace(&here.to_string(), &there.to_string());
            let mut daemon = TcpStream::connect(("127.0.0.1", there)).unwrap();
            daemon.write_all(asked.as_bytes()).unwrap();
            std::thread::spawn(move || {
                let mut left = events;
                for line in BufReader::new(&daemon).split(b'\n').map_while(Result::ok) {
                    let data = line.starts_with(b"data: ");
                    if data && left == 0 {
                        let _ = client.write_all(&line[..line.len() / 2]);
                        break;
                    }
                    left -= usize::from(data);
                    if client.write_all(&[&line[..], b"\n"].concat()).is_err() {
                        break;
                    }
                }
                let _ = client.shutdown(Shutdown::Both);
                let _ = daemon.shutdown(Shutdown::Both);
            });
        }
    });
    let endpoint = Endpoint {
        port: here,
        ..to.clone()
    };
    (endpoint, count)
}

/// Names the folder a child process of these tests serves from.
pub const CHILD: &str = "JUNE_DESK_TEST_CHILD";
/// Makes that child fail as it starts, with these words.
pub const BROKEN: &str = "JUNE_DESK_TEST_BROKEN";

/// The arguments the desk gave the program [`install`] made.
#[cfg(unix)]
const ARGUMENTS: &str = "JUNE_DESK_TEST_ARGUMENTS";

/// Puts a program `june` in `root` that runs the test `name` of this one, as
/// [`child`] does.
#[cfg(unix)]
pub fn install(name: &str, root: &TempDir) {
    use std::os::unix::fs::PermissionsExt;
    let june = root.june();
    std::fs::write(&june, format!("#!/bin/sh\n{}\n", script(name, root))).unwrap();
    std::fs::set_permissions(&june, PermissionsExt::from_mode(0o700)).unwrap();
}

/// The shell's line that becomes the test `name` of this program, in `root`.
#[cfg(unix)]
pub fn script(name: &str, root: &TempDir) -> String {
    let (own, folder) = (std::env::current_exe().unwrap(), root.0.display());
    format!(
        "{ARGUMENTS}=\"$*\" {CHILD}='{folder}' exec '{}' --exact {name} --nocapture",
        own.display()
    )
}

/// What `june key` does, with the keys in a [`Folder`].
#[cfg(unix)]
pub fn key_as_child() {
    let (Some(root), Ok(arguments)) = (std::env::var_os(CHILD), std::env::var(ARGUMENTS)) else {
        return;
    };
    let arguments: Vec<String> = arguments.split(' ').map(str::to_owned).collect();
    assert_eq!(arguments[0], "key");
    let command = june_daemon::key::parse(&arguments[1..], &providers::presets(None)).unwrap();
    let mut said = b"\n".to_vec();
    let keys = Folder(root.into());
    let done = june_daemon::key::run(&command, &keys, &mut std::io::stdin(), &mut said);
    std::io::stdout().write_all(&said).unwrap();
    std::process::exit(match done {
        Ok(()) => 0,
        Err(why) => {
            eprintln!("{why}");
            1
        }
    });
}

/// Keys in a folder, so that two processes share them.
pub struct Folder(PathBuf);

impl Folder {
    fn at(&self, account: &Account) -> PathBuf {
        self.0.join(account.as_str().replace(':', "-"))
    }
}

impl Secrets for Folder {
    fn get(&self, account: &Account) -> Result<Option<Secret>, SecretsError> {
        let kept = std::fs::read_to_string(self.at(account)).ok();
        kept.as_deref().map(Secret::parse).transpose()
    }

    fn set(&self, account: &Account, secret: &Secret) -> Result<(), SecretsError> {
        std::fs::write(self.at(account), secret.expose())
            .map_err(|error| SecretsError::Store(error.to_string()))
    }

    fn remove(&self, account: &Account) -> Result<bool, SecretsError> {
        Ok(std::fs::remove_file(self.at(account)).is_ok())
    }

    fn place(&self) -> &'static str {
        "the folder"
    }
}

/// June's own, with the local ones and the providers where these tests can
/// answer for them: nothing listens at port 9, and June sends Mistral's key
/// nowhere but to an HTTPS address.
/// Ollama starts through `openers`, whatever this computer has installed.
fn presets(ollama_url: Option<&str>, openers: Vec<Opener>) -> Vec<Preset> {
    let mut presets = providers::presets(ollama_url);
    presets[0].openers = openers;
    for preset in &mut presets {
        if preset.needs_key {
            let scheme = match preset.route.id {
                "mistral" => "http",
                _ => "https",
            };
            preset.base_url = format!("{scheme}://localhost:9/v1");
            preset.route.host = "localhost:9".to_owned();
        }
    }
    presets
}

/// The body of the test that [`child`] runs in its own process: what
/// `june serve` does, for the folder in [`CHILD`].
pub fn serve_as_child() {
    let Some(root) = std::env::var_os(CHILD) else {
        return;
    };
    if let Ok(words) = std::env::var(BROKEN) {
        eprintln!("{words}");
        std::process::exit(1);
    }
    let root = std::mem::ManuallyDrop::new(TempDir(PathBuf::from(root)));
    // A model of its own: the one this computer may run is none of the tests'.
    let model = Some(scripted(Vec::new()));
    let host = Host::new(&root, model, Catalog::default());
    // On a line of its own: the test runner has begun one.
    println!("\n{}{{}}", Endpoint::READY);
    let _ = std::io::stdin().read_to_end(&mut Vec::new());
    drop(host);
}

/// The command that runs the test `name` of this program as a daemon.
pub fn child(name: &str, root: &Path) -> std::process::Command {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, root);
    command
}
