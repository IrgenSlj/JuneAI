//! `june serve`: start the daemon and print where to open it.
//!
//! The token comes from `JUNE_TOKEN` (how the Mac app passes it: environment,
//! not argv, because any local user can read another process's arguments) or is
//! generated here. The first stdout line is for machines:
//!   JUNE_READY {"port":53121}
//! then a line for people with the URL to open.
//!
//! With `--when-free` it first waits until no other June serves from the same
//! folder. launchd runs it so once `june background on` has asked for it; see
//! [`june_daemon::background`].
//!
//! `june key set|remove <route>` stores or removes a provider's API key; the
//! key is read from standard input, never from an argument.
//!
//! `june doctor` says what June needs and whether it has it; see
//! [`june_daemon::doctor`].
//!
//! `june chat` runs the daemon in this process, on loopback with a token
//! that never leaves it, and holds one conversation in the terminal; see
//! [`june_daemon::console`]. While it runs it is the vault's daemon.

#![forbid(unsafe_code)]

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use june_core::{IdKind, format_id};
use june_daemon::catalog::Catalog;
use june_daemon::console::{self, Console};
use june_daemon::endpoint::Place;
use june_daemon::lock::LockError;
use june_daemon::net::HttpClient;
use june_daemon::secrets::{self, MemorySecrets, Secrets};
use june_daemon::{
    RunningServer, ServerOptions, carry, clock, computer, doctor, endpoint, key, note, paths,
    providers, random, start,
};
use june_protocol::Endpoint;
use tokio::sync::mpsc;

const USAGE: &str = "usage: june serve [--port N] [--static DIR] [--config-dir DIR] [--exit-with-stdin] [--when-free] [--memory-secrets]\n       june background [on|off]\n       june chat [--vault DIR] [--route ROUTE] [--model MODEL] [--thinking default|off] [--config-dir DIR] [--resume]\n       june doctor [--config-dir DIR]\n       june key set <route> | june key remove <route>\n       june export FILE | june import FILE\n\njune background on keeps June running from login to logout, so its routines run with no window open; off ends that. With neither it says whether June runs so.\njune doctor says what June needs, whether it has it and how to repair what is missing.\njune chat uses the best model Ollama has here by June's own tests; --model names another. Those June tested answer without thinking first, unless --thinking default.\njune export puts June's set-up and your skills in one .june file, without keys or private things; june import opens one, and its skills arrive switched off. Both take --help.\n--vault opens and remembers a vault; --resume continues its last conversation.\n--memory-secrets keeps API keys in memory only, for tests; keys are otherwise kept in the macOS Keychain.";

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), String> {
    let mut port: u16 = 0;
    let mut static_dir: Option<PathBuf> = None;
    let mut config_dir: Option<PathBuf> = None;
    let mut exit_with_stdin = false;
    let mut when_free = false;
    let mut resume = false;
    let mut disable_thinking = None;
    let mut command: Option<String> = None;
    let mut turn: Option<String> = None;
    let mut memory_secrets = false;
    let mut key_args: Vec<String> = Vec::new();
    let mut carry_args: Vec<String> = Vec::new();
    let mut vault: Option<String> = None;
    let mut route = "ollama".to_owned();
    let mut model: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if matches!(command.as_deref(), Some("export" | "import")) {
            carry_args.push(argument);
            continue;
        }
        // After `key`, every argument is kept for the key command and never
        // echoed: one of them may be a key typed in the wrong place.
        if command.as_deref() == Some("key") {
            match argument.as_str() {
                "--memory-secrets" => memory_secrets = true,
                "-h" | "--help" => {
                    println!("{USAGE}");
                    return Ok(());
                }
                _ => key_args.push(argument),
            }
            continue;
        }
        match argument.as_str() {
            "--port" => {
                let value = args.next().ok_or("--port needs a value")?;
                port = value
                    .parse()
                    .map_err(|_| format!("invalid port: {value}"))?;
            }
            "--static" => {
                static_dir = Some(PathBuf::from(args.next().ok_or("--static needs a value")?));
            }
            "--config-dir" => {
                config_dir = Some(PathBuf::from(
                    args.next().ok_or("--config-dir needs a value")?,
                ));
            }
            "--exit-with-stdin" => exit_with_stdin = true,
            "--when-free" => when_free = true,
            "--resume" => resume = true,
            "--memory-secrets" => memory_secrets = true,
            "--vault" => vault = Some(args.next().ok_or("--vault needs a value")?),
            "--route" => route = args.next().ok_or("--route needs a value")?,
            "--model" => model = Some(args.next().ok_or("--model needs a value")?),
            "--thinking" => {
                disable_thinking = Some(match args.next().as_deref() {
                    Some("default") => false,
                    Some("off") => true,
                    _ => return Err("--thinking expects default or off".into()),
                });
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}\n{USAGE}"));
            }
            other => {
                if command.as_deref() == Some("background") && turn.is_none() {
                    turn = Some(other.to_owned());
                    continue;
                }
                if command.is_some() {
                    // Not echoed: it may be a key typed in the wrong place.
                    return Err(format!("unexpected argument\n{USAGE}"));
                }
                command = Some(other.to_string());
            }
        }
    }

    let command = command.unwrap_or_else(|| "serve".to_string());
    if command == "export" || command == "import" {
        if carry_args.iter().any(|one| one == "-h" || one == "--help") {
            println!("{}", carry::command::USAGE);
            return Ok(());
        }
        let told = carry::command::run(&command, &carry_args, &paths::home_dir()).await?;
        // The work is done, whether or not anyone reads of it.
        let _ = writeln!(std::io::stdout(), "{told}");
        return Ok(());
    }
    if command == "key" {
        return run_key(&key_args, memory_secrets).await;
    }
    if command == "background" {
        let config_dir = config_dir.map(|directory| paths::absolute(&directory));
        return run_background(turn.as_deref(), config_dir);
    }
    if !matches!(&command[..], "serve" | "chat" | "doctor") {
        return Err(format!("unknown command\n{USAGE}"));
    }

    let home = paths::home_dir();
    if command == "doctor" {
        let config_dir = config_dir
            .map(|directory| paths::absolute(&directory))
            .unwrap_or_else(|| paths::default_config_dir(&home));
        return run_doctor(home, config_dir, memory_secrets).await;
    }
    if command == "chat" {
        let config_dir = config_dir
            .map(|directory| paths::absolute(&directory))
            .unwrap_or_else(|| paths::default_config_dir(&home));
        if disable_thinking == Some(true) && route != "ollama" {
            return Err("--thinking off requires the Ollama route".into());
        }
        return run_chat(
            home,
            config_dir,
            vault,
            route,
            model,
            resume,
            disable_thinking,
        )
        .await;
    }
    let environment_token = std::env::var("JUNE_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    let token = environment_token
        .clone()
        .unwrap_or_else(june_daemon::random::hex::<32>);
    let static_dir = static_dir
        .map(|directory| paths::absolute(&directory))
        .unwrap_or_else(default_static_dir);
    let config_dir = config_dir
        .map(|directory| paths::absolute(&directory))
        .unwrap_or_else(|| paths::default_config_dir(&home));
    let ollama_host = std::env::var("OLLAMA_HOST").ok();
    let ollama_url = providers::ollama_from_env(ollama_host.as_deref());
    // Before the wait for its turn, which an update can outlast.
    let built = endpoint::built();

    let stop = Arc::new(tokio::sync::Notify::new());
    let signal_stop = stop.clone();
    let signal_task = tokio::spawn(async move {
        wait_for_signal().await;
        signal_stop.notify_one();
    });
    // Held until the vault has closed.
    let place = tokio::select! {
        place = take_place(&config_dir, when_free) => place?,
        () = stop.notified() => return Ok(()),
    };

    #[cfg(target_os = "macos")]
    if when_free && let Err(error) = agent().and_then(|agent| agent.trim_log()) {
        june_daemon::note!("june: the log could not be cut: {error}");
    }

    let mut server = start(ServerOptions {
        token: token.clone(),
        static_dir: Some(static_dir),
        config_dir: config_dir.clone(),
        home,
        version: june_daemon::crate_version().to_string(),
        port,
        ollama_url,
        secrets: key_store(memory_secrets),
        http: HttpClient::new(),
        presets: None,
        catalog: Arc::new(Catalog::shipped()),
        clock: Arc::new(clock::System),
        computer: Arc::new(computer::System),
    })
    .await
    .map_err(|error| format!("could not start June: {error}"))?;
    if let Some(busy) = server.busy_vault.take() {
        server.close().await;
        return Err(format!("could not start June: {busy}"));
    }

    let endpoint = Endpoint {
        version: june_protocol::VERSION,
        port: server.port,
        token: token.clone(),
        built,
    };
    if let Some(place) = &place
        && let Err(error) = place.publish(&endpoint)
    {
        note!("june: clients cannot find this daemon: {error}");
    }

    let running = if environment_token.is_none() {
        format!(
            "June is running. Open: http://127.0.0.1:{}/#token={token}",
            server.port
        )
    } else {
        format!("June is running on 127.0.0.1:{}", server.port)
    };
    let ready = serde_json::json!({ "port": server.port });
    // A parent that has stopped reading does not stop June.
    let _ = writeln!(std::io::stdout(), "{}{ready}\n{running}", Endpoint::READY);

    if exit_with_stdin {
        let stop = stop.clone();
        // On a thread of its own, which does not hold up a June told to stop.
        std::thread::spawn(move || {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            stop.notify_one();
        });
    }

    stop.notified().await;
    if let Some(place) = &place {
        place.withdraw();
    }
    server.close().await;
    drop(place);
    signal_task.abort();
    Ok(())
}

/// The place to serve from `dir`; with `wait` only once no other June has it.
/// None where the folder cannot be written: June then serves whoever has the
/// token, and clients that look for June do not find it.
async fn take_place(dir: &Path, wait: bool) -> Result<Option<Place>, String> {
    let taken = if wait {
        // On a thread of its own, which does not hold up a June told to stop.
        let (send, taken) = tokio::sync::oneshot::channel();
        let dir = dir.to_owned();
        std::thread::spawn(move || send.send(Place::wait(&dir)));
        taken.await.expect("the thread answers")
    } else {
        Place::take(dir)
    };
    match taken {
        Ok(place) => Ok(Some(place)),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
            let busy = match june_daemon::config::read_vault(dir).await {
                Some(vault) => LockError::Busy(vault).to_string(),
                None => error.to_string(),
            };
            Err(format!("could not start June: {busy}"))
        }
        Err(error) => {
            note!("june: clients cannot find this daemon: {error}");
            Ok(None)
        }
    }
}

/// June as launchd runs it for this person.
#[cfg(target_os = "macos")]
fn agent() -> std::io::Result<june_daemon::background::Agent> {
    use june_daemon::background::Agent;
    Agent::new(&paths::home_dir(), Agent::LABEL, "/bin/launchctl".as_ref())
}

/// Turns June in the background on or off, or says which it is.
#[cfg(target_os = "macos")]
fn run_background(turn: Option<&str>, config_dir: Option<PathBuf>) -> Result<(), String> {
    let agent = agent().map_err(|error| format!("could not read the home folder: {error}"))?;
    match turn {
        Some("on") => {
            let june = std::env::current_exe()
                .map_err(|error| format!("could not find this program: {error}"))?;
            agent.on(&june, config_dir.as_deref())?;
            println!(
                "June now runs in the background, from login to logout.\nIt is the program {}: run this again if you move it.\nIts notes go to {}.",
                june.display(),
                agent.log().display()
            );
        }
        Some("off") => {
            agent.off()?;
            println!("June no longer runs in the background.");
        }
        None => {
            let config =
                config_dir.unwrap_or_else(|| paths::default_config_dir(&paths::home_dir()));
            println!("{}", agent.says(&config, endpoint::built())?);
        }
        Some(_) => return Err(USAGE.to_owned()),
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn run_background(_: Option<&str>, _: Option<PathBuf>) -> Result<(), String> {
    Err("June runs in the background only on a Mac so far".to_owned())
}

/// Runs the daemon in this process for one conversation in the terminal.
async fn run_chat(
    home: PathBuf,
    config_dir: PathBuf,
    vault: Option<String>,
    route: String,
    model: Option<String>,
    resume: bool,
    disable_thinking: Option<bool>,
) -> Result<(), String> {
    let (mut server, token) = start_here(home, config_dir, false).await?;
    // Another vault named with --vault can still be opened.
    if let Some(busy) = server.busy_vault.take()
        && vault.is_none()
    {
        server.close().await;
        return Err(busy.to_string());
    }
    let random = u128::from_be_bytes(random::bytes()) & ((1_u128 << 80) - 1);
    let mut console = Console {
        http: HttpClient::new(),
        port: server.port,
        token,
        thread: format_id(IdKind::Thread, clock::now_ms(), random),
        route,
        model: model.clone().unwrap_or_default(),
        disable_thinking,
        after: None,
    };
    let chosen = match model {
        Some(_) => Ok(()),
        None => console.choose().await,
    };
    let result = match chosen {
        Ok(()) => chat(&mut console, vault.as_deref(), resume).await,
        Err(why) => Err(why),
    };
    server.close().await;
    result
}

/// Starts the daemon in this process, on loopback with a token that never
/// leaves it.
async fn start_here(
    home: PathBuf,
    config_dir: PathBuf,
    memory_secrets: bool,
) -> Result<(RunningServer, String), String> {
    let token = random::hex::<32>();
    let ollama_host = std::env::var("OLLAMA_HOST").ok();
    let server = start(ServerOptions {
        token: token.clone(),
        static_dir: None,
        config_dir,
        home,
        version: june_daemon::crate_version().to_string(),
        port: 0,
        ollama_url: providers::ollama_from_env(ollama_host.as_deref()),
        secrets: key_store(memory_secrets),
        http: HttpClient::new(),
        presets: None,
        catalog: Arc::new(Catalog::shipped()),
        clock: Arc::new(clock::System),
        computer: Arc::new(computer::System),
    })
    .await
    .map_err(|error| format!("could not start June: {error}"))?;
    Ok((server, token))
}

fn key_store(memory_secrets: bool) -> Arc<dyn Secrets> {
    if memory_secrets {
        Arc::new(MemorySecrets::new())
    } else {
        secrets::platform_default()
    }
}

/// Asks the June that runs what it needs, or one in this process.
async fn run_doctor(
    home: PathBuf,
    config_dir: PathBuf,
    memory_secrets: bool,
) -> Result<(), String> {
    let needs = match endpoint::find(&config_dir) {
        Some(running) => doctor::ask(&running).await?,
        None => {
            let (mut server, token) = start_here(home, config_dir, memory_secrets).await?;
            let busy = server.busy_vault.take();
            let here = Endpoint {
                version: june_protocol::VERSION,
                port: server.port,
                token,
                built: None,
            };
            let told = match busy {
                None => doctor::ask(&here).await,
                Some(busy) => Err(busy.to_string()),
            };
            server.close().await;
            told?
        }
    };
    let (lines, well) = doctor::report(&needs);
    // What it found is the answer, also when June cannot work.
    let _ = writeln!(std::io::stdout(), "{lines}");
    if well {
        Ok(())
    } else {
        Err("Repair the first line that says stopped, then run june doctor again.".to_owned())
    }
}

async fn chat(console: &mut Console, vault: Option<&str>, resume: bool) -> Result<(), String> {
    let root = console.vault(vault).await?;
    if resume {
        let last = console::last_conversation(&root)
            .await
            .map_err(|error| format!("could not read the vault's conversations: {error}"))?;
        console.thread =
            last.ok_or_else(|| format!("no conversation to resume in {}", root.display()))?;
        console.after = console::last_seq(&root, &console.thread)
            .await
            .map_err(|error| format!("could not read the conversation: {error}"))?;
    }
    let written = console::seed(&root)
        .await
        .map_err(|error| format!("could not add the chat node to the vault: {error}"))?;
    if !written.is_empty() {
        let folders: Vec<String> = written.iter().map(|f| format!("skills/{f}")).collect();
        println!("Added {} to {}.", folders.join(" and "), root.display());
    }
    println!(
        "June chat through {} {}, conversation {}.\nCtrl-C stops a reply; at the prompt it ends the chat.",
        console.route, console.model, console.thread
    );
    // Standard input is read on its own thread: a read blocked on the
    // terminal would hold up the runtime's shutdown.
    let (send, mut lines) = mpsc::channel(8);
    std::thread::spawn(move || {
        for line in std::io::stdin().lines() {
            let Ok(line) = line else { break };
            if send.blocking_send(line).is_err() {
                break;
            }
        }
    });
    let (stop, mut stops) = mpsc::channel(1);
    let signals = tokio::spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            if stop.send(()).await.is_err() {
                break;
            }
        }
    });
    let result = console
        .talk(&mut lines, &mut stops, &mut std::io::stdout())
        .await;
    signals.abort();
    result
}

async fn run_key(args: &[String], memory_secrets: bool) -> Result<(), String> {
    if memory_secrets {
        return Err("the memory store forgets on exit; nothing would be saved".to_owned());
    }
    let presets = providers::presets(None);
    let command = key::parse(args, &presets)?;
    let store: Arc<dyn Secrets> = secrets::platform_default();
    if !store.available() {
        return Err("key storage is not available on this platform yet".to_owned());
    }
    let mut reader: Box<dyn Read + Send> = match &command {
        key::KeyCommand::Remove(_) => Box::new(std::io::empty()),
        key::KeyCommand::Set(_) if !std::io::stdin().is_terminal() => Box::new(std::io::stdin()),
        key::KeyCommand::Set(preset) => {
            let prompt = format!("Key for {} (typing is hidden): ", preset.route.name);
            let route_id = preset.route.id;
            // Listeners exist before the read starts, so no signal can kill
            // the process with echo still off.
            let interrupt = interrupt_listener()?;
            let read =
                tokio::task::spawn_blocking(move || key::read_hidden_line(&prompt, route_id));
            let line = tokio::select! {
                read = read => read.map_err(|error| error.to_string())??,
                code = interrupt => {
                    key::restore_echo();
                    eprintln!();
                    std::process::exit(code);
                }
            };
            Box::new(std::io::Cursor::new(line.into_bytes()))
        }
    };
    let message = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        key::run(&command, &*store, &mut reader, &mut out)?;
        Ok::<_, String>(String::from_utf8_lossy(&out).into_owned())
    })
    .await
    .map_err(|error| error.to_string())??;
    print!("{message}");
    Ok(())
}

/// Resolves to the exit code once SIGINT (130), SIGTERM (143) or SIGHUP (129)
/// arrives; elsewhere, once Ctrl-C does.
#[cfg(unix)]
fn interrupt_listener() -> Result<impl std::future::Future<Output = i32>, String> {
    use tokio::signal::unix::{SignalKind, signal};
    let make = |kind| signal(kind).map_err(|error| format!("could not watch signals: {error}"));
    let mut interrupt = make(SignalKind::interrupt())?;
    let mut terminate = make(SignalKind::terminate())?;
    let mut hangup = make(SignalKind::hangup())?;
    Ok(async move {
        tokio::select! {
            _ = interrupt.recv() => 130,
            _ = terminate.recv() => 143,
            _ = hangup.recv() => 129,
        }
    })
}

#[cfg(not(unix))]
fn interrupt_listener() -> Result<impl std::future::Future<Output = i32>, String> {
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
        130
    })
}

fn default_static_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|executable| executable.parent().map(|dir| dir.join("web")))
        .unwrap_or_else(|| PathBuf::from("web"))
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let (Ok(mut interrupt), Ok(mut terminate)) = (
            signal(SignalKind::interrupt()),
            signal(SignalKind::terminate()),
        ) {
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = terminate.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}
