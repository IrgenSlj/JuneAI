//! `june serve`: start the daemon and print where to open it.
//!
//! The token comes from `JUNE_TOKEN` (how the Mac app passes it: environment,
//! not argv, because any local user can read another process's arguments) or is
//! generated here. The first stdout line is for machines:
//!   JUNE_READY {"port":53121}
//! then a line for people with the URL to open.
//!
//! `june key set|remove <route>` stores or removes a provider's API key; the
//! key is read from standard input, never from an argument.

#![forbid(unsafe_code)]

use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use june_daemon::net::HttpClient;
use june_daemon::secrets::{self, MemorySecrets, Secrets};
use june_daemon::{ServerOptions, key, paths, providers, start};
use tokio::io::AsyncReadExt;

const USAGE: &str = "usage: june serve [--port N] [--static DIR] [--config-dir DIR] [--exit-with-stdin] [--memory-secrets]\n       june key set <route> | june key remove <route>\n\n--memory-secrets keeps API keys in memory only, for tests; keys are otherwise kept in the macOS Keychain.";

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
    let mut command: Option<String> = None;
    let mut memory_secrets = false;
    let mut key_args: Vec<String> = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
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
            "--memory-secrets" => memory_secrets = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}\n{USAGE}"));
            }
            other => {
                if command.is_some() {
                    // Not echoed: it may be a key typed in the wrong place.
                    return Err(format!("unexpected argument\n{USAGE}"));
                }
                command = Some(other.to_string());
            }
        }
    }

    let command = command.unwrap_or_else(|| "serve".to_string());
    if command == "key" {
        return run_key(&key_args, memory_secrets).await;
    }
    if command != "serve" {
        return Err(format!("unknown command\n{USAGE}"));
    }

    let home = paths::home_dir();
    let environment_token = std::env::var("JUNE_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    let token = environment_token.clone().unwrap_or_else(|| {
        format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        )
    });
    let static_dir = static_dir
        .map(|directory| paths::absolute(&directory))
        .unwrap_or_else(default_static_dir);
    let config_dir = config_dir
        .map(|directory| paths::absolute(&directory))
        .unwrap_or_else(|| paths::default_config_dir(&home));
    let ollama_host = std::env::var("OLLAMA_HOST").ok();
    let ollama_url = providers::ollama_from_env(ollama_host.as_deref());

    let server = start(ServerOptions {
        token: token.clone(),
        static_dir: Some(static_dir),
        config_dir,
        home,
        version: june_daemon::crate_version().to_string(),
        port,
        ollama_url,
        secrets: if memory_secrets {
            Arc::new(MemorySecrets::new())
        } else {
            secrets::platform_default()
        },
        http: HttpClient::new(),
        presets: None,
    })
    .await
    .map_err(|error| format!("could not start June: {error}"))?;

    println!("JUNE_READY {}", serde_json::json!({ "port": server.port }));
    if environment_token.is_none() {
        println!(
            "June is running. Open: http://127.0.0.1:{}/#token={token}",
            server.port
        );
    } else {
        println!("June is running on 127.0.0.1:{}", server.port);
    }

    let stop = server.shutdown_signal();
    let stdin_stop = stop.clone();
    let mut stdin_task = None;
    if exit_with_stdin {
        stdin_task = Some(tokio::spawn(async move {
            let mut stdin = tokio::io::stdin();
            let mut buffer = [0_u8; 1024];
            loop {
                match stdin.read(&mut buffer).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
            stdin_stop.notify_one();
        }));
    }
    let signal_stop = stop.clone();
    let signal_task = tokio::spawn(async move {
        wait_for_signal().await;
        signal_stop.notify_one();
    });

    stop.notified().await;
    server.close().await;
    if let Some(task) = stdin_task {
        task.abort();
    }
    signal_task.abort();
    Ok(())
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
