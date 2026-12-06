//! `june serve`: start the daemon and print where to open it.
//!
//! The token comes from `JUNE_TOKEN` (how the Mac app passes it: environment,
//! not argv, because any local user can read another process's arguments) or is
//! generated here. The first stdout line is for machines:
//!   JUNE_READY {"port":53121}
//! then a line for people with the URL to open.

use std::path::PathBuf;
use std::process::ExitCode;

use june_daemon::{paths, providers, start, ServerOptions};
use tokio::io::AsyncReadExt;

const USAGE: &str = "usage: june serve [--port N] [--static DIR] [--config-dir DIR] [--exit-with-stdin] [--memory-secrets]";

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

    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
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
            "--memory-secrets" => {}
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}\n{USAGE}"));
            }
            other => {
                if command.is_some() {
                    return Err(format!("unexpected argument: {other}\n{USAGE}"));
                }
                command = Some(other.to_string());
            }
        }
    }

    let command = command.unwrap_or_else(|| "serve".to_string());
    if command != "serve" {
        return Err(format!("unknown command: {command}\n{USAGE}"));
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

fn default_static_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|executable| executable.parent().map(|dir| dir.join("web")))
        .unwrap_or_else(|| PathBuf::from("web"))
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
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
