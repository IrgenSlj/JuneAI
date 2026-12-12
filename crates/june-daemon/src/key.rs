//! `june key set|remove <route>`: put an API key in the secrets port, or take
//! it out.
//!
//! The key is read from standard input and never from an argument, because any
//! local user can read another process's arguments. Nothing here prints a key,
//! and a refused argument is never echoed, since it may be the key itself.

use std::io::{BufRead, Read, Write};
use std::process::Command as Process;

use crate::providers::Preset;
use crate::secrets::{Account, Secret, Secrets};

/// The most standard input the key reader looks at.
const MAX_INPUT: u64 = 4096;

/// A parsed `june key` command.
#[derive(Clone, Debug)]
pub enum KeyCommand {
    Set(Preset),
    Remove(Preset),
}

impl KeyCommand {
    pub fn preset(&self) -> &Preset {
        match self {
            Self::Set(preset) | Self::Remove(preset) => preset,
        }
    }
}

fn routes_hint(presets: &[Preset]) -> String {
    let ids: Vec<&str> = presets
        .iter()
        .filter(|preset| preset.needs_key)
        .map(|preset| preset.route.id)
        .collect();
    format!("routes that take keys: {}", ids.join(", "))
}

/// Reads the arguments after `key`. Errors never repeat an argument.
pub fn parse(args: &[String], presets: &[Preset]) -> Result<KeyCommand, String> {
    let usage = || {
        format!(
            "usage: june key set <route> | june key remove <route>\n{}",
            routes_hint(presets)
        )
    };
    let (Some(action), Some(route)) = (args.first(), args.get(1)) else {
        return Err(usage());
    };
    if args.len() > 2 {
        return Err("pass the key on standard input, never as an argument".to_owned());
    }
    let preset = presets
        .iter()
        .find(|preset| preset.needs_key && preset.route.id == route.as_str())
        .cloned()
        .ok_or_else(|| {
            format!(
                "that is not a route that takes a key; {}",
                routes_hint(presets)
            )
        })?;
    match action.as_str() {
        "set" => Ok(KeyCommand::Set(preset)),
        "remove" => Ok(KeyCommand::Remove(preset)),
        _ => Err(usage()),
    }
}

/// Runs a parsed command. `reader` supplies the key for `set`: up to 4096
/// bytes, of which the first line is the key.
pub fn run(
    command: &KeyCommand,
    secrets: &dyn Secrets,
    reader: &mut dyn Read,
    out: &mut dyn Write,
) -> Result<(), String> {
    let preset = command.preset();
    let name = preset.route.name;
    let place = secrets.place();
    let account = Account::for_route(preset.route.id).map_err(|error| error.to_string())?;
    match command {
        KeyCommand::Set(_) => {
            let secret = read_key(reader)?;
            secrets
                .set(&account, &secret)
                .map_err(|error| error.to_string())?;
            writeln!(
                out,
                "Saved the {name} key in {place}. June sends it only to {}.",
                preset.route.host
            )
            .map_err(|error| error.to_string())
        }
        KeyCommand::Remove(_) => {
            let removed = secrets
                .remove(&account)
                .map_err(|error| error.to_string())?;
            if removed {
                writeln!(out, "Removed the {name} key from {place}.")
            } else {
                writeln!(out, "No {name} key was stored.")
            }
            .map_err(|error| error.to_string())
        }
    }
}

/// Parse and run in one step.
#[cfg(test)]
fn execute(
    args: &[String],
    presets: &[Preset],
    secrets: &dyn Secrets,
    reader: &mut dyn Read,
    out: &mut dyn Write,
) -> Result<(), String> {
    let command = parse(args, presets)?;
    if !secrets.available() {
        return Err("key storage is not available on this platform yet".to_owned());
    }
    run(&command, secrets, reader, out)
}

fn read_key(reader: &mut dyn Read) -> Result<Secret, String> {
    let mut bytes = Vec::new();
    reader
        .take(MAX_INPUT)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("could not read the key: {error}"))?;
    let first = bytes
        .split(|byte| *byte == b'\n')
        .next()
        .unwrap_or_default();
    let line = std::str::from_utf8(first).map_err(|_| {
        "the key must be one line of printable characters without spaces".to_owned()
    })?;
    Secret::parse(line.trim_end_matches('\r')).map_err(|error| error.to_string())
}

/// Reads one line from a terminal with typing hidden, after `prompt` on
/// standard error. Echo is restored on every path.
pub fn read_hidden_line(prompt: &str, route_id: &str) -> Result<String, String> {
    let guard = EchoGuard::hide(route_id)?;
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let read = std::io::stdin().lock().read_line(&mut line);
    drop(guard);
    eprintln!();
    read.map_err(|error| format!("could not read the key: {error}"))?;
    Ok(line)
}

/// Turns terminal echo off, and back on when dropped.
struct EchoGuard;

impl EchoGuard {
    fn hide(route_id: &str) -> Result<Self, String> {
        match Process::new("stty").arg("-echo").status() {
            Ok(status) if status.success() => Ok(Self),
            _ => Err(format!(
                "could not hide typing; pipe the key in instead, for example: pbpaste | june key set {route_id}"
            )),
        }
    }
}

impl Drop for EchoGuard {
    fn drop(&mut self) {
        restore_echo();
    }
}

/// Turns terminal echo back on; used after an interrupt, when the reading
/// thread cannot run its guard.
pub fn restore_echo() {
    let _ = Process::new("stty").arg("echo").status();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::presets;
    use crate::secrets::MemorySecrets;
    use std::io::Cursor;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|text| (*text).to_owned()).collect()
    }

    fn go(list: &[&str], input: &str, store: &MemorySecrets) -> (Result<(), String>, String) {
        let mut out = Vec::new();
        let result = execute(
            &args(list),
            &presets(None),
            store,
            &mut Cursor::new(input.as_bytes().to_vec()),
            &mut out,
        );
        (result, String::from_utf8(out).unwrap())
    }

    fn stored(store: &MemorySecrets, id: &str) -> Option<String> {
        store
            .get(&Account::for_route(id).unwrap())
            .unwrap()
            .map(|secret| secret.expose().to_owned())
    }

    #[test]
    fn set_replace_and_remove() {
        let store = MemorySecrets::new();
        let (result, out) = go(&["set", "anthropic"], "test-key-one\nignored\n", &store);
        assert_eq!(result, Ok(()));
        assert_eq!(
            out,
            "Saved the Anthropic key in memory. June sends it only to api.anthropic.com.\n"
        );
        assert_eq!(stored(&store, "anthropic").as_deref(), Some("test-key-one"));

        let (result, _) = go(&["set", "anthropic"], "  test-key-two \r\n", &store);
        assert_eq!(result, Ok(()));
        assert_eq!(stored(&store, "anthropic").as_deref(), Some("test-key-two"));

        let (result, out) = go(&["remove", "anthropic"], "", &store);
        assert_eq!(result, Ok(()));
        assert_eq!(out, "Removed the Anthropic key from memory.\n");
        assert_eq!(stored(&store, "anthropic"), None);
    }

    #[test]
    fn removing_a_missing_key_says_so() {
        let store = MemorySecrets::new();
        let (result, out) = go(&["remove", "openai"], "", &store);
        assert_eq!(result, Ok(()));
        assert_eq!(out, "No OpenAI key was stored.\n");
    }

    #[test]
    fn a_route_without_a_key_is_refused_with_the_list() {
        let store = MemorySecrets::new();
        for route in ["ollama", "nonsense"] {
            let (result, out) = go(&["set", route], "test-key-one\n", &store);
            let error = result.unwrap_err();
            assert!(
                error.contains("routes that take keys: openai, anthropic"),
                "{error}"
            );
            assert!(out.is_empty());
        }
        assert_eq!(stored(&store, "ollama"), None);
    }

    #[test]
    fn bad_keys_are_refused_and_not_stored() {
        let store = MemorySecrets::new();
        for input in ["", "\n", "two words\n", "caf\u{e9}\n"] {
            let (result, out) = go(&["set", "mistral"], input, &store);
            assert!(result.is_err(), "{input:?}");
            assert!(out.is_empty());
        }
        let (result, _) = go(&["set", "mistral"], "\u{0}\u{1}bad\n", &store);
        assert!(result.is_err());
        assert_eq!(stored(&store, "mistral"), None);
    }

    #[test]
    fn a_key_given_as_an_argument_is_refused_without_echo() {
        let store = MemorySecrets::new();
        for list in [
            &["set", "anthropic", "sk-synthetic-argument"][..],
            &["set", "sk-synthetic-argument"][..],
            &["sk-synthetic-argument", "anthropic"][..],
            &["remove", "anthropic", "sk-synthetic-argument", "more"][..],
        ] {
            let (result, out) = go(list, "test-key-one\n", &store);
            let error = result.unwrap_err();
            assert!(!error.contains("sk-synthetic-argument"), "{error}");
            assert!(out.is_empty());
        }
        let (result, _) = go(&["set", "anthropic", "sk-synthetic-argument"], "", &store);
        assert_eq!(
            result.unwrap_err(),
            "pass the key on standard input, never as an argument"
        );
        assert_eq!(stored(&store, "anthropic"), None);
    }

    #[test]
    fn missing_arguments_print_usage() {
        let store = MemorySecrets::new();
        for list in [&[][..], &["set"][..]] {
            let (result, _) = go(list, "", &store);
            assert!(result.unwrap_err().starts_with("usage: june key set"));
        }
    }

    #[test]
    fn input_beyond_the_limit_is_ignored() {
        let store = MemorySecrets::new();
        let long = format!("{}\n", "k".repeat(5000));
        let (result, _) = go(&["set", "openai"], &long, &store);
        assert!(result.is_err());
        assert_eq!(stored(&store, "openai"), None);
    }
}
