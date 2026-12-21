//! `june key set|remove <route>`: put an API key in the secrets port, or take
//! it out. Every saved key gets a new random id, kept beside it, which a
//! task's scope records: a replaced key, even the same one entered again, is
//! a new account. Nothing in the id comes from the key.
//!
//! The key is read from standard input and never from an argument, because any
//! local user can read another process's arguments. Nothing here prints a key,
//! and a refused argument is never echoed, since it may be the key itself.

use std::io::{BufRead, Read, Write};
use std::process::Command as Process;
use std::time::Duration;

use crate::providers::Preset;
use crate::random;
use crate::secrets::{Account, Secret, Secrets, SecretsError};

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
    match command {
        KeyCommand::Set(_) => {
            let secret = read_key(reader)?;
            save(secrets, preset.route.id, &secret).map_err(|error| error.to_string())?;
            writeln!(
                out,
                "Saved the {name} key in {place}. June sends it only to {}.",
                preset.route.host
            )
            .map_err(|error| error.to_string())
        }
        KeyCommand::Remove(_) => {
            let removed = remove(secrets, preset.route.id).map_err(|error| error.to_string())?;
            if removed {
                writeln!(out, "Removed the {name} key from {place}.")
            } else {
                writeln!(out, "No {name} key was stored.")
            }
            .map_err(|error| error.to_string())
        }
    }
}

/// What the id entry holds while a key is being written. A read that meets
/// it waits; a save cut short leaves it, and the route sends nothing until
/// the key is saved again.
const CHANGING: &str = "changing";

/// How often [`read`] looks again while a save is under way, and how long
/// it waits between looks.
const LOOKS: u32 = 10;
const PAUSE: Duration = Duration::from_millis(20);

/// Saves `secret` as the route's key under a new id. The id entry reads
/// [`CHANGING`] while the key is written, so [`read`] never pairs one key
/// with another key's id.
pub fn save(secrets: &dyn Secrets, route: &str, secret: &Secret) -> Result<(), SecretsError> {
    let id = Account::key_id(route)?;
    secrets.set(&id, &Secret::parse(CHANGING)?)?;
    secrets.set(&Account::for_route(route)?, secret)?;
    secrets.set(&id, &Secret::parse(&random::hex::<16>())?)?;
    secrets.remove(&Account::adopted_key_id(route)?)?;
    Ok(())
}

/// Deletes the route's key, then its id. True when a key was deleted.
pub fn remove(secrets: &dyn Secrets, route: &str) -> Result<bool, SecretsError> {
    let removed = secrets.remove(&Account::for_route(route)?)?;
    secrets.remove(&Account::key_id(route)?)?;
    secrets.remove(&Account::adopted_key_id(route)?)?;
    Ok(removed)
}

/// The route's key and its id, or `None` without a key. The id is read
/// before and after the key and must not change in between: [`save`] marks
/// the id before writing the key, so both belong to one save. A key saved
/// before ids gets an id of its own on first read; two first reads at once
/// may give the same key two ids, which only withholds more.
pub fn read(secrets: &dyn Secrets, route: &str) -> Result<Option<(Secret, String)>, SecretsError> {
    let (key, id) = (Account::for_route(route)?, Account::key_id(route)?);
    for look in 0..LOOKS {
        if look > 0 {
            std::thread::sleep(PAUSE);
        }
        let before = secrets.get(&id)?;
        let Some(secret) = secrets.get(&key)? else {
            return Ok(None);
        };
        let after = secrets.get(&id)?;
        match (before, after) {
            (Some(before), Some(after))
                if before.expose() == after.expose() && before.expose() != CHANGING =>
            {
                return Ok(Some((secret, before.expose().to_owned())));
            }
            (None, None) => return Ok(Some((secret, adopted(secrets, route)?))),
            _ => {}
        }
    }
    Err(SecretsError::Store(format!(
        "the {route} key is being saved, or a save did not finish; run `june key set {route}` again"
    )))
}

/// The id of a key saved before ids, made on first use.
/// The id a task on `route` would record, read without the key, for a
/// preview. `None` while no id is settled: no key, a key saved before ids
/// that no task has read yet, or a save under way. A task then shares no
/// account with any earlier one, as with a fresh id.
pub fn current_id(secrets: &dyn Secrets, route: &str) -> Result<Option<String>, SecretsError> {
    let id = match secrets.get(&Account::key_id(route)?)? {
        Some(id) => Some(id),
        None => secrets.get(&Account::adopted_key_id(route)?)?,
    };
    Ok(id
        .map(|id| id.expose().to_owned())
        .filter(|id| id != CHANGING))
}

fn adopted(secrets: &dyn Secrets, route: &str) -> Result<String, SecretsError> {
    let account = Account::adopted_key_id(route)?;
    if let Some(id) = secrets.get(&account)? {
        return Ok(id.expose().to_owned());
    }
    let id = random::hex::<16>();
    secrets.set(&account, &Secret::parse(&id)?)?;
    Ok(id)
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

    fn id(store: &dyn Secrets) -> String {
        read(store, "anthropic").unwrap().unwrap().1
    }

    fn entry(store: &dyn Secrets, account: Account) -> Option<String> {
        let secret = store.get(&account).unwrap();
        secret.map(|secret| secret.expose().to_owned())
    }

    #[test]
    fn every_save_gets_a_new_id_and_remove_takes_it() {
        let store = MemorySecrets::new();
        let key = Secret::parse("test-key-one").unwrap();
        save(&store, "anthropic", &key).unwrap();
        let first = id(&store);
        assert_eq!(first, id(&store));
        assert_eq!(first.len(), 32);
        save(&store, "anthropic", &key).unwrap();
        assert_ne!(first, id(&store));

        assert!(remove(&store, "anthropic").unwrap());
        assert_eq!(read(&store, "anthropic").unwrap().map(|(_, id)| id), None);
        assert_eq!(entry(&store, Account::key_id("anthropic").unwrap()), None);
    }

    #[test]
    fn the_preview_reads_the_id_a_task_would_record_without_the_key() {
        let store = MemorySecrets::new();
        let key = Secret::parse("test-key-one").unwrap();
        assert_eq!(current_id(&store, "anthropic").unwrap(), None);
        store
            .set(&Account::for_route("anthropic").unwrap(), &key)
            .unwrap();
        assert_eq!(current_id(&store, "anthropic").unwrap(), None);
        let adopted = id(&store);
        assert_eq!(current_id(&store, "anthropic").unwrap(), Some(adopted));

        save(&store, "anthropic", &key).unwrap();
        let saved = id(&store);
        assert_eq!(current_id(&store, "anthropic").unwrap(), Some(saved));
        let changing = Secret::parse(CHANGING).unwrap();
        store
            .set(&Account::key_id("anthropic").unwrap(), &changing)
            .unwrap();
        assert_eq!(current_id(&store, "anthropic").unwrap(), None);
    }

    #[test]
    fn a_key_saved_before_ids_is_adopted_until_saved_again() {
        let store = MemorySecrets::new();
        let key = Secret::parse("test-key-one").unwrap();
        store
            .set(&Account::for_route("anthropic").unwrap(), &key)
            .unwrap();
        let adopted = id(&store);
        assert_eq!(adopted, id(&store));

        save(&store, "anthropic", &key).unwrap();
        assert_ne!(adopted, id(&store));
        let account = Account::adopted_key_id("anthropic").unwrap();
        assert_eq!(entry(&store, account), None);
    }

    #[test]
    fn a_save_cut_short_stops_the_route_until_saved_again() {
        let store = MemorySecrets::new();
        let key = Secret::parse("test-key-one").unwrap();
        let account = Account::key_id("anthropic").unwrap();
        store
            .set(&account, &Secret::parse(CHANGING).unwrap())
            .unwrap();
        store
            .set(&Account::for_route("anthropic").unwrap(), &key)
            .unwrap();
        let error = read(&store, "anthropic").unwrap_err().to_string();
        assert!(
            error.contains("run `june key set anthropic` again"),
            "{error}"
        );

        save(&store, "anthropic", &key).unwrap();
        assert_eq!(id(&store).len(), 32);
    }

    /// Applies the next `burst` writes of a save before each read past the
    /// first `wait`, as another process saving a key would.
    struct Racing {
        store: MemorySecrets,
        writes: std::sync::Mutex<Vec<(Account, Option<Secret>)>>,
        wait: std::sync::atomic::AtomicUsize,
        burst: usize,
    }

    impl Secrets for Racing {
        fn get(&self, account: &Account) -> Result<Option<Secret>, SecretsError> {
            use std::sync::atomic::Ordering;
            let waited = self
                .wait
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
            let mut writes = self.writes.lock().unwrap();
            let due = if waited.is_err() { self.burst } else { 0 };
            let due = due.min(writes.len());
            for write in writes.drain(..due) {
                match write {
                    (to, Some(value)) => self.store.set(&to, &value)?,
                    (to, None) => drop(self.store.remove(&to)?),
                }
            }
            drop(writes);
            self.store.get(account)
        }
        fn set(&self, account: &Account, secret: &Secret) -> Result<(), SecretsError> {
            self.store.set(account, secret)
        }
        fn remove(&self, account: &Account) -> Result<bool, SecretsError> {
            self.store.remove(account)
        }
        fn place(&self) -> &'static str {
            "memory"
        }
    }

    #[test]
    fn a_read_during_a_save_pairs_each_key_with_its_own_id() {
        let secret = |text: &str| Secret::parse(text).unwrap();
        let (key, id_account) = (
            Account::for_route("anthropic").unwrap(),
            Account::key_id("anthropic").unwrap(),
        );
        let cases = [Some("old-id"), None].into_iter().flat_map(|old_id| {
            (0..8).flat_map(move |wait| (1..=4).map(move |burst| (old_id, wait, burst)))
        });
        for (old_id, wait, burst) in cases {
            let store = MemorySecrets::new();
            store.set(&key, &secret("old-key")).unwrap();
            if let Some(old_id) = old_id {
                store.set(&id_account, &secret(old_id)).unwrap();
            }
            let racing = Racing {
                store,
                writes: std::sync::Mutex::new(vec![
                    (id_account.clone(), Some(secret(CHANGING))),
                    (key.clone(), Some(secret("new-key"))),
                    (id_account.clone(), Some(secret("new-id"))),
                    (Account::adopted_key_id("anthropic").unwrap(), None),
                ]),
                wait: wait.into(),
                burst,
            };
            let (got, id) = read(&racing, "anthropic").unwrap().unwrap();
            let pair = (got.expose(), id.as_str());
            let old = match old_id {
                Some(old_id) => pair == ("old-key", old_id),
                None => pair.0 == "old-key" && id.len() == 32,
            };
            let case = format!("{old_id:?} wait {wait} burst {burst}");
            assert!(old || pair == ("new-key", "new-id"), "{case}: {pair:?}");
        }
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
