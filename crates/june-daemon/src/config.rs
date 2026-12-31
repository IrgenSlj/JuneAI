//! Reading and writing June's config file. The vault is a bookmark outside the
//! vault itself; writes merge into what is there so other keys survive.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use tokio::runtime::Handle;

use crate::disk;

static CONFIG_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The setting that lets June file and use facts of the person.
pub(crate) const KNOWS: &str = "knowsPerson";

/// The setting that opens June's door to other programs.
pub(crate) const VISITORS: &str = "visitors";

/// The setting that shows the computer's own calendar in the bar.
pub(crate) const CALENDAR: &str = "calendar";
/// The setting for whether June may ask to search the web.
pub(crate) const SEARCH: &str = "search";

/// The setting for how long June's answers are, and what it may be. Without it
/// they are as June ships.
pub(crate) const ANSWERS: &str = "answers";
pub(crate) const SHORT: &str = "short";
pub(crate) const NORMAL: &str = "normal";
pub(crate) const LONG: &str = "long";
pub(crate) const LENGTHS: [&str; 3] = [SHORT, NORMAL, LONG];

/// The setting for the window's colours, and the one that has it hold still.
pub(crate) const COLOURS: &str = "colours";
pub(crate) const STILL: &str = "still";

/// The config for reading: empty when the file is missing, unreadable or
/// malformed.
pub async fn read_config(dir: &Path) -> Map<String, Value> {
    load_config(dir).await.unwrap_or_default()
}

/// The config for updating: empty only when the file is missing, so an update
/// never writes over settings it could not read.
pub(crate) async fn load_config(dir: &Path) -> std::io::Result<Map<String, Value>> {
    let text = match tokio::fs::read_to_string(dir.join("config.json")).await {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(error) => return Err(error),
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "config.json is not a JSON object; fix or remove it",
        )),
    }
}

pub async fn read_vault(dir: &Path) -> Option<PathBuf> {
    read_config(dir)
        .await
        .get("vault")
        .and_then(Value::as_str)
        .map(PathBuf::from)
}

pub async fn update_vault(dir: &Path, vault: &Path) -> std::io::Result<()> {
    update_config(dir, |config| {
        config.insert(
            "vault".to_string(),
            Value::String(vault.to_string_lossy().into_owned()),
        );
    })
    .await?;
    Ok(())
}

/// Read, change and atomically rewrite the config under one lock, so
/// concurrent settings and vault writes do not clobber each other.
pub async fn update_config(
    dir: &Path,
    change: impl FnOnce(&mut Map<String, Value>),
) -> std::io::Result<Map<String, Value>> {
    let _guard = CONFIG_LOCK.lock().await;
    let mut config = load_config(dir).await?;
    change(&mut config);
    write_config(dir, &config).await?;
    Ok(config)
}

async fn save_last_choice(dir: &Path, route: &str, model: &str) -> std::io::Result<()> {
    update_config(dir, |config| {
        config.insert(
            "lastChoice".to_string(),
            serde_json::json!({ "route": route, "model": model }),
        );
    })
    .await?;
    Ok(())
}

/// Saves the model the person asked last, unless it is saved already. What
/// they asked goes on without it.
pub async fn remember_choice(dir: &Path, route: &str, model: &str) {
    let last = &settings(dir).await["lastChoice"];
    if last["route"] == route && last["model"] == model {
        return;
    }
    if let Err(error) = save_last_choice(dir, route, model).await {
        crate::note!("june: could not save the last model choice: {error}");
    }
}

/// The settings that are one of a few names, each with those it takes.
pub(crate) const NAMED: [(&str, &[&str]); 3] = [
    ("transparency", &["quiet", "glance", "full"]),
    (ANSWERS, &LENGTHS),
    (
        COLOURS,
        &[
            "computer",
            "white",
            "charcoal",
            "ceramic",
            "amber",
            "observatory",
            "hours",
        ],
    ),
];

/// The settings that are on or off.
pub(crate) const SWITCHES: [&str; 5] = [KNOWS, VISITORS, CALENDAR, SEARCH, STILL];

/// `GET /api/settings`: the saved model choice, the transparency setting,
/// "glance" by default, and the rest of [`NAMED`] and [`SWITCHES`] once the
/// person has said so.
pub async fn settings(dir: &Path) -> Value {
    let config = read_config(dir).await;
    let mut out = Map::new();
    if let Some(choice) = config.get("lastChoice") {
        out.insert("lastChoice".to_string(), choice.clone());
    }
    out.insert(
        "transparency".to_string(),
        config
            .get("transparency")
            .cloned()
            .unwrap_or_else(|| Value::String("glance".to_string())),
    );
    for name in NAMED.map(|(name, _)| name).into_iter().chain(SWITCHES) {
        if let Some(set) = config.get(name) {
            out.insert(name.to_owned(), set.clone());
        }
    }
    Value::Object(out)
}

/// What the setting `name` is now. Blocks, so only for a thread that may.
pub(crate) fn now(dir: &Path, name: &str) -> std::io::Result<Option<Value>> {
    let config = Handle::current().block_on(load_config(dir))?;
    Ok(config.get(name).cloned())
}

/// Sets `name`, or takes it out, and returns what it was. Blocks likewise.
pub(crate) fn swap(dir: &Path, name: &str, to: Option<Value>) -> std::io::Result<Option<Value>> {
    let mut was = None;
    let change = |config: &mut Map<String, Value>| {
        was = match to {
            Some(to) => config.insert(name.to_owned(), to),
            None => config.remove(name),
        };
    };
    Handle::current().block_on(update_config(dir, change))?;
    Ok(was)
}

/// Whether June gets to know the person: yes, unless they switched it off.
pub(crate) async fn knows(dir: &Path) -> bool {
    read_config(dir).await.get(KNOWS) != Some(&Value::Bool(false))
}

/// Whether June lets other programs in: no, until the person says so.
pub(crate) async fn visitors(dir: &Path) -> bool {
    read_config(dir).await.get(VISITORS) == Some(&Value::Bool(true))
}

/// Whether the bar shows the computer's own calendar: no, until the person
/// says so.
pub(crate) async fn calendar(dir: &Path) -> bool {
    read_config(dir).await.get(CALENDAR) == Some(&Value::Bool(true))
}

async fn write_config(dir: &Path, config: &Map<String, Value>) -> std::io::Result<()> {
    let mut text = serde_json::to_string_pretty(&Value::Object(config.clone()))
        .map_err(std::io::Error::other)?;
    text.push('\n');
    disk::write_file(dir, "config.json", &text).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir() -> PathBuf {
        let unique = format!(
            "june-config-{}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        std::env::temp_dir().join(unique)
    }

    #[tokio::test]
    async fn update_vault_preserves_other_keys() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"lastChoice":{"route":"r","model":"m"},"transparency":"full"}"#,
        )
        .unwrap();

        update_vault(&dir, Path::new("/Users/ada/June"))
            .await
            .unwrap();

        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["vault"], "/Users/ada/June");
        assert_eq!(value["transparency"], "full");
        assert_eq!(value["lastChoice"]["model"], "m");
        assert_eq!(
            read_vault(&dir).await,
            Some(PathBuf::from("/Users/ada/June"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn unreadable_config_reads_as_empty() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "not json").unwrap();
        assert!(read_config(&dir).await.is_empty());
        assert_eq!(read_vault(&dir).await, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn an_update_leaves_a_malformed_config_alone() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let broken = r#"{"vault":"/Users/ada/June","transparency":"full""#;
        std::fs::write(dir.join("config.json"), broken).unwrap();
        assert!(
            update_vault(&dir, Path::new("/Users/ada/Other"))
                .await
                .is_err()
        );
        assert!(save_last_choice(&dir, "r", "m").await.is_err());
        assert_eq!(
            std::fs::read_to_string(dir.join("config.json")).unwrap(),
            broken
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn an_update_creates_a_missing_config() {
        let dir = temp_dir();
        save_last_choice(&dir, "r", "m").await.unwrap();
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["lastChoice"]["route"], "r");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
