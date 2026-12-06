//! Reading and writing June's config file. The vault is a bookmark outside the
//! vault itself; writes merge into what is there so other keys survive.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

static CONFIG_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub async fn read_config(dir: &Path) -> Map<String, Value> {
    let text = match tokio::fs::read_to_string(dir.join("config.json")).await {
        Ok(text) => text,
        Err(_) => return Map::new(),
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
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
    let mut config = read_config(dir).await;
    change(&mut config);
    write_config(dir, &config).await?;
    Ok(config)
}

pub async fn save_last_choice(dir: &Path, route: &str, model: &str) -> std::io::Result<()> {
    update_config(dir, |config| {
        config.insert(
            "lastChoice".to_string(),
            serde_json::json!({ "route": route, "model": model }),
        );
    })
    .await?;
    Ok(())
}

/// `GET /api/settings`: the saved model choice and the transparency setting,
/// defaulting the latter to "glance".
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
    Value::Object(out)
}

async fn write_config(dir: &Path, config: &Map<String, Value>) -> std::io::Result<()> {
    tokio::fs::create_dir_all(dir).await?;
    let mut text = serde_json::to_string_pretty(&Value::Object(config.clone()))
        .map_err(std::io::Error::other)?;
    text.push('\n');
    let tmp = dir.join(format!("config.json.{}.tmp", std::process::id()));
    tokio::fs::write(&tmp, text).await?;
    match tokio::fs::rename(&tmp, dir.join("config.json")).await {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            Err(error)
        }
    }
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
}
