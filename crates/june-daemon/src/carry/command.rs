//! `june export` and `june import`.

use std::fmt::Write as _;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};

use june_runtime::rights;

use super::{LARGEST, Made, Part, TOO_LARGE, make, open, plan, read};
use crate::lock::{LockError, VaultLock};
use crate::{config, paths};

pub const USAGE: &str = "usage: june export FILE [--parts setup,skills] [--vault DIR] [--config-dir DIR]\n       june import FILE [--parts setup,skills] [--use-settings] [--dry-run] [--vault DIR] [--config-dir DIR]";

struct Asked {
    file: PathBuf,
    parts: Vec<Part>,
    vault: Option<PathBuf>,
    config_dir: PathBuf,
    use_settings: bool,
    dry_run: bool,
}

/// Runs `command`, `export` or `import`, and returns what to tell the person.
pub async fn run(command: &str, args: &[String], home: &Path) -> Result<String, String> {
    let imports = command == "import";
    let asked = parse(args, home, imports)?;
    let root = match &asked.vault {
        Some(vault) => Some(vault.clone()),
        None => config::read_vault(&asked.config_dir).await,
    };
    let root = root.ok_or("June knows no vault yet. Name one with --vault DIR.")?;
    if !root.is_dir() {
        return Err(format!("There is no folder {}.", root.display()));
    }
    if imports {
        import(&asked, &root).await
    } else {
        export(&asked, &root, home).await
    }
}

fn parse(args: &[String], home: &Path, imports: bool) -> Result<Asked, String> {
    let mut asked = Asked {
        file: PathBuf::new(),
        parts: Part::ALL.to_vec(),
        vault: None,
        config_dir: paths::default_config_dir(home),
        use_settings: false,
        dry_run: false,
    };
    let folder = |raw: &String| paths::absolute(&paths::expand_home(home, raw));
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--parts" => asked.parts = parts(value()?)?,
            "--vault" => asked.vault = Some(folder(value()?)),
            "--config-dir" => asked.config_dir = folder(value()?),
            "--use-settings" if imports => asked.use_settings = true,
            "--dry-run" if imports => asked.dry_run = true,
            file if !file.starts_with('-') && asked.file.as_os_str().is_empty() => {
                asked.file = folder(arg);
            }
            _ => return Err(format!("unexpected argument\n{USAGE}")),
        }
    }
    if asked.file.as_os_str().is_empty() {
        return Err(USAGE.to_owned());
    }
    Ok(asked)
}

fn parts(names: &str) -> Result<Vec<Part>, String> {
    let part = |name: &str| {
        let known = Part::ALL.into_iter().find(|part| part.name() == name);
        known.ok_or_else(|| {
            format!("`{name}` is no part of a .june file yet. There are setup and skills.")
        })
    };
    names.split(',').map(|name| part(name.trim())).collect()
}

async fn export(asked: &Asked, root: &Path, home: &Path) -> Result<String, String> {
    let settings = config::settings(&asked.config_dir).await;
    let Made {
        bytes,
        skills,
        left_out,
    } = make(root, &settings, home, &asked.parts)?;
    let mut options = rights::options();
    let file = options.write(true).create_new(true).open(&asked.file);
    let mut file = file.map_err(|error| match error.kind() {
        io::ErrorKind::AlreadyExists => format!(
            "{} is there already. June writes over no file: choose another name.",
            asked.file.display()
        ),
        _ => format!("{} cannot be written: {error}", asked.file.display()),
    })?;
    if let Err(error) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
        let _ = std::fs::remove_file(&asked.file);
        return Err(format!(
            "{} cannot be written: {error}",
            asked.file.display()
        ));
    }
    let mut told = format!("Made {}, {} bytes.", asked.file.display(), bytes.len());
    if asked.parts.contains(&Part::Setup) {
        told.push_str("\nSet-up: the last model chosen and June's settings. No keys.");
    }
    if asked.parts.contains(&Part::Skills) {
        let named = if skills.is_empty() {
            "none of your own".to_owned()
        } else {
            skills.join(", ")
        };
        let _ = write!(
            told,
            "\nSkills: {named}. Whoever gets the file can read them."
        );
    }
    if !left_out.is_empty() {
        let _ = write!(told, "\nLeft out: {}.", left_out.join(", "));
    }
    Ok(told)
}

async fn import(asked: &Asked, root: &Path) -> Result<String, String> {
    let shown = asked.file.display();
    let unread = |error: io::Error| format!("{shown} cannot be read: {error}");
    let mut bytes = Vec::new();
    let file = std::fs::File::open(&asked.file).map_err(unread)?;
    file.take(LARGEST + 1)
        .read_to_end(&mut bytes)
        .map_err(unread)?;
    if bytes.len() as u64 > LARGEST {
        return Err(TOO_LARGE.to_owned());
    }
    let carried = read(&bytes)?;
    // What the person never set is not here: a default gives way to the file.
    let saved = serde_json::Value::Object(
        config::load_config(&asked.config_dir)
            .await
            .map_err(unread)?,
    );
    if asked.dry_run {
        let told = plan(&carried, root, &saved, &asked.parts)?.told();
        return serde_json::to_string_pretty(&told).map_err(|error| error.to_string());
    }
    let _lock = VaultLock::acquire(root).map_err(|error| match error {
        LockError::Busy(_) => {
            "June is open with this vault. Close her first. Nothing was changed.".to_owned()
        }
        LockError::Io(error) => format!("Nothing was changed: {error}"),
    })?;
    let plan = plan(&carried, root, &saved, &asked.parts)?;
    let told = told(&plan, asked.use_settings);
    open(&carried, plan, root, &asked.config_dir, asked.use_settings).await?;
    Ok(told)
}

fn told(plan: &super::Plan, use_settings: bool) -> String {
    let mut lines = Vec::new();
    let mut line = |names: &[String], words: &str| {
        if !names.is_empty() {
            lines.push(format!("{words}: {}.", names.join(", ")));
        }
    };
    if let Some(setup) = &plan.setup {
        line(&setup.new, "Settings taken from the file");
        let differ = if use_settings {
            "Settings changed to the file's"
        } else {
            "Settings that differ and stay as they are here (--use-settings takes the file's)"
        };
        line(&setup.differ, differ);
    }
    let arrived: Vec<String> = plan.arrive.keys().cloned().collect();
    line(&arrived, "Skills that arrived, switched off");
    if !arrived.is_empty() {
        lines.push(
            "A skill steers June. Read it first; to switch it on, move its folder from skills-off to skills."
                .to_owned(),
        );
    }
    if lines.is_empty() {
        lines.push("Everything in the file is here already.".to_owned());
    }
    lines.join("\n")
}
