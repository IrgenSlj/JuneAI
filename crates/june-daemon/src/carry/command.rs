//! `june export` and `june import`.

use std::fmt::Write as _;
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};

use june_runtime::rights;

use super::{LARGEST_LOCKED, Part, TOO_LARGE, age, check, make, open, plan, read, unlock};
use crate::lock::{LockError, VaultLock};
use crate::{config, paths};

pub const USAGE: &str = "usage: june export FILE [--parts setup,skills,memories,conversations] [--lock] [--vault DIR] [--config-dir DIR]\n       june import FILE [--parts ...] [--use-settings] [--compact] [--dry-run] [--vault DIR] [--config-dir DIR]\n\nMemories, which are me/, notes/, habits/ and reminders/, and conversations go only with --lock and only if named. --compact takes only the title and the days of each conversation. --lock asks for a pass phrase, or reads it from standard input. Without the phrase nobody opens the file again, June neither. Other programs that read the age format open it with the phrase.";

struct Asked {
    file: PathBuf,
    parts: Vec<Part>,
    vault: Option<PathBuf>,
    config_dir: PathBuf,
    use_settings: bool,
    dry_run: bool,
    compact: bool,
    lock: bool,
}

/// Runs `command`, `export` or `import`, and returns what to tell the person.
/// `ask` gets the pass phrase from them, at the words it is given.
pub async fn run(
    command: &str,
    args: &[String],
    home: &Path,
    ask: impl AsyncFn(&'static str) -> Result<String, String>,
) -> Result<String, String> {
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
        import(&asked, &root, ask).await
    } else {
        export(&asked, &root, home, ask).await
    }
}

fn parse(args: &[String], home: &Path, imports: bool) -> Result<Asked, String> {
    let mut asked = Asked {
        file: PathBuf::new(),
        parts: if imports {
            Part::ALL.to_vec()
        } else {
            Part::PLAIN.to_vec()
        },
        vault: None,
        config_dir: paths::default_config_dir(home),
        use_settings: false,
        dry_run: false,
        compact: false,
        lock: false,
    };
    let folder = |raw: &String| paths::absolute(&paths::expand_home(home, raw));
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--parts" => asked.parts = Part::all_in(value()?)?,
            "--vault" => asked.vault = Some(folder(value()?)),
            "--config-dir" => asked.config_dir = folder(value()?),
            "--use-settings" if imports => asked.use_settings = true,
            "--compact" if imports => asked.compact = true,
            "--lock" if !imports => asked.lock = true,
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

async fn export(
    asked: &Asked,
    root: &Path,
    home: &Path,
    ask: impl AsyncFn(&'static str) -> Result<String, String>,
) -> Result<String, String> {
    let settings = config::settings(&asked.config_dir).await;
    let mut made = make(root, &settings, home, &asked.parts)?;
    let (skills, left_out) = (
        std::mem::take(&mut made.skills),
        std::mem::take(&mut made.left_out),
    );
    let (memories, conversations) = (made.memories, made.conversations);
    let mut phrase = None;
    if asked.lock {
        let first = ask("Pass phrase for the file (typing is hidden): ").await?;
        if ask("The same once more: ").await? != first {
            return Err("No file was made: the two phrases differ.".to_owned());
        }
        phrase = Some(first);
    }
    let bytes = made.shut(phrase.as_deref())?;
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
        let opens = if asked.lock {
            "has the phrase"
        } else {
            "gets the file"
        };
        let _ = write!(told, "\nSkills: {named}. Whoever {opens} can read them.");
    }
    if let Some(memories) = memories {
        let _ = write!(told, "\nMemories: {memories} files.");
    }
    if let Some(conversations) = conversations {
        let _ = write!(told, "\nConversations: {conversations}.");
    }
    if asked.lock {
        told.push_str("\nLocked. Without the pass phrase nobody opens it again.");
    }
    if !left_out.is_empty() {
        let _ = write!(told, "\nLeft out: {}.", left_out.join(", "));
    }
    Ok(told)
}

async fn import(
    asked: &Asked,
    root: &Path,
    ask: impl AsyncFn(&'static str) -> Result<String, String>,
) -> Result<String, String> {
    let shown = asked.file.display();
    let unread = |error: io::Error| format!("{shown} cannot be read: {error}");
    let mut bytes = Vec::new();
    let file = std::fs::File::open(&asked.file).map_err(unread)?;
    file.take(LARGEST_LOCKED + 1)
        .read_to_end(&mut bytes)
        .map_err(unread)?;
    if bytes.len() as u64 > LARGEST_LOCKED {
        return Err(TOO_LARGE.to_owned());
    }
    let mut carried = if age::is_locked(&bytes) {
        let phrase = ask("Pass phrase of the file (typing is hidden): ").await?;
        check(&unlock(&bytes, &phrase)?)?
    } else {
        read(&bytes)?
    };
    if asked.compact {
        carried.compact();
    }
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
    if let Some(meets) = &plan.memories {
        let mut line = |names: &[String], words: &str| {
            if !names.is_empty() {
                lines.push(format!("{words}: {}.", names.join(", ")));
            }
        };
        line(&meets.new, "Memories that arrived");
        line(
            &meets.differ,
            "Notes that arrived beside another of their name, as \"(from file)\"",
        );
        if meets.new.iter().any(|name| name.starts_with("me/")) {
            lines.push(
                "What the file says of you in me/ ends with \"(from file)\". June uses such a line once you take those words away or tell her the same."
                    .to_owned(),
            );
        }
    }
    if let Some(met) = &plan.conversations {
        for (ids, words) in [
            (&met.new, "new here"),
            (&met.longer, "that go on where the one here ended"),
            (
                &met.parted,
                "that went another way than the one here, beside it as \"(from file)\"",
            ),
            (&met.erased, "erased here, and left out"),
        ] {
            if !ids.is_empty() {
                lines.push(format!("Conversations {words}: {}.", ids.len()));
            }
        }
    }
    if lines.is_empty() {
        lines.push("Everything in the file is here already.".to_owned());
    }
    lines.join("\n")
}
