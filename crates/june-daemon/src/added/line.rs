//! The line by which a person names a program: what it starts, and which
//! folders that needs to read. No shell sees it.

use std::io::Read;
use std::path::{Path, PathBuf};

use crate::paths;

/// Programs that fetch another one and start it, which June lets none do.
const FETCHERS: [&str; 8] = ["npx", "npm", "bunx", "pnpm", "uvx", "uv", "pipx", "docker"];

/// Where programs stand, beside `PATH`, which a window opened from the Finder
/// hardly has.
const PLACES: [&str; 4] = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"];

/// How far above its script a program's own folder may start.
const ABOVE: usize = 4;

/// How the names of scripts end.
const SCRIPTS: [&str; 9] = ["cjs", "js", "mjs", "php", "pl", "py", "rb", "sh", "ts"];

/// What a line starts.
#[derive(Debug, PartialEq)]
pub(super) struct Started {
    pub argv: Vec<String>,
    /// The folders it reads whatever it is asked: its own and its parts'.
    pub reads: Vec<PathBuf>,
    /// The program and its script, whose content June remembers.
    pub files: Vec<PathBuf>,
}

/// The words of `line`, as a shell would part them: a space inside quotes or
/// after a backslash parts nothing. All else is taken as it stands.
fn words(line: &str) -> Result<Vec<String>, String> {
    let mut words: Vec<String> = Vec::new();
    let mut word: Option<String> = None;
    let mut quote = None;
    let mut letters = line.trim().chars();
    while let Some(letter) = letters.next() {
        match (letter, quote) {
            (_, Some(open)) if letter == open => quote = None,
            ('\'' | '"', None) => {
                quote = Some(letter);
                word.get_or_insert_default();
            }
            ('\\', None | Some('"')) => word.get_or_insert_default().extend(letters.next()),
            (_, None) if letter.is_whitespace() => words.extend(word.take()),
            _ => word.get_or_insert_default().push(letter),
        }
    }
    if quote.is_some() {
        return Err("a quote in the line is not closed".to_owned());
    }
    words.extend(word);
    Ok(words)
}

/// Finds what `line` starts, for the person whose folder is `home`.
pub(super) fn read(line: &str, home: &Path) -> Result<Started, String> {
    let argv = words(line)?;
    let mut argv: Vec<String> = argv.iter().map(|word| spelled_out(word, home)).collect();
    let Some(first) = argv.first_mut() else {
        return Err("write the line that starts the program".to_owned());
    };
    let name = first.rsplit('/').next().unwrap_or_default().to_owned();
    if FETCHERS.contains(&name.as_str()) {
        return Err(format!(
            "`{name}` fetches another program and starts it, which June lets none do: install that \
             program first, then name it here"
        ));
    }
    *first = found(first)?;
    if let Some(mut runs) = interpreter(first)? {
        runs.append(&mut argv);
        argv = runs;
    }
    let program = real(Path::new(&argv[0]))?;
    if let Some(inner) = python(&program) {
        argv[0] = text(&inner)?;
    }
    let program = real(Path::new(&argv[0]))?;
    let mut reads = beside(&program, home);
    let mut files = vec![program];
    let script = argv[1..].iter().find(|word| Path::new(word).is_file());
    if let Some(script) = script {
        let script = real(Path::new(script))?;
        reads.push(own_folder(&script, home)?);
        files.push(script);
    } else if let Some(script) = argv[1..].iter().find(|word| is_script(word)) {
        return Err(format!("there is nothing at {script}"));
    }
    reads.sort();
    reads.dedup();
    Ok(Started { argv, reads, files })
}

/// Whether `word` can only be meant as the path of a script.
fn is_script(word: &str) -> bool {
    let kind = Path::new(word).extension().and_then(|kind| kind.to_str());
    word.starts_with('/') && kind.is_some_and(|kind| SCRIPTS.contains(&kind))
}

fn spelled_out(word: &str, home: &Path) -> String {
    match word == "~" || word.starts_with("~/") {
        true => paths::expand_home(home, word)
            .to_string_lossy()
            .into_owned(),
        false => word.to_owned(),
    }
}

/// The full path of the program `name`.
fn found(name: &str) -> Result<String, String> {
    if name.starts_with('/') {
        return match Path::new(name).is_file() {
            true => Ok(name.to_owned()),
            false => Err(format!("there is no program at {name}")),
        };
    }
    if name.contains('/') {
        return Err(format!("write the whole path of `{name}`, from / or ~"));
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let places = std::env::split_paths(&path).chain(PLACES.map(PathBuf::from));
    let mut there = places
        .filter(|place| place.is_absolute())
        .map(|place| place.join(name));
    match there.find(|program| program.is_file()) {
        Some(program) => text(&program),
        None => Err(format!(
            "June found no program called `{name}` on this computer"
        )),
    }
}

/// What runs the program at `path`, if that is a script that says so in its
/// first line.
fn interpreter(path: &str) -> Result<Option<Vec<String>>, String> {
    let mut start = Vec::new();
    let file = std::fs::File::open(path).map_err(|error| format!("{path}: {error}"))?;
    let read = file.take(256).read_to_end(&mut start);
    read.map_err(|error| format!("{path}: {error}"))?;
    let Some(rest) = start.strip_prefix(b"#!") else {
        return Ok(None);
    };
    let line = rest.split(|byte| *byte == b'\n').next().unwrap_or_default();
    let line = String::from_utf8_lossy(line);
    let mut runs: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
    if runs.first().is_some_and(|first| first == "/usr/bin/env") {
        runs.remove(0);
        runs.retain(|word| word != "-S");
    }
    let Some(first) = runs.first_mut() else {
        return Err(format!("{path} does not say what runs it"));
    };
    *first = found(first)?;
    Ok(Some(runs))
}

/// The program that the `python` of a framework starts in its place, which
/// June lets none do.
fn python(program: &Path) -> Option<PathBuf> {
    let version = program.parent()?.parent()?;
    let framework = version.ancestors().nth(2)?;
    let inner = version.join("Resources/Python.app/Contents/MacOS/Python");
    (framework.ends_with("Python.framework") && inner.is_file()).then_some(inner)
}

/// The folders with the parts of `program`.
fn beside(program: &Path, home: &Path) -> Vec<PathBuf> {
    let above = |name: &str| program.ancestors().find(|above| above.ends_with(name));
    if let Some(prefix) = above("Cellar").and_then(Path::parent) {
        let mut parts = ["Cellar", "opt", "lib"]
            .map(|part| prefix.join(part))
            .to_vec();
        let settings = std::fs::read_dir(prefix.join("etc")).into_iter().flatten();
        let settings = settings.flatten().map(|entry| entry.path());
        let shared = |path: &PathBuf| {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            name.starts_with("openssl") || name.starts_with("ca-certificates")
        };
        parts.extend(settings.filter(shared));
        parts.retain(|part| part.is_dir());
        return parts;
    }
    let bin = program.parent().filter(|bin| bin.ends_with("bin"));
    let whole = bin.and_then(Path::parent).filter(|whole| {
        // These hold what other programs and the person keep, too.
        let shared = ["/", "/usr", "/usr/local", "/opt"].map(PathBuf::from);
        !shared.contains(&whole.to_path_buf())
            && **whole != *home
            && **whole != home.join(".local")
            && !home.starts_with(whole)
    });
    whole.map(Path::to_owned).into_iter().collect()
}

/// The folder a script and its parts stand in, which the program reads whole.
fn own_folder(script: &Path, home: &Path) -> Result<PathBuf, String> {
    let above = script.ancestors().skip(1).take(ABOVE);
    let mut above = above.take_while(|folder| !home.starts_with(folder));
    let marked = |folder: &&Path| {
        let marks = ["package.json", "pyproject.toml"];
        marks.iter().any(|mark| folder.join(mark).is_file())
    };
    let folder = match above.find(marked) {
        Some(whole) => whole,
        None => script.parent().unwrap_or(script),
    };
    let everyday = ["Desktop", "Documents", "Downloads", "Library"].map(|name| home.join(name));
    if home.starts_with(folder) || everyday.iter().any(|one| one == folder) {
        return Err(format!(
            "put {} in a folder of its own first: the program can read all that stands beside it",
            script.display()
        ));
    }
    Ok(folder.to_owned())
}

/// The path with every link followed.
pub(super) fn real(path: &Path) -> Result<PathBuf, String> {
    path.canonicalize().map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => format!("there is nothing at {}", path.display()),
        _ => format!("{}: {error}", path.display()),
    })
}

fn text(path: &Path) -> Result<String, String> {
    let text = path.to_str().map(str::to_owned);
    text.ok_or_else(|| format!("{} has a name that June cannot read", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_parts_as_a_shell_would_and_no_shell_reads_it() {
        let parts = |line: &str| words(line).unwrap();
        assert_eq!(parts(" a  b\tc "), ["a", "b", "c"]);
        assert_eq!(
            parts(r#"a 'b "c' "d e" f\ g """#),
            ["a", "b \"c", "d e", "f g", ""]
        );
        assert_eq!(
            parts("a;b $(c) | d > e"),
            ["a;b", "$(c)", "|", "d", ">", "e"]
        );
        assert!(words("a 'b").is_err());
        assert!(words("").unwrap().is_empty());
    }

    #[cfg(unix)] // It asks for a perl.
    #[test]
    fn a_program_that_fetches_another_or_is_not_there_is_refused_in_plain_words() {
        let home = Path::new("/nobody");
        for (line, why) in [
            ("", "write the line"),
            ("npx -y some-server", "install that program first"),
            ("/nowhere/at/all", "no program at"),
            ("perl ~/tool.pl /nowhere", "nothing at /nobody/tool.pl"),
            ("./server", "whole path"),
            ("june-test-is-not-there", "found no program"),
        ] {
            let said = read(line, home).unwrap_err();
            assert!(said.contains(why), "{line}: {said}");
        }
    }

    #[cfg(unix)] // It asks for a perl.
    #[test]
    fn a_script_brings_what_runs_it_and_reads_only_its_own_folder() {
        let dir = std::env::temp_dir().join(format!("june-line-{}", crate::random::hex::<8>()));
        let home = dir.join("home");
        let own = home.join("tool/dist");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::create_dir_all(home.join("Documents")).unwrap();
        let home = home.canonicalize().unwrap();
        let script = home.join("tool/dist/run");
        std::fs::write(&script, "#!/usr/bin/env perl -w\nprint 1;\n").unwrap();
        let started = read("~/tool/dist/run --fast", &home).unwrap();
        let path = script.to_str().unwrap();
        assert!(started.argv[0].ends_with("/perl"), "{started:?}");
        assert_eq!(started.argv[1..], ["-w", path, "--fast"]);
        assert!(started.reads.contains(&home.join("tool/dist")));
        assert_eq!(started.files.last(), Some(&script));

        std::fs::write(home.join("tool/package.json"), "{}").unwrap();
        let started = read("~/tool/dist/run", &home).unwrap();
        assert!(started.reads.contains(&home.join("tool")), "{started:?}");
        assert!(!started.reads.contains(&home), "{started:?}");

        for loose in ["Documents/run", "run"] {
            std::fs::copy(&script, home.join(loose)).unwrap();
            let said = read(&format!("perl ~/{loose}"), &home).unwrap_err();
            assert!(said.contains("a folder of its own"), "{said}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
