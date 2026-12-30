//! What must not leave in a file made to be shared: a key, or a path that
//! tells the person's account name.

/// How a key begins at the services a person is likely to have one from.
const KEYS: [&str; 13] = [
    "sk-",
    "sk_",
    "gsk_",
    "ghp_",
    "gho_",
    "github_pat_",
    "glpat-",
    "hf_",
    "AKIA",
    "AIza",
    "xoxb-",
    "xoxp-",
    "eyJ",
];
/// Shorter than any of those keys.
const SHORTEST: usize = 20;

/// The first line of `text` that holds such a thing, counted from 1, and what
/// it is. `own` are paths of this computer; without them a path may stay.
pub(super) fn found(text: &str, own: Option<&[String]>) -> Option<(usize, &'static str)> {
    text.lines().enumerate().find_map(|(at, line)| {
        let what = if holds_key(line) {
            "what looks like a key"
        } else if own.is_some_and(|own| holds_path(line, own)) {
            "a path of this computer"
        } else {
            return None;
        };
        Some((at + 1, what))
    })
}

fn holds_key(line: &str) -> bool {
    let is_part = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
    let is_key = |word: &str| {
        word.len() >= SHORTEST
            && word.contains(|c: char| c.is_ascii_digit())
            && KEYS.iter().any(|begin| word.starts_with(begin))
    };
    line.contains("PRIVATE KEY-----") || line.split(|c| !is_part(c)).any(is_key)
}

fn holds_path(line: &str, own: &[String]) -> bool {
    let plain = line.replace('\\', "/").to_lowercase();
    let homes = ["/users/", "/home/"];
    let named = |home: &&str| {
        let mut after = plain.split(*home).skip(1);
        after.any(|rest| rest.starts_with(|c: char| c.is_alphanumeric()))
    };
    homes.iter().any(named) || own.iter().any(|path| line.contains(path.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_or_a_path_is_found_with_its_line_and_plain_words_are_not() {
        let key = format!("sk-{}", "a1".repeat(12));
        let own = ["/srv/vault".to_owned()];
        for (text, line) in [
            (format!("Use this:\n  token={key}."), 2),
            (format!("-----BEGIN {} KEY-----", "PRIVATE"), 1),
            ("one\ntwo\nsee /Users/ada/notes".to_owned(), 3),
            ("C:\\Users\\ada\\notes".to_owned(), 1),
            ("/home/ada".to_owned(), 1),
            ("in /srv/vault/notes".to_owned(), 1),
        ] {
            assert_eq!(
                found(&text, Some(&own)).map(|(at, _)| at),
                Some(line),
                "{text}"
            );
        }
        for text in [
            "Write the brief in five lines. Look in notes/ and ~/June.",
            "An sk-learn model; a sk-this-is-a-long-name-without-figures",
            "Users of June, and the home page at example.com/home/",
        ] {
            assert_eq!(found(text, Some(&own)), None, "{text}");
        }
    }
}
