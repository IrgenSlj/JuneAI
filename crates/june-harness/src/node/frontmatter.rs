use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

const FENCE: &str = "---";
const NAME_MAX: usize = 64;
const DESCRIPTION_MAX: usize = 1_024;
const COMPATIBILITY_MAX: usize = 500;
const INDICATORS: &[char] = &['|', '>', '[', '{', '&', '*', '!', '%', '@', '`'];

/// The front matter of a `SKILL.md` file (Agent Skills fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontMatter {
    pub name: String,
    pub description: String,
    pub license: Option<String>,
    pub compatibility: Option<String>,
    pub allowed_tools: Vec<String>,
    pub metadata: BTreeMap<String, String>,
}

/// Why a file's front matter was refused. Line numbers are 1-based lines of
/// the whole file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeError {
    NoFrontMatter,
    Unclosed,
    Unsupported {
        line: usize,
    },
    UnknownField {
        line: usize,
        field: String,
    },
    Duplicate {
        line: usize,
        field: String,
    },
    Missing {
        field: &'static str,
    },
    Invalid {
        field: &'static str,
        reason: &'static str,
    },
}

impl fmt::Display for NodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NodeError::NoFrontMatter => write!(f, "file does not start with a front matter fence"),
            NodeError::Unclosed => write!(f, "front matter has no closing fence"),
            NodeError::Unsupported { line } => {
                write!(f, "line {line}: syntax outside the supported YAML subset")
            }
            NodeError::UnknownField { line, field } => {
                write!(f, "line {line}: unknown field `{field}`")
            }
            NodeError::Duplicate { line, field } => {
                write!(f, "line {line}: duplicate field `{field}`")
            }
            NodeError::Missing { field } => write!(f, "missing field `{field}`"),
            NodeError::Invalid { field, reason } => write!(f, "invalid `{field}`: {reason}"),
        }
    }
}

impl std::error::Error for NodeError {}

/// Parses the front matter and returns it with the body after the closing
/// fence.
pub fn parse(src: &str) -> Result<(FrontMatter, &str), NodeError> {
    let mut rest = src;
    let mut lines: Vec<(usize, &str)> = Vec::new();
    let mut number = 0;
    let mut body = None;
    while !rest.is_empty() {
        let (raw, next) = match rest.find('\n') {
            Some(i) => (&rest[..i], &rest[i + 1..]),
            None => (rest, ""),
        };
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        number += 1;
        rest = next;
        if number == 1 {
            if line != FENCE {
                return Err(NodeError::NoFrontMatter);
            }
        } else if line == FENCE {
            body = Some(rest);
            break;
        } else {
            lines.push((number, line));
        }
    }
    if number == 0 {
        return Err(NodeError::NoFrontMatter);
    }
    let body = body.ok_or(NodeError::Unclosed)?;
    Ok((fields(&lines)?, body))
}

#[derive(Default)]
struct Raw {
    name: Option<String>,
    description: Option<String>,
    license: Option<String>,
    compatibility: Option<String>,
    allowed_tools: Option<String>,
    metadata: BTreeMap<String, String>,
}

fn fields(lines: &[(usize, &str)]) -> Result<FrontMatter, NodeError> {
    let mut raw = Raw::default();
    let mut seen = BTreeSet::new();
    let mut in_map = false;
    for &(line, text) in lines {
        if text.trim().is_empty() || text.trim_start().starts_with('#') {
            continue;
        }
        if text.starts_with('\t') {
            return Err(NodeError::Unsupported { line });
        }
        if text.starts_with(' ') {
            let entry = text
                .strip_prefix("  ")
                .filter(|e| !e.starts_with([' ', '\t']));
            let Some(entry) = entry.filter(|_| in_map) else {
                return Err(NodeError::Unsupported { line });
            };
            let (key, value) = split_pair(entry, line)?;
            if key.is_empty() || key.contains(['"', '\'']) {
                return Err(NodeError::Unsupported { line });
            }
            let value = scalar(value, line)?;
            if raw.metadata.insert(key.to_string(), value).is_some() {
                return Err(NodeError::Duplicate {
                    line,
                    field: key.to_string(),
                });
            }
            continue;
        }
        in_map = false;
        if text.starts_with("- ") || text == "-" {
            return Err(NodeError::Unsupported { line });
        }
        let (key, value) = split_pair(text, line)?;
        let field: &'static str = match key {
            "name" => "name",
            "description" => "description",
            "license" => "license",
            "compatibility" => "compatibility",
            "metadata" => "metadata",
            "allowed-tools" => "allowed-tools",
            _ => {
                return Err(NodeError::UnknownField {
                    line,
                    field: key.to_string(),
                });
            }
        };
        if !seen.insert(field) {
            return Err(NodeError::Duplicate {
                line,
                field: field.to_string(),
            });
        }
        if field == "metadata" {
            if !value.is_empty() {
                return Err(NodeError::Unsupported { line });
            }
            in_map = true;
            continue;
        }
        if value.is_empty() {
            return Err(NodeError::Invalid {
                field,
                reason: "empty",
            });
        }
        let value = scalar(value, line)?;
        match field {
            "name" => raw.name = Some(value),
            "description" => raw.description = Some(value),
            "license" => raw.license = Some(value),
            "compatibility" => raw.compatibility = Some(value),
            _ => raw.allowed_tools = Some(value),
        }
    }
    validate(raw)
}

fn split_pair(text: &str, line: usize) -> Result<(&str, &str), NodeError> {
    let Some(i) = text.find(':') else {
        return Err(NodeError::Unsupported { line });
    };
    let (key, rest) = (&text[..i], &text[i + 1..]);
    if !rest.is_empty() && !rest.starts_with(' ') {
        return Err(NodeError::Unsupported { line });
    }
    Ok((key.trim_end(), rest.trim()))
}

fn scalar(text: &str, line: usize) -> Result<String, NodeError> {
    let unsupported = NodeError::Unsupported { line };
    let Some(first) = text.chars().next() else {
        return Ok(String::new());
    };
    let (out, tail) = match first {
        '\'' => single_quoted(&text[1..]),
        '"' => double_quoted(&text[1..]),
        _ => {
            if INDICATORS.contains(&first) || text.contains(": ") || text.contains(" #") {
                return Err(unsupported);
            }
            return Ok(text.trim_end().to_string());
        }
    }
    .ok_or_else(|| unsupported.clone())?;
    let tail_ok =
        tail.trim().is_empty() || (tail.starts_with(' ') && tail.trim_start().starts_with('#'));
    if tail_ok { Ok(out) } else { Err(unsupported) }
}

fn single_quoted(text: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c != '\'' {
            out.push(c);
        } else if chars.peek().is_some_and(|&(_, n)| n == '\'') {
            chars.next();
            out.push('\'');
        } else {
            return Some((out, &text[i + 1..]));
        }
    }
    None
}

fn double_quoted(text: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = text.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Some((out, &text[i + 1..])),
            '\\' => match chars.next()?.1 {
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                _ => return None,
            },
            _ => out.push(c),
        }
    }
    None
}

fn invalid(field: &'static str, reason: &'static str) -> NodeError {
    NodeError::Invalid { field, reason }
}

fn validate(raw: Raw) -> Result<FrontMatter, NodeError> {
    let name = raw.name.ok_or(NodeError::Missing { field: "name" })?;
    let description = raw.description.ok_or(NodeError::Missing {
        field: "description",
    })?;
    if name.is_empty() || name.chars().count() > NAME_MAX {
        return Err(invalid("name", "must be 1 to 64 characters"));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(invalid("name", "only a-z, 0-9 and hyphen"));
    }
    if name.starts_with('-') || name.ends_with('-') {
        return Err(invalid("name", "must not start or end with a hyphen"));
    }
    if name.contains("--") {
        return Err(invalid("name", "must not contain consecutive hyphens"));
    }
    if description.trim().is_empty() {
        return Err(invalid("description", "empty"));
    }
    if description.chars().count() > DESCRIPTION_MAX {
        return Err(invalid("description", "longer than 1024 characters"));
    }
    if raw
        .compatibility
        .as_ref()
        .is_some_and(|c| c.chars().count() > COMPATIBILITY_MAX)
    {
        return Err(invalid("compatibility", "longer than 500 characters"));
    }
    Ok(FrontMatter {
        name,
        description,
        license: raw.license,
        compatibility: raw.compatibility,
        allowed_tools: raw
            .allowed_tools
            .map(|t| t.split_whitespace().map(str::to_string).collect())
            .unwrap_or_default(),
        metadata: raw.metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(src: &str) -> NodeError {
        parse(src).unwrap_err()
    }

    fn with_name(name: &str) -> String {
        format!("---\nname: {name}\ndescription: d\n---\n")
    }

    #[test]
    fn minimal_file_with_body() {
        let (fm, body) =
            parse("---\nname: pdf\ndescription: Read PDFs\n---\n# Body\ntext\n").unwrap();
        assert_eq!(fm.name, "pdf");
        assert_eq!(fm.description, "Read PDFs");
        assert_eq!(fm.license, None);
        assert!(fm.allowed_tools.is_empty());
        assert!(fm.metadata.is_empty());
        assert_eq!(body, "# Body\ntext\n");
    }

    #[test]
    fn no_body_is_empty() {
        assert_eq!(parse("---\nname: a\ndescription: d\n---").unwrap().1, "");
        assert_eq!(parse("---\nname: a\ndescription: d\n---\n").unwrap().1, "");
    }

    #[test]
    fn all_fields() {
        let src = "---\nname: pdf-tools\ndescription: Work with PDFs\nlicense: MIT\n\
                   compatibility: Needs a shell\nallowed-tools: read  write\tbash\n\
                   metadata:\n  author: june\n  version: 1.2\n---\nbody";
        let (fm, body) = parse(src).unwrap();
        assert_eq!(fm.license.as_deref(), Some("MIT"));
        assert_eq!(fm.compatibility.as_deref(), Some("Needs a shell"));
        assert_eq!(fm.allowed_tools, ["read", "write", "bash"]);
        assert_eq!(fm.metadata["author"], "june");
        assert_eq!(fm.metadata["version"], "1.2");
        assert_eq!(body, "body");
    }

    #[test]
    fn quoted_strings_with_escapes() {
        let src = "---\nname: a\ndescription: \"line\\none \\\"q\\\" \\\\ \\t.\"\nlicense: 'it''s' # note\n\
                   metadata:\n  k: 'x: y'\n---\n";
        let (fm, _) = parse(src).unwrap();
        assert_eq!(fm.description, "line\none \"q\" \\ \t.");
        assert_eq!(fm.license.as_deref(), Some("it's"));
        assert_eq!(fm.metadata["k"], "x: y");
    }

    #[test]
    fn crlf_file() {
        let (fm, body) = parse("---\r\nname: a\r\ndescription: d\r\n---\r\nbody\r\n").unwrap();
        assert_eq!(fm.name, "a");
        assert_eq!(fm.description, "d");
        assert_eq!(body, "body\r\n");
    }

    #[test]
    fn comments_and_blank_lines() {
        let src =
            "---\n# top\n\nname: a\n   # indented comment\ndescription: \"d\" # trailing\n---\n";
        let (fm, _) = parse(src).unwrap();
        assert_eq!(fm.name, "a");
        assert_eq!(fm.description, "d");
        assert_eq!(
            parse("---\nname: a\ndescription: x#y\n---\n")
                .unwrap()
                .0
                .description,
            "x#y"
        );
    }

    #[test]
    fn missing_or_unclosed_fence() {
        assert_eq!(err(""), NodeError::NoFrontMatter);
        assert_eq!(err("name: a\n"), NodeError::NoFrontMatter);
        assert_eq!(err("--- \nname: a\n---\n"), NodeError::NoFrontMatter);
        assert_eq!(err("---\nname: a\ndescription: d\n"), NodeError::Unclosed);
        assert_eq!(err("---"), NodeError::Unclosed);
    }

    #[test]
    fn unknown_and_duplicate_fields() {
        assert_eq!(
            err("---\nname: a\ntags: x\n---\n"),
            NodeError::UnknownField {
                line: 3,
                field: "tags".into()
            }
        );
        assert_eq!(
            err("---\nname: a\ndescription: d\nname: b\n---\n"),
            NodeError::Duplicate {
                line: 4,
                field: "name".into()
            }
        );
        assert_eq!(
            err("---\nname: a\nmetadata:\n  k: 1\n  k: 2\n---\n"),
            NodeError::Duplicate {
                line: 5,
                field: "k".into()
            }
        );
    }

    #[test]
    fn unsupported_syntax() {
        let cases = [
            ("---\nname a\n---\n", 2),
            ("---\nname: a\n\tdescription: d\n---\n", 3),
            ("---\nname: a\n- item\n---\n", 3),
            ("---\nname: a\n  description: d\n---\n", 3),
            ("---\nname: a\nmetadata:\n    k: v\n---\n", 4),
            ("---\nname: a\nmetadata:\n\tk: v\n---\n", 4),
            ("---\nname: a\nmetadata:\n  k\n---\n", 4),
            ("---\nname: a\nmetadata: x\n---\n", 3),
            ("---\nname: a\ndescription: [a, b]\n---\n", 3),
            ("---\nname: a\ndescription: a: b\n---\n", 3),
            ("---\nname: a\ndescription: a #b\n---\n", 3),
            ("---\nname: a\ndescription: \"a\\x\"\n---\n", 3),
            ("---\nname: a\ndescription: \"a\" b\n---\n", 3),
            ("---\nname: a\ndescription: 'a\n---\n", 3),
            ("---\nname: a\ndescription:d\n---\n", 3),
        ];
        for (src, line) in cases {
            assert_eq!(err(src), NodeError::Unsupported { line }, "{src:?}");
        }
    }

    #[test]
    fn block_scalar_is_unsupported() {
        assert_eq!(
            err("---\nname: a\ndescription: >\n  text\n---\n"),
            NodeError::Unsupported { line: 3 }
        );
    }

    #[test]
    fn missing_and_empty_fields() {
        assert_eq!(
            err("---\ndescription: d\n---\n"),
            NodeError::Missing { field: "name" }
        );
        assert_eq!(
            err("---\nname: a\n---\n"),
            NodeError::Missing {
                field: "description"
            }
        );
        assert_eq!(
            err("---\nname: a\ndescription:\n---\n"),
            NodeError::Invalid {
                field: "description",
                reason: "empty"
            }
        );
        assert_eq!(
            err("---\nname: a\ndescription: '  '\n---\n"),
            NodeError::Invalid {
                field: "description",
                reason: "empty"
            }
        );
    }

    #[test]
    fn name_rules() {
        for bad in ["Pdf", "-pdf", "pdf-", "a--b", "a_b", &"a".repeat(65)] {
            assert!(
                matches!(
                    err(&with_name(bad)),
                    NodeError::Invalid { field: "name", .. }
                ),
                "{bad}"
            );
        }
        assert_eq!(parse(&with_name(&"a".repeat(64))).unwrap().0.name.len(), 64);
        assert_eq!(parse(&with_name("a-b-1")).unwrap().0.name, "a-b-1");
    }

    #[test]
    fn description_length_counts_chars() {
        let ok = format!("---\nname: a\ndescription: {}\n---\n", "é".repeat(1_024));
        assert_eq!(parse(&ok).unwrap().0.description.chars().count(), 1_024);
        let long = format!("---\nname: a\ndescription: {}\n---\n", "é".repeat(1_025));
        assert_eq!(
            err(&long),
            NodeError::Invalid {
                field: "description",
                reason: "longer than 1024 characters"
            }
        );
    }

    #[test]
    fn compatibility_length() {
        let ok = format!(
            "---\nname: a\ndescription: d\ncompatibility: {}\n---\n",
            "x".repeat(500)
        );
        assert!(parse(&ok).is_ok());
        let long = format!(
            "---\nname: a\ndescription: d\ncompatibility: {}\n---\n",
            "x".repeat(501)
        );
        assert!(matches!(
            err(&long),
            NodeError::Invalid {
                field: "compatibility",
                ..
            }
        ));
    }

    #[test]
    fn errors_display_one_line() {
        let all = [
            NodeError::NoFrontMatter,
            NodeError::Unclosed,
            NodeError::Unsupported { line: 2 },
            NodeError::UnknownField {
                line: 2,
                field: "x".into(),
            },
            NodeError::Duplicate {
                line: 2,
                field: "x".into(),
            },
            NodeError::Missing { field: "name" },
            NodeError::Invalid {
                field: "name",
                reason: "r",
            },
        ];
        for e in all {
            let text = e.to_string();
            assert!(!text.is_empty() && !text.contains('\n'));
            let _: &dyn std::error::Error = &e;
        }
    }
}
