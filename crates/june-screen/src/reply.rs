//! A reply as the model wrote it, read for its signs: bold, slanted, code,
//! headings and lists. What is no sign, or is never closed, stays as it is;
//! links and tables stay as they were written, so nothing hides where a link
//! goes.

/// One piece of a reply, under the one before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub kind: Kind,
    pub runs: Vec<Run>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Words,
    /// A heading and its level, 1 the largest.
    Head(u8),
    /// A line of a list: what stands before it, and how deep it lies.
    Item {
        mark: String,
        depth: u8,
    },
    /// Code or a table, whose spaces count.
    Code,
}

/// Words in one style.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub text: String,
    pub style: Style,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Style {
    pub bold: bool,
    pub slanted: bool,
    pub code: bool,
}

/// How deep signs may lie in each other, and lists in lists.
const DEPTH: u8 = 6;

/// The parts of `text`. While it is still coming, `live`, a sign at its end
/// that is open may yet be closed and counts as one.
pub fn read(text: &str, live: bool) -> Vec<Part> {
    // Of two stars the first may be all that has come yet.
    let text = match live {
        true => text.trim_end_matches(['*', '_', '`']),
        false => text,
    };
    let mut reader = Reader::default();
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        let bare = line.trim_start();
        if let Some(fence) = fence(bare) {
            let mut code = Vec::new();
            for line in lines.by_ref() {
                let end = line.trim();
                if end.starts_with(fence) && end.chars().all(|c| fence.starts_with(c)) {
                    break;
                }
                code.push(line);
            }
            reader.code(&code.join("\n"));
        } else if bare.starts_with('|') {
            let mut table = vec![line];
            while let Some(row) = lines.next_if(|row| row.trim_start().starts_with('|')) {
                table.push(row);
            }
            reader.code(&table.join("\n"));
        } else {
            reader.line(line, bare);
        }
    }
    reader.finish(live)
}

fn fence(line: &str) -> Option<&'static str> {
    ["```", "~~~"].into_iter().find(|f| {
        // "```a``` b" is code within a line.
        line.strip_prefix(f)
            .is_some_and(|more| !more.contains(&f[..1]))
    })
}

#[derive(Default)]
struct Reader {
    parts: Vec<(Kind, String)>,
    /// Whether the next line of words goes on in the last part.
    open: bool,
    /// How far in each list around the next line begins.
    lists: Vec<usize>,
}

impl Reader {
    fn code(&mut self, text: &str) {
        self.parts.push((Kind::Code, text.to_owned()));
        self.open = false;
    }

    fn line(&mut self, line: &str, bare: &str) {
        let inside = line.len() - bare.len();
        let bare = bare.trim_end();
        if bare.is_empty() || is_rule(bare) {
            self.open = false;
        } else if let Some((level, words)) = heading(bare) {
            self.lists.clear();
            self.parts.push((Kind::Head(level), words.to_owned()));
            self.open = false;
        } else if let Some((mark, words)) = item(bare) {
            self.lists.retain(|from| *from < inside);
            let depth = self.lists.len().min(usize::from(DEPTH)) as u8;
            self.lists.push(inside);
            self.parts
                .push((Kind::Item { mark, depth }, words.to_owned()));
            self.open = true;
        } else {
            let in_list = matches!(self.parts.last(), Some((Kind::Item { .. }, _)));
            match self.parts.last_mut() {
                Some((_, words)) if self.open && (!in_list || inside > 0) => {
                    words.push('\n');
                    words.push_str(bare);
                }
                _ => {
                    if inside == 0 {
                        self.lists.clear();
                    }
                    self.parts.push((Kind::Words, bare.to_owned()));
                    self.open = true;
                }
            }
        }
    }

    fn finish(self, live: bool) -> Vec<Part> {
        let last = self.parts.len();
        let parts = self.parts.into_iter().enumerate();
        parts
            .map(|(n, (kind, text))| {
                let mut runs = Vec::new();
                match kind {
                    Kind::Code => push(&mut runs, &text, CODE),
                    _ => inline(&text, Style::default(), live && n + 1 == last, 0, &mut runs),
                }
                Part { kind, runs }
            })
            .collect()
    }
}

const CODE: Style = Style {
    bold: false,
    slanted: false,
    code: true,
};

/// A line of three signs or more, which only parts what is around it.
fn is_rule(line: &str) -> bool {
    let signs: Vec<char> = line.chars().filter(|c| !c.is_whitespace()).collect();
    signs.len() > 2 && matches!(signs[0], '-' | '*' | '_') && signs.iter().all(|c| *c == signs[0])
}

fn heading(line: &str) -> Option<(u8, &str)> {
    let words = line.trim_start_matches('#');
    let level = line.len() - words.len();
    let is_head = (1..=6).contains(&level) && words.starts_with(' ');
    is_head.then(|| (level as u8, words.trim_end_matches('#').trim()))
}

fn item(line: &str) -> Option<(String, &str)> {
    let (sign, words) = line.split_once(' ')?;
    if matches!(sign, "-" | "*" | "+" | "•") {
        return Some(("•".to_owned(), words.trim_start()));
    }
    let number = sign.strip_suffix(['.', ')'])?;
    let is_number = (1..=3).contains(&number.len()) && number.bytes().all(|b| b.is_ascii_digit());
    is_number.then(|| (sign.to_owned(), words.trim_start()))
}

fn push(runs: &mut Vec<Run>, text: &str, style: Style) {
    match runs.last_mut() {
        _ if text.is_empty() => {}
        Some(last) if last.style == style => last.text.push_str(text),
        _ => runs.push(Run {
            text: text.to_owned(),
            style,
        }),
    }
}

/// Adds `text` in `style` to `runs`, with the signs in it read.
fn inline(text: &str, style: Style, live: bool, depth: u8, runs: &mut Vec<Run>) {
    let mut at = 0;
    // A sign with no end after one place has none after a later one.
    let mut endless = Vec::new();
    while let Some(sign) = text[at..].chars().next() {
        let rest = &text[at..];
        let next = rest[sign.len_utf8()..].chars().next();
        if sign == '\\' && next.is_some_and(|c| c.is_ascii_punctuation()) {
            push(runs, &rest[1..2], style);
            at += 2;
            continue;
        }
        if !matches!(sign, '`' | '*' | '_') || depth == DEPTH {
            push(runs, &rest[..sign.len_utf8()], style);
            at += sign.len_utf8();
            continue;
        }
        let long = length(rest, sign);
        let before = text[..at].chars().next_back();
        let open = match sign {
            '`' => long,
            _ => long.min(3),
        };
        let after = rest[open..].chars().next();
        let is_open = sign == '`' || opens(sign, open, before, after, live);
        let end = match is_open && !endless.contains(&(sign, open)) {
            true => close(&rest[open..], sign, open),
            false => None,
        };
        let (inner, to) = match end {
            Some(end) => (&rest[open..open + end], open + end + open),
            None if is_open && live => (&rest[open..], rest.len()),
            None => {
                endless.push((sign, open));
                push(runs, &rest[..long], style);
                at += long;
                continue;
            }
        };
        if sign == '`' {
            let code = Style {
                code: true,
                ..style
            };
            push(runs, inner, code);
        } else {
            let more = Style {
                bold: style.bold || open > 1,
                slanted: style.slanted || open != 2,
                ..style
            };
            inline(inner, more, live && end.is_none(), depth + 1, runs);
        }
        at += to;
    }
}

/// How many of `sign` `text` begins with.
fn length(text: &str, sign: char) -> usize {
    text.chars().take_while(|c| *c == sign).count()
}

/// Whether signs between `before` and `after` can begin a style: "2 * 3" and
/// `file_name` do not.
fn opens(sign: char, count: usize, before: Option<char>, after: Option<char>, live: bool) -> bool {
    let in_word = before.is_some_and(char::is_alphanumeric);
    let begins = after.map_or(live, |c| !c.is_whitespace());
    begins && !(in_word && (count == 1 || sign == '_'))
}

/// Where in `text` the style that `count` signs began ends.
fn close(text: &str, sign: char, count: usize) -> Option<usize> {
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let rest = &text[at..];
        if c == sign {
            let long = length(rest, sign);
            let after = rest[long..].chars().next();
            let before = text[..at].chars().next_back();
            let in_word = after.is_some_and(char::is_alphanumeric);
            let ends = match sign {
                '`' => long == count,
                _ => {
                    before.is_some_and(|c| !c.is_whitespace())
                        && !(in_word && (count == 1 || sign == '_'))
                        && long >= count
                        && !(count == 1 && long == 2)
                }
            };
            if ends {
                return Some(at + long - count);
            }
            at += long;
        } else if c == '\\' && sign != '`' {
            at += 1 + rest[1..].chars().next().map_or(0, char::len_utf8);
        } else if c == '`' {
            // A sign within code is none.
            let long = length(rest, c);
            at += long + close(&rest[long..], c, long).map_or(0, |end| end + long);
        } else {
            at += c.len_utf8();
        }
    }
    None
}
