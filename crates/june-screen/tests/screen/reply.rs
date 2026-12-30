//! What a reply's signs mean, whole and while it comes.

use june_screen::reply::{Kind, Part, read};

/// A part on one line: its kind, then its words with the styles as tags.
fn told(part: &Part) -> String {
    let words = part.runs.iter().map(|run| {
        let style = run.style;
        let tags = [(style.bold, "b"), (style.slanted, "i"), (style.code, "c")];
        let tags: String = tags.iter().filter(|(on, _)| *on).map(|(_, t)| *t).collect();
        match tags.is_empty() {
            true => run.text.clone(),
            false => format!("<{tags}:{}>", run.text),
        }
    });
    let words: String = words.collect();
    match &part.kind {
        Kind::Words => words,
        Kind::Head(level) => format!("h{level} {words}"),
        Kind::Item { mark, depth } => format!("{depth}{mark} {words}"),
        Kind::Code => format!("code {words}"),
    }
}

fn parts(text: &str, live: bool) -> Vec<String> {
    read(text, live).iter().map(told).collect()
}

#[test]
fn a_reply_is_read_for_its_signs() {
    let reply = "# Oslo\nTake **these** with *you*:\n\n1. A __coat__\n   and a hat\n2. Boots\n   - wool `socks`\n   - ***both***\n\nThen:\n```sh\nls *.md **\n```\n| a | b |\n|---|---|\n---\nBye.";
    assert_eq!(
        parts(reply, false),
        [
            "h1 Oslo",
            "Take <b:these> with <i:you>:",
            "01. A <b:coat>\nand a hat",
            "02. Boots",
            "1• wool <c:socks>",
            "1• <bi:both>",
            "Then:",
            "code <c:ls *.md **>",
            "code <c:| a | b |\n|---|---|>",
            "Bye.",
        ]
    );
}

#[test]
fn what_is_no_sign_stays_as_it_is() {
    for text in [
        "2 * 3 * 4 and 2*3*4",
        "my_file_name and __init__py",
        "A star * alone, and **never closed",
        "`never closed",
        "[June](https://example.org)",
        "#5 is no heading, 1.5 no list, -5 no item",
        "",
        "é*",
    ] {
        let whole: String = read(text, false)
            .into_iter()
            .flat_map(|part| part.runs)
            .map(|run| run.text)
            .collect();
        assert_eq!(whole, text);
    }
    assert_eq!(parts(r"\*so\* and \`so\`", false), ["*so* and `so`"]);
    assert_eq!(parts("**a *b* c**", false), ["<b:a ><bi:b><b: c>"]);
    assert_eq!(parts("**a `**` b**", false), ["<b:a ><bc:**><b: b>"]);
}

#[test]
fn a_sign_that_may_yet_be_closed_is_not_shown_while_the_reply_comes() {
    let reply = "Take **two *warm* coats** and `x`.\n- **One**";
    for (end, _) in reply.char_indices() {
        for part in read(&reply[..end], true) {
            let seen: String = part.runs.iter().map(|run| &run.text[..]).collect();
            assert!(!seen.contains(['*', '`']), "{end}: {seen}");
        }
    }
    assert_eq!(parts("Take **tw", true), ["Take <b:tw>"]);
    assert_eq!(parts("Take **tw", false), ["Take **tw"]);
}

#[test]
fn a_reply_full_of_open_signs_is_read_at_once() {
    let text = "*a **b _c `d ".repeat(20_000);
    let from = std::time::Instant::now();
    read(&text, false);
    read(&text, true);
    assert!(from.elapsed().as_secs() < 2, "{:?}", from.elapsed());
}
