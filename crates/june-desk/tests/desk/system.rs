//! What the window shares with other programs. The macOS tests run the
//! system's own programs on the pasteboard for rulers, which holds nothing
//! of the person's.

#[cfg(target_os = "macos")]
use eframe::egui::{Context, Event};
use eframe::egui::{OpenUrl, OutputCommand};
use june_desk::system::{System, is_link};

#[cfg(target_os = "macos")]
use crate::window;

/// The text the toolkit's own clipboard holds after `commands`.
fn own(commands: &[OutputCommand]) -> Option<&str> {
    let mut texts = commands.iter().filter_map(|command| match command {
        OutputCommand::CopyText(text) => Some(text.as_str()),
        _ => None,
    });
    texts.next_back()
}

#[test]
fn the_toolkits_own_clipboard_is_never_empty() {
    // While it is, a paste reaches neither the field nor the system.
    let mut system = System::on("ruler");
    let mut commands = Vec::new();
    system.after(&mut commands);
    let mark = own(&commands).expect("the first frame fills it").to_owned();
    assert!(!mark.is_empty());
    let mut commands = Vec::new();
    system.after(&mut commands);
    assert!(commands.is_empty(), "once is enough: {commands:?}");
}

#[cfg(target_os = "macos")]
#[test]
fn a_paste_brings_what_another_program_copied() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let copied = "Grüße ☕\nand a second line";
    let mut other = Command::new("/usr/bin/pbcopy")
        .args(["-pboard", "ruler"])
        .env("LC_ALL", "en_US.UTF-8")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut words = other.stdin.take().unwrap();
    words.write_all(copied.as_bytes()).unwrap();
    drop(words);
    assert!(other.wait().unwrap().success());

    let mut system = System::on("ruler");
    let mut commands = Vec::new();
    system.after(&mut commands);
    let paste = Event::Paste(own(&commands).unwrap().to_owned());
    let mut events = vec![Event::Text("a".into()), paste.clone()];
    system.before(&mut events);
    let pasted = Event::Paste(copied.into());
    assert_eq!(events, [Event::Text("a".into()), pasted]);

    // What the person copies in the window, others can paste, and so can
    // the window.
    let ctx = Context::default();
    let mut commands = Vec::new();
    window::frame(&ctx, 0.0, Vec::new(), |ui| {
        ui.ctx().copy_text("Zürich".into());
        commands = ui.ctx().output(|output| output.commands.clone());
    });
    system.after(&mut commands);
    let mut events = vec![paste.clone()];
    system.before(&mut events);
    assert_eq!(events, [Event::Paste("Zürich".into())]);

    // An empty clipboard pastes nothing, not what the window keeps there.
    system.after(&mut vec![OutputCommand::CopyText(String::new())]);
    let mut events = vec![paste];
    system.before(&mut events);
    assert_eq!(events, []);
}

#[test]
fn only_a_web_address_opens_outside_the_window() {
    assert!(is_link("https://ollama.com/download"));
    for other in [
        "http://ollama.com/download",
        "file:///etc/passwd",
        "/Applications",
        "-a Terminal",
        "https://",
        "https://a b",
        "https://a\nb",
        "",
    ] {
        assert!(!is_link(other), "{other:?}");
    }
    let open = OutputCommand::OpenUrl(OpenUrl::new_tab("file:///etc/passwd"));
    let mut commands = vec![open];
    System::on("ruler").after(&mut commands);
    assert!(own(&commands).is_some(), "refused without a word to others");
}
