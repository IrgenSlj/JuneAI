//! A reminder whose time has come, on a desk that is open: it stands above
//! the field in full until the person presses "Done". Only Unix: June does
//! not know the local time elsewhere yet.

use june_daemon::catalog::Catalog;

use crate::composer::{Desk, shows};
use crate::link::host::{Host, TempDir, scripted};
use crate::window::find;

#[test]
fn a_reminder_shows_in_full_until_the_person_presses_done() {
    let root = TempDir::new();
    let text = "bring the blue folder, the keys of the garden shed and the two signed forms \
                to the office on the second floor before anyone else is there";
    let folder = root.0.join("vault/reminders");
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("2026.md");
    let lines = format!("- [ ] 2026-01-02 09:00 {text}\n- [ ] 2026-01-03 09:00 tea\n");
    std::fs::write(&file, &lines).unwrap();

    let _host = Host::new(&root, Some(scripted(Vec::new())), Catalog::shipped());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "tea"));
    find(&seen, "and 1 more");
    desk.press(find(&seen, "Done").at.center());

    let seen = desk.until(|seen| shows(seen, "anyone else is there"));
    let (card, done) = (
        find(&seen, "anyone else is there").at,
        find(&seen, "Done").at,
    );
    assert!(card.height() > 2.0 * done.height(), "it takes some rows");
    assert!(card.max.x < done.min.x);
    assert!(!shows(&seen, "more"));
    desk.press(done.center());
    desk.until(|seen| !shows(seen, "Done"));
    let ticked = lines.replace("[ ]", "[x]");
    desk.until(|_| std::fs::read_to_string(&file).unwrap() == ticked);
}

#[test]
fn june_says_hello_only_once_nothing_else_waits() {
    let root = TempDir::new();
    let folder = root.0.join("vault/reminders");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("2026.md"), "- [ ] 2026-01-03 09:00 tea\n").unwrap();

    let _host = Host::new(&root, Some(scripted(Vec::new())), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    let seen = desk.until(|seen| shows(seen, "tea"));
    assert!(!shows(&seen, "more") && !shows(&seen, "Hello"));
    desk.press(find(&seen, "Done").at.center());
    desk.until(|seen| shows(seen, "Hello, I am June"));
}
