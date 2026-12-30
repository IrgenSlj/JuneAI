//! What is saved, changed, moved and taken out at the person's word, and put
//! back by "Undo": each case looks at the files.

use june_agent::Call;
use serde_json::json;

use super::super::tests::Vault;
use super::super::{Run, out, take_back, tools};
use super::*;

const HEAD: &str = "# Habits 2026\n\nmine\n\n";

/// A vault with a few things in it.
fn full() -> Vault {
    let vault = Vault::new();
    for (file, text) in [
        (
            "habits/2026.md",
            format!(
                "{HEAD}- 2026-12-20 walk: 20 minutes, by the sea\n- 2026-12-21 meal: soup\n\
                 - 2026-12-22 walk: 30 minutes\n- 2026-12-22 sleep: 6 hours\n"
            ),
        ),
        (
            "reminders/2099.md",
            "# Reminders 2099\n\n- [ ] 2099-03-02 09:00 call the dentist\n\
             - [ ] 2099-03-03 18:00 buy milk\n"
                .to_owned(),
        ),
        (
            "notes/2026-12-22-bike-lock.md",
            "# Bike lock\n\nThe code is 4711.\n".to_owned(),
        ),
        (
            "notes/2026-12-20-boiler.md",
            "# Boiler\n\nIt is old.\nThe code is E4.\n".to_owned(),
        ),
    ] {
        let path = vault.0.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    vault
}

/// Every file with its text.
fn all(vault: &Vault) -> Vec<(String, String)> {
    let mut all = Vec::new();
    for folder in ["habits", "notes", "reminders"] {
        for entry in std::fs::read_dir(vault.0.join(folder)).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap();
            all.push((vault::relative_path(&vault.0, &path), text));
        }
    }
    all.sort();
    all
}

fn call(vault: &Vault, said: &str, name: &str, asked: Value) -> ToolResult {
    let tool = tools().into_iter().find(|(def, _)| def.spec().name == name);
    let (_, run): (_, Run) = tool.unwrap();
    let call = Call {
        id: "c1".into(),
        name: name.into(),
        arguments: asked,
    };
    run(&vault.0, said, &call)
}

/// Does it, sees `file` hold `gone` no more and `new` once, and presses "Undo"
/// twice: the first puts every byte back, the second does nothing.
fn holds_and_goes_back(said: &str, name: &str, asked: Value, file: &str, gone: &str, new: &str) {
    let vault = full();
    let before = all(&vault);
    let result = call(&vault, said, name, asked);
    assert!(!result.is_error, "{said}: {}", result.content);
    let text = std::fs::read_to_string(vault.0.join(file)).unwrap_or_default();
    assert!(!text.contains(gone), "{said}: {text}");
    assert!(
        new.is_empty() || text.matches(new).count() == 1,
        "{said}: {text}"
    );
    let undo = &result.details.unwrap()["undo"];
    assert!(take_back(&vault.0, undo).unwrap(), "{said}");
    assert_eq!(all(&vault), before, "{said}");
    assert!(!take_back(&vault.0, undo).unwrap(), "{said}: only once");
    assert_eq!(all(&vault), before, "{said}");
}

#[test]
fn a_change_leaves_one_line_and_undo_brings_the_old_one_back() {
    let habits = "habits/2026.md";
    let walk = json!({"habit": "walk", "amount": 45, "unit": "minutes"});
    for (said, asked, gone, new) in [
        (
            "Change my walk to 45 minutes",
            walk.clone(),
            "walk: 30",
            "2026-12-22 walk: 45 minutes\n",
        ),
        // The day in the model's own guess, which they did not name.
        (
            "Can you correct the walk? It was 45 minutes.",
            json!({"habit": "walking", "amount": 45, "day": "today"}),
            "walk: 30",
            "2026-12-22 walk: 45 minutes\n",
        ),
        // Their own words beside it stay.
        (
            "Change the walk of 2026-12-20 to 45 minutes",
            json!({"habit": "walk", "amount": 45, "day": "2026-12-20"}),
            "walk: 20",
            "2026-12-20 walk: 45 minutes, by the sea\n",
        ),
        // No word for a change, but both numbers.
        (
            "Actually the walk was 45 minutes, not 30.",
            json!({"habit": "walk", "amount": 45, "unit": "minutes"}),
            "walk: 30",
            "2026-12-22 walk: 45 minutes\n",
        ),
        (
            "The walk was not 30 but 45 minutes",
            json!({"habit": "walk", "amount": 45, "day": "today"}),
            "walk: 30",
            "2026-12-22 walk: 45 minutes\n",
        ),
        (
            "Please change my meal to salad",
            json!({"habit": "meal", "detail": "salad"}),
            "soup",
            "2026-12-21 meal: salad\n",
        ),
        // Only the day is new.
        (
            "Move my walk to 2026-12-19",
            json!({"habit": "walk", "amount": 30, "unit": "minutes", "day": "2026-12-19"}),
            "2026-12-22 walk",
            "2026-12-19 walk: 30 minutes\n",
        ),
    ] {
        holds_and_goes_back(said, habits::SAVE, asked, habits, gone, new);
    }
}

#[test]
fn june_corrects_a_number_itself_where_only_one_entry_can_be_meant() {
    let vault = full();
    let look = |said: &str| first_look(&vault.0, said).map(|call| call.arguments);
    let walk = json!({"habit": "walk", "amount": 45.0, "day": "2026-12-22"});
    let sleep = json!({"habit": "sleep", "amount": 7.0, "day": "2026-12-22"});
    for (said, asked) in [
        ("Actually the walk was 45 minutes, not 30.", &walk),
        ("It was 45 minutes, not 30", &walk),
        ("No, my walk was not 30 but 45 minutes!", &walk),
        ("Sorry, it was not 6 but 7 hours.", &sleep),
    ] {
        assert_eq!(look(said).as_ref(), Some(asked), "{said}");
        holds_and_goes_back(
            said,
            habits::SAVE,
            asked.clone(),
            "habits/2026.md",
            if asked == &walk {
                "walk: 30"
            } else {
                "sleep: 6"
            },
            if asked == &walk {
                "walk: 45 minutes\n"
            } else {
                "sleep: 7 hours\n"
            },
        );
    }
    for said in [
        // Not of a habit, or not surely.
        "The flight takes 7 hours, not 6.",
        "The meeting is at 7, not 6.",
        "It was 7, not 6.",
        // Not what is saved, or a day of its own.
        "The walk was 45 minutes, not 60.",
        "The walk yesterday was 45 minutes, not 30.",
        // An older walk, which June would have to guess.
        "The walk was 45 minutes, not 20.",
        "Was the walk 45 minutes, not 30?",
        "Save a walk of 45 minutes, not 30.",
        "The walk was 45 or 50 minutes, not 30.",
        "I did not walk.",
    ] {
        assert_eq!(look(said), None, "{said}");
    }
}

#[test]
fn a_correction_needs_the_number_that_is_saved() {
    let vault = full();
    let before = all(&vault);
    let walk = json!({"habit": "walk", "amount": 45, "unit": "minutes"});
    let result = call(
        &vault,
        "I walked 45 minutes, not 60 as planned.",
        habits::SAVE,
        walk,
    );
    assert!(
        result.is_error && result.content.contains("Do they want"),
        "{}",
        result.content
    );
    let out = json!({"what": "walk"});
    let result = call(
        &vault,
        "The walk was 45 minutes, not 30.",
        out::TAKE_OUT,
        out,
    );
    assert!(result.content.contains("save_habit"), "{}", result.content);
    assert_eq!(all(&vault), before);
}

#[test]
fn words_after_a_note_without_a_full_stop_get_one_stop_not_two() {
    let paint = "# Bike lock\n\nthe paint is white, two buckets";
    for text in [
        "the paint is white, two buckets. also a small brush.",
        "the paint is white, two buckets, also a small brush.",
        "the paint is white, two buckets also a small brush.",
        "also a small brush.",
    ] {
        let vault = full();
        let file = vault.0.join("notes/2026-12-22-bike-lock.md");
        std::fs::write(&file, format!("{paint}\n")).unwrap();
        let asked = json!({"title": "Bike lock", "text": text});
        call(
            &vault,
            "Add to that note: also a small brush.",
            notes::SAVE,
            asked,
        );
        let held = std::fs::read_to_string(&file).unwrap();
        assert_eq!(held, format!("{paint}. also a small brush.\n"), "{text}");
    }
}

#[test]
fn words_are_added_to_a_note_whichever_way_the_model_gives_them() {
    let (lock, boiler) = (
        "notes/2026-12-22-bike-lock.md",
        "notes/2026-12-20-boiler.md",
    );
    let said = "Add to that note: it opens on the left";
    for text in [
        "It opens on the left.",
        "The code is 4711. It opens on the left.",
        "The code is 4711.\nIt opens on the left.",
    ] {
        let asked = json!({"title": "Bike lock", "text": text});
        let new = "\n\nThe code is 4711. It opens on the left.\n";
        holds_and_goes_back(said, notes::SAVE, asked, lock, "4711.\nIt", new);
    }
    // The request itself, as a small model copies it.
    let request = "Add a spare key to the bike note too.";
    for text in [request.to_owned(), format!("The code is 4711. {request}")] {
        let asked = json!({"title": "Bike lock", "text": text});
        let new = "The code is 4711. A spare key.\n";
        holds_and_goes_back(request, notes::SAVE, asked, lock, "Add", new);
    }
    // One sentence that holds the old one takes its place.
    let asked =
        json!({"title": "Bike lock", "text": "The code is 4711, and it opens on the left."});
    let new = "\n\nThe code is 4711, and it opens on the left.\n";
    holds_and_goes_back(said, notes::SAVE, asked, lock, "4711.", new);
    // A longer note keeps every line of theirs.
    let asked = json!({"title": "Boiler", "text": "Call Ana."});
    let new = "It is old.\nThe code is E4.\nCall Ana.\n";
    let said = "Please add Call Ana to the boiler note";
    holds_and_goes_back(said, notes::SAVE, asked, boiler, "nothing", new);

    let vault = full();
    let before = all(&vault);
    let again = json!({"title": "Bike lock", "text": "The code is 4711."});
    let result = call(&vault, said, notes::SAVE, again);
    assert!(
        result.content.contains("reads so already"),
        "{}",
        result.content
    );
    assert_eq!(all(&vault), before);
    // These ask for a note of its own.
    for said in ["Add a note: Call Ana", "Add to my notes that Ana called"] {
        let asked = json!({"title": "Boiler", "text": "Call Ana."});
        assert!(!call(&vault, said, notes::SAVE, asked).is_error, "{said}");
    }
    assert_eq!(all(&vault).len(), before.len() + 2);
}

#[test]
fn a_line_moved_to_another_years_file_and_back_is_never_lost() {
    let vault = full();
    let last = vault.0.join("habits/2026.md");
    std::fs::write(&last, "- 2026-01-01 walk: 30 minutes\n").unwrap();
    let asked = json!({"habit": "walk", "day": "2025-12-31"});
    let moved = call(&vault, "Move my walk to 2025-12-31", habits::SAVE, asked);
    assert!(!moved.is_error, "{}", moved.content);
    let text = std::fs::read_to_string(vault.0.join("habits/2025.md")).unwrap();
    assert!(text.ends_with("- 2025-12-31 walk: 30 minutes\n"));
    assert_eq!(std::fs::read_to_string(&last).unwrap(), "");
    assert!(take_back(&vault.0, &moved.details.unwrap()["undo"]).unwrap());
    let back = std::fs::read_to_string(&last).unwrap();
    assert_eq!(back, "- 2026-01-01 walk: 30 minutes\n");
}

#[test]
fn a_reminder_moves_with_what_they_left_out_unchanged() {
    let file = "reminders/2099.md";
    let set = |text: &str, at: &str| json!({"text": text, "at": at});
    for (said, asked, gone, new) in [
        (
            "Move the dentist reminder to 10",
            set("dentist", "10"),
            "09:00",
            "- [ ] 2099-03-02 10:00 call the dentist\n",
        ),
        (
            "Can you push the dentist to 2099-03-05?",
            set("call the dentist", "2099-03-05"),
            "2099-03-02",
            "- [ ] 2099-03-05 09:00 call the dentist\n",
        ),
        (
            "Change the milk reminder to buy oat milk",
            set("buy oat milk", ""),
            "buy milk",
            "- [ ] 2099-03-03 18:00 buy oat milk\n",
        ),
    ] {
        holds_and_goes_back(said, reminders::SET, asked, file, gone, new);
    }
}

#[test]
fn a_note_of_one_line_changes_and_a_longer_one_is_theirs() {
    let asked = json!({"title": "Bike lock", "text": "The code is 1234."});
    holds_and_goes_back(
        "Change the bike lock code to 1234",
        notes::SAVE,
        asked,
        "notes/2026-12-22-bike-lock.md",
        "4711",
        "# Bike lock\n\nThe code is 1234.\n",
    );
    let vault = full();
    let before = all(&vault);
    let asked = json!({"title": "Boiler", "text": "The code is E5."});
    let refused = call(&vault, "Change the boiler code to E5", notes::SAVE, asked);
    assert!(
        refused.content.contains("several lines"),
        "{}",
        refused.content
    );
    assert_eq!(all(&vault), before);
}

#[test]
fn one_thing_is_taken_out_at_their_word_and_put_back_in_its_place() {
    let (habits, reminders) = ("habits/2026.md", "reminders/2099.md");
    let lock = "notes/2026-12-22-bike-lock.md";
    for (said, what, file, gone, new) in [
        ("Delete my walk", "walk", habits, "walk: 30", ""),
        (
            "I did not have soup. Take that out.",
            "soup",
            habits,
            "soup",
            "",
        ),
        (
            "Delete the reminder to buy milk.",
            "buy milk",
            reminders,
            "milk",
            "",
        ),
        ("Cancel the dentist", "dentist", reminders, "dentist", ""),
        (
            "Delete the note about the bike lock.",
            "bike lock",
            lock,
            "4711",
            "",
        ),
        (
            "Mark the dentist reminder as done.",
            "dentist reminder",
            reminders,
            "- [ ] 2099-03-02",
            "- [x] 2099-03-02 09:00 call the dentist\n",
        ),
    ] {
        let asked = json!({ "what": what });
        holds_and_goes_back(said, "take_out", asked, file, gone, new);
    }
}

#[test]
fn an_answer_to_junes_question_takes_out_the_one_they_mean() {
    let asked = json!({"what": "bike lock note"});
    let lock = "notes/2026-12-22-bike-lock.md";
    let said = "The one about the bike.";
    holds_and_goes_back(said, out::TAKE_OUT, asked.clone(), lock, "4711", "");
    // Two fit the model's words; theirs are in the text of one.
    let vault = full();
    for (name, text) in [("code", "It is E4."), ("man", "His name is Piet.")] {
        let file = format!("notes/2026-12-28-cellar-{name}.md");
        std::fs::write(vault.0.join(file), format!("# Cellar {name}\n\n{text}\n")).unwrap();
    }
    let cellar = json!({"what": "cellar note"});
    let open = call(
        &vault,
        "Delete the cellar note",
        out::TAKE_OUT,
        cellar.clone(),
    );
    assert!(open.content.contains("2 fit"), "{}", open.content);
    let taken = call(&vault, "The one about Piet.", out::TAKE_OUT, cellar);
    assert!(taken.content.contains("cellar-man"), "{}", taken.content);
    assert!(!vault.0.join("notes/2026-12-28-cellar-man.md").exists());
    assert!(vault.0.join("notes/2026-12-28-cellar-code.md").exists());
    for said in [
        "The one I like is the bike.",
        "The bike lock is a good one.",
    ] {
        let refused = call(&full(), said, out::TAKE_OUT, asked.clone());
        assert!(refused.content.contains("did not ask"), "{said}");
    }
}

#[test]
fn where_june_cannot_be_sure_it_changes_nothing_and_says_what_to_ask() {
    let walk = json!({"habit": "walk", "amount": 45});
    for (said, name, asked, told) in [
        (
            "I walked 45 minutes to work.",
            "take_out",
            json!({"what": "walk"}),
            "did not ask",
        ),
        (
            "Cancel all my reminders.",
            "take_out",
            json!({"what": "reminders"}),
            "one thing at a time",
        ),
        (
            "Delete my swim",
            "take_out",
            json!({"what": "swim"}),
            "No note",
        ),
        (
            "Cancel a reminder please",
            "take_out",
            json!({"what": "reminder"}),
            "These are set",
        ),
        ("Delete my walk", habits::SAVE, walk, "call take_out"),
        (
            "Change my swim to 2 km",
            habits::SAVE,
            json!({"habit": "swim", "amount": 2, "unit": "km"}),
            "No entry of swim",
        ),
        (
            "Move the taxes reminder to 10",
            reminders::SET,
            json!({"text": "taxes", "at": "10"}),
            "No reminder fits",
        ),
    ] {
        let vault = full();
        let before = all(&vault);
        let refused = call(&vault, said, name, asked);
        assert!(refused.is_error, "{said}: {}", refused.content);
        assert!(
            refused.content.contains(told),
            "{said}: {}",
            refused.content
        );
        assert_eq!(all(&vault), before, "{said}");
    }
}

#[test]
fn of_two_on_one_day_the_number_they_name_decides() {
    let vault = full();
    let file = vault.0.join("habits/2026.md");
    let two = format!("{HEAD}- 2026-12-22 walk: 30 minutes\n- 2026-12-22 walk: 10 minutes\n");
    std::fs::write(&file, &two).unwrap();
    let change = |said: &str| {
        let asked = json!({"habit": "walk", "amount": 45, "unit": "minutes"});
        call(&vault, said, habits::SAVE, asked)
    };
    let asked = change("Change my walk to 45 minutes");
    assert!(
        asked.is_error && asked.content.contains("2 fit:"),
        "{}",
        asked.content
    );
    assert_eq!(std::fs::read_to_string(&file).unwrap(), two);
    assert!(!change("Change my walk from 10 to 45 minutes").is_error);
    let text = std::fs::read_to_string(&file).unwrap();
    assert_eq!(text, two.replace("10 minutes", "45 minutes"));
}

#[test]
fn a_reminder_to_change_something_is_a_new_one() {
    for said in [
        "Remind me to change the bulb on 2099-01-02 at 9:00",
        "Remind me on 2099-01-02 at 9:00 to call them and cancel the order",
    ] {
        let vault = full();
        let asked = json!({"text": "the bulb or the order", "at": "2099-01-02 9:00"});
        let set = call(&vault, said, reminders::SET, asked);
        assert!(
            set.content.starts_with("Reminder set for"),
            "{said}: {}",
            set.content
        );
    }
}
