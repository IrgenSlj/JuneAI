//! Tests of what June saves and tells of habits.

use super::super::tests::Vault;
use super::*;

impl Vault {
    fn save(&self, asked: Value) -> ToolResult {
        save_habit(&self.0, "", &asked, parse_date("2026-12-22"))
    }

    fn read(&self, asked: Value) -> String {
        let result = read_habits(&self.0, &asked, parse_date("2026-12-22"));
        assert!(!result.is_error, "{}", result.content);
        result.content
    }

    fn year(&self) -> std::path::PathBuf {
        self.0.join("habits/2026.md")
    }
}

#[test]
fn an_amount_the_person_did_not_say_is_refused() {
    for (said, amount, wrong) in [
        ("I walked 30 minutes", 45.0, Some("30")),
        ("I drank 1,200 ml", 1.0, Some("1,200")),
        ("I walked 30 minutes", 30.0, None),
        ("I walked 2 hours", 120.0, None),
        ("I ran 5k", 5000.0, None),
        ("I slept 7,5 hours", 7.5, None),
        ("I drank 1,200 ml", 1200.0, None),
        ("I slept from 11 to 7", 8.0, None),
        ("On 24 December I walked an hour", 1.0, None),
        ("I walked for two hours on the 24th", 2.0, None),
        ("I slept until 7:30", 7.5, None),
        ("I walked", 45.0, None),
    ] {
        assert_eq!(not_said(said, amount), wrong, "{said}, {amount}");
    }
    let asked = json!({"habit": "walk", "amount": 45});
    let told = entry("I walked 30 minutes", &asked, parse_date("2026-12-22"));
    assert!(told.err().unwrap().starts_with("They said 30, and no"));
    // A unit alone: the number they said would be lost.
    let today = parse_date("2026-12-22");
    let asked = json!({"habit": "run", "unit": "km"});
    let told = entry("I ran 5 km this morning", &asked, today);
    assert!(told.err().unwrap().contains("They said 5:"));
    assert!(entry("I ran some km", &asked, today).is_ok());
}

#[test]
fn what_is_saved_is_one_line_of_markdown_and_is_added_up() {
    let vault = Vault::new();
    assert_eq!(vault.read(json!({})), "No habit is saved yet.");
    let saved = vault.save(json!({"habit": "Walk", "amount": 30, "unit": "minutes"}));
    assert_eq!(
        saved.content,
        "Saved in the habits file, for Tuesday: 2026-12-22 walk: 30 minutes"
    );
    assert_eq!(
        saved.details,
        Some(json!({
            "said": "saved 2026-12-22 walk: 30 minutes",
            "undo": {"file": "habits/2026.md", "line": "- 2026-12-22 walk: 30 minutes"},
        }))
    );
    for asked in [
        json!({"habit": "walk", "amount": 12.5, "unit": "min", "detail": "min", "day": "2026-12-20"}),
        json!({"habit": "meal", "detail": "salad,\nwith bread"}),
        json!({"habit": "sleep: deep", "amount": 7, "unit": "hours", "day": "2025-12-31"}),
        json!({"habit": "bed", "amount": 1, "unit": "am", "day": "Sunday"}),
    ] {
        assert!(!vault.save(asked).is_error);
    }
    let file = std::fs::read_to_string(vault.year()).unwrap();
    let (_, lines) = file.split_once("each time.\n\n").unwrap();
    assert!(file.starts_with("# Habits 2026\n\n"), "{file}");
    assert_eq!(
        lines,
        "- 2026-12-22 walk: 30 minutes\n- 2026-12-20 walk: 12.5 min\n\
         - 2026-12-22 meal: salad, with bread\n- 2026-12-20 bed: 1 am\n"
    );
    assert_eq!(
        vault.read(json!({"from": "2025-12-01"})),
        "Sums:\n- bed: entries 1, days 1\n- meal: entries 1, days 1\n- sleep deep: entries 1, days 1, total 7 hours\n\
         - walk: entries 2, days 2, total 42.5 minutes\nEntries:\n\
         - 2025-12-31 sleep deep: 7 hours\n- 2026-12-20 walk: 12.5 min\n\
         - 2026-12-20 bed: 1 am\n- 2026-12-22 walk: 30 minutes\n\
         - 2026-12-22 meal: salad, with bread"
    );
}

#[test]
fn the_person_can_correct_the_file_in_any_editor() {
    let vault = Vault::new();
    std::fs::create_dir(vault.0.join("habits")).unwrap();
    let theirs = "My own words.\n* 2026-12-21 Sleep: 7,5 hours\n- 2026-12-21 steps: 9,500\n\
                  - 2026-12-20 sleep: 23:30 to 7:00\n- 2026-12-19 run: 5km, by the sea\n\
                  - buy new shoes\n- 2026-12-18 stretch";
    std::fs::write(vault.year(), theirs).unwrap();
    assert!(!vault.save(json!({"habit": "nap"})).is_error);
    let file = std::fs::read_to_string(vault.year()).unwrap();
    assert_eq!(file, format!("{theirs}\n- 2026-12-22 nap\n"));
    let read = vault.read(json!({}));
    for told in [
        "- sleep: entries 2, days 2, total 7.5 hours\n",
        "- steps: entries 1, days 1, total 9500\n",
        "- run: entries 1, days 1, total 5 km\n",
        "- 2026-12-20 sleep: 23:30 to 7:00\n",
        "- 2026-12-19 run: 5 km, by the sea\n",
        "\n1 lines in the habits files are not in June's form",
    ] {
        assert!(read.contains(told), "{told} in {read}");
    }
}

#[test]
fn a_file_that_is_no_plain_text_hides_no_habit() {
    let vault = Vault::new();
    std::fs::create_dir(vault.0.join(FOLDER)).unwrap();
    std::fs::write(vault.0.join("habits/._2026.md"), b"\xff\n- x\n").unwrap();
    std::fs::write(
        vault.year(),
        b"- 2026-12-21 meal: caf\xe9\n- 2026-12-21 walk: 5 km\n",
    )
    .unwrap();
    let read = vault.read(json!({"habit": "walk"}));
    assert!(read.ends_with("- 2026-12-21 walk: 5 km"), "{read}");
}

#[test]
fn one_cup_and_two_cups_are_three() {
    let vault = Vault::new();
    std::fs::create_dir(vault.0.join(FOLDER)).unwrap();
    let theirs = "- 2026-12-21 coffee: 1 cup\n- 2026-12-22 coffee: 2 Cups\n\
                  - 2026-12-22 run: 5 km\n- 2026-12-22 run: 20 minutes\n";
    std::fs::write(vault.year(), theirs).unwrap();
    let read = vault.read(json!({}));
    for sum in [
        "days 2, total 3 cups\n",
        "days 1, total 5 km, total 20 minutes\n",
    ] {
        assert!(read.contains(sum), "{read}");
    }
}

#[test]
fn a_question_finds_the_habit_by_its_name_and_days() {
    let vault = Vault::new();
    for (habit, day) in [("walking", 20), ("sleep", 20), ("walk", 22)] {
        let day = format!("2026-12-{day}");
        assert!(!vault.save(json!({"habit": habit, "day": day})).is_error);
    }
    let read = vault.read(json!({"habit": "Walk", "from": "2026-12-01"}));
    assert!(
        read.contains("walking") && !read.contains("sleep"),
        "{read}"
    );
    let read = vault.read(json!({"from": "2026-12-20", "to": "2026-12-21"}));
    assert!(!read.contains("2026-12-22"), "{read}");
    let sunday = vault.read(json!({"habit": "sleep", "from": "last week"}));
    assert!(sunday.contains("2026-12-20 sleep"), "{sunday}");
    for word in ["last", "ever", "All", ""] {
        let ever = vault.read(json!({"habit": "sleep", "from": word}));
        assert_eq!(ever, vault.read(json!({"habit": "sleep"})), "{word}");
    }
    let last = vault.read(json!({"habit": "sleep", "from": "this week"}));
    assert!(last.contains("on Sunday: 2026-12-20 sleep"), "{last}");
    let last = vault.read(json!({"habit": "sleep", "from": "today"}));
    assert!(last.ends_with("The last before them, on Sunday: 2026-12-20 sleep"));
    let none = vault.read(json!({"habit": "swim", "from": "2026-12-01"}));
    assert!(none.ends_with("Habits with entries: sleep, walk, walking."));
    for _ in 0..LISTED {
        assert!(
            !vault
                .save(json!({"habit": "water", "amount": 0.1}))
                .is_error
        );
    }
    let many = vault.read(json!({}));
    assert!(
        many.contains("water: entries 40, days 1, total 4\n"),
        "{many}"
    );
    assert!(many.contains("The newest 40 entries:") && !many.contains("- 2026-12-20"));
}

#[test]
fn june_never_says_it_saved_what_it_did_not() {
    let vault = Vault::new();
    let long = "a".repeat(SHORT + 1);
    for asked in [
        json!({"habit": "swim", "day": "2026-12-23"}),
        json!({"habit": "swim", "day": "someday"}),
        json!({"habit": "swim", "amount": -1}),
        json!({"habit": " : "}),
        json!({"habit": long}),
    ] {
        let result = vault.save(asked.clone());
        assert!(result.is_error && result.details.is_none(), "{asked}");
        assert!(result.content.starts_with("Nothing was saved."), "{asked}");
    }
    assert!(save_habit(&vault.0, "", &json!({"habit": "swim"}), None).is_error);
    assert!(!vault.0.join("habits").exists());
}

#[cfg(unix)] // Elsewhere June does not know today, so no year's file.
#[test]
fn june_says_that_it_cannot_write_the_file() {
    use crate::need::Level;

    let vault = Vault::new();
    assert_eq!(need(&vault.0).level, Level::Ready);
    let year = format!("habits/{:04}.md", civil_date(today().unwrap()).0);
    std::fs::create_dir_all(vault.0.join(year)).unwrap();
    let lacks = need(&vault.0);
    assert_eq!(lacks.level, Level::Limited);
    assert!(lacks.words().unwrap().contains("I can still answer"));
    let refused = save_habit(&vault.0, "", &json!({"habit": "swim"}), today());
    assert!(
        refused
            .content
            .starts_with("Nothing was saved: June cannot write")
    );
}
#[test]
fn a_time_of_day_is_no_amount() {
    let time = |said, amount, unit| time_of_day(said, amount, unit);
    for (said, amount, is) in [
        ("I walked 30 minutes today and slept at 1am.", 1.0, "at 1am"),
        ("Slept at 1 a.m. again", 1.0, "at 1 am"),
        ("went to bed at 1:30", 1.5, "at 1:30"),
        ("I slept until 7.", 7.0, "until 7"),
        ("Up at 7 o'clock!", 7.0, "at 7 o'clock"),
        ("11pm bed", 11.0, "11pm"),
    ] {
        assert_eq!(time(said, amount, "hours").as_deref(), Some(is), "{said}");
    }
    for (said, amount) in [
        ("Slept 6 hours, from 1am.", 6.0),
        ("Slept from 11pm to 7am.", 8.0),
        ("I walked 1 hour at 1am.", 1.0),
        ("I walked an hour at 1am.", 1.0),
        ("Ran at 7 km an hour", 7.0),
        ("Drank 300ml at 3", 300.0),
    ] {
        assert_eq!(time(said, amount, "hours"), None, "{said}");
    }
    let vault = Vault::new();
    let asked = json!({"habit": "sleep", "amount": 1, "unit": "hour"});
    let today = parse_date("2026-12-22");
    let saved = save_habit(&vault.0, "I slept at 1am.", &asked, today);
    assert!(
        saved.content.ends_with("sleep: at 1am"),
        "{}",
        saved.content
    );
}
#[test]
fn what_others_did_is_no_habit_of_theirs() {
    let vault = Vault::new();
    let today = parse_date("2026-12-22");
    let save = |said: &str, asked: Value| save_habit(&vault.0, said, &asked, today);
    for (said, habit) in [
        ("It rained all morning.", "rain"),
        ("My sister has a new job.", "sister"),
        ("Tom is turning forty this year.", "tom"),
        ("My train was late again.", "train"),
    ] {
        let result = save(said, json!({"habit": habit, "detail": said}));
        assert!(result.is_error && result.content.contains("not something they did"));
    }
    for (said, habit) in [
        ("I meditated today.", "meditate"),
        ("Did my stretches", "stretch"),
        ("My lunch was soup", "meal"),
        ("My walk was lovely", "walk"),
    ] {
        assert!(!save(said, json!({"habit": habit})).is_error, "{said}");
    }
    // With a number it is counted, and so is a habit they have saved.
    let chess = json!({"habit": "chess", "amount": 2, "unit": "games"});
    assert!(!save("My chess tonight: 2 games", chess).is_error);
    assert!(!save("My chess was fun", json!({"habit": "chess"})).is_error);
}

#[test]
fn what_another_person_did_is_not_saved_even_with_a_number() {
    let vault = Vault::new();
    let of = |said: &str, habit: &str| {
        let asked = json!({"habit": habit, "amount": 10, "unit": "hours"});
        save_habit(&vault.0, said, &asked, parse_date("2026-12-22"))
    };
    for said in [
        "My brother slept ten hours.",
        "She slept ten hours.",
        "His wife slept 10 hours.",
    ] {
        assert_eq!(of(said, "sleep").content, ANOTHERS, "{said}");
    }
    for said in [
        "My sleep was ten hours.",
        "My brother and I slept ten hours.",
        "My brother let me sleep ten hours.",
        "The night was good, ten hours.",
    ] {
        assert!(!of(said, "sleep").is_error, "{said}");
    }
}

#[test]
fn a_past_day_that_they_named_is_never_lost() {
    let today = parse_date("2026-12-24"); // A Thursday.
    let day = |said: &str, asked: Value| {
        let vault = Vault::new();
        let result = save_habit(&vault.0, said, &asked, today);
        assert!(!result.is_error, "{said}: {}", result.content);
        result.content
    };
    let run = || json!({"habit": "run", "amount": 5, "unit": "km"});
    for (said, date) in [
        ("Yesterday I ran 5 km.", "2026-12-23"),
        ("Ran 5 km the day before yesterday", "2026-12-22"),
        ("I ran 5 km on Sunday.", "2026-12-20"),
        ("Sunday: ran 5 km", "2026-12-20"),
        ("I ran 5 km last Thursday", "2026-12-17"),
        // Today, or no one day.
        ("I ran 5 km.", "2026-12-24"),
        ("I ran 5 km today, yesterday I rested.", "2026-12-24"),
        ("Ran 5 km this morning, not like on Sunday", "2026-12-24"),
        ("Ran 5 km, more than yesterday", "2026-12-24"),
        ("Ran 5 km, the first time since Sunday", "2026-12-24"),
        ("Did my Sunday run, 5 km", "2026-12-24"),
    ] {
        let told = day(said, run());
        assert!(told.contains(&format!(": {date} run")), "{said}: {told}");
    }
    // The model also fills in today; another day that it read stays.
    let mut asked = run();
    asked["day"] = json!("today");
    assert!(day("Yesterday I ran 5 km.", asked.clone()).contains(": 2026-12-23 run"));
    asked["day"] = json!("2026-12-01");
    assert!(day("Yesterday I ran 5 km.", asked.clone()).contains(": 2026-12-01 run"));
    asked["day"] = json!("the day before yesterday");
    assert!(day("Ran 5 km two days ago", asked).contains(": 2026-12-22 run"));
}

#[test]
fn a_day_without_a_habit_is_no_day_of_it() {
    let vault = Vault::new();
    std::fs::create_dir(vault.0.join(FOLDER)).unwrap();
    let lines = "- 2026-12-19 run: 5 km\n- 2026-12-20 run: 0 km\n- 2026-12-21 run: 0\n";
    std::fs::write(vault.year(), lines).unwrap();
    let read = vault.read(json!({"habit": "run"}));
    assert!(
        read.contains("- run: entries 3, days 1, days without it 2, total 5 km\n"),
        "{read}"
    );
    let last = vault.read(json!({"habit": "run", "from": "today"}));
    assert!(
        last.ends_with("on Saturday: 2026-12-19 run: 5 km"),
        "{last}"
    );
}

#[test]
fn a_zero_that_nobody_said_is_left_out() {
    let vault = Vault::new();
    let today = parse_date("2026-12-22");
    let soup = json!({"habit": "meal", "amount": 0, "unit": "none", "detail": "soup"});
    let saved = save_habit(&vault.0, "Had soup for dinner.", &soup, today).content;
    assert!(saved.ends_with("meal: soup"), "{saved}");
    let none = json!({"habit": "coffee", "amount": 0, "unit": "cups"});
    let saved = save_habit(&vault.0, "No coffee today!", &none, today).content;
    assert!(saved.ends_with("coffee: 0 cups"), "{saved}");
}

#[test]
fn hours_stay_hours_whatever_the_model_worked_out() {
    let saved = |said: &str, amount: f64, unit: &str| {
        let asked = json!({"habit": "gym", "amount": amount, "unit": unit});
        entry(said, &asked, parse_date("2026-12-22"))
            .unwrap()
            .to_string()
    };
    let two = "2026-12-22 gym: 2 hours";
    assert_eq!(saved("Two hours at the gym", 120.0, "hours"), two);
    assert_eq!(saved("I was at the gym for 2 hours", 120.0, "hours"), two);
    assert_eq!(saved("two hours at the gym today", 2.0, "minutes"), two);
    assert_eq!(saved("Two hours at the gym", 2.0, "hours"), two);
    // The same length in the other unit is right, and so is a sum.
    let same = "2026-12-22 gym: 120 minutes";
    assert_eq!(saved("Two hours at the gym", 120.0, "minutes"), same);
    let sum = saved("one hour and thirty minutes at the gym", 90.0, "minutes");
    assert_eq!(sum, "2026-12-22 gym: 90 minutes");
    let half = saved("two and a half hours at the gym", 2.5, "hours");
    assert_eq!(half, "2026-12-22 gym: 2.5 hours");
}
