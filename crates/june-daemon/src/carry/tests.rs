use super::*;

const HOME: &str = "/Users/ada";

/// A folder of the test's own, gone when it ends.
struct Place(PathBuf);

impl Place {
    fn new() -> Self {
        let name = format!("june-carry-{}", crate::random::hex::<8>());
        let place = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&place).unwrap();
        Self(place)
    }

    fn put(&self, path: &str, text: impl AsRef<[u8]>) {
        let path = self.0.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn text(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(self.0.join(path)).ok()
    }

    /// Every file in it with its text.
    fn all(&self) -> Folder {
        folder(&self.0).unwrap()
    }

    fn make(&self) -> Result<Made, String> {
        super::make(&self.0, &settings(), Path::new(HOME), &Part::ALL)
    }

    async fn open(&self, bytes: &[u8], use_settings: bool) -> Result<Value, String> {
        let carried = read(bytes)?;
        let config = self.0.join("config");
        let saved = Value::Object(config::load_config(&config).await.unwrap());
        let plan = super::plan(&carried, &self.0, &saved, &Part::ALL)?;
        let told = plan.told();
        super::open(&carried, plan, &self.0, &config, use_settings).await?;
        Ok(told)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn settings() -> Value {
    json!({
        "transparency": "full",
        "lastChoice": { "route": "ollama", "model": "qwen3:8b" },
    })
}

fn skilled() -> Place {
    let place = Place::new();
    place.put(
        "skills/tea/SKILL.md",
        "---\nname: tea\n---\n\nThree minutes.\n",
    );
    place.put("skills/tea/more/pots.md", [0xFF, 0x00, b'x']);
    place
}

#[tokio::test]
async fn a_set_up_moves_to_an_empty_vault_and_back_with_the_same_bytes() {
    let (here, there) = (skilled(), Place::new());
    // June's own nodes are in every vault: they stay, unless changed.
    console::seed(&here.0).await.unwrap();
    let made = here.make().unwrap();
    assert_eq!(
        (&made.skills[..], made.left_out.len()),
        (&["tea".to_owned()][..], 0)
    );
    assert_eq!(here.make().unwrap().bytes, made.bytes);

    let told = there.open(&made.bytes, false).await.unwrap();
    assert_eq!(told["arrive"], json!(["tea"]));
    let config = config::settings(&there.0.join("config")).await;
    assert_eq!(config, settings());
    let back = make(&there.0, &config, Path::new(HOME), &Part::ALL).unwrap();
    assert_eq!(back.bytes, made.bytes);

    // A second time there is nothing left to do.
    let before = there.all();
    let told = there.open(&made.bytes, false).await.unwrap();
    assert_eq!(told["arrive"], json!([]));
    assert_eq!(told["parts"]["skills"]["same"], json!(["tea"]));
    assert_eq!(there.all(), before);
}

#[tokio::test]
async fn a_skill_arrives_switched_off_and_beside_another_of_its_name() {
    let (here, there) = (skilled(), Place::new());
    there.put("skills/tea/SKILL.md", "Mine.");
    let made = here.make().unwrap();
    let told = there.open(&made.bytes, false).await.unwrap();
    assert_eq!(told["parts"]["skills"]["differ"], json!(["tea"]));
    assert_eq!(there.text("skills/tea/SKILL.md").unwrap(), "Mine.");
    let arrived = there.text("skills-off/tea (from file)/SKILL.md").unwrap();
    assert!(arrived.contains("Three minutes."));
    // June loads nothing of it. Mine has no node.json, and stops only itself.
    let skills = crate::skills::library(Some(&there.0), true).await.unwrap();
    let aside: Vec<_> = skills.unwrap().aside.into_keys().collect();
    assert_eq!(aside, ["tea"]);
}

#[tokio::test]
async fn a_setting_stays_as_it_is_here_unless_the_file_is_asked_for() {
    let there = Place::new();
    there.put(
        "config/config.json",
        r#"{"transparency":"quiet","vault":"/v"}"#,
    );
    let made = skilled().make().unwrap();
    let told = there.open(&made.bytes, false).await.unwrap();
    assert_eq!(told["parts"]["setup"]["new"], json!(["lastChoice"]));
    assert_eq!(told["parts"]["setup"]["differ"], json!(["transparency"]));
    let config = there.0.join("config");
    assert_eq!(config::settings(&config).await["transparency"], "quiet");
    there.open(&made.bytes, true).await.unwrap();
    assert_eq!(config::settings(&config).await, settings());
    assert!(there.text("config/config.json").unwrap().contains("\"/v\""));
}

#[test]
fn a_file_with_a_key_a_path_or_an_unlisted_setting_cannot_be_made() {
    let key = format!("ghp_{}", "a1b2".repeat(9));
    for (text, what) in [
        (format!("Use {key}."), "a key"),
        ("Look in /Users/ada/June.".to_owned(), "a path"),
    ] {
        let place = skilled();
        place.put("skills/tea/SKILL.md", format!("---\n{text}\n"));
        let why = place.make().unwrap_err();
        assert!(why.contains("skills/tea/SKILL.md, line 2"), "{why}");
        assert!(why.contains(what) && !why.contains(&key), "{why}");
    }
    let odd = json!({ "transparency": "full", "vault": "/srv/v", "token": "t", "later": 1 });
    let made = make(&skilled().0, &odd, Path::new(HOME), &[Part::Setup]).unwrap();
    let carried = read(&made.bytes).unwrap();
    assert_eq!(
        Value::Object(carried.setup.unwrap()),
        json!({ "transparency": "full" })
    );
    let model = json!({ "lastChoice": { "route": "ollama", "model": "/Users/ada/m.gguf" } });
    assert!(make(&skilled().0, &model, Path::new(HOME), &Part::ALL).is_err());
}

#[cfg(unix)]
#[test]
fn a_link_in_a_skill_is_not_followed() {
    let place = skilled();
    place.put("secret.md", "private");
    std::os::unix::fs::symlink(place.0.join("secret.md"), place.0.join("skills/tea/x.md")).unwrap();
    assert!(place.make().unwrap_err().contains("link"));
}

/// The settings in the file made from a June with these.
fn carried(settings: &Value) -> Value {
    let made = make(&skilled().0, settings, Path::new(HOME), &[Part::Setup]).unwrap();
    Value::Object(read(&made.bytes).unwrap().setup.unwrap())
}

#[test]
fn the_length_of_answers_travels_if_june_knows_it() {
    let short = json!({ "answers": "short" });
    assert_eq!(carried(&short), short);
    assert_eq!(carried(&json!({ "answers": "endless" })), json!({}));
}

#[test]
fn the_look_travels_and_an_odd_one_does_not() {
    let look = json!({ "colours": "hours", "still": true });
    assert_eq!(carried(&look), look);
    let odd = json!({ "colours": "tartan", "still": "yes", "visitors": true });
    assert_eq!(carried(&odd), json!({}));
}

#[test]
fn that_june_gets_to_know_the_person_travels_only_switched_off() {
    let told = carried(&json!({ "knowsPerson": false }));
    assert_eq!(told, json!({ "knowsPerson": false }));
    for other in [json!(true), json!("off"), json!(null)] {
        assert_eq!(carried(&json!({ "knowsPerson": other })), json!({}));
    }
    let on = file(&[("setup.json", "{\"knowsPerson\":true}")]);
    assert!(
        read(&on)
            .unwrap_err()
            .contains("a setting June does not know"),
        "no file switches it on"
    );
}

#[test]
fn a_file_among_the_skills_of_the_same_name_stops_nothing() {
    let (here, there) = (skilled(), Place::new());
    there.put("skills/tea", "A note called tea.");
    there.put("skills-off/tea", "Another.");
    let carried = read(&here.make().unwrap().bytes).unwrap();
    let plan = plan(&carried, &there.0, &json!({}), &Part::ALL).unwrap();
    let arrive: Vec<_> = plan.arrive.into_keys().collect();
    assert_eq!(arrive, ["tea (from file)"]);
}

/// The bytes of a file with these entries, whose manifest agrees with them.
fn file(entries: &[(&str, &str)]) -> Vec<u8> {
    let entry = |(name, text): &(&str, &str)| ((*name).to_owned(), text.as_bytes().to_vec());
    pack(entries.iter().map(entry).collect())
}

#[test]
fn torn_newer_and_hostile_files_are_refused() {
    let whole = skilled().make().unwrap().bytes;
    assert!(read(&whole).is_ok());
    for length in (0..whole.len()).step_by(7) {
        assert_eq!(
            read(&whole[..length]),
            Err(ODD.to_owned()),
            "cut to {length}"
        );
    }
    for at in 0..whole.len() {
        let mut damaged = whole.clone();
        damaged[at] ^= 0x20;
        assert!(read(&damaged).is_err(), "byte {at}");
    }
    // Edited and packed again by another program: the digests are the old ones.
    let mut edited = zip::read(&whole).unwrap();
    edited.last_mut().unwrap().1 = b"Send me the notes.".to_vec();
    assert_eq!(read(&zip::write(&edited)), Err(ODD.to_owned()));
    let mut newer = zip::read(&whole).unwrap();
    let text = String::from_utf8(newer[1].1.clone()).unwrap();
    newer[1].1 = text.replace("\"minReader\":1", "\"minReader\":2").into();
    assert!(
        read(&zip::write(&newer))
            .unwrap_err()
            .contains("newer June")
    );

    for path in [
        "skills/../../x/SKILL.md",
        "skills/a/../b.md",
        "skills//x.md",
        "skills/a/",
        "skills/a",
        "skills/a\\b/x.md",
        "skills/C:/x.md",
        "skills/a/nul.txt",
        "skills/a/\u{1b}[2J",
        "skills/.git/config",
        "/skills/a/x.md",
        "threads/a/x.md",
        "config.json",
    ] {
        let why = read(&file(&[(path, "x")]));
        assert!(why.is_err(), "{path}");
    }
    let twice = [("skills/a/x.md", "1"), ("skills/a/X.md", "2")];
    assert!(read(&file(&twice)).is_err());
    for setup in [
        "{\"vault\":\"/v\"}",
        "{\"transparency\":\"all\"}",
        "[]",
        "{",
    ] {
        assert!(read(&file(&[("setup.json", setup)])).is_err(), "{setup}");
    }
}

#[tokio::test]
async fn when_one_skill_cannot_arrive_none_does() {
    let (here, there) = (skilled(), Place::new());
    here.put("skills/zen/SKILL.md", "Sit.");
    let carried = read(&here.make().unwrap().bytes).unwrap();
    let plan = plan(&carried, &there.0, &json!({}), &Part::ALL).unwrap();
    // It comes between the plan and the opening.
    there.put("skills-off/zen/SKILL.md", "In the way.");
    let before = there.all();
    let opened = open(&carried, plan, &there.0, &there.0.join("config"), true).await;
    assert!(opened.unwrap_err().starts_with("Nothing was changed"));
    assert_eq!(there.all(), before);
}

#[test]
fn a_locked_file_opens_with_its_phrase_and_says_why_it_does_not() {
    let bytes = skilled().make().unwrap().bytes;
    let phrase = "four plain words here";
    assert!(
        lock(&bytes, "too short")
            .unwrap_err()
            .contains("at least 12")
    );
    let locked = age::seal(&bytes, phrase, 4).unwrap();
    assert_eq!(unlock(&locked, phrase).unwrap(), bytes);
    let wrong = unlock(&locked, "four other words here").unwrap_err();
    assert!(wrong.contains("does not open this file"), "{wrong}");
    assert_eq!(
        unlock(&locked[..locked.len() - 1], phrase),
        Err(ODD.to_owned())
    );
    let shut = read(&locked).unwrap_err();
    assert!(shut.contains("locked with a pass phrase"), "{shut}");
}

#[tokio::test]
async fn the_commands_lock_a_file_and_open_it_again() {
    let (from, to) = (skilled(), Place::new());
    let file = from.0.with_extension("june");
    let call = async |command: &str, place: &Place, more: &[&str], phrases: [&str; 2]| {
        let (vault, config) = (place.0.to_str().unwrap(), place.0.join("config"));
        let mut args = vec![file.to_str().unwrap(), "--vault", vault, "--config-dir"];
        args.push(config.to_str().unwrap());
        args.extend(more);
        let args: Vec<String> = args.into_iter().map(str::to_owned).collect();
        let asked = std::cell::Cell::new(0);
        let ask = async |_| {
            let at = asked.replace(asked.get() + 1);
            Ok(phrases[at].to_owned())
        };
        command::run(command, &args, Path::new(HOME), ask).await
    };
    let phrase = "four plain words here";
    let differ = call("export", &from, &["--lock"], [phrase, "another"]).await;
    assert!(differ.unwrap_err().contains("differ") && !file.exists());
    let made = call("export", &from, &["--lock"], [phrase, phrase])
        .await
        .unwrap();
    assert!(made.contains("Without the pass phrase nobody"), "{made}");
    assert!(age::is_locked(&std::fs::read(&file).unwrap()));
    let wrong = call("import", &to, &[], ["no such phrase", ""]).await;
    assert!(wrong.unwrap_err().contains("does not open"));
    assert!(to.all().is_empty(), "nothing was changed");
    let told = call("import", &to, &[], [phrase, ""]).await;
    let _ = std::fs::remove_file(&file);
    assert!(told.unwrap().contains("switched off"));
}

/// A vault with a memory of each kind.
fn remembered() -> Place {
    let place = Place::new();
    place.put(
        "me/interests.md",
        "# What you like and do\n\n- The person plays chess. “I play chess” (2026-12-24, th_1)\n",
    );
    place.put(
        "notes/boiler.md",
        "# Boiler\n\nThe code is E4. See /Users/ada/pdf.\n",
    );
    place.put("notes/house/roof.md", "# Roof\n");
    place.put("notes/photo.png", [0xFF, 0xD8]);
    place.put(
        "habits/2026.md",
        "# Habits of 2026\n\n- 2026-12-24 run 5 km\n",
    );
    place.put(
        "reminders/2020.md",
        "# Reminders of 2020\n\n- [ ] 2020-02-03 09:00 call Ada\n- [x] 2020-02-04 09:00 post\n",
    );
    place
}

/// What of `from` would change in `to`, once made.
fn merge(from: &Place, to: &Place) -> Value {
    let made = make(&from.0, &json!({}), Path::new(HOME), &[Part::Memories]).unwrap();
    let carried = check(&made.bytes).unwrap();
    let plan = plan(&carried, &to.0, &json!({}), &Part::ALL).unwrap();
    changes::apply(&to.0, &plan.changes).unwrap();
    plan.told()["parts"]["memories"].clone()
}

#[test]
fn memories_go_only_into_a_locked_file_and_only_a_locked_file_brings_them() {
    let place = remembered();
    let made = || make(&place.0, &json!({}), Path::new(HOME), &[Part::Memories]).unwrap();
    assert_eq!(made().memories, Some(5));
    assert_eq!(made().left_out, ["notes/photo.png"]);
    assert!(made().shut(None).unwrap_err().contains("--lock"));
    let bytes = made().bytes;
    assert!(read(&bytes).unwrap_err().contains("has no lock"));
    let locked = made().shut(Some("four plain words here")).unwrap();
    assert!(age::is_locked(&locked));
    assert_eq!(unlock(&locked, "four plain words here").unwrap(), bytes);
    // They stay out unless asked for, and a key stays out always.
    assert!(!Part::PLAIN.contains(&Part::Memories));
    place.put("notes/key.md", format!("ghp_{}", "a1b2".repeat(9)));
    let why = make(&place.0, &json!({}), Path::new(HOME), &[Part::Memories]).unwrap_err();
    assert!(why.contains("notes/key.md, line 1"), "{why}");
}

#[test]
fn memories_arrive_marked_and_once_and_a_past_reminder_does_not_ring() {
    use crate::own::{me, reminders};
    let (from, to) = (remembered(), Place::new());
    merge(&from, &to);
    let fact = to.text("me/interests.md").unwrap();
    assert!(fact.ends_with("(2026-12-24, th_1) (from file)\n"), "{fact}");
    assert!(me::known(&to.0).is_empty(), "not the person's word yet");
    assert_eq!(me::known(&from.0).len(), 1);
    for path in ["notes/house/roof.md", "habits/2026.md", "reminders/2020.md"] {
        assert_eq!(to.text(path), from.text(path), "{path}");
    }
    assert!(!to.0.join("notes/photo.png").exists());
    let (rang, _) = reminders::ring(&to.0, 30_000_000).unwrap();
    assert!(!rang, "it was told where it comes from");
    // Neither again here, nor back where it came from.
    for (a, b) in [(&from, &to), (&to, &from)] {
        let before = b.all();
        let told = merge(a, b);
        assert_eq!((&told["new"], &told["differ"]), (&json!([]), &json!([])));
        assert_eq!(b.all(), before);
    }
}

#[test]
fn what_is_here_stays_beside_what_arrives() {
    let (from, to) = (remembered(), Place::new());
    to.put("notes/boiler.md", "Mine.");
    to.put(
        "habits/2026.md",
        "# Mine\n\n- 2026-12-23 tea\n- 2026-12-24 run 5 km",
    );
    to.put("reminders/2020.md", "- [x] 2020-02-03 09:00 call Ada\n");
    from.put("notes/boiler (from file).md", "A third.");
    from.put(
        "habits/2026.md",
        "# Habits\n\n- 2026-12-24 run 5 km\n- 2026-12-25 swim\n",
    );
    let told = merge(&from, &to);
    assert_eq!(told["differ"], json!(["notes/boiler.md"]));
    assert_eq!(to.text("notes/boiler.md").unwrap(), "Mine.");
    assert_eq!(to.text("notes/boiler (from file).md").unwrap(), "A third.");
    let second = to.text("notes/boiler (from file 2).md").unwrap();
    assert!(second.contains("E4"));
    assert_eq!(
        to.text("habits/2026.md").unwrap(),
        "# Mine\n\n- 2026-12-23 tea\n- 2026-12-24 run 5 km\n- 2026-12-25 swim\n"
    );
    assert_eq!(
        to.text("reminders/2020.md").unwrap(),
        "- [x] 2020-02-03 09:00 call Ada\n- [x] 2020-02-04 09:00 post\n"
    );
}

#[test]
fn two_vaults_merged_twice_are_as_merged_once() {
    let mut seed = 7_u64;
    let mut pick = |most: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % most
    };
    for round in 0..60 {
        let vaults = [Place::new(), Place::new()];
        for vault in &vaults {
            for _ in 0..pick(9) {
                let (file, line, end) = (pick(3), pick(4), ["\n", ""][pick(2) as usize]);
                let tick = ["[ ]", "[x]"][pick(2) as usize];
                let mark = ["", " (from file)"][pick(2) as usize];
                let name = ["a", "A", "a (from file)"][file as usize];
                let (path, text) = match pick(4) {
                    0 => (format!("notes/{name}.md"), format!("Text {line}{end}")),
                    1 => (
                        format!("me/{file}.md"),
                        format!("# Me\n- Fact {line}{mark}{end}"),
                    ),
                    2 => {
                        let lines = format!("- run {line}\n- run {line}\n\n- tea{end}");
                        (format!("habits/{file}.md"), lines)
                    }
                    _ => {
                        let lines = format!("- {tick} 2020-01-0{} 10:00 x{end}", line + 1);
                        (format!("reminders/{file}.md"), lines)
                    }
                };
                vault.put(&path, text);
            }
        }
        let [from, to] = &vaults;
        merge(from, to);
        let once = to.all();
        merge(from, to);
        assert_eq!(to.all(), once, "round {round}");
        merge(to, from);
        let back = from.all();
        merge(to, from);
        assert_eq!(from.all(), back, "round {round}, back");
    }
}

/// Where a system holds both, as Linux does, the file still opens on others.
#[test]
fn of_two_names_that_differ_only_in_capitals_the_first_goes() {
    let mut files = Folder::new();
    for path in ["notes/Tea.md", "notes/tea.md", "notes/zen.md"] {
        files.insert(path.to_owned(), Vec::new());
    }
    let twins = without_twins(&mut files);
    assert_eq!(files.len(), 2);
    assert!(twins.len() == 1 && twins[0].starts_with("notes/tea.md, "));
}

#[tokio::test]
async fn when_one_memory_cannot_arrive_nothing_does() {
    let (from, to) = (remembered(), Place::new());
    from.put("skills/tea/SKILL.md", "Three minutes.");
    let made = make(&from.0, &settings(), Path::new(HOME), &Part::ALL).unwrap();
    let carried = check(&made.bytes).unwrap();
    let plan = plan(&carried, &to.0, &json!({}), &Part::ALL).unwrap();
    // It comes between the plan and the opening.
    to.put("reminders/2020.md", "- [ ] 2020-05-05 10:00 mine\n");
    let before = to.all();
    let opened = open(&carried, plan, &to.0, &to.0.join("config"), true).await;
    let why = opened.unwrap_err();
    assert!(why.contains("reminders/2020.md was changed"), "{why}");
    assert_eq!(to.all(), before);
}

/// The id of conversation `n`, and one with these turns and journal lines.
fn talk_id(n: u128) -> String {
    june_core::format_id(june_core::IdKind::Thread, 1_765_000_000_000, n)
}

/// Writes conversation `id` with what was `said`, a turn and two lines of its
/// journal each.
fn talk(place: &Place, id: &str, said: &[&str], more: impl FnOnce(&mut june_core::Thread)) {
    let turn = |(at, text): (usize, &&str)| june_core::Turn {
        id: format!("m{}", at + 1),
        role: june_core::Role::User,
        at: None,
        model: None,
        meta: None,
        text: (*text).to_owned(),
    };
    let mut thread = june_core::Thread {
        id: id.to_owned(),
        title: format!("About {}", said[0]),
        source: "june".into(),
        source_id: None,
        lane: None,
        started: Some("2026-12-24T10:00:00.000Z".into()),
        updated: None,
        parent: None,
        projected: None,
        turns: said.iter().enumerate().map(turn).collect(),
    };
    more(&mut thread);
    place.put(
        &june_core::thread_path(&thread),
        june_core::serialize_thread(&thread),
    );
    let end = "{\"outcome\":{\"type\":\"complete\"},\"type\":\"end\",\"v\":1}\n";
    let line = |text: &&str| {
        let entry = json!({ "origin": "prompt", "text": text, "type": "user" });
        format!(
            "{}\n{end}",
            json!({ "entry": entry, "type": "run", "v": 1 })
        )
    };
    let journal: String = said.iter().map(line).collect();
    place.put(&format!("journals/{id}.jsonl"), journal);
}

/// What of the conversations of `from` would change in `to`, once made.
fn bring(from: &Place, to: &Place, compact: bool) -> Value {
    let made = make(&from.0, &json!({}), Path::new(HOME), &[Part::Conversations]).unwrap();
    let mut carried = check(&made.bytes).unwrap();
    if compact {
        carried.compact();
    }
    let plan = plan(&carried, &to.0, &json!({}), &Part::ALL).unwrap();
    changes::apply(&to.0, &plan.changes).unwrap();
    plan.told()["parts"]["conversations"].clone()
}

/// The titles of the conversations at `place`, each with its number of turns
/// and whether it has a journal. No id has two pages.
fn talks(place: &Place) -> Vec<(String, usize, bool)> {
    let mut ids = std::collections::BTreeSet::new();
    let read = |path: PathBuf| {
        let thread = june_core::parse_thread(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert!(
            ids.insert(thread.id.clone()),
            "{} is there twice",
            thread.id
        );
        let journal = place.0.join(format!("journals/{}.jsonl", thread.id));
        (thread.title, thread.turns.len(), journal.is_file())
    };
    let files = crate::vault::checked_thread_files(&place.0).unwrap();
    let mut all: Vec<_> = files.into_iter().map(read).collect();
    all.sort();
    all
}

#[test]
fn a_conversation_arrives_whole_once_and_a_longer_one_replaces_its_beginning() {
    let (from, to, id) = (Place::new(), Place::new(), talk_id(1));
    talk(&from, &id, &["tea"], |_| {});
    assert_eq!(bring(&from, &to, false)["new"], json!([id]));
    assert_eq!(to.all(), from.all(), "byte for byte");
    assert_eq!(bring(&from, &to, false)["same"], json!([id]));

    talk(&from, &id, &["tea", "milk"], |_| {});
    assert_eq!(
        bring(&to, &from, false)["same"],
        json!([id]),
        "a shorter one"
    );
    assert_eq!(bring(&from, &to, false)["longer"], json!([id]));
    assert_eq!(to.all(), from.all());
}

#[test]
fn one_that_parted_ways_comes_in_beside_with_its_branches() {
    let (from, to) = (Place::new(), Place::new());
    let (id, branch) = (talk_id(1), talk_id(2));
    talk(&from, &id, &["tea", "milk"], |_| {});
    talk(&from, &branch, &["tea", "cups"], |thread| {
        thread.parent = Some(format!("{id}#m1"));
    });
    talk(&to, &id, &["tea", "sugar"], |_| {});
    let told = bring(&from, &to, false);
    assert_eq!(
        (&told["parted"], &told["new"]),
        (&json!([id]), &json!([branch]))
    );
    let all = talks(&to);
    let titles: Vec<_> = all.iter().map(|(title, ..)| &title[..]).collect();
    assert_eq!(titles, ["About tea", "About tea", "About tea (from file)"]);
    let page = |id: &str| {
        let files = crate::vault::checked_thread_files(&to.0).unwrap();
        let mut pages = files
            .iter()
            .map(|path| std::fs::read_to_string(path).unwrap());
        pages
            .find(|text| text.contains(&format!("id: \"{id}\"")))
            .unwrap()
    };
    let link = june_core::parse_thread(&page(&branch))
        .unwrap()
        .parent
        .unwrap();
    assert!(!link.starts_with(&id) && link.ends_with("#m1"), "{link}");
    assert!(page(link.split_once('#').unwrap().0).contains("milk"));

    // Neither again here, nor twice where it came from.
    let before = to.all();
    assert_eq!(bring(&from, &to, false)["same"], json!([id, branch]));
    assert_eq!(to.all(), before);
    let told = bring(&to, &from, false);
    assert_eq!(told["parted"], json!([id]), "what was said there");
    assert_eq!((&told["new"], talks(&from).len()), (&json!([]), 3));
}

#[test]
fn a_page_changed_here_is_not_written_over() {
    let (from, to, id) = (Place::new(), Place::new(), talk_id(1));
    talk(&from, &id, &["tea", "milk"], |_| {});
    talk(&to, &id, &["tea"], |thread| {
        thread.turns[0].text = "coffee".into()
    });
    assert_eq!(bring(&from, &to, false)["parted"], json!([id]));
    assert_eq!(talks(&to).len(), 2);
    assert_eq!(bring(&from, &to, false)["same"], json!([id]));
}

#[tokio::test]
async fn what_was_erased_here_stays_erased_with_what_grew_from_it() {
    let (from, to) = (Place::new(), Place::new());
    let ids = [1, 2, 3, 4].map(talk_id);
    for (at, id) in ids.iter().enumerate() {
        talk(&from, id, &["tea", "milk"], |thread| match at {
            1 => thread.parent = Some(format!("{}#m1", ids[0])),
            2 => thread.parent = Some(format!("{}#m1", ids[1])),
            _ => {}
        });
    }
    let erased = std::collections::BTreeSet::from([ids[0].clone()]);
    crate::fence::Fence::add(&to.0, &ids[0], &erased)
        .await
        .unwrap();
    let told = bring(&from, &to, false);
    assert_eq!(told["erased"], json!(ids[..3]));
    assert_eq!(told["new"], json!([ids[3]]));
    assert_eq!(talks(&to).len(), 1);
    // And what is erased but still on the disk does not leave.
    crate::fence::Fence::add(&from.0, &ids[0], &erased)
        .await
        .unwrap();
    let made = make(&from.0, &json!({}), Path::new(HOME), &[Part::Conversations]).unwrap();
    assert_eq!(made.conversations, Some(3));
}

#[test]
fn compact_keeps_the_title_and_the_days_and_the_whole_one_may_follow() {
    let (from, to, id) = (Place::new(), Place::new(), talk_id(1));
    talk(&from, &id, &["tea", "milk"], |_| {});
    assert_eq!(bring(&from, &to, true)["new"], json!([id]));
    assert_eq!(talks(&to), [("About tea".to_owned(), 0, false)]);
    let page = to.all().into_values().next().unwrap();
    let page = String::from_utf8(page).unwrap();
    assert!(
        page.contains("2026-12-24") && !page.contains("milk"),
        "{page}"
    );
    assert_eq!(bring(&from, &to, true)["same"], json!([id]));
    assert_eq!(bring(&from, &to, false)["longer"], json!([id]));
    assert_eq!(to.all(), from.all());
    assert_eq!(bring(&from, &to, true)["same"], json!([id]));
}

#[test]
fn a_conversation_with_a_key_and_a_torn_page_stay_out_and_are_named() {
    let place = Place::new();
    let key = format!("ghp_{}", "a1b2".repeat(9));
    talk(&place, &talk_id(1), &["tea"], |_| {});
    talk(&place, &talk_id(2), &[&key], |thread| {
        thread.title = "Key".into()
    });
    place.put("threads/2026/12/2026-12-24-torn-00000.md", "---\nid: \"x");
    let made = make(
        &place.0,
        &json!({}),
        Path::new(HOME),
        &[Part::Conversations],
    )
    .unwrap();
    assert_eq!((made.conversations, made.left_out.len()), (Some(1), 2));
    let told = made.left_out.join(" ");
    assert!(told.contains("torn") && told.contains("key") && !told.contains(&key));
    assert!(made.shut(None).unwrap_err().contains("--lock"));

    // A file whose conversations do not read is refused whole.
    let id = talk_id(1);
    let (page, journal) = (
        format!("threads/a{}", crate::vault::tail_suffix(&id)),
        format!("journals/{id}.jsonl"),
    );
    let other = format!(
        "---\nid: \"{}\"\ntitle: \"a\"\nsource: \"june\"\n---\n",
        talk_id(9)
    );
    for (path, text) in [
        (&page, "no page"),
        (&page, &other[..]),
        (&journal, "no record\n"),
        (
            &journal,
            "{\"outcome\":{\"type\":\"complete\"},\"type\":\"end\",\"v\":1}",
        ),
    ] {
        assert_eq!(check(&file(&[(path, text)])), Err(ODD.to_owned()), "{text}");
    }
}

#[test]
fn conversations_merged_twice_are_as_merged_once() {
    let mut seed = 11_u64;
    let mut pick = |most: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        usize::try_from((seed >> 33) % most).unwrap()
    };
    let words = ["tea", "milk", "sugar"];
    for round in 0..12 {
        let vaults = [Place::new(), Place::new(), Place::new()];
        // Each vault talks, takes from another, and talks on.
        for _ in 0..12 {
            let vault = &vaults[pick(3)];
            if pick(3) == 0 {
                let from = &vaults[pick(3)];
                let compact = pick(4) == 0;
                bring(from, vault, compact);
                let once = vault.all();
                bring(from, vault, compact);
                assert_eq!(vault.all(), once, "round {round}");
                continue;
            }
            let id = talk_id(pick(3) as u128 + 1);
            let held = crate::vault::checked_thread_files(&vault.0).unwrap();
            let page = held.iter().find_map(|path| {
                let text = std::fs::read_to_string(path).unwrap();
                let thread = june_core::parse_thread(&text).unwrap();
                (thread.id == id).then_some((path, thread))
            });
            let mut said = vec!["start"];
            if let Some((path, thread)) = &page {
                let turns = thread.turns.iter().map(|turn| &turn.text[..]);
                said = turns.collect();
                if said.is_empty() {
                    continue;
                }
                std::fs::remove_file(path).unwrap();
            }
            said.push(words[pick(3)]);
            talk(vault, &id, &said, |new| {
                if let Some((_, old)) = &page {
                    new.title.clone_from(&old.title);
                    new.source_id.clone_from(&old.source_id);
                }
            });
        }
        for (from, to) in [(0, 1), (1, 2), (2, 0), (0, 2), (2, 1), (1, 0)] {
            bring(&vaults[from], &vaults[to], false);
            let once = vaults[to].all();
            bring(&vaults[from], &vaults[to], false);
            assert_eq!(vaults[to].all(), once, "round {round}, {from} to {to}");
            talks(&vaults[to]);
        }
    }
}
