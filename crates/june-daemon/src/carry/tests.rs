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
