//! Agent profiles on the task path. Daily and study run the same brief in
//! one conversation against one catalog. Study's handlers are made with the
//! course calendar alone, so no request it sends holds a personal event,
//! and each task continues only the exchanges of its own profile.

use std::collections::BTreeSet;
use std::path::Path;

use june_agent::{Call, ToolResult};
use june_core::{IdKind, format_id};
use june_harness::node::profile::Profile;
use june_harness::node::spec::{Budget, Caveats};
use june_harness::task::{Record, Scope};
use june_runtime::{Answer, Follow};
use serde_json::json;

use super::brief;
use super::*;

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

fn daily() -> Profile {
    Profile {
        id: "daily".into(),
        targets: names(&["morning-brief", "week-planning"]),
        style: Some("Keep it short and plain.".into()),
        sources: None,
        tools: None,
        caveats: Caveats::default(),
        budget: Budget::default(),
    }
}

fn study() -> Profile {
    Profile {
        id: "study".into(),
        targets: names(&["morning-brief"]),
        style: Some("Lead with classes and deadlines.".into()),
        sources: Some(names(&["course-calendar"])),
        tools: None,
        caveats: Caveats::default(),
        budget: Budget {
            turns: Some(2),
            ..Budget::default()
        },
    }
}

/// A course event and a personal one, each tagged with its calendar.
fn agenda() -> Vec<Value> {
    vec![
        json!({"id": "e1", "at": "09:00", "title": "Linear algebra lecture",
            "calendar": "course-calendar"}),
        json!({"id": "e2", "at": "15:00", "title": "Dentist",
            "calendar": "personal-calendar"}),
    ]
}

/// Both calendars authorised, both profiles, and a calendar whose handler
/// lists only the events of the sources it was made with.
fn catalog() -> Catalog {
    let answer = |value: Value| {
        Answer::Done(ToolResult {
            structured: Some(value.clone()),
            ..ToolResult::ok(&value.to_string())
        })
    };
    let mut catalog = Catalog::default();
    for source in ["course-calendar", "personal-calendar"] {
        catalog.source(source).unwrap();
    }
    assert_eq!(
        catalog.source("course-calendar").unwrap_err().0,
        "course-calendar"
    );
    let calendar = brief::tool(
        "calendar.list",
        json!({"from": {"type": "string"}, "to": {"type": "string"}}),
    );
    let list = move |sources: &BTreeSet<String>| {
        let sources = sources.clone();
        move |_: &Call| {
            let readable = |event: &Value| {
                event["calendar"]
                    .as_str()
                    .is_some_and(|calendar| sources.contains(calendar))
            };
            answer(agenda().into_iter().filter(readable).collect())
        }
    };
    catalog.tool(calendar, list).unwrap();
    let weather = brief::tool("weather.get", json!({"city": {"type": "string"}}));
    catalog
        .tool(weather, move |_: &BTreeSet<String>| {
            move |_: &Call| answer(brief::forecast())
        })
        .unwrap();
    for name in [
        "brief-cites-events",
        "brief-under-120-words",
        "cites-results",
    ] {
        catalog
            .check(name, move |checks| brief::passes(name, checks))
            .unwrap();
    }
    catalog.profile(daily()).unwrap();
    catalog.profile(study()).unwrap();
    assert_eq!(catalog.profile(study()).unwrap_err().0, "study");
    catalog
}

/// The records of conversation `id`, none before its first task.
fn records(vault: &Path, id: &str) -> Vec<Record> {
    let path = vault.join("journals").join(format!("{id}.jsonl"));
    Follow::open(&path)
        .and_then(|mut journal| journal.read())
        .unwrap_or_default()
}

fn ends(vault: &Path, id: &str) -> usize {
    let ended = |record: &&Record| matches!(record, Record::End(_));
    records(vault, id).iter().filter(ended).count()
}

/// Starts the brief in conversation `id` once it is free, waits for the
/// task to end, and returns how many exchanges it withheld.
async fn brief_in(port: u16, vault: &Path, id: &str, body: Value) -> u64 {
    let before = ends(vault, id);
    let (path, body) = (format!("/api/threads/{id}/tasks"), body.to_string());
    let (path, body) = (path.as_str(), body.as_str());
    let started = wait_until(
        "the conversation is free",
        Duration::from_secs(5),
        || async move {
            let started = post(port, path, body).await;
            if started.status == 409 {
                return None;
            }
            assert_eq!(started.status, 202, "{}", started.body);
            Some(json(&started))
        },
    )
    .await;
    let what = format!("task {} in {id} never ended", before + 1);
    wait_until(&what, Duration::from_secs(5), || async move {
        (ends(vault, id) > before).then_some(())
    })
    .await;
    started["withheld"].as_u64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn study_never_sends_a_personal_event_and_continues_only_its_own_exchanges() {
    let replies = [
        "Study: 09:00 Linear algebra lecture [e1].",
        "Daily: 09:00 Linear algebra lecture [e1]. 15:00 Dentist [e2].",
        "Study again: 09:00 Linear algebra lecture [e1].",
    ];
    let replies = Vec::from(replies.map(|text| ScriptedTurn {
        chunks: vec![text.into()],
        complete: true,
    }));
    let (url, upstream) = fake_provider_scripted(replies).await;
    let fixture = ProviderFixture::with_catalog(url, Arc::new(catalog())).await;
    let port = fixture.open_vault().await;
    for (path, text) in brief::FILES {
        let file = fixture.vault.join("skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let body = |profile: Value, continues: bool| {
        json!({
            "route": "ollama",
            "model": "m",
            "target": "morning-brief",
            "variables": {"home_city": "Lisbon", "today": "2026-12-15"},
            "profile": profile,
            "continue": continues,
        })
    };
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 1);

    let refused = [
        (json!("travel"), "unknown profile `travel`"),
        (json!(7), "profile must be a string"),
    ];
    for (profile, why) in refused {
        let path = format!("/api/threads/{id}/tasks");
        let answer = post(port, &path, &body(profile, false).to_string()).await;
        assert_eq!(answer.status, 400, "{}", answer.body);
        assert!(answer.body.contains(why), "{}", answer.body);
    }
    let turn = json!({"route": "ollama", "model": "m", "text": "Hi.", "profile": "study"});
    let path = format!("/api/threads/{id}/turns");
    let answer = post(port, &path, &turn.to_string()).await;
    assert_eq!(answer.status, 400, "{}", answer.body);
    assert!(
        answer.body.contains("profile `study` does not run `chat`"),
        "{}",
        answer.body
    );

    let vault = fixture.vault.as_path();
    let study = || body(json!("study"), true);
    assert_eq!(brief_in(port, vault, &id, study()).await, 0);
    assert_eq!(
        brief_in(port, vault, &id, body(json!("daily"), true)).await,
        1
    );
    assert_eq!(brief_in(port, vault, &id, study()).await, 1);

    let scopes: Vec<Option<String>> = records(vault, &id)
        .into_iter()
        .filter_map(|record| match record {
            Record::Scope(Scope { remote, profile }) => {
                assert_eq!(remote, None);
                Some(profile)
            }
            _ => None,
        })
        .collect();
    let profile = |id: &str| Some(id.to_owned());
    assert_eq!(
        scopes,
        [profile("study"), profile("daily"), profile("study")]
    );

    let sent: Vec<String> = upstream
        .await
        .unwrap()
        .iter()
        .map(Value::to_string)
        .collect();
    let [first, daily, again] = &sent[..] else {
        panic!("three model requests, not {}", sent.len());
    };
    assert!(first.contains("Linear algebra lecture") && first.contains("Lead with classes"));
    assert!(!first.contains("Dentist"), "{first}");
    assert!(daily.contains("Dentist") && daily.contains("Keep it short and plain."));
    assert!(!daily.contains("Study:"), "{daily}");
    assert!(again.contains("Study: 09:00"), "{again}");
    assert!(
        !again.contains("Dentist") && !again.contains("Daily:"),
        "{again}"
    );
    fixture.server.close().await;
}
