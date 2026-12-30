//! The models that Ollama's own computers run stand in a group of their own.
//! They are asked through the Ollama of this computer, and are held to every
//! rule for what leaves it.

use june_daemon::catalog::Routine;
use june_harness::schedule::Schedule;
use serde_json::json;

use super::held::{asked, june, label};
use super::routines::{FIRST_MS, Home, Wall, routine};
use super::*;
use crate::faults::receipts;

const FAR: &str = "gpt-oss:120b-cloud";

async fn ask(june: &ProviderFixture, thread: &str, model: &str) -> HttpResponse {
    let body = json!({ "route": "ollama-cloud", "model": model, "text": "My secret" });
    let path = format!("/api/threads/{thread}/turns");
    post(june.port(), &path, &body.to_string()).await
}

fn ids(info: &Value) -> Vec<&str> {
    let models = info["models"].as_array().unwrap().iter();
    models.map(|model| model["id"].as_str().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn they_stand_apart_and_ollama_is_asked_once_for_both_groups() {
    let (june, _, _) = june(32_768, Duration::ZERO).await;
    let infos = json(&get(june.port(), "/api/providers").await);
    let of = |id: &str| {
        let mut infos = infos.as_array().unwrap().iter();
        infos.find(|info| info["route"]["id"] == id).unwrap()
    };
    let (here, far) = (of("ollama"), of("ollama-cloud"));
    assert_eq!(ids(here), ["a-model", "big"]);
    assert_eq!(here["route"]["leavesDevice"], false);
    let note = here["route"]["dataNote"].as_str().unwrap();
    assert!(note.contains("Nothing is sent anywhere"), "{note}");

    assert_eq!(far["route"]["leavesDevice"], true);
    assert_eq!(far["route"]["host"], "ollama.com");
    let told = [&far["ready"], &far["running"], &far["needsKey"]];
    assert_eq!(told, [true, true, false]);
    assert!(ids(far).contains(&FAR));
    for model in far["models"].as_array().unwrap() {
        assert!(model["id"].as_str().unwrap().ends_with("cloud"), "{model}");
        assert!(model["price"]["input"].as_u64() > Some(0), "{model}");
    }
    // June never puts one of them first by itself.
    assert!(far["best"].is_null() && far["suggested"].is_null());

    // One question for the two groups, and it stayed here.
    let probes = receipts(&june.vault);
    let probes = probes
        .iter()
        .filter(|line| line["meta"]["route"] != "lm-studio");
    let probes: Vec<_> = probes.map(|line| &line["meta"]["route"]).collect();
    assert_eq!(probes, ["ollama"]);
    let alone = json(&get(june.port(), "/api/providers/ollama-cloud").await);
    assert_eq!(&alone, far);
    let last = receipts(&june.vault).pop().unwrap();
    assert_eq!(
        last["meta"]["leavesDevice"], false,
        "the list is asked here"
    );

    let listed = json(&get(june.port(), "/api/providers/ollama-cloud/models").await);
    assert_eq!(listed["models"], json!(ids(far)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_to_one_is_marked_as_leaving_and_takes_nothing_said_here_along() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    let here = june.turn(&thread, "a-model", "Eva comes on 14 March").await;
    assert_eq!(
        label(&here.body)["route"]["leavesDevice"],
        false,
        "{}",
        here.body
    );
    let before = asked(&saw).len();

    let far = ask(&june, &thread, FAR).await;
    assert_eq!(far.status, 200, "{}", far.body);
    assert!(far.body.contains("Hi."), "{}", far.body);
    let told = label(&far.body);
    assert_eq!(told["route"]["leavesDevice"], true, "{told}");
    assert_eq!(told["route"]["host"], "ollama.com", "{told}");
    assert_eq!(
        asked(&saw)[before..],
        ["/v1/chat/completions"],
        "none is loaded here"
    );
    let first = saw.lock().unwrap().first.clone();
    assert!(
        first.contains("My secret") && !first.contains("Eva"),
        "{first}"
    );

    let last = receipts(&june.vault).pop().unwrap();
    assert_eq!(last["meta"]["route"], "ollama-cloud", "{last}");
    assert_eq!(last["meta"]["leavesDevice"], true, "{last}");
    assert_eq!(last["meta"]["host"], "ollama.com", "{last}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_without_a_price_and_one_of_this_computer_are_refused_there() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    for model in ["far:cloud", "a-model"] {
        let refused = ask(&june, &thread, model).await;
        assert_eq!(refused.status, 403, "{model}: {}", refused.body);
        assert!(refused.body.contains("no known price"), "{}", refused.body);
    }
    assert_eq!(asked(&saw), [""; 0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_says_how_to_sign_in_and_passes_no_address_on() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    saw.lock().unwrap().signed_out = true;
    let refused = ask(&june, &thread, FAR).await;
    assert!(refused.body.contains("ollama signin"), "{}", refused.body);
    assert!(!refused.body.contains("their-key"), "{}", refused.body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_ollama_june_says_that_it_does_not_answer() {
    let june = ProviderFixture::new("http://127.0.0.1:9/v1".to_owned()).await;
    june.open_vault().await;
    let choice = json!({ "route": "ollama-cloud", "model": FAR }).to_string();
    let needs = json(&post(june.port(), "/api/readiness", &choice).await);
    let mut needs = needs.as_array().unwrap().iter();
    let need = needs.find(|need| need["id"] == "model").unwrap();
    assert_eq!(need["level"], "stopped", "{need}");
    assert_eq!(need["offer"], "model", "{need}");
    let wrong = need["wrong"].as_str().unwrap();
    assert!(wrong.contains("through Ollama"), "{wrong}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routine_for_this_computer_never_goes_there() {
    let (url, saw) = super::held::ollama(32_768, Duration::ZERO).await;
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let events = Arc::new(std::sync::Mutex::new(super::brief::events()));
    let mut catalog = super::catalog::catalog(events, calls);
    let daily = Schedule::every(FIRST_MS, 86_400_000, 1_800_000, 0, None).unwrap();
    let slot = daily.due("brief", FIRST_MS, 0).unwrap();
    let when = june_daemon::catalog::When::Schedule(daily);
    let brief = Routine {
        model: "far:cloud".into(),
        ..routine("brief", "morning-brief", when)
    };
    catalog.routine(brief).unwrap();
    let server = home.start(&url, Arc::new(catalog), &wall).await;
    wall.slept().await;
    wall.wake_at(FIRST_MS + 1_000).await;
    assert_eq!(home.journal(slot.conversation()), None);
    assert_eq!(asked(&saw), [""; 0]);
    server.close().await;
}
