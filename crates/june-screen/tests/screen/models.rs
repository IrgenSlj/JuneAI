//! What can answer, as the daemon tells it and the drawer shows it.

use june_screen::models::{Fetch, Model, Offer, Offers, Stands, State};
use serde_json::{Value, json};

fn info(id: &str, away: bool, ready: bool, models: Value) -> Value {
    let route = json!({"id": id, "name": id.to_uppercase(), "leavesDevice": away, "dataNote": "A note.",
        "host": "a.host"});
    let mut info = json!({"route": route, "needsKey": away, "ready": ready, "models": models});
    if !away {
        info["running"] = json!(ready);
    }
    info
}

fn priced(id: &str, input: u64, output: u64) -> Value {
    json!({"id": id, "price": {"input": input, "output": output,
        "checked": "2026-12-21", "note": "Indicative only."}})
}

#[test]
fn what_runs_here_comes_first_and_what_cannot_answer_is_left_out() {
    let remote = json!([priced("big", 2_000_000, 10_000_000)]);
    let offers = Offers::read(&json!([
        info("far", true, false, remote.clone()),
        info("ollama", false, false, json!([])),
        info("lm-studio", false, false, json!([])),
        info("unpriced", true, true, json!([])),
        info("near", false, true, json!([{"id": "small"}])),
        info("keyed", true, true, remote),
    ]));
    let states: Vec<_> = offers
        .list
        .iter()
        .map(|offer| (offer.route.as_str(), offer.away, offer.state))
        .collect();
    // Ollama is the one June helps to get, so it shows while it is silent.
    assert_eq!(
        states,
        [
            ("ollama", false, State::Silent),
            ("near", false, State::Ready),
            ("far", true, State::NoKey),
            ("keyed", true, State::Ready),
        ]
    );
    let near = Offer {
        route: "near".into(),
        name: "NEAR".into(),
        away: false,
        needs_key: false,
        host: "a.host".into(),
        note: "A note.".into(),
        state: State::Ready,
        can_open: false,
        key_page: None,
        models: vec![Model {
            id: "small".into(),
            words: None,
        }],
        suggested: vec![],
    };
    assert_eq!(offers.list[1], near);
}

#[test]
fn a_model_june_recommends_says_why_and_shows_apart_until_it_is_there() {
    let suggested = json!([
        {"id": "good", "size": 9_608_350_718_u64, "why": "Right most often."},
        {"id": "light", "size": 1_000_000_000, "why": "For small computers."},
    ]);
    let read = |running| {
        let mut near = info(
            "ollama",
            false,
            running,
            json!([{"id": "good"}, {"id": "own"}]),
        );
        near["suggested"] = suggested.clone();
        Offers::read(&json!([near])).list.remove(0)
    };
    let near = read(true);
    let words: Vec<_> = near.models.iter().map(|m| m.words.as_deref()).collect();
    assert_eq!(words, [Some("Right most often."), None]);
    let apart: Vec<_> = near
        .suggested
        .iter()
        .map(|s| (&s.id[..], &s.words[..]))
        .collect();
    assert_eq!(apart, [("light", "1.0 GB · For small computers.")]);
    assert_eq!(read(false).suggested, [], "nobody knows what is there");
}

#[test]
fn a_provider_tells_where_to_get_a_key() {
    let mut keyed = info("x", true, false, json!([priced("m", 1, 1)]));
    keyed["route"]["keyPage"] = json!("https://a.page");
    let page = Offers::read(&json!([keyed])).list.remove(0).key_page;
    assert_eq!(page.as_deref(), Some("https://a.page"));
}

#[test]
fn a_provider_that_does_not_say_where_it_runs_is_away() {
    let mut unknown = info("x", true, true, json!([priced("m", 1, 1)]));
    unknown["route"]["leavesDevice"] = Value::Null;
    assert!(Offers::read(&json!([unknown])).list[0].away);
}

#[test]
fn a_price_reads_in_dollars_with_when_it_was_checked() {
    let price = |input, output| {
        let models = json!([priced("m", input, output)]);
        let offers = Offers::read(&json!([info("r", true, true, models)]));
        offers.list[0].models[0].words.clone().unwrap()
    };
    assert_eq!(price(2_000_000, 10_000_000), "$2 in · $10 out");
    assert_eq!(price(100_000, 500_000), "$0.10 in · $0.50 out");
    assert_eq!(price(105_000, 12_500), "$0.105 in · $0.0125 out");
    assert_eq!(price(0, 1), "$0 in · $0.000001 out");

    let mut long = priced("m", 100_000, 500_000);
    long["price"]["longAbove"] = json!(272_000);
    let mut offers = Offers::read(&json!([info("r", true, true, json!([long]))]));
    let model = offers.list.remove(0).models.remove(0);
    let words = "$0.10 in · $0.50 out, more for long texts";
    assert_eq!(model.words.as_deref(), Some(words));
    let note = "Prices are in US dollars for a million tokens, in and out, checked on 2026-12-21. Indicative only.";
    assert_eq!(offers.note.as_deref(), Some(note));
    let local = info("near", false, true, json!([{"id": "small"}]));
    assert_eq!(Offers::read(&json!([local])).note, None);
}

#[test]
fn a_fetched_model_tells_how_much_is_here_and_how_it_stands() {
    let told = |here: u64, there: bool, failed: Value| {
        let size = 7_162_405_886_u64;
        json!({ "model": "a", "here": here, "size": size, "there": there, "failed": failed })
    };
    let read = |told: Value| Fetch::read(&told).unwrap();
    let begun = read(told(99_999_999, false, Value::Null));
    assert_eq!(begun, Fetch::begun("a"), "nothing worth a number yet");
    let comes = read(told(3_199_999_999, false, Value::Null));
    assert_eq!(comes.words, "3.1 of 7.2 GB", "never more than is here");
    assert_eq!(comes.stands, Stands::Comes);
    assert_eq!(read(told(0, true, Value::Null)).stands, Stands::There);
    let failed = read(told(0, false, "The disk is full.".into()));
    assert_eq!(failed.stands, Stands::Failed("The disk is full.".into()));
    assert_eq!(Fetch::read(&Value::Null), None);
}

#[test]
fn one_that_is_reached_through_ollama_asks_for_no_key_and_the_oldest_day_is_said() {
    let mut through = info(
        "through",
        true,
        false,
        json!([priced("big:cloud", 150_000, 600_000)]),
    );
    through["needsKey"] = json!(false);
    through["models"][0]["price"]["checked"] = json!("2026-12-30");
    let keyed = info(
        "keyed",
        true,
        true,
        json!([priced("big", 2_000_000, 10_000_000)]),
    );
    let mut infos = json!([through, keyed]);
    let offers = Offers::read(&infos);
    let (first, second) = (&offers.list[0], &offers.list[1]);
    assert_eq!((first.state, first.needs_key), (State::Silent, false));
    assert_eq!((second.state, second.needs_key), (State::Ready, true));
    assert!(offers.note.unwrap().contains("checked on 2026-12-21"));
    infos[0]["ready"] = json!(true);
    assert_eq!(Offers::read(&infos).list[0].state, State::Ready);
}
