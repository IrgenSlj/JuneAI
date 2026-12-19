use june_harness::schedule::{ActiveHours, Cron, LocalClock, Schedule};

use super::*;

const DAY: i64 = 86_400_000;
const MORNING: u16 = 7 * 60 + 30;

#[test]
fn a_quiet_week_stays_silent_and_a_busy_slot_starts_once() {
    let vault = TempDir::new();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let provider = ollama();
    let active = ActiveHours::new(7 * 60, 19 * 60).unwrap();
    let morning_ms = i64::from(MORNING) * 60_000;
    let morning = Schedule::every(DAY + morning_ms, DAY, 60_000, 0, Some(active)).unwrap();

    // A scheduled wake in quiet hours does not take a journal or dispatch.
    assert!(
        morning
            .due("morning-brief", DAY + morning_ms, 2 * 60)
            .is_none()
    );
    assert!(!vault.0.join("journals").exists());

    for day in 1..=7 {
        let slot = morning
            .due("morning-brief", day * DAY + morning_ms, MORNING)
            .unwrap();
        let mut conversation = Conversation::claim_slot(&vault.0, &slot).unwrap().unwrap();
        let mut gate = ReceiptLog::new(
            &vault.0,
            runtime.handle().clone(),
            slot.conversation(),
            &provider,
        );
        let mut tools = tools();
        tools.add("calendar.list", |_: &june_agent::Call| {
            Answer::Done(ToolResult {
                structured: Some(json!([])),
                ..ToolResult::ok("[]")
            })
        });
        let ports = Ports {
            model: &mut |_: &Request, _: Option<Instant>| -> Message {
                panic!("an empty agenda needs no model")
            },
            gate: &mut gate,
            tools: &mut tools,
            check: &mut check,
            interrupted: &|| false,
        };
        let stopped = conversation
            .run(brief("qwen3:8b", false), variables(), None, ports)
            .unwrap();
        assert_eq!(stopped, Stopped::Done(Outcome::Silent));
        drop(conversation);
        assert!(Conversation::claim_slot(&vault.0, &slot).unwrap().is_none());
    }
    assert!(receipts(&vault.0).is_empty());

    let utc_ms = 8 * DAY + morning_ms;
    let cron = Cron::parse("30 7 * * *", 60_000, 0, Some(active)).unwrap();
    let clock = LocalClock {
        utc_ms,
        local_ms: utc_ms,
        repeated: false,
    };
    let slot = cron.due("morning-brief", clock).unwrap();
    let mut conversation = Conversation::claim_slot(&vault.0, &slot).unwrap().unwrap();
    let mut gate = ReceiptLog::new(
        &vault.0,
        runtime.handle().clone(),
        slot.conversation(),
        &provider,
    );
    let mut faux = FauxProvider::new(vec![Script::text(
        "09:00 Stand-up [e1], 15:00 Design review [e2].",
    )]);
    let mut model = |request: &Request, _: Option<Instant>| {
        let Some(Event::Done(message)) = faux.respond(request).pop() else {
            panic!("faux ends with done");
        };
        message
    };
    assert_eq!(
        run(
            &mut conversation,
            brief("qwen3:8b", false),
            &mut model,
            &mut gate
        ),
        Stopped::Done(Outcome::Complete)
    );
    assert_eq!(faux.requests().len(), 1);
    drop(conversation);

    let reopened_slot = morning.due("morning-brief", utc_ms + 1, MORNING).unwrap();
    assert_eq!(reopened_slot, slot);
    assert!(
        Conversation::claim_slot(&vault.0, &reopened_slot)
            .unwrap()
            .is_none()
    );
    let lines = receipts(&vault.0);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["targets"], json!([slot.conversation()]));
}

#[test]
fn an_empty_claim_is_consumed_across_reopen() {
    let vault = TempDir::new();
    let at = Schedule::at(DAY, 60_000, 0, None).unwrap();
    let slot = at.due("morning-brief", DAY, MORNING).unwrap();
    let claimed = Conversation::claim_slot(&vault.0, &slot).unwrap().unwrap();
    assert!(Conversation::claim_slot(&vault.0, &slot).unwrap().is_none());
    drop(claimed);

    assert!(Conversation::claim_slot(&vault.0, &slot).unwrap().is_none());
    let conversation = Conversation::open(&vault.0, slot.conversation()).unwrap();
    assert!(conversation.records().is_empty());
    assert!(receipts(&vault.0).is_empty());
}
