use super::*;

const WALL: Duration = Duration::from_secs(60);

#[test]
fn the_wall_time_cuts_a_hung_call_and_ends_the_task_after_the_grace_window() {
    let mut owner = brief(Memory::new(), two_events());
    owner.running.insert("weather.get");
    owner.start(None).unwrap();
    owner.tick(WALL - Duration::from_secs(1)).unwrap();
    assert_eq!(owner.outcome, None);

    owner.tick(WALL).unwrap();
    assert_eq!(owner.driver.deadline(), Some(WALL + GRACE));
    owner.tick(WALL + GRACE).unwrap();
    let wall = Outcome::Open(Open::Budget(Limit::Wall));
    assert_eq!(owner.outcome, Some(wall));
    assert_eq!(owner.driver.deadline(), None);
    assert_eq!(owner.model_calls(), 0);
    assert!(owner.records().iter().any(|record| matches!(
        record,
        Record::Result { call_id, reason: Some(Reason::Aborted), .. } if call_id == "weather"
    )));
}

#[test]
fn a_preview_waits_past_the_wall_time_and_a_stale_note_is_not_inspected_again() {
    let mut owner = editor(Memory::new(), vec![search("c1"), search("c2")]);
    owner.note().drift = [true].into();
    owner.start(Some("Plan my week.")).unwrap();
    owner.tick(Duration::from_secs(120)).unwrap();
    assert_eq!(owner.outcome, None, "still parked");
    assert_eq!(owner.driver.deadline(), None);

    owner.send(Input::Decided(true)).unwrap();
    let wall = Outcome::Open(Open::Budget(Limit::Wall));
    assert_eq!(owner.outcome, Some(wall));
    assert_eq!((owner.model_calls(), owner.note().applied), (1, 0));
}
