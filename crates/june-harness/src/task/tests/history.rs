use super::*;
use june_llm::Input as Wire;

/// The records among `effects`.
fn appended(effects: &[Effect]) -> impl Iterator<Item = Record> + '_ {
    effects.iter().filter_map(|effect| match effect {
        Effect::Append(record) => Some(record.clone()),
        _ => None,
    })
}

#[test]
fn a_continuing_task_sends_the_earlier_turns_on_its_node_and_checks_its_own_answer() {
    let mut first = new_task(json!({"kind": "task"}));
    let mut records: Vec<Record> = appended(&start(&mut first, Some("I am Ada."))).collect();
    records.extend(appended(&feed(
        &mut first,
        reply("Hello, Ada.", StopReason::Stop),
    )));
    let Some(Record::Started {
        prompt_id,
        variables,
        ..
    }) = records.first().cloned()
    else {
        panic!("{records:?}")
    };
    records.push(Record::Started {
        target: "other".into(),
        prompt_id,
        variables,
        request: Some("Elsewhere.".into()),
        loaded: None,
    });
    records.push(Record::Run(Entry::User {
        text: "Elsewhere.".into(),
        origin: Origin::Prompt,
    }));

    let earlier = history(&records, "proc");
    assert_eq!(earlier.len(), 3, "the user turn, the reply and its end");
    let mut task = new_task(json!({"kind": "task", "tests": ["ok"]})).continuing(earlier);
    let out = start(&mut task, Some("Who am I?"));
    let runs = appended(&out)
        .filter(|record| matches!(record, Record::Run(_)))
        .count();
    assert_eq!(runs, 1, "only the new turn is journaled");
    let Some(Effect::CallModel(request)) = out.last() else {
        panic!("{out:?}")
    };
    assert_eq!(
        request.messages,
        [
            Wire::User("I am Ada.".into()),
            Wire::Assistant(vec![Part::Text("Hello, Ada.".into())]),
            Wire::User("Who am I?".into()),
        ]
    );
    let out = feed(&mut task, reply("Ada.", StopReason::Stop));
    let Some(Effect::Check(checks)) = out.last() else {
        panic!("{out:?}")
    };
    assert_eq!(checks.answer, "Ada.");
}
