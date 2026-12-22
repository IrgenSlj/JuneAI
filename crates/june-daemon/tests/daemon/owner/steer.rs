//! What the person says when the task no longer asks the model.

use std::sync::mpsc;

use june_daemon::owner::Steer;
use tokio::sync::oneshot::{self, error::TryRecvError};

use super::*;

fn steer() -> (Steer, oneshot::Receiver<bool>) {
    let (read, told) = oneshot::channel();
    let text = "Only today.".to_owned();
    (Steer { text, read }, told)
}

#[test]
fn words_said_during_the_checks_are_late_for_a_task_that_completes() {
    for (pass, late) in [(true, Ok(false)), (false, Err(TryRecvError::Closed))] {
        let vault = TempDir::new();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let handle = runtime.handle().clone();
        let mut gate = ReceiptLog::new(&vault.0, handle, &conversation_id(), &ollama());
        let mut faux = FauxProvider::new(vec![Script::text("Nothing is due.")]);
        let mut model = |request: &Request, _: Option<Instant>| -> Message {
            let Some(Event::Done(message)) = faux.respond(request).pop() else {
                panic!("faux ends with done")
            };
            message
        };
        let (steers, said) = mpsc::channel();
        let (words, mut told) = steer();
        let mut words = Some(words);
        let mut check = |checks: &Checks| {
            steers.send(words.take().expect("one check")).unwrap();
            checks.names.iter().map(|n| (n.clone(), pass)).collect()
        };
        let conversation = Conversation::open(&vault.0, &conversation_id()).unwrap();
        let mut conversation = conversation.steered(said);
        let ports = Ports {
            model: &mut model,
            gate: &mut gate,
            tools: &mut tools(),
            check: &mut check,
            interrupted: &|| false,
        };
        let task = brief("m", false);
        let stopped = conversation.run(task, variables(), None, ports).unwrap();
        assert_eq!(stopped == Stopped::Done(Outcome::Complete), pass);
        assert_eq!(told.try_recv(), late);
        assert!(steers.send(steer().0).is_err(), "nobody listens any more");
        let journal = format!("{:?}", conversation.records());
        assert!(!journal.contains("Only today."));
    }
}
