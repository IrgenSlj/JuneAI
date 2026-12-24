//! What a client reads of a turn while it runs: the text as it comes, the count of tokens and a fault.

use bytes::Bytes;
use june_llm::{Event, Message, StopReason, Usage};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::providers;
use crate::route::Route;

#[derive(Clone)]
pub(crate) struct Frames {
    sender: mpsc::Sender<Bytes>,
    pub(crate) usage: Usage,
    pub(crate) error: Option<String>,
}

impl Frames {
    pub(crate) fn channel() -> (Self, mpsc::Receiver<Bytes>) {
        let (sender, receiver) = mpsc::channel(64);
        (
            Self {
                sender,
                usage: Usage::default(),
                error: None,
            },
            receiver,
        )
    }

    pub(crate) async fn emit(&self, frame: Value) {
        let _ = self
            .sender
            .send(Bytes::from(format!("data: {frame}\n\n")))
            .await;
    }

    pub(crate) async fn observe(&self, event: &Event) {
        let frame = match event {
            Event::Text { delta, .. } => json!({"type":"text","text":delta}),
            Event::Usage(usage) => {
                let mut frame = providers::usage_json(*usage);
                frame["type"] = json!("usage");
                frame
            }
            _ => return,
        };
        self.emit(frame).await;
    }

    pub(crate) fn completed(&mut self, route: &Route, reply: &Message) {
        self.usage = reply.usage;
        self.error = match reply.stop {
            StopReason::Refusal => Some(format!(
                "{} declined to answer this. No reply was saved.",
                route.name
            )),
            StopReason::Aborted => Some("the reply was interrupted".into()),
            _ => reply.failure.as_ref().map(ToString::to_string),
        };
    }

    pub(crate) async fn failure(&self, stage: &str, message: &str) {
        self.emit(json!({"type":"error","stage":stage,"message":message}))
            .await;
        self.emit(json!({"type":"done"})).await;
    }
}
