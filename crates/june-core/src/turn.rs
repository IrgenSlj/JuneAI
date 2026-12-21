//! What a send is made of, computed from the thread and the draft itself so
//! the preview and the real request cannot disagree.

use crate::thread::{Role, Thread, is_imported};
use serde::Serialize;

/// A chat message in the provider's wire shape.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

/// One labelled contributor to a send. Imported text is kept apart from June's
/// own history because it is untrusted provenance.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum LabelPart {
    History { chars: usize, turns: usize },
    Imported { chars: usize, turns: usize },
    Draft { chars: usize },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SendPlan {
    pub parts: Vec<LabelPart>,
    pub messages: Vec<ChatMessage>,
    pub total_chars: usize,
}

/// Label the selected history by UTF-16 length and import origin.
/// The draft is separate and always last.
pub fn label_parts(
    history: impl IntoIterator<Item = (usize, bool)>,
    draft: usize,
) -> (Vec<LabelPart>, usize) {
    let (mut own, mut imported) = (0, 0);
    let (mut own_chars, mut imported_chars) = (0, 0);
    for (chars, from_import) in history {
        if from_import {
            imported += 1;
            imported_chars += chars;
        } else {
            own += 1;
            own_chars += chars;
        }
    }
    let mut parts = Vec::new();
    if own > 0 {
        parts.push(LabelPart::History {
            chars: own_chars,
            turns: own,
        });
    }
    if imported > 0 {
        parts.push(LabelPart::Imported {
            chars: imported_chars,
            turns: imported,
        });
    }
    parts.push(LabelPart::Draft { chars: draft });
    (parts, own_chars + imported_chars + draft)
}

/// The plain Markdown send plan, before any task-specific history selection.
pub fn build_send_plan(thread: &Thread, text: &str) -> SendPlan {
    let sent = thread.turns.iter().filter(|turn| turn.role != Role::Tool);
    let (parts, total_chars) = label_parts(
        sent.clone()
            .map(|turn| (utf16_len(&turn.text), is_imported(turn))),
        utf16_len(text),
    );
    let mut messages: Vec<ChatMessage> = sent
        .map(|turn| ChatMessage {
            role: turn.role,
            content: turn.text.clone(),
        })
        .collect();
    messages.push(ChatMessage {
        role: Role::User,
        content: text.to_owned(),
    });

    SendPlan {
        parts,
        messages,
        total_chars,
    }
}

/// JavaScript counts UTF-16 code units; astral characters count as two.
pub fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread::Turn;
    use serde_json::Value;

    fn turn(id: &str, role: Role, text: &str, source_id: Option<&str>) -> Turn {
        Turn {
            id: id.into(),
            role,
            at: None,
            model: None,
            meta: source_id.map(|id| {
                [("sourceId".to_owned(), Value::String(id.into()))]
                    .into_iter()
                    .collect()
            }),
            text: text.into(),
        }
    }

    fn thread(turns: Vec<Turn>) -> Thread {
        Thread {
            id: "th_01JD3K9V2Q8XN4M6P0R7S5T1WB".into(),
            title: "t".into(),
            source: "june".into(),
            source_id: None,
            lane: None,
            started: None,
            updated: None,
            parent: None,
            projected: None,
            turns,
        }
    }

    #[test]
    fn labels_own_and_imported_history_apart_and_keeps_wire_order() {
        let thread = thread(vec![
            turn("m1", Role::User, "hello", Some("claude-1")),
            turn("m2", Role::Assistant, "hi", Some("claude-2")),
            turn("m3", Role::Tool, "ignored", None),
            turn("m4", Role::User, "own", None),
        ]);
        let plan = build_send_plan(&thread, "draft");
        assert_eq!(
            plan.parts,
            [
                LabelPart::History { chars: 3, turns: 1 },
                LabelPart::Imported { chars: 7, turns: 2 },
                LabelPart::Draft { chars: 5 },
            ]
        );
        assert_eq!(plan.total_chars, 15);
        assert_eq!(
            plan.messages,
            [
                ChatMessage {
                    role: Role::User,
                    content: "hello".into()
                },
                ChatMessage {
                    role: Role::Assistant,
                    content: "hi".into()
                },
                ChatMessage {
                    role: Role::User,
                    content: "own".into()
                },
                ChatMessage {
                    role: Role::User,
                    content: "draft".into()
                },
            ]
        );
    }

    #[test]
    fn an_empty_thread_has_only_a_draft() {
        let plan = build_send_plan(&thread(Vec::new()), "hi");
        assert_eq!(plan.parts, [LabelPart::Draft { chars: 2 }]);
        assert_eq!(plan.total_chars, 2);
        assert_eq!(plan.messages.len(), 1);
    }

    #[test]
    fn counts_utf16_units_like_javascript() {
        assert_eq!(utf16_len("a"), 1);
        assert_eq!(utf16_len("é"), 1);
        assert_eq!(utf16_len("😀"), 2);
        let plan = build_send_plan(&thread(vec![turn("m1", Role::User, "😀", None)]), "é");
        assert_eq!(plan.total_chars, 3);
    }
}
