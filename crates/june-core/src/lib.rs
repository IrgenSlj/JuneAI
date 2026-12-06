//! June's provider, turn, and vault rules. The daemon supplies I/O.

#![forbid(unsafe_code)]

mod canonical;
mod ids;
mod receipts;
mod reply;
mod sse;
mod thread;
mod turn;

pub use canonical::{canonical_json, sha256_hex};
pub use ids::{format_id, id_time, is_id, is_id_kind, is_thread_id, IdError, IdKind, IdState};
pub use receipts::{
    is_receipt_file, make_receipt, payload_hash, verify_receipts, BrokenAt, Receipt, ReceiptDraft,
    VerifyResult, GENESIS_HASH,
};
pub use reply::{CompletedReply, ProviderProtocol, ReplyError, ReplyStream, Usage};
pub use sse::SseDecoder;
pub use thread::{
    is_imported, next_turn_id, parse_thread, serialize_thread, slugify, thread_path, Role, Thread,
    ThreadFormatError, Turn,
};
pub use turn::{build_send_plan, ChatMessage, LabelPart, SendPlan};
