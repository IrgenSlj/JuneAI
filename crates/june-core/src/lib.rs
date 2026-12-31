//! June's provider, turn, and vault rules. The daemon supplies I/O.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

mod calendar;
mod canonical;
mod ids;
mod receipts;
pub mod romix;
mod thread;
mod turn;

pub use calendar::{civil_date, parse_date};
pub use canonical::{canonical_json, hex, hmac_sha256, sha256_hex};
pub use ids::{IdError, IdKind, IdState, format_id, id_time, is_id, is_id_kind, is_thread_id};
pub use receipts::{
    BrokenAt, GENESIS_HASH, Receipt, ReceiptDraft, VerifyResult, is_receipt_file, make_receipt,
    payload_mac, verify_receipts,
};
pub use thread::{
    Role, Thread, ThreadFormatError, Turn, is_imported, next_turn_id, parse_thread,
    serialize_thread, slugify, thread_path,
};
pub use turn::{ChatMessage, LabelPart, SendPlan, build_send_plan, label_parts, utf16_len};
