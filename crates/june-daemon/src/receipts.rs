//! The receipt log on disk: one JSON line per receipt, append-only, chained.
//! The core owns the shape and hash; this module owns the files and the lock.

use std::io;
use std::path::Path;

use june_core::{is_receipt_file, make_receipt, Receipt, ReceiptDraft, VerifyResult, GENESIS_HASH};
use serde_json::Value;

use crate::{clock, vault};

static RECEIPT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Read the last line in the newest month, or the genesis hash.
async fn tail(root: &Path) -> io::Result<(u64, String)> {
    for file in vault::receipt_files(root).into_iter().rev() {
        let Some(contents) = vault::read_file(root, &file).await else {
            continue;
        };
        let Some(last) = contents.split('\n').filter(|line| !line.is_empty()).last() else {
            continue;
        };
        let receipt: Value = serde_json::from_str(last)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let seq = receipt["seq"]
            .as_u64()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "receipt seq is missing"))?;
        let hash = receipt["hash"]
            .as_str()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "receipt hash is missing"))?;
        return Ok((seq, hash.to_owned()));
    }
    Ok((0, GENESIS_HASH.to_owned()))
}

/// Write one receipt. A failure here means the caller must not act.
pub async fn append(root: &Path, draft: ReceiptDraft) -> io::Result<Receipt> {
    let _guard = RECEIPT_LOCK.lock().await;
    let (seq, prev) = tail(root).await?;
    let at = clock::now_iso();
    let receipt = make_receipt(&draft, seq + 1, &at, &prev);
    vault::append_file(
        root,
        &format!("receipts/{}.jsonl", &at[..7]),
        &receipt.line(),
    )
    .await?;
    Ok(receipt)
}

/// Receipts with seq above `after`, oldest first, at most `limit`.
pub async fn list(root: &Path, after: u64, limit: usize) -> Vec<Value> {
    let mut out = Vec::new();
    for file in vault::receipt_files(root) {
        let Some(contents) = vault::read_file(root, &file).await else {
            continue;
        };
        for line in contents.split('\n').filter(|line| !line.is_empty()) {
            let Ok(receipt) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let seq = receipt["seq"].as_f64().unwrap_or(f64::NAN);
            if seq > after as f64 {
                out.push(receipt);
            }
            if out.len() >= limit {
                return out;
            }
        }
    }
    out
}

/// Walk every monthly file and check sequence, links and hashes.
pub async fn verify(root: &Path) -> io::Result<VerifyResult> {
    let mut files = Vec::new();
    for file in vault::receipt_files(root) {
        let Some(contents) = vault::read_file(root, &file).await else {
            continue;
        };
        if !is_receipt_file(&file) {
            continue;
        }
        files.push((file, contents));
    }
    let refs: Vec<(&str, &str)> = files
        .iter()
        .map(|(file, contents)| (file.as_str(), contents.as_str()))
        .collect();
    Ok(june_core::verify_receipts(refs))
}
