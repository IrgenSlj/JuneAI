//! The receipt log on disk: one JSON line per receipt, append-only, chained.
//! The core owns the shape and hash; this module owns the files and the lock.
//!
//! A receipt binds its payload under the salt of the conversation it names
//! first, kept at `salts/{conversation}` apart from the log. Deleting that
//! file unbinds every receipt of the conversation for good, and the chain
//! still verifies. A request outside any conversation is recorded whole in
//! its `meta`, so it needs no salt.

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};

use june_core::{GENESIS_HASH, Receipt, ReceiptDraft, VerifyResult, is_thread_id, make_receipt};
use serde_json::{Value, json};

use crate::disk;
use crate::route::Route;
use crate::{clock, random, vault};

static RECEIPT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TOMBSTONE: &str = "conversation.erase";

/// The receipt of a request to `url` that the person allowed in conversation
/// `thread`: where it goes and whose it is stand there to be read, and
/// `payload`, what it carries, is bound to it.
pub(crate) fn asked(
    kind: &str,
    thread: &str,
    who: &str,
    payload: Value,
    url: &str,
) -> ReceiptDraft {
    let host = url.split('/').nth(2).unwrap_or_default();
    let host = host.split(['?', '#']).next();
    let meta = json!({
        "route": "web", "host": host, "leavesDevice": true, "bytes": url.len(),
    });
    ReceiptDraft {
        kind: kind.to_owned(),
        actor: who.to_owned(),
        targets: vec![thread.to_owned()],
        payload,
        meta: meta.as_object().cloned(),
    }
}

fn last_line(contents: &[u8]) -> Option<&[u8]> {
    contents
        .split(|byte| *byte == b'\n')
        .rfind(|line| !line.is_empty())
}

fn parse_tail(last: &[u8]) -> io::Result<(u64, String)> {
    let text = std::str::from_utf8(last)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    let receipt: Value = serde_json::from_str(text)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    let seq = receipt["seq"]
        .as_u64()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "receipt seq is missing"))?;
    let hash = receipt["hash"]
        .as_str()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "receipt hash is missing"))?;
    Ok((seq, hash.to_owned()))
}

/// A crash during an append can leave a partial final line. That fragment was
/// never reported to a caller, so a torn tail is safe to quarantine: the raw
/// fragment bytes are preserved beside the log and the file is cut back to its
/// last complete line. A file that ends with a newline but has an unreadable last
/// record is corruption, not a torn write, and still fails closed.
async fn repair_torn_tail(root: &Path, file: &str, contents: &[u8]) -> io::Result<Option<Vec<u8>>> {
    if contents.is_empty() || contents.ends_with(b"\n") {
        return Ok(None);
    }
    let fragment = match contents.iter().rposition(|byte| *byte == b'\n') {
        Some(cut) => &contents[cut + 1..],
        // Every byte in the file is a fragment.
        None => contents,
    };
    // A complete record that lost only its newline still chains correctly.
    if parse_tail(fragment).is_ok() {
        let mut repaired = contents.to_vec();
        repaired.push(b'\n');
        disk::write_bytes(root, file, &repaired).await?;
        crate::note!("june: restored the missing newline on the last receipt in {file}");
        return Ok(Some(repaired));
    }
    let kept = &contents[..contents.len() - fragment.len()];
    quarantine(root, file, fragment).await?;
    let repaired = kept.to_vec();
    disk::write_bytes(root, file, &repaired).await?;
    Ok(Some(repaired))
}

fn quarantine_path(root: &Path, file: &str) -> PathBuf {
    let name = Path::new(file)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("receipts");
    root.join("receipts")
        .join(".torn")
        .join(format!("{name}.{}.fragment", crate::random::hex::<16>()))
}

async fn quarantine(root: &Path, file: &str, fragment: &[u8]) -> io::Result<()> {
    let path = quarantine_path(root, file);
    // Forward slashes on every OS: `vault::join` drops any part holding a
    // backslash, so a Windows-style name would resolve to the vault root.
    let relative = vault::relative_path(root, &path);
    disk::write_bytes(root, &relative, fragment).await?;
    crate::note!(
        "june: recovered a torn receipt tail in {file}; the partial last line was moved to {relative}",
    );
    Ok(())
}

/// Read the last line in the newest month, or the genesis hash. A missing
/// trailing newline is repaired first so the next append cannot glue two
/// records onto one line. An unreadable file is an error, never skipped: chaining
/// onto an older month would fork the sequence.
async fn tail(root: &Path) -> io::Result<(u64, String)> {
    for file in vault::receipt_files(root)?.into_iter().rev() {
        let Some(mut contents) = disk::read_bytes(root, &file).await? else {
            continue;
        };
        if !contents.ends_with(b"\n")
            && let Some(repaired) = repair_torn_tail(root, &file, &contents).await?
        {
            contents = repaired;
        }
        let Some(last) = last_line(&contents) else {
            continue;
        };
        match parse_tail(last) {
            Ok(tail) => return Ok(tail),
            Err(error) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "{file} ends with an unreadable receipt ({error}); nothing was appended and \
                         the file was left untouched. Restore it from a backup, then check the chain."
                    ),
                ));
            }
        }
    }
    Ok((0, GENESIS_HASH.to_owned()))
}

/// Write one receipt. A failure here means the caller must not act.
pub async fn append(root: &Path, draft: ReceiptDraft) -> io::Result<Receipt> {
    let _guard = RECEIPT_LOCK.lock().await;
    let conversation = draft.targets.first().map_or("", String::as_str);
    crate::fence::Fence::read(root).await?.check(conversation)?;
    let salt = match salt(root, conversation).await? {
        Some(salt) => salt,
        None => {
            let salt = random::bytes();
            disk::write_bytes(root, &salt_file(conversation)?, &salt).await?;
            salt
        }
    };
    let mut receipts = chain(root, &[draft], &salt).await?;
    Ok(receipts.remove(0))
}

/// A request that belongs to no conversation: it asks a route what it offers
/// or whether it answers, and carries nothing of the person's.
pub(crate) struct Attempt<'a> {
    pub kind: &'static str,
    pub route: &'a Route,
    pub path: &'a str,
}

/// Record every one of `attempts` with one sync, before any of them leaves.
/// A failure here means none may be sent.
pub(crate) async fn admit(root: &Path, attempts: &[Attempt<'_>]) -> io::Result<()> {
    if attempts.is_empty() {
        return Ok(());
    }
    let drafts: Vec<ReceiptDraft> = attempts
        .iter()
        .map(|attempt| {
            let mut meta = attempt.route.destination();
            meta.insert("path".to_owned(), attempt.path.into());
            ReceiptDraft {
                kind: attempt.kind.to_owned(),
                actor: "june".to_owned(),
                targets: Vec::new(),
                payload: Value::Null,
                meta: Some(meta),
            }
        })
        .collect();
    let _guard = RECEIPT_LOCK.lock().await;
    chain(root, &drafts, &random::bytes()).await.map(drop)
}

/// Record that an erasure job removed `conversations`. The tombstone holds no
/// content and its salt is discarded at once, so it creates no salt file. A
/// job repeated after a crash finds its tombstone and adds no second one.
pub(crate) async fn tombstone(root: &Path, conversations: &BTreeSet<String>) -> io::Result<()> {
    let _guard = RECEIPT_LOCK.lock().await;
    let targets: Vec<String> = conversations.iter().cloned().collect();
    if has_tombstone(root, &targets).await? {
        return Ok(());
    }
    let draft = ReceiptDraft {
        kind: TOMBSTONE.to_owned(),
        actor: "june".to_owned(),
        targets,
        payload: Value::Null,
        meta: None,
    };
    chain(root, &[draft], &random::bytes()).await.map(drop)
}

/// Reads the whole log, so it runs only while an erasure job is pending.
async fn has_tombstone(root: &Path, targets: &[String]) -> io::Result<bool> {
    for file in vault::receipt_files(root)? {
        let Some(contents) = disk::read_bytes(root, &file).await? else {
            continue;
        };
        for line in contents.split(|byte| *byte == b'\n') {
            let Ok(receipt) = serde_json::from_slice::<Value>(line) else {
                continue;
            };
            if receipt["kind"] == TOMBSTONE && receipt["targets"] == serde_json::json!(targets) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Chain `drafts` onto the log in order, in one append.
async fn chain(root: &Path, drafts: &[ReceiptDraft], salt: &[u8; 32]) -> io::Result<Vec<Receipt>> {
    let (mut seq, mut prev) = tail(root).await?;
    let at = clock::now_iso();
    let mut receipts = Vec::with_capacity(drafts.len());
    let mut lines = String::new();
    for draft in drafts {
        seq += 1;
        let receipt = make_receipt(draft, salt, seq, &at, &prev);
        lines.push_str(&receipt.line());
        prev.clone_from(&receipt.hash);
        receipts.push(receipt);
    }
    disk::append_file(root, &format!("receipts/{}.jsonl", &at[..7]), &lines).await?;
    Ok(receipts)
}

/// The salt binding the receipts of `conversation`, while it is kept.
pub async fn salt(root: &Path, conversation: &str) -> io::Result<Option<[u8; 32]>> {
    let Some(bytes) = disk::read_bytes(root, &salt_file(conversation)?).await? else {
        return Ok(None);
    };
    let salt = bytes.try_into().map_err(|_| {
        let message = format!("the salt of {conversation} is not 32 bytes");
        io::Error::new(io::ErrorKind::InvalidData, message)
    })?;
    Ok(Some(salt))
}

fn salt_file(conversation: &str) -> io::Result<String> {
    if !is_thread_id(conversation) {
        let message = "a receipt names its conversation first";
        return Err(io::Error::new(io::ErrorKind::InvalidInput, message));
    }
    Ok(format!("salts/{conversation}"))
}

/// Receipts with seq above `after`, oldest first, at most `limit`. An unreadable
/// file is an error rather than a silently shorter list.
pub async fn list(root: &Path, after: u64, limit: usize) -> io::Result<Vec<Value>> {
    select(root, after, limit, |_| true).await
}

/// As [`list`], of the receipts that name `conversation`.
pub async fn list_of(
    root: &Path,
    conversation: &str,
    after: u64,
    limit: usize,
) -> io::Result<Vec<Value>> {
    let names = |receipt: &Value| {
        let targets = receipt["targets"].as_array();
        targets.is_some_and(|targets| targets.iter().any(|target| target == conversation))
    };
    select(root, after, limit, names).await
}

async fn select(
    root: &Path,
    after: u64,
    limit: usize,
    wanted: impl Fn(&Value) -> bool,
) -> io::Result<Vec<Value>> {
    let mut out = Vec::new();
    for file in vault::receipt_files(root)? {
        let Some(contents) = disk::read_bytes(root, &file).await? else {
            continue;
        };
        let contents = String::from_utf8_lossy(&contents);
        for line in contents.split('\n').filter(|line| !line.is_empty()) {
            let Ok(receipt) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let seq = receipt["seq"].as_u64().unwrap_or(0);
            if seq > after && wanted(&receipt) {
                out.push(receipt);
            }
            if out.len() >= limit {
                return Ok(out);
            }
        }
    }
    Ok(out)
}

/// Walk every monthly file and check sequence, links and hashes. An unreadable
/// file is an error: reporting `ok` for a log that was never fully read would be
/// a false all-clear.
pub async fn verify(root: &Path) -> io::Result<VerifyResult> {
    let mut files = Vec::new();
    for file in vault::receipt_files(root)? {
        let Some(bytes) = disk::read_bytes(root, &file).await? else {
            continue;
        };
        let contents = String::from_utf8_lossy(&bytes).into_owned();
        files.push((file, contents));
    }
    let refs: Vec<(&str, &str)> = files
        .iter()
        .map(|(file, contents)| (file.as_str(), contents.as_str()))
        .collect();
    Ok(june_core::verify_receipts(refs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use june_core::payload_mac;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let unique = format!(
                "june-receipts-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            );
            let path = std::env::temp_dir().join(unique);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const CONVERSATION: &str = "th_01KBS35CG0000000000000001A";

    fn draft(text: &str) -> ReceiptDraft {
        ReceiptDraft {
            kind: "send".to_owned(),
            actor: "june".to_owned(),
            targets: vec![CONVERSATION.to_owned()],
            payload: serde_json::json!({ "text": text }),
            meta: None,
        }
    }

    #[tokio::test]
    async fn a_receipt_binds_its_payload_only_while_its_salt_is_kept() {
        let root = TempDir::new();
        let sent = draft("hi");
        let first = append(&root.0, sent.clone()).await.unwrap();
        let kept = salt(&root.0, CONVERSATION).await.unwrap().unwrap();
        assert_eq!(first.payload_mac, payload_mac(&kept, &sent.payload));
        let second = append(&root.0, draft("again")).await.unwrap();
        assert_eq!(Some(kept), salt(&root.0, CONVERSATION).await.unwrap());
        assert_ne!(first.payload_mac, second.payload_mac);
        let log = std::fs::read_to_string(
            root.0
                .join(vault::receipt_files(&root.0).unwrap().pop().unwrap()),
        );
        let unsalted = june_core::sha256_hex(&june_core::canonical_json(&sent.payload));
        assert!(!log.unwrap().contains(&unsalted));

        std::fs::remove_file(root.0.join("salts").join(CONVERSATION)).unwrap();
        assert!(verify(&root.0).await.unwrap().ok);
        assert_eq!(salt(&root.0, CONVERSATION).await.unwrap(), None);
        // The conversation's next receipt gets a new salt, which does not
        // bind the old ones.
        append(&root.0, draft("later")).await.unwrap();
        let fresh = salt(&root.0, CONVERSATION).await.unwrap().unwrap();
        assert_ne!(first.payload_mac, payload_mac(&fresh, &sent.payload));
        assert_eq!(verify(&root.0).await.unwrap().count, 3);

        let mut nameless = draft("hi");
        nameless.targets = vec!["../me".to_owned()];
        let refused = append(&root.0, nameless).await.unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
    }

    #[tokio::test]
    async fn a_torn_tail_is_quarantined_and_the_chain_continues() {
        let root = TempDir::new();
        let first = append(&root.0, draft("one")).await.unwrap();
        let file = vault::receipt_files(&root.0).unwrap().pop().unwrap();
        let path = root.0.join(&file);
        let mut contents = std::fs::read_to_string(&path).unwrap();
        contents.push_str("{\"seq\":2,\"hash\":\"partial");
        std::fs::write(&path, &contents).unwrap();

        let second = append(&root.0, draft("two")).await.unwrap();
        assert_eq!(second.seq, first.seq + 1);
        assert_eq!(second.prev, first.hash);

        let repaired = std::fs::read_to_string(&path).unwrap();
        assert!(!repaired.contains("partial"));
        assert!(repaired.ends_with('\n'));

        let fragments: Vec<_> = std::fs::read_dir(root.0.join("receipts/.torn"))
            .unwrap()
            .flatten()
            .collect();
        assert_eq!(fragments.len(), 1);
        assert!(verify(&root.0).await.unwrap().ok);
    }

    #[tokio::test]
    async fn a_complete_tail_without_a_newline_is_kept() {
        let root = TempDir::new();
        let first = append(&root.0, draft("one")).await.unwrap();
        let file = vault::receipt_files(&root.0).unwrap().pop().unwrap();
        let path = root.0.join(&file);

        // A complete record that lost its trailing newline chains normally.
        let contents = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, contents.trim_end_matches('\n')).unwrap();

        let second = append(&root.0, draft("two")).await.unwrap();
        assert_eq!(second.seq, first.seq + 1);
        assert_eq!(second.prev, first.hash);
        let repaired = std::fs::read_to_string(&path).unwrap();
        assert!(repaired.ends_with('\n'));
        assert!(repaired.contains(&first.hash));
        assert!(verify(&root.0).await.unwrap().ok);
    }

    #[tokio::test]
    async fn a_torn_tail_that_is_not_utf8_is_recovered_not_skipped() {
        let root = TempDir::new();
        let first = append(&root.0, draft("one")).await.unwrap();
        let file = vault::receipt_files(&root.0).unwrap().pop().unwrap();
        let path = root.0.join(&file);
        let mut bytes = std::fs::read(&path).unwrap();
        let kept = bytes.clone();
        bytes.extend_from_slice(&[0xff, 0xfe, 0x7b]);
        std::fs::write(&path, &bytes).unwrap();

        let second = append(&root.0, draft("two")).await.unwrap();
        assert_eq!(second.seq, first.seq + 1);
        assert_eq!(second.prev, first.hash);

        // The surviving prefix is the original bytes; nothing was lossily
        // rewritten, and the discarded fragment is preserved byte for byte.
        assert!(std::fs::read(&path).unwrap().starts_with(&kept));
        let mut fragments = std::fs::read_dir(root.0.join("receipts/.torn"))
            .unwrap()
            .flatten();
        let fragment = fragments.next().expect("a quarantined fragment");
        assert!(fragments.next().is_none(), "one fragment only");
        assert_eq!(std::fs::read(fragment.path()).unwrap(), [0xff, 0xfe, 0x7b]);
        assert!(verify(&root.0).await.unwrap().ok);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_unreadable_receipt_file_fails_closed() {
        use std::os::unix::fs::PermissionsExt;
        let root = TempDir::new();
        append(&root.0, draft("one")).await.unwrap();
        let file = vault::receipt_files(&root.0).unwrap().pop().unwrap();
        let path = root.0.join(&file);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::read(&path).is_ok() {
            // Running as root: permissions do not block the read, so the case
            // under test cannot be set up here.
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            return;
        }
        assert!(append(&root.0, draft("two")).await.is_err());
        assert!(verify(&root.0).await.is_err());
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
    }

    #[tokio::test]
    async fn verify_reports_a_file_full_of_invalid_bytes() {
        let root = TempDir::new();
        append(&root.0, draft("one")).await.unwrap();
        let file = vault::receipt_files(&root.0).unwrap().pop().unwrap();
        std::fs::write(root.0.join(&file), [0xff, 0xfe, 0xfd]).unwrap();
        let result = verify(&root.0).await.unwrap();
        assert!(!result.ok);
        assert_eq!(result.broken_at.as_ref().map(|broken| broken.line), Some(1));
    }

    #[tokio::test]
    async fn an_unreadable_complete_line_fails_closed() {
        let root = TempDir::new();
        append(&root.0, draft("one")).await.unwrap();
        let file = vault::receipt_files(&root.0).unwrap().pop().unwrap();
        let path = root.0.join(&file);
        let mut contents = std::fs::read_to_string(&path).unwrap();
        contents.push_str("{not json}\n");
        std::fs::write(&path, &contents).unwrap();

        let error = append(&root.0, draft("two")).await.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("unreadable receipt"));
        // Nothing new was written and the corrupt line was left for a human.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), contents);
    }
}
