use std::io;
use std::path::Path;

use june_harness::schedule::Slot;
use june_runtime::Disk;

use super::Conversation;
use crate::vault::journal_path;

impl Conversation {
    /// Whether `slot` was claimed before, erased since or not.
    /// [`claim_slot`](Self::claim_slot) still decides.
    pub(crate) async fn claimed(root: &Path, slot: &Slot) -> io::Result<bool> {
        let id = slot.conversation();
        Ok(tokio::fs::try_exists(journal_path(root, id)).await?
            || crate::fence::Fence::read(root).await?.contains(id))
    }

    /// Claims a slot by creating its journal exclusively. An existing journal
    /// consumes the slot, even if a crash happened before the first append.
    pub fn claim_slot(root: &Path, slot: &Slot) -> io::Result<Option<Self>> {
        if crate::fence::Fence::load(root)?.contains(slot.conversation()) {
            return Ok(None);
        }
        let disk = match Disk::create(&journal_path(root, slot.conversation())) {
            Ok(disk) => disk,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(Some(Self {
            id: slot.conversation().to_owned(),
            disk,
            records: Vec::new(),
            recovered: None,
            open: false,
            sent: Default::default(),
            steers: None,
        }))
    }
}
