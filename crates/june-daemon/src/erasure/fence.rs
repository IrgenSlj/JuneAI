//! Durable erasure intent. Pending and completed jobs both exclude their
//! conversations from use, even if a derivative file remains on disk.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use june_core::is_thread_id;
use serde::{Deserialize, Serialize};

use crate::vault;

pub(crate) const FILE: &str = "erasures.json";

/// Held across each read-modify-write of the file.
static WRITE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Deserialize, Serialize)]
pub(crate) struct Fence {
    version: u32,
    jobs: BTreeMap<String, Job>,
}

#[derive(Deserialize, Serialize)]
struct Job {
    conversations: BTreeSet<String>,
    complete: bool,
}

impl Fence {
    pub(crate) fn load(root: &Path) -> io::Result<Self> {
        Self::decode(std::fs::read(root.join(FILE)))
    }

    pub(crate) async fn read(root: &Path) -> io::Result<Self> {
        Self::decode(tokio::fs::read(root.join(FILE)).await)
    }

    fn decode(bytes: io::Result<Vec<u8>>) -> io::Result<Self> {
        let bytes = match bytes {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Self {
                    version: 1,
                    jobs: BTreeMap::new(),
                });
            }
            Err(error) => return Err(error),
        };
        let fence: Self = serde_json::from_slice(&bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        if !fence.valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid erasure state",
            ));
        }
        Ok(fence)
    }

    /// Each job names itself among its conversations, all thread ids.
    fn valid(&self) -> bool {
        self.version == 1
            && self.jobs.iter().all(|(id, job)| {
                job.conversations.contains(id)
                    && job.conversations.iter().all(|id| is_thread_id(id))
            })
    }

    /// Jobs whose cleanup has not finished, by job id.
    pub(crate) fn pending(&self) -> impl Iterator<Item = (&String, &BTreeSet<String>)> {
        self.jobs
            .iter()
            .filter(|(_, job)| !job.complete)
            .map(|(id, job)| (id, &job.conversations))
    }

    /// Record a pending job, which fences `conversations` before any of
    /// their files is removed.
    pub(crate) async fn add(
        root: &Path,
        job: &str,
        conversations: &BTreeSet<String>,
    ) -> io::Result<()> {
        let _guard = WRITE_LOCK.lock().await;
        let mut fence = Self::read(root).await?;
        if fence.jobs.contains_key(job) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "erasure job already recorded",
            ));
        }
        let pending = Job {
            conversations: conversations.clone(),
            complete: false,
        };
        fence.jobs.insert(job.to_owned(), pending);
        fence.save(root).await
    }

    /// Record that the cleanup of `job` finished. Its conversations stay fenced.
    pub(crate) async fn finish(root: &Path, job: &str) -> io::Result<()> {
        let _guard = WRITE_LOCK.lock().await;
        let mut fence = Self::read(root).await?;
        let entry = fence
            .jobs
            .get_mut(job)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such erasure job"))?;
        entry.complete = true;
        fence.save(root).await
    }

    /// A state that would fail to load is never written: it would close
    /// every conversation.
    async fn save(&self, root: &Path) -> io::Result<()> {
        if !self.valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid erasure state",
            ));
        }
        let mut bytes = serde_json::to_vec(self).map_err(io::Error::other)?;
        bytes.push(b'\n');
        vault::write_bytes(root, FILE, &bytes).await
    }

    pub(crate) fn contains(&self, id: &str) -> bool {
        self.jobs.values().any(|job| job.conversations.contains(id))
    }

    pub(crate) fn check(&self, id: &str) -> io::Result<()> {
        if !is_thread_id(id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid conversation id",
            ));
        }
        if self.contains(id) {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "conversation has been fenced for erasure",
            ));
        }
        Ok(())
    }
}
