//! Durable erasure intent. Pending and completed jobs both exclude their
//! conversations from use, even if a derivative file remains on disk.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use june_core::is_thread_id;
use serde::Deserialize;

const FILE: &str = "erasures.json";

#[derive(Deserialize)]
pub(crate) struct Fence {
    version: u32,
    jobs: BTreeMap<String, Job>,
}

#[derive(Deserialize)]
struct Job {
    conversations: BTreeSet<String>,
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
        if fence.version != 1
            || fence.jobs.iter().any(|(id, job)| {
                !job.conversations.contains(id)
                    || job.conversations.iter().any(|id| !is_thread_id(id))
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid erasure state",
            ));
        }
        Ok(fence)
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
