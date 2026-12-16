//! A conversation's events over SSE. The stream projects the journal's
//! committed records, sends the events after the client's `Last-Event-ID`,
//! then follows the journal as tasks append to it. Each event's SSE id is
//! its seq, so a client that reconnects with the last id it saw receives
//! each later event once, in order.

use std::io;
use std::path::PathBuf;
use std::time::Duration;

use bytes::Bytes;
use http::HeaderValue;
use june_harness::task::Record;
use june_protocol::{Event, ThreadId};
use june_runtime::{Follow, Projection};
use tokio::sync::mpsc::{self, Receiver, Sender};

use crate::web::HttpError;

/// How often an open stream looks for new records.
const POLL: Duration = Duration::from_millis(100);
/// How long a stream stays silent before it sends a comment, whose write
/// finds a client that has gone.
const HEARTBEAT: Duration = Duration::from_secs(15);

/// Opens the stream of the journal at `path`. A `last` id past the
/// journal's end is refused: the client holds records this journal lacks.
pub async fn stream(
    path: PathBuf,
    thread: &str,
    last: Option<&HeaderValue>,
) -> Result<Receiver<Bytes>, HttpError> {
    let invalid = || HttpError::new(400, "Last-Event-ID must be an event seq");
    let after = match last {
        None => 0,
        Some(value) => value
            .to_str()
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .ok_or_else(invalid)?,
    };
    let opened = tokio::task::spawn_blocking(move || {
        let mut follow = Follow::open(&path)?;
        let records = follow.read()?;
        Ok::<_, io::Error>((follow, records))
    })
    .await
    .map_err(HttpError::internal)?;
    let (follow, records) = opened.map_err(|error| match error.kind() {
        io::ErrorKind::NotFound => HttpError::new(404, "no such conversation"),
        _ => HttpError::internal(error),
    })?;
    if usize::try_from(after >> 32).map_or(true, |record| record > records.len()) {
        return Err(HttpError::new(
            409,
            "Last-Event-ID is past the end of this conversation",
        ));
    }
    let (sender, receiver) = mpsc::channel(64);
    let projection = Projection::new(ThreadId::from(thread));
    tokio::spawn(send(follow, projection, records, after, sender));
    Ok(receiver)
}

async fn send(
    mut follow: Follow,
    mut projection: Projection,
    mut records: Vec<Record>,
    after: u64,
    sender: Sender<Bytes>,
) {
    let mut quiet = Duration::ZERO;
    loop {
        let mut events = Vec::new();
        for record in &records {
            projection.record(record, &mut events);
        }
        for event in events.iter().filter(|event| event.seq.0 > after) {
            if sender.send(frame(event)).await.is_err() {
                return;
            }
            quiet = Duration::ZERO;
        }
        tokio::time::sleep(POLL).await;
        quiet += POLL;
        if quiet >= HEARTBEAT {
            if sender.send(Bytes::from_static(b":\n\n")).await.is_err() {
                return;
            }
            quiet = Duration::ZERO;
        }
        if sender.is_closed() {
            return;
        }
        let read = tokio::task::spawn_blocking(move || {
            let records = follow.read();
            (follow, records)
        })
        .await;
        let Ok((back, read)) = read else { return };
        follow = back;
        records = match read {
            Ok(records) => records,
            Err(error) => {
                eprintln!("june: following a journal stopped: {error}");
                return;
            }
        };
    }
}

fn frame(event: &Event) -> Bytes {
    let data = serde_json::to_string(event).expect("an event serialises");
    Bytes::from(format!("id: {}\ndata: {data}\n\n", event.seq.0))
}
