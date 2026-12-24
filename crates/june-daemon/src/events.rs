//! A conversation's events over SSE. The stream projects the journal's
//! committed records, sends the events after the client's `Last-Event-ID`,
//! then follows the journal as tasks append to it. Between records it
//! shows the reply streaming now as one live item, removed just before the
//! reply's record. Each event's SSE id is its seq, so a client that
//! reconnects with the last id it saw receives each later event once, in
//! order, and never a live item that has been replaced.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::HeaderValue;
use june_agent::Entry;
use june_harness::task::Record;
use june_protocol::{Endpoint, Event, EventBody, ItemId, ThreadId};
use june_runtime::{Follow, Projection};
use tokio::sync::mpsc::{self, Receiver, Sender};
use tokio::time::Instant;

use crate::live::{Hub, Reply};
use crate::web::{BEAT, HEARTBEAT, HttpError};

/// How often an open stream looks for new records.
const POLL: Duration = Duration::from_millis(100);

/// Opens the stream of the journal at `path`. A `last` id past the
/// journal's end is refused: the client holds records this journal lacks.
pub async fn stream(
    path: PathBuf,
    thread: &str,
    last: Option<&HeaderValue>,
    hub: Arc<Hub>,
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
        return Err(HttpError::new(409, Endpoint::PAST_END));
    }
    let (sender, receiver) = mpsc::channel(64);
    let follower = Follower {
        thread: thread.to_owned(),
        projection: Projection::new(ThreadId::from(thread)),
        after,
        held: Projection::live_version(after).map(|(base, change)| Held {
            base,
            change,
            sent: None,
        }),
    };
    tokio::spawn(send(follow, follower, records, hub, sender));
    Ok(receiver)
}

/// What one client has been sent.
struct Follower {
    thread: String,
    projection: Projection,
    /// The last seq sent.
    after: u64,
    /// The live item the client may hold.
    held: Option<Held>,
}

/// The records to send of those just `read`. A reply waits for one more
/// reading if none follows it yet: what comes at once is its end, or word
/// that June withdrew it.
fn settled(waits: &mut Option<Record>, read: Vec<Record>) -> Vec<Record> {
    let fresh = !read.is_empty();
    let mut records: Vec<Record> = waits.take().into_iter().chain(read).collect();
    let is_reply = |record: &mut Record| matches!(record, Record::Run(Entry::Assistant { .. }));
    if fresh {
        *waits = records.pop_if(is_reply);
    }
    records
}

/// Drops a withdrawn reply that is still to be sent, and its removal, which
/// `events` holds from `from` on: June writes both records at once.
fn unsay(events: &mut Vec<Event>, from: usize) {
    let gone: Vec<ItemId> = events[from..]
        .iter()
        .filter_map(|event| match &event.body {
            EventBody::Remove { item } => Some(item.clone()),
            _ => None,
        })
        .collect();
    for id in gone {
        let shows =
            |event: &Event| matches!(&event.body, EventBody::Upsert { item } if item.id == id);
        if events.iter().any(shows) {
            let removes =
                |event: &Event| matches!(&event.body, EventBody::Remove { item } if *item == id);
            events.retain(|event| !shows(event) && !removes(event));
        }
    }
}

/// A live item a client holds: the records before its reply, its change,
/// and how much of the reply's text the client has, unknown after a
/// reconnect.
struct Held {
    base: u64,
    change: u32,
    sent: Option<usize>,
}

impl Follower {
    /// The events for `records`, each live item removed just before the
    /// record that replaces it.
    fn records(&mut self, records: &[Record], events: &mut Vec<Event>) {
        for record in records {
            let replaced = self.projection.records();
            if self.held.take_if(|held| held.base == replaced).is_some() {
                events.push(self.projection.settle());
            }
            let from = events.len();
            self.projection.record(record, events);
            if matches!(record, Record::Run(Entry::Withdrawn)) {
                unsay(events, from);
            }
        }
    }

    /// The event that brings the client's live item up to `reply`, if the
    /// reply follows the records sent and has text the client lacks.
    fn live(&mut self, reply: &Reply) -> Option<Event> {
        let base = self.projection.records();
        if reply.base != base || reply.change == 0 {
            return None;
        }
        let held = self.held.as_ref().filter(|held| held.base == base);
        if held.is_some_and(|held| held.change >= reply.change) {
            return None;
        }
        let rest = held
            .and_then(|held| held.sent)
            .and_then(|sent| reply.text.get(sent..));
        let event = match rest {
            Some(rest) => self.projection.append(reply.change, rest.to_owned()),
            None => self.projection.live(reply.change, reply.text.clone()),
        };
        self.held = Some(Held {
            base,
            change: reply.change,
            sent: Some(reply.text.len()),
        });
        Some(event)
    }
}

async fn send(
    mut follow: Follow,
    mut follower: Follower,
    mut records: Vec<Record>,
    hub: Arc<Hub>,
    sender: Sender<Bytes>,
) {
    // The hub outlives this task, so its wake never closes.
    let mut wake = hub.watch();
    let (mut spoke, mut poll) = (Instant::now(), Instant::now() + POLL);
    let mut waits = None;
    loop {
        if hub.is_closed(&follower.thread) {
            return;
        }
        let mut events = Vec::new();
        follower.records(&records, &mut events);
        records.clear();
        let thread = follower.thread.clone();
        events.extend(hub.view(&thread, |reply| follower.live(reply)).flatten());
        for event in events {
            if event.seq.0 <= follower.after {
                continue;
            }
            follower.after = event.seq.0;
            if sender.send(frame(&event)).await.is_err() {
                return;
            }
            spoke = Instant::now();
        }
        // A reply's change wakes the stream at once; records wait for
        // the next poll.
        let woken = tokio::select! {
            () = tokio::time::sleep_until(poll) => false,
            changed = wake.changed() => changed.is_ok(),
        };
        if sender.is_closed() {
            return;
        }
        if woken {
            continue;
        }
        poll = Instant::now() + POLL;
        if spoke.elapsed() >= HEARTBEAT {
            if sender.send(BEAT).await.is_err() {
                return;
            }
            spoke = Instant::now();
        }
        let read = tokio::task::spawn_blocking(move || {
            let records = follow.read();
            (follow, records)
        })
        .await;
        let Ok((back, read)) = read else { return };
        follow = back;
        records = match read {
            Ok(read) => settled(&mut waits, read),
            Err(error) => {
                crate::note!("june: following a journal stopped: {error}");
                return;
            }
        };
    }
}

fn frame(event: &Event) -> Bytes {
    let data = serde_json::to_string(event).expect("an event serialises");
    Bytes::from(format!("id: {}\ndata: {data}\n\n", event.seq.0))
}
