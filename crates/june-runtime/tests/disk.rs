//! The journal file: groups read back after reopening, a torn tail is cut,
//! damage fails closed, one writer holds the file, and a reader follows it.

mod common;

use std::fs;
use std::io::ErrorKind;

use common::TempDir;
use june_agent::{Entry, Origin};
use june_harness::task::Record;
use june_runtime::record::encode;
use june_runtime::{Disk, Follow, Journal, Opened};

fn group(n: usize) -> Vec<Record> {
    vec![
        Record::Run(Entry::User {
            text: format!("message {n}"),
            origin: Origin::Prompt,
        }),
        Record::Checked {
            check: format!("check-{n}"),
            passed: n.is_multiple_of(2),
        },
    ]
}

fn bytes(records: &[Record]) -> Vec<u8> {
    let mut out = Vec::new();
    records.iter().for_each(|record| encode(record, &mut out));
    out
}

fn open(path: &std::path::Path) -> Opened {
    Disk::open(path).unwrap_or_else(|error| panic!("open failed: {error}"))
}

#[test]
fn committed_groups_read_back_in_order() {
    let dir = TempDir::new();
    let path = dir.join("task.jsonl");
    let mut disk = Disk::create(&path).unwrap();
    disk.commit(&group(1)).unwrap();
    disk.commit(&[]).unwrap();
    disk.commit(&group(2)).unwrap();
    drop(disk);

    let Opened {
        mut disk,
        records,
        dropped,
    } = open(&path);
    assert_eq!(records, [group(1), group(2)].concat());
    assert_eq!(dropped, 0);
    disk.commit(&group(3)).unwrap();
    drop(disk);
    assert_eq!(open(&path).records, [group(1), group(2), group(3)].concat());
    let error = Disk::create(&path).err().map(|error| error.kind());
    assert_eq!(error, Some(ErrorKind::AlreadyExists));
}

#[test]
fn a_cut_anywhere_in_the_open_group_loses_only_that_group() {
    let dir = TempDir::new();
    let path = dir.join("task.jsonl");
    let committed = bytes(&[group(1), group(2)].concat());
    let open_group = group(3);
    let torn = bytes(&open_group);
    for cut in 0..torn.len() {
        let written = &torn[..cut];
        fs::write(&path, [committed.as_slice(), written].concat()).unwrap();
        let whole = written.iter().filter(|byte| **byte == b'\n').count();
        let kept = written
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map_or(0, |index| index + 1);

        let opened = open(&path);
        let expected = [group(1), group(2), open_group[..whole].to_vec()].concat();
        assert_eq!(opened.records, expected, "cut at {cut}");
        assert_eq!(opened.dropped, (cut - kept) as u64, "cut at {cut}");
        drop(opened);
        assert_eq!(fs::read(&path).unwrap().len(), committed.len() + kept);
    }
}

#[test]
fn a_journal_cut_mid_line_continues_after_the_cut() {
    let dir = TempDir::new();
    let path = dir.join("task.jsonl");
    let torn = bytes(&group(2));
    fs::write(
        &path,
        [bytes(&group(1)), torn[..torn.len() / 3].to_vec()].concat(),
    )
    .unwrap();

    let Opened { mut disk, .. } = open(&path);
    disk.commit(&group(3)).unwrap();
    drop(disk);
    let opened = open(&path);
    assert_eq!(opened.records, [group(1), group(3)].concat());
    assert_eq!(opened.dropped, 0);
}

#[test]
fn a_damaged_line_fails_closed_and_leaves_the_file_as_it_was() {
    let dir = TempDir::new();
    let path = dir.join("task.jsonl");
    let first = bytes(&group(1));
    let mut broken = first.clone();
    broken[0] = b'[';
    // A broken line, a blank line, and pages of zeros that reached the disk
    // out of order; each followed by a torn tail that must stay too.
    let damaged = [
        (broken, 1),
        ([first.as_slice(), b"\n"].concat(), 3),
        ([first.as_slice(), &[0; 40], b"\n"].concat(), 3),
    ];
    for (mut bytes, line) in damaged {
        bytes.extend_from_slice(b"{\"torn");
        fs::write(&path, &bytes).unwrap();
        let error = Disk::open(&path).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        let reason = format!("journal line {line}: not JSON");
        assert!(error.to_string().starts_with(&reason), "{error}");
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
}

#[test]
fn a_second_writer_is_refused_until_the_first_closes() {
    let dir = TempDir::new();
    let path = dir.join("task.jsonl");
    let held = |path| Disk::open(path).err().map(|error| error.kind());
    let disk = Disk::create(&path).unwrap();
    assert_eq!(held(&path), Some(ErrorKind::WouldBlock));
    drop(disk);
    let opened = open(&path);
    assert!(opened.records.is_empty());
    assert_eq!(held(&path), Some(ErrorKind::WouldBlock));
    drop(opened);
    assert!(open(&path).records.is_empty());
}

#[test]
fn a_reader_follows_whole_lines_while_the_writer_holds_the_file() {
    let dir = TempDir::new();
    let path = dir.join("task.jsonl");
    let mut disk = Disk::create(&path).unwrap();
    let mut follow = Follow::open(&path).unwrap();
    assert!(follow.read().unwrap().is_empty());
    disk.commit(&group(1)).unwrap();
    assert_eq!(follow.read().unwrap(), group(1));
    assert!(follow.read().unwrap().is_empty(), "each line once");

    // A writer that stops mid-line, as a crash leaves it.
    drop(disk);
    let torn = bytes(&group(2));
    let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut file, &torn[..torn.len() / 3]).unwrap();
    drop(file);
    assert!(
        follow.read().unwrap().is_empty(),
        "a line still being written"
    );

    let Opened { mut disk, .. } = open(&path);
    disk.commit(&group(3)).unwrap();
    assert_eq!(
        follow.read().unwrap(),
        group(3),
        "the cut bytes never appear"
    );
}
