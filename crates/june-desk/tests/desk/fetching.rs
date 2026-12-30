//! A new person's first day: with no model here, one press has Ollama fetch
//! one, and June answers with it. No terminal, no web page.

use std::io::Write;
use std::net::TcpListener;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use eframe::egui::{Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_desk::talk::Phase;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{Host, TempDir, request, says, stream};
use crate::talk::messages;
use crate::window::{Seen, find};

/// The tests' computer does not tell its memory, so June offers the lightest.
const MODEL: &str = "gemma4:e2b";
const GET: &str = "Get gemma4:e2b";
const STOP: &str = "Stop getting gemma4:e2b";

/// The way to a fetch that goes on: each line is one piece of news, and it
/// ends when this is gone.
type News = Sender<String>;

/// A stand-in for Ollama with `models`, which hands each fetch to the test.
fn ollama(models: &[&str]) -> (String, Receiver<News>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (pulls, came) = mpsc::channel();
    let models: Vec<_> = models.iter().map(|&id| id.to_owned()).collect();
    let models = Arc::new(Mutex::new(models));
    std::thread::spawn(move || {
        for socket in listener.incoming() {
            let (mut socket, pulls) = (socket.unwrap(), pulls.clone());
            let models = Arc::clone(&models);
            std::thread::spawn(move || {
                let asked = request(&socket);
                if asked.starts_with("GET ") {
                    let list = models.lock().unwrap();
                    let list: Vec<_> = list.iter().map(|id| json!({ "id": id })).collect();
                    let list = json!({ "data": list }).to_string();
                    let head = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length:";
                    let _ = write!(socket, "{head} {}\r\n\r\n{list}", list.len());
                } else if asked.starts_with("POST /api/pull") {
                    let (news, lines) = mpsc::channel::<String>();
                    let _ = pulls.send(news);
                    let _ = write!(socket, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
                    for line in lines {
                        if line.contains("success") {
                            models.lock().unwrap().push(MODEL.to_owned());
                        }
                        if writeln!(socket, "{line}").is_err() {
                            break;
                        }
                    }
                } else if asked.contains("You read one message and list") {
                    let _ = stream(&mut socket, says(&["NONE"]));
                } else if !asked.is_empty() {
                    let _ = stream(&mut socket, says(&["Good evening."]));
                }
            });
        }
    });
    (url, came)
}

fn desk(models: &[&str]) -> (TempDir, Host, Desk, Receiver<News>) {
    let root = TempDir::new();
    let (url, came) = ollama(models);
    let host = Host::new(&root, Some(url), Catalog::default());
    let desk = Desk::new(&root);
    (root, host, desk, came)
}

/// Presses the button that reads `words`, and waits for the fetch it begins.
fn get(desk: &mut Desk, came: &Receiver<News>) -> News {
    let seen = desk.until(|seen| reads(seen, GET));
    let at = exactly(&seen, GET).at.center();
    desk.press(at);
    let news = came.recv_timeout(std::time::Duration::from_secs(10));
    news.expect("one press begins it")
}

fn reads(seen: &[Seen], words: &str) -> bool {
    seen.iter().any(|seen| seen.words == words)
}

fn exactly<'a>(seen: &'a [Seen], words: &str) -> &'a Seen {
    let found = seen.iter().find(|seen| seen.words == words);
    found.unwrap_or_else(|| panic!("{words} does not show: {seen:#?}"))
}

fn part(here: u64) -> String {
    json!({ "digest": "a", "total": 7_162_405_886_u64, "completed": here }).to_string()
}

#[test]
fn a_new_person_gets_a_model_with_one_press_and_a_first_answer() {
    let (_root, _host, mut desk, came) = desk(&[]);
    let news = get(&mut desk, &came);
    news.send(part(3_200_000_000)).unwrap();
    let seen = desk.until(|seen| shows(seen, "3.2 of 7.2 GB"));
    assert!(reads(&seen, STOP) && !reads(&seen, GET));
    assert!(desk.gave().is_empty(), "no page opens");
    let turn = desk.talk.turn().unwrap();
    assert!(turn.words.contains("I am getting gemma4:e2b"), "{turn:?}");

    // Away from the settings it goes on, and June says so.
    desk.talk.close_drawer();
    news.send(part(5_000_000_000)).unwrap();
    desk.until(|seen| shows(seen, "5.0 of 7.2 GB"));
    news.send(json!({ "status": "success" }).to_string())
        .unwrap();
    drop(news);
    desk.until(|seen| shows(seen, &format!("on this computer · {MODEL}")));
    let model = match desk.talk.phase() {
        Phase::Ready(model) => model.clone(),
        other => panic!("{other:?}"),
    };
    assert_eq!(model.choice.model, MODEL);
    assert!(!model.leaves_device);
    desk.write("Hi");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Good evening."));
    assert_eq!(messages(&desk.talk), ["> Hi", "Good evening."]);
}

#[test]
fn a_fetch_can_be_stopped_and_begun_again() {
    let (_root, _host, mut desk, came) = desk(&[]);
    let news = get(&mut desk, &came);
    let seen = desk.until(|seen| reads(seen, STOP));
    desk.press(exactly(&seen, STOP).at.center());
    desk.until(|seen| reads(seen, GET));
    drop(news);
    let _news = get(&mut desk, &came);
    desk.until(|seen| reads(seen, STOP));
}

#[test]
fn a_fetch_that_fails_says_why_under_its_button() {
    let (_root, _host, mut desk, came) = desk(&[]);
    let news = get(&mut desk, &came);
    let full = json!({ "error": "write: no space left on device" });
    news.send(full.to_string()).unwrap();
    let seen = desk.until(|seen| shows(seen, "the disk is full"));
    assert!(reads(&seen, GET), "they can try again");
    assert_eq!(*desk.talk.phase(), Phase::NeedsModel);
}

#[test]
fn one_window_goes_on_with_what_another_began() {
    let (root, _host, mut desk, came) = desk(&[]);
    let news = get(&mut desk, &came);
    news.send(part(1_000_000_000)).unwrap();
    desk.until(|seen| shows(seen, "1.0 of 7.2 GB"));
    let mut later = Desk::new(&root);
    later.until(|seen| shows(seen, "1.0 of 7.2 GB") && reads(seen, STOP));
}

#[test]
fn a_model_that_comes_does_not_take_the_place_of_the_one_that_answers() {
    let (_root, _host, mut desk, came) = desk(&["a-model"]);
    let seen = desk.until(|seen| shows(seen, "a-model"));
    desk.press(find(&seen, "June · AI").at.center());
    let news = get(&mut desk, &came);
    news.send(json!({ "status": "success" }).to_string())
        .unwrap();
    drop(news);
    desk.until(|seen| reads(seen, MODEL) && !reads(seen, STOP));
    let phase = desk.talk.phase();
    assert!(matches!(phase, Phase::Ready(model) if model.choice.model == "a-model"));
}
