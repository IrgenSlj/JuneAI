//! A search of the web: switched on in the settings, shown before it goes,
//! and answered from as soon as the person said yes.

use std::io::{Read, Write};
use std::net::TcpListener;

use eframe::egui::{Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_daemon::search::Places;
use serde_json::json;

use crate::carry::press;
use crate::composer::{Desk, shows};
use crate::link::host::{Host, TempDir, says, scripted};

/// Two places that know one made-up page.
fn places() -> Places {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                head.push(byte[0]);
            }
            let page = json!({"title": "Quokka", "url": "https://wiki.example/Quokka",
                "description": "The quokka eats leaves."});
            let body = json!({ "results": [page] }).to_string();
            let head = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length:";
            write!(stream, "{head} {}\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    Places::at(&url)
}

#[test]
fn a_search_is_switched_on_shown_and_answered_after_one_yes() {
    let root = TempDir::new();
    let mut catalog = Catalog::shipped();
    catalog.search_at(places());
    let script = vec![says(&["It eats leaves, says the page Quokka."])];
    let _host = Host::new(&root, Some(scripted(script)), catalog);
    let mut desk = Desk::new(&root);
    desk.ready();
    press(&mut desk, "Settings");
    desk.until(|seen| shows(seen, "June searches nothing."));
    press(&mut desk, "Let June search the web");
    desk.until(|seen| shows(seen, "Stop searching the web"));
    press(&mut desk, "Close settings");

    desk.write("Search the web for quokka food");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| {
        shows(seen, "HELD FOR YOU")
            && shows(seen, "Only these words go to Wikipedia and Marginalia")
            && shows(seen, "quokka food")
    });
    desk.rest();
    press(&mut desk, "Approve");
    desk.until(|seen| shows(seen, "It eats leaves, says the page Quokka."));
    desk.until(|seen| shows(seen, "https://wiki.example/Quokka"));
}
