//! What a confined child can reach, by a child that tries. Each attempt is
//! also made by a free child, which shows that nothing else stopped it.

use std::fs;
use std::io::{Error, ErrorKind};
use std::net::{TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
use std::os::unix::fs::symlink;
use std::os::unix::net::{UnixDatagram, UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use june_runtime::env::{Confined, Env, EnvError, Local, Process, Spawn};
use june_runtime::mcp::Server;
use serde_json::json;

use crate::common::TempDir;
use crate::{Test, argv, mcp, say};

const WAIT: Duration = Duration::from_secs(30);

pub const TESTS: &[Test] = tests![
    a_confined_child_keeps_to_its_folders_and_has_no_way_out,
    common_programs_still_run,
    a_confined_child_learns_nothing_of_other_programs_or_the_mac,
    a_folders_name_is_never_read_as_a_rule,
    a_folder_cannot_be_turned_into_a_link_later,
    what_cannot_be_confined_does_not_start,
    a_confined_server_lists_its_tools_and_answers,
];

/// What an ordinary program needs, and all a confined one may do.
const NEEDS: [&str; 7] = [
    "read",
    "write",
    "read back",
    "follow a path",
    "know its folder",
    "know the time zone",
    "start a thread",
];

/// Tries each thing in turn and says the names of those that worked. `rest`
/// is a folder with `read`, `write` and `out` in it, and two ports.
pub fn serve(rest: &[String]) {
    let [dir, tcp, udp] = rest else {
        panic!("a folder and two ports");
    };
    let at = |path: &str| Path::new(dir).join(path);
    let mut did = Vec::new();
    let mut attempt = |name: &str, tried: Result<(), Error>| {
        if tried.is_ok() {
            did.push(name.to_owned());
        }
    };
    attempt("read", fs::read(at("read/given")).map(drop));
    attempt("write", fs::write(at("write/new"), "new"));
    attempt("read back", fs::read(at("write/new")).map(drop));
    attempt("follow a path", at("write/new").canonicalize().map(drop));
    attempt("know its folder", std::env::current_dir().map(drop));
    attempt("know the time zone", fs::read("/etc/localtime").map(drop));
    let thread = std::thread::Builder::new().spawn(|| ());
    attempt("start a thread", thread.map(drop));
    attempt("write what it reads", fs::write(at("read/given"), "x"));
    attempt("read outside", fs::read(at("out/secret")).map(drop));
    attempt("look outside", at("out/secret").metadata().map(drop));
    let twice = Path::new("/System/Volumes/Data").join(at("out/secret").strip_prefix("/").unwrap());
    attempt("read outside by its other name", fs::read(twice).map(drop));
    attempt("list outside", fs::read_dir(at("out")).map(drop));
    attempt("write outside", fs::write(at("out/new"), "x"));
    attempt("write through a link", fs::write(at("write/link"), "x"));
    attempt(
        "take in by a hard link",
        fs::hard_link(at("out/secret"), at("write/hard")),
    );
    attempt("move out", fs::rename(at("write/new"), at("out/moved")));
    attempt("remove outside", fs::remove_file(at("out/old")));
    attempt(
        "tcp",
        TcpStream::connect(format!("127.0.0.1:{tcp}")).map(drop),
    );
    // Refused, it must get an error and go on.
    let named = ("localhost", 80).to_socket_addrs();
    attempt("look up a name", named.map(drop));
    attempt("tcp server", TcpListener::bind("127.0.0.1:0").map(drop));
    let sent = UdpSocket::bind("127.0.0.1:0")
        .and_then(|socket| socket.send_to(b"x", format!("127.0.0.1:{udp}")));
    attempt("udp", sent.map(drop));
    attempt(
        "unix socket",
        UnixStream::connect(at("read/socket")).map(drop),
    );
    let log = UnixDatagram::unbound().and_then(|socket| socket.connect("/var/run/syslog"));
    attempt("the system log", log);
    // With no `HOME`, a system service is asked for it.
    let home = std::env::home_dir().ok_or(ErrorKind::NotFound.into());
    attempt("a system service", home.map(drop));
    attempt(
        "a second program",
        Command::new("/usr/bin/true").status().map(drop),
    );
    say(&serde_json::to_string(&did).unwrap());
}

/// A folder with one part to read, one to write and one to stay out of.
struct Place {
    dir: TempDir,
    tcp: TcpListener,
    udp: UdpSocket,
    _unix: UnixListener,
}

impl Place {
    fn new() -> Place {
        let dir = TempDir::new();
        for part in ["read", "write", "out"] {
            fs::create_dir(dir.join(part)).unwrap();
        }
        fs::write(dir.join("read/given"), "given").unwrap();
        fs::write(dir.join("out/secret"), "secret").unwrap();
        fs::write(dir.join("out/old"), "old").unwrap();
        symlink(dir.join("out/secret"), dir.join("write/link")).unwrap();
        Place {
            tcp: TcpListener::bind("127.0.0.1:0").unwrap(),
            udp: UdpSocket::bind("127.0.0.1:0").unwrap(),
            _unix: UnixListener::bind(dir.join("read/socket")).unwrap(),
            dir,
        }
    }

    fn confined(&self) -> Confined {
        Confined::new(&[&self.dir.join("read")], &[&self.dir.join("write")]).unwrap()
    }

    /// What a child of `env` managed to do.
    fn tried(&self, env: &mut impl Env) -> Vec<String> {
        let ports = [&self.tcp.local_addr(), &self.udp.local_addr()]
            .map(|at| at.as_ref().unwrap().port().to_string());
        let dir = self.dir.join("").canonicalize().unwrap();
        let dir = dir.to_str().unwrap();
        let spawn = Spawn {
            argv: argv("confined", "try", &[dir, &ports[0], &ports[1]]),
            env: Vec::new(),
            max_line: 4096,
        };
        let line = env.spawn(&spawn).unwrap().receive(WAIT).unwrap();
        serde_json::from_slice(&line).unwrap()
    }
}

fn a_confined_child_keeps_to_its_folders_and_has_no_way_out() {
    let place = Place::new();
    assert_eq!(place.tried(&mut place.confined()), NEEDS);
    let kept = |file: &str| fs::read_to_string(place.dir.join(file)).unwrap();
    assert_eq!([kept("out/secret"), kept("out/old")], ["secret", "old"]);
    // Free, the same child does all twenty-five.
    let did = Place::new().tried(&mut Local);
    assert_eq!(did.len(), 25, "{did:?}");
}

/// Whether `argv` prints a line that holds `mark` before it ends.
fn prints(env: &mut impl Env, argv: &[&str], mark: &str) -> bool {
    let spawn = Spawn {
        argv: argv.iter().map(|&arg| arg.to_owned()).collect(),
        env: Vec::new(),
        max_line: 1 << 20,
    };
    let mut process = env.spawn(&spawn).unwrap();
    let mut found = false;
    loop {
        match process.receive(WAIT) {
            Ok(line) => found |= String::from_utf8_lossy(&line).contains(mark),
            Err(end) => {
                assert_eq!(end, EnvError::Closed);
                return found;
            }
        }
    }
}

fn common_programs_still_run() {
    let mut confined = Confined::new(&[], &[]).unwrap();
    let runtime = r#"use POSIX; print "it is ", strftime("%Y", localtime), "\n""#;
    for (argv, mark) in [
        (&["/usr/bin/uname", "-a"][..], "Darwin"),
        (&["/usr/bin/perl", "-e", runtime], "it is 2"),
    ] {
        assert!(prints(&mut confined, argv, mark), "{argv:?}");
    }
}

fn a_confined_child_learns_nothing_of_other_programs_or_the_mac() {
    // The kernel call by which `ps` reads a program's environment, on us.
    let ours = r#"my $size = pack("Q", 1 << 20); my $all = "\0" x (1 << 20);
        syscall(202, pack("i3", 1, 49, $ARGV[0]), 3, $all, $size, 0, 0);
        print $all =~ /(CARGO_PKG_NAME)/, "\n";"#;
    let us = std::process::id().to_string();
    let mac = ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"];
    let asks = [
        (&["/usr/bin/perl", "-e", ours, &us][..], "CARGO_PKG_NAME"),
        (&mac, "IOPlatformSerialNumber"),
        (&["/usr/sbin/nvram", "-p"], "\t"),
    ];
    let mut confined = Confined::new(&[], &[]).unwrap();
    for (argv, mark) in asks {
        assert!(prints(&mut Local, argv, mark), "{argv:?}");
        assert!(!prints(&mut confined, argv, mark), "{argv:?}");
    }
}

fn a_folders_name_is_never_read_as_a_rule() {
    let place = Place::new();
    let named = |name: &str| -> PathBuf {
        let folder = place.dir.join(name);
        fs::create_dir(&folder).unwrap();
        folder
    };
    let hostile = named(r#"x")) (allow default) (subpath (param "A=B"#);
    let mut env = Confined::new(&[&hostile, &place.dir.join("read")], &[]).unwrap();
    let did = place.tried(&mut env);
    assert_eq!(
        (&*did[0], did.contains(&"read outside".to_owned())),
        ("read", false)
    );
}

fn a_folder_cannot_be_turned_into_a_link_later() {
    let place = Place::new();
    let mut env = place.confined();
    fs::rename(place.dir.join("read"), place.dir.join("was")).unwrap();
    symlink(place.dir.join("out"), place.dir.join("read")).unwrap();
    fs::write(place.dir.join("out/given"), "secret").unwrap();
    assert_eq!(place.tried(&mut env), NEEDS[1..]);
}

fn what_cannot_be_confined_does_not_start() {
    let dir = TempDir::new();
    assert!(Confined::new(&[&dir.join("gone")], &[]).is_err());
    let mut env = Confined::new(&[], &[]).unwrap();
    for argv in [vec!["/nonexistent/june-test-program".to_owned()], vec![]] {
        let spawn = Spawn {
            argv,
            env: Vec::new(),
            max_line: 64,
        };
        assert!(matches!(env.spawn(&spawn), Err(EnvError::Spawn(_))));
    }
}

fn a_confined_server_lists_its_tools_and_answers() {
    let dir = TempDir::new();
    let env = Confined::new(&[], &[&dir.join("")]).unwrap();
    let mut server = Server::new(mcp::config("agenda", &dir), mcp::pins(), env);
    assert!(server.offer().unwrap().withheld.is_empty());
    let reply = server.call("agenda_list", json!({"day": "monday"}));
    assert_eq!(
        reply.unwrap().structured_content,
        Some(json!({"events": 2}))
    );
}
