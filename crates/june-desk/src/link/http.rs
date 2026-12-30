//! One call to the daemon on loopback, over a blocking socket. The request
//! is HTTP/1.0, so the daemon ends its answer by closing the connection and
//! never splits a body into chunks.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

use june_protocol::{Endpoint, Seq};
use serde_json::Value;

const CONNECT: Duration = Duration::from_secs(2);
/// How long an answer may stay silent. A decision runs its writer first.
const ANSWER: Duration = Duration::from_secs(60);
/// The daemon speaks at least every 15 s on an open event stream, so a
/// stream silent for longer than this is dead.
const STREAM: Duration = Duration::from_secs(40);
/// The most read from an answer; an event stream has no bound.
const MAX_ANSWER: u64 = 4 * 1024 * 1024;
const MAX_HEADERS: usize = 100;

/// Why a call gave no result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallError {
    /// The daemon did not answer, or not in full.
    Lost(String),
    /// The daemon refused, with its status and its words.
    Refused(u16, String),
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lost(why) => write!(f, "June did not answer: {why}"),
            Self::Refused(_, why) => f.write_str(why),
        }
    }
}

impl std::error::Error for CallError {}

impl From<io::Error> for CallError {
    fn from(error: io::Error) -> Self {
        Self::Lost(error.to_string())
    }
}

/// Calls `path`: a POST with a `body`, a GET without. Returns the JSON of a
/// successful answer.
pub fn call(at: &Endpoint, path: &str, body: Option<&Value>) -> Result<Value, CallError> {
    let body = body.map(Value::to_string);
    send(at, path, body.as_deref().map(json), None, Some(ANSWER))?.json()
}

/// Puts `body` at `path`, and returns the JSON of the answer.
pub fn put(at: &Endpoint, path: &str, body: &Value) -> Result<Value, CallError> {
    let body = body.to_string();
    let body = ("PUT", "application/json", body.as_bytes());
    send(at, path, Some(body), None, Some(ANSWER))?.json()
}

/// Hands over `bytes` as they are, and returns the JSON of the answer.
pub fn hand(at: &Endpoint, path: &str, bytes: &[u8]) -> Result<Value, CallError> {
    let body = ("POST", "application/octet-stream", bytes);
    send(at, path, Some(body), None, Some(ANSWER))?.json()
}

/// Gets the bytes at `path`, at most `most`.
pub fn fetch(
    at: &Endpoint,
    path: &str,
    body: Option<&Value>,
    most: u64,
) -> Result<Vec<u8>, CallError> {
    let body = body.map(Value::to_string);
    let body = body.as_deref().map(json);
    Ok(send(at, path, body, None, Some(ANSWER))?.bytes(most)?)
}

fn json(body: &str) -> Body<'_> {
    ("POST", "application/json", body.as_bytes())
}

/// What a request carries: how it is sent, its kind and its bytes.
type Body<'a> = (&'static str, &'static str, &'a [u8]);

/// Posts `body` to a call that answers when June gets to it, however long
/// that takes. A daemon that ends closes the connection.
pub fn wait(at: &Endpoint, path: &str, body: &Value) -> Result<Value, CallError> {
    let body = body.to_string();
    send(at, path, Some(json(&body)), None, None)?.json()
}

/// Opens the event stream at `path`, after the event `last`.
pub fn events(
    at: &Endpoint,
    path: &str,
    last: Option<Seq>,
) -> Result<BufReader<TcpStream>, CallError> {
    let answer = send(at, path, None, last, Some(STREAM))?;
    Ok(answer.body)
}

struct Answer {
    length: Option<u64>,
    body: BufReader<TcpStream>,
}

impl Answer {
    fn json(self) -> Result<Value, CallError> {
        let text = self.text()?;
        serde_json::from_str(&text).map_err(|error| CallError::Lost(error.to_string()))
    }

    fn text(self) -> io::Result<String> {
        let bytes = self.bytes(MAX_ANSWER)?;
        String::from_utf8(bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }

    fn bytes(self, most: u64) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.body.take(most).read_to_end(&mut bytes)?;
        match self.length {
            Some(length) if length != bytes.len() as u64 => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the answer was cut short",
            )),
            _ => Ok(bytes),
        }
    }
}

fn send(
    at: &Endpoint,
    path: &str,
    body: Option<Body<'_>>,
    last: Option<Seq>,
    silence: Option<Duration>,
) -> Result<Answer, CallError> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, at.port));
    let mut stream = TcpStream::connect_timeout(&address, CONNECT)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(silence)?;
    stream.set_write_timeout(silence)?;
    let method = body.map_or("GET", |(method, ..)| method);
    let mut request = format!(
        "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nx-june-token: {}\r\n",
        at.port, at.token
    );
    if let Some(Seq(last)) = last {
        request.push_str(&format!("Last-Event-ID: {last}\r\n"));
    }
    if let Some((_, kind, bytes)) = body {
        let length = bytes.len();
        request.push_str(&format!(
            "Content-Type: {kind}\r\nContent-Length: {length}\r\n"
        ));
    }
    request.push_str("\r\n");
    let mut request = request.into_bytes();
    request.extend_from_slice(body.map_or(&[], |(.., bytes)| bytes));
    stream.write_all(&request)?;

    let mut body = BufReader::new(stream);
    let status = line(&mut body)?;
    let status: u16 = status
        .split(' ')
        .nth(1)
        .and_then(|status| status.parse().ok())
        .ok_or_else(|| CallError::Lost("the answer is not HTTP".to_owned()))?;
    let mut length = None;
    for _ in 0..MAX_HEADERS {
        let header = line(&mut body)?;
        if header.is_empty() {
            let answer = Answer { length, body };
            return if (200..300).contains(&status) {
                Ok(answer)
            } else {
                Err(CallError::Refused(status, refusal(answer)))
            };
        }
        if let Some((name, value)) = header.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().ok();
        }
    }
    Err(CallError::Lost("the answer has too many headers".into()))
}

/// The daemon's words for a refusal.
fn refusal(answer: Answer) -> String {
    let text = answer.text().unwrap_or_default();
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| value["error"].as_str().map(str::to_owned))
        .unwrap_or_else(|| "June refused without a reason".to_owned())
}

/// One header line without its ending.
fn line(body: &mut BufReader<TcpStream>) -> io::Result<String> {
    let mut line = String::new();
    body.take(16 * 1024).read_line(&mut line)?;
    if !line.ends_with('\n') {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    line.truncate(line.trim_end().len());
    Ok(line)
}
