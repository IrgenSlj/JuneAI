//! Small HTTP helpers shared by the daemon's routes.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http::header::{CONTENT_LENGTH, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use http::{Response, StatusCode};
use http_body::{Body, Frame};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use tokio::sync::mpsc::Receiver;

use crate::static_files::StaticFile;

const MAX_BODY: usize = 1_000_000;

pub type Resp = Response<BoxBody<Bytes, Infallible>>;

#[derive(Debug)]
pub struct HttpError {
    pub status: StatusCode,
    pub message: String,
}

impl HttpError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        Self {
            status,
            message: message.into(),
        }
    }

    pub fn internal(error: impl std::fmt::Display) -> Self {
        Self::new(500, error.to_string())
    }
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.status.as_u16(), self.message)
    }
}

impl std::error::Error for HttpError {}

/// Constant-time comparison of the header's bytes with the token's bytes.
pub fn same_secret(given: Option<&HeaderValue>, expected: &str) -> bool {
    let Some(value) = given else {
        return false;
    };
    let Ok(given) = value.to_str() else {
        return false;
    };
    let given = given.as_bytes();
    let expected = expected.as_bytes();
    if given.len() != expected.len() {
        return false;
    }
    let mut difference = 0_u8;
    for (left, right) in given.iter().zip(expected) {
        difference |= left ^ right;
    }
    difference == 0
}

pub fn security_headers(headers: &mut HeaderMap, script_hashes: &[String]) {
    let mut csp = String::from("default-src 'self'; script-src 'self'");
    for hash in script_hashes {
        csp.push(' ');
        csp.push_str(hash);
    }
    csp.push_str(
        "; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; \
         connect-src 'self' ipc: http://ipc.localhost; object-src 'none'; base-uri 'none'; \
         form-action 'self'; frame-ancestors 'none'",
    );
    headers.insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_str(&csp).expect("CSP is ASCII"),
    );
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        HeaderName::from_static("cache-control"),
        HeaderValue::from_static("no-store"),
    );
}

pub fn json_response(status: StatusCode, body: &serde_json::Value) -> Resp {
    let bytes =
        serde_json::to_vec(body).unwrap_or_else(|_| br#"{"error":"internal error"}"#.to_vec());
    let length = bytes.len();
    let mut response = Response::new(Full::new(Bytes::from(bytes)).boxed());
    *response.status_mut() = status;
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    response.headers_mut().insert(
        CONTENT_LENGTH,
        HeaderValue::from_str(&length.to_string()).expect("length is ASCII"),
    );
    security_headers(response.headers_mut(), &[]);
    response
}

/// A file that the window writes where the person wants it.
pub fn bytes_response(bytes: Vec<u8>) -> Resp {
    let length = HeaderValue::from(bytes.len());
    let mut response = Response::new(Full::new(Bytes::from(bytes)).boxed());
    let kind = HeaderValue::from_static("application/octet-stream");
    response.headers_mut().insert(CONTENT_TYPE, kind);
    response.headers_mut().insert(CONTENT_LENGTH, length);
    security_headers(response.headers_mut(), &[]);
    response
}

pub fn error_response(status: StatusCode, message: &str) -> Resp {
    json_response(status, &serde_json::json!({ "error": message }))
}

/// A body that sends each event as it arrives and ends when the sender
/// closes.
struct Events(Receiver<Bytes>);

impl Body for Events {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        self.0
            .poll_recv(cx)
            .map(|bytes| bytes.map(|bytes| Ok(Frame::data(bytes))))
    }
}

/// How long an event stream stays silent before it sends [`BEAT`], a
/// comment whose write finds a client that has gone.
pub(crate) const HEARTBEAT: Duration = Duration::from_secs(15);
pub(crate) const BEAT: Bytes = Bytes::from_static(b":\n\n");

pub fn sse_response(events: Receiver<Bytes>) -> Resp {
    let mut response = Response::new(Events(events).boxed());
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response.headers_mut().insert(
        HeaderName::from_static("connection"),
        HeaderValue::from_static("keep-alive"),
    );
    security_headers(response.headers_mut(), &[]);
    response
}

pub fn file_response(head: bool, file: &StaticFile) -> Resp {
    let body = if head {
        Bytes::new()
    } else {
        file.body.clone()
    };
    let mut response = Response::new(Full::new(body).boxed());
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(file.content_type));
    response.headers_mut().insert(
        CONTENT_LENGTH,
        HeaderValue::from_str(&file.body.len().to_string()).expect("length is ASCII"),
    );
    security_headers(response.headers_mut(), &file.script_hashes);
    response
}

/// The whole request body, refusing it once it passes `max` bytes.
pub async fn read_body(body: Incoming, max: usize) -> Result<Bytes, HttpError> {
    let mut body = body;
    let mut bytes = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(HttpError::internal)?;
        if let Some(data) = frame.data_ref() {
            if bytes.len() + data.len() > max {
                return Err(HttpError::new(413, "request body too large"));
            }
            bytes.extend_from_slice(data);
        }
    }
    Ok(Bytes::from(bytes))
}

/// The JSON of an ordinary request.
pub async fn json(body: Incoming) -> Result<serde_json::Value, HttpError> {
    read_json(body, MAX_BODY).await
}

pub async fn read_json(body: Incoming, max: usize) -> Result<serde_json::Value, HttpError> {
    let bytes = read_body(body, max).await?;
    serde_json::from_slice(&bytes).map_err(|_| HttpError::new(400, "body is not JSON"))
}

/// Read a small response body (for provider error messages and model lists).
pub async fn read_all(mut body: Incoming, max: usize) -> Result<Bytes, String> {
    let mut bytes = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|error| error.to_string())?;
        if let Some(data) = frame.data_ref() {
            if bytes.len() + data.len() > max {
                return Err("response body too large".to_owned());
            }
            bytes.extend_from_slice(data);
        }
    }
    Ok(Bytes::from(bytes))
}
