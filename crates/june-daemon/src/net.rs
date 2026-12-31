//! A small HTTP/1.1 client over TCP or TLS.
//!
//! `https` trusts the Mozilla roots compiled in by `webpki-roots` and nothing
//! else, the same on every OS; tests and the sandbox add their own root with
//! `HttpClient::with_extra_roots`. Only HTTP/1.1 is spoken (ALPN `http/1.1`).
//! Redirects are never followed: hyper does not, and a provider that answers
//! 3xx gets that status back, so a key is never replayed to a second host.
//!
//! Timeouts live on the client so tests can shorten them. The connect timeout
//! covers the TCP connect and the TLS handshake. The idle timeout covers the
//! wait for response headers here and each body frame in callers. The list
//! timeout bounds a whole model listing across its pages.
//!
//! Defence in depth: a credential is refused over plain http, and a URL with a
//! user name or password is refused always.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderValue, Method, Request, StatusCode, Uri, header::HOST};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::rt::ReadBufCursor;
use june_llm::Auth;
use rustls::pki_types::{CertificateDer, ServerName};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

use crate::secrets::Secret;

/// June names herself and nobody who uses her.
pub(crate) const AGENT: &str = concat!(
    "June/",
    env!("CARGO_PKG_VERSION"),
    " (a personal assistant)"
);

/// TCP connect plus TLS handshake (the default).
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Waiting for response headers, and in callers for each body frame (the
/// default). A local
/// model may take a minute or two to load before it answers; Anthropic sends
/// pings while it thinks.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// A whole model listing, across all its pages (the default).
pub const LIST_TIMEOUT: Duration = Duration::from_secs(30);

/// A duration for messages: milliseconds under a second, seconds below a
/// minute, minutes otherwise.
pub fn describe(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds == 0 {
        format!("{} ms", duration.as_millis())
    } else if seconds < 60 {
        format!("{seconds} seconds")
    } else {
        let minutes = seconds / 60;
        format!("{minutes} minute{}", if minutes == 1 { "" } else { "s" })
    }
}

/// An authentication header, built only from a stored key. Its value is marked
/// sensitive so hyper keeps it out of debug output.
pub struct Credential {
    name: &'static str,
    value: HeaderValue,
}

impl Credential {
    /// The header a protocol wants for `secret`, or `None` when it wants none.
    pub fn for_auth(auth: Auth, secret: &Secret) -> Option<Self> {
        let (name, text) = match auth {
            Auth::None => return None,
            Auth::Bearer => ("authorization", format!("Bearer {}", secret.expose())),
            Auth::ApiKeyHeader(name) => (name, secret.expose().to_owned()),
        };
        // A secret is printable ASCII, so this cannot fail; if it ever did,
        // sending nothing is safer than sending something else.
        let mut value = HeaderValue::from_str(&text).ok()?;
        value.set_sensitive(true);
        Some(Self { name, value })
    }
}

impl std::fmt::Debug for Credential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Credential")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

pub struct HttpResponse {
    pub status: StatusCode,
    pub body: Incoming,
    /// The client's idle timeout, for callers reading the body.
    pub idle: Duration,
}

impl HttpResponse {
    /// Pull a readable message out of an error body. Callers redact keys.
    pub async fn error_message(self, host: &str, max: usize) -> String {
        let status = self.status.as_u16();
        let body = match tokio::time::timeout(self.idle, crate::web::read_all(self.body, max)).await
        {
            Ok(read) => read.unwrap_or_default(),
            Err(_) => Bytes::new(),
        };
        let text = String::from_utf8_lossy(&body);
        let bounded = |message: &str| message.chars().take(500).collect::<String>();
        if let Ok(json) = serde_json::from_str(&text)
            && let Some(message) = message_of(&json)
        {
            return bounded(message);
        }
        let text = bounded(&text);
        if text.is_empty() {
            format!("{host} answered {status}")
        } else {
            text
        }
    }
}

/// Where the providers put the words of an error.
fn message_of(json: &serde_json::Value) -> Option<&str> {
    let error = &json["error"];
    [error, &error["message"], &json["message"], &json["detail"]]
        .into_iter()
        .find_map(serde_json::Value::as_str)
}

/// The ring provider. rustls deprecated its constructor because ring lacks
/// post-quantum key exchange; the provider choice is an open founder question
/// in PLAN.md.
#[allow(deprecated)]
pub(crate) fn crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

#[derive(Clone)]
pub struct HttpClient {
    tls: TlsConnector,
    connect_timeout: Duration,
    idle_timeout: Duration,
    list_timeout: Duration,
}

impl Default for HttpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClient {
    /// Trusts the compiled-in Mozilla roots only.
    pub fn new() -> Self {
        Self::build(Vec::new())
    }

    /// Also trusts `ders`, each one a DER certificate.
    pub fn with_extra_roots(ders: Vec<CertificateDer<'static>>) -> Result<Self, String> {
        let mut roots = rustls::RootCertStore::empty();
        for der in ders {
            roots
                .add(der)
                .map_err(|error| format!("not a usable root certificate: {error}"))?;
        }
        Ok(Self::build(roots.roots))
    }

    fn build(extra: Vec<rustls::pki_types::TrustAnchor<'static>>) -> Self {
        let roots: rustls::RootCertStore = webpki_roots::TLS_SERVER_ROOTS
            .iter()
            .cloned()
            .chain(extra)
            .collect();
        let mut config = rustls::ClientConfig::builder_with_provider(crypto_provider())
            .with_safe_default_protocol_versions()
            .expect("the ring provider supports the default protocol versions")
            .with_root_certificates(roots)
            .with_no_client_auth();
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Self {
            tls: TlsConnector::from(Arc::new(config)),
            connect_timeout: CONNECT_TIMEOUT,
            idle_timeout: IDLE_TIMEOUT,
            list_timeout: LIST_TIMEOUT,
        }
    }

    /// The same client with other connect and idle timeouts, for tests.
    pub fn with_timeouts(mut self, connect: Duration, idle: Duration) -> Self {
        self.connect_timeout = connect;
        self.idle_timeout = idle;
        self
    }

    /// The same client with another whole-listing deadline, for tests.
    pub fn with_list_timeout(mut self, list: Duration) -> Self {
        self.list_timeout = list;
        self
    }

    pub fn idle_timeout(&self) -> Duration {
        self.idle_timeout
    }

    pub fn list_timeout(&self) -> Duration {
        self.list_timeout
    }

    pub async fn get(
        &self,
        url: &str,
        credential: Option<&Credential>,
    ) -> Result<HttpResponse, String> {
        self.get_with(url, &[], credential).await
    }

    pub async fn get_with(
        &self,
        url: &str,
        headers: &[(&'static str, String)],
        credential: Option<&Credential>,
    ) -> Result<HttpResponse, String> {
        self.request(Method::GET, url, None, headers, credential)
            .await
    }

    pub async fn post_json(
        &self,
        url: &str,
        body: Vec<u8>,
        headers: &[(&'static str, String)],
        credential: Option<&Credential>,
    ) -> Result<HttpResponse, String> {
        self.request(
            Method::POST,
            url,
            Some(Bytes::from(body)),
            headers,
            credential,
        )
        .await
    }

    async fn request(
        &self,
        method: Method,
        url: &str,
        body: Option<Bytes>,
        headers: &[(&'static str, String)],
        credential: Option<&Credential>,
    ) -> Result<HttpResponse, String> {
        let uri: Uri = url
            .parse()
            .map_err(|error| format!("invalid URL: {error}"))?;
        let https = match uri.scheme_str() {
            Some("http") => false,
            Some("https") => true,
            _ => return Err("only http and https URLs are supported".to_owned()),
        };
        let authority = uri
            .authority()
            .ok_or_else(|| "the URL has no host".to_owned())?;
        if authority.as_str().contains('@') {
            return Err("URLs with a user name or password are not supported".to_owned());
        }
        if credential.is_some() && !https {
            return Err("a credential is only sent over https".to_owned());
        }
        let host = authority
            .host()
            .trim_start_matches('[')
            .trim_end_matches(']');
        let port = authority.port_u16().unwrap_or(if https { 443 } else { 80 });

        // Origin-form on the wire: a direct connection must not send the
        // absolute URL as the request target (some servers bind it as the path
        // and answer 404). The Host header already names the authority.
        let target: Uri = uri
            .path_and_query()
            .map(|path| path.as_str())
            .unwrap_or("/")
            .parse()
            .map_err(|error| format!("invalid path: {error}"))?;
        let mut builder = Request::builder().method(method).uri(target);
        builder = builder.header(
            HOST,
            HeaderValue::from_str(authority.as_str()).map_err(|error| error.to_string())?,
        );
        if body.is_some() {
            builder = builder.header(
                http::header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
        }
        for (name, value) in headers {
            builder = builder.header(
                *name,
                HeaderValue::from_str(value).map_err(|error| error.to_string())?,
            );
        }
        if let Some(credential) = credential {
            builder = builder.header(credential.name, credential.value.clone());
        }
        let request = builder
            .body(Full::new(body.unwrap_or_default()))
            .map_err(|error| error.to_string())?;

        let tcp_connect = async {
            TcpStream::connect((host, port))
                .await
                .map_err(|error| format!("could not connect to {host}: {error}"))
        };
        if !https {
            let tcp = within_connect_timeout(self.connect_timeout, host, tcp_connect).await?;
            return send(tcp, request, host, self.idle_timeout).await;
        }
        let name = ServerName::try_from(host.to_owned())
            .map_err(|_| format!("{host} is not a valid server name"))?;
        let tls = within_connect_timeout(self.connect_timeout, host, async {
            let tcp = tcp_connect.await?;
            self.tls
                .connect(name, tcp)
                .await
                .map_err(|error| format!("TLS with {host} failed: {error}"))
        })
        .await?;
        send(tls, request, host, self.idle_timeout).await
    }
}

async fn within_connect_timeout<T>(
    limit: Duration,
    host: &str,
    connect: impl std::future::Future<Output = Result<T, String>>,
) -> Result<T, String> {
    match tokio::time::timeout(limit, connect).await {
        Ok(result) => result,
        Err(_) => Err(format!(
            "could not connect to {host}: no answer within {}",
            describe(limit)
        )),
    }
}

async fn send<S>(
    stream: S,
    request: Request<Full<Bytes>>,
    host: &str,
    idle: Duration,
) -> Result<HttpResponse, String>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut sender, connection) = hyper::client::conn::http1::handshake(Io::new(stream))
        .await
        .map_err(|error| format!("could not talk to {host}: {error}"))?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let response = match tokio::time::timeout(idle, sender.send_request(request)).await {
        Ok(result) => result.map_err(|error| format!("could not talk to {host}: {error}"))?,
        Err(_) => return Err(format!("{host} did not answer within {}", describe(idle))),
    };
    let status = response.status();
    Ok(HttpResponse {
        status,
        body: response.into_body(),
        idle,
    })
}

/// A tokio stream as hyper's I/O. Reads copy through a scratch buffer,
/// zeroed once per connection: hyper's zero-copy read needs unsafe code,
/// which the workspace forbids.
pub struct Io<T> {
    inner: T,
    scratch: Box<[u8]>,
}

impl<T> Io<T> {
    pub fn new(inner: T) -> Self {
        Self {
            inner,
            scratch: vec![0; 16 * 1024].into_boxed_slice(),
        }
    }
}

impl<T: AsyncRead + Unpin> hyper::rt::Read for Io<T> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        mut buf: ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let len = buf.remaining().min(this.scratch.len());
        let mut read = tokio::io::ReadBuf::new(&mut this.scratch[..len]);
        ready!(Pin::new(&mut this.inner).poll_read(cx, &mut read))?;
        buf.put_slice(read.filled());
        Poll::Ready(Ok(()))
    }
}

impl<T: AsyncWrite + Unpin> hyper::rt::Write for Io<T> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn an_error_is_found_where_each_provider_puts_it() {
        let forms = [
            r#"{"error": "why"}"#,
            r#"{"error": {"message": "why"}}"#,
            r#"{"message": "why"}"#,
            r#"{"detail": "why"}"#,
        ];
        for form in forms {
            let json = serde_json::from_str(form).unwrap();
            assert_eq!(message_of(&json), Some("why"), "{form}");
        }
        assert_eq!(message_of(&serde_json::json!({"code": 401})), None);
    }

    #[tokio::test]
    async fn io_reads_past_its_scratch_buffer_in_order() {
        let data: Vec<u8> = (0..40_000_u32).map(|i| (i % 251) as u8).collect();
        let (mut writer, reader) = tokio::io::duplex(64 * 1024);
        writer.write_all(&data).await.unwrap();
        drop(writer);
        let mut io = Io::new(reader);
        let mut storage = vec![0; 50_000];
        let mut buf = hyper::rt::ReadBuf::new(&mut storage);
        loop {
            let before = buf.filled().len();
            std::future::poll_fn(|cx| {
                hyper::rt::Read::poll_read(Pin::new(&mut io), cx, buf.unfilled())
            })
            .await
            .unwrap();
            if buf.filled().len() == before {
                break;
            }
        }
        assert_eq!(buf.filled(), &data[..]);
    }

    const CA: &[u8] = include_bytes!("../tests/fixtures/tls/ca.der");
    const LEAF: &[u8] = include_bytes!("../tests/fixtures/tls/localhost.der");
    const KEY: &[u8] = include_bytes!("../tests/fixtures/tls/localhost.key.der");

    fn acceptor() -> tokio_rustls::TlsAcceptor {
        let key = rustls::pki_types::PrivateKeyDer::Pkcs8(
            rustls::pki_types::PrivatePkcs8KeyDer::from(KEY.to_vec()),
        );
        let config = rustls::ServerConfig::builder_with_provider(crypto_provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![CertificateDer::from(LEAF.to_vec())], key)
            .unwrap();
        tokio_rustls::TlsAcceptor::from(Arc::new(config))
    }

    /// Serves one TLS request with a fixed body, then closes cleanly.
    async fn serve_once() -> u16 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let acceptor = acceptor();
        tokio::spawn(async move {
            let Ok((socket, _)) = listener.accept().await else {
                return;
            };
            let Ok(mut tls) = acceptor.accept(socket).await else {
                return;
            };
            let mut buffer = [0_u8; 2048];
            let _ = tls.read(&mut buffer).await;
            let _ = tls
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok")
                .await;
            let _ = tls.shutdown().await;
        });
        port
    }

    fn trusting() -> HttpClient {
        HttpClient::with_extra_roots(vec![CertificateDer::from(CA.to_vec())]).unwrap()
    }

    #[tokio::test]
    async fn https_works_with_the_extra_root() {
        let port = serve_once().await;
        let response = trusting()
            .get(&format!("https://localhost:{port}/x"), None)
            .await
            .unwrap();
        assert_eq!(response.status, StatusCode::OK);
        let body = crate::web::read_all(response.body, 100).await.unwrap();
        assert_eq!(&body[..], b"ok");
    }

    #[tokio::test]
    async fn the_default_client_refuses_an_unknown_root() {
        let port = serve_once().await;
        let error = match HttpClient::new()
            .get(&format!("https://localhost:{port}/x"), None)
            .await
        {
            Ok(_) => panic!("an unknown root must be refused"),
            Err(error) => error,
        };
        assert!(error.starts_with("TLS with localhost failed"), "{error}");
    }

    #[tokio::test]
    async fn the_certificate_must_name_the_host() {
        let port = serve_once().await;
        let error = match trusting()
            .get(&format!("https://127.0.0.1:{port}/x"), None)
            .await
        {
            Ok(_) => panic!("an IP address is not in the certificate"),
            Err(error) => error,
        };
        assert!(error.starts_with("TLS with 127.0.0.1 failed"), "{error}");
    }

    #[tokio::test]
    async fn other_schemes_are_refused() {
        let error = match HttpClient::new().get("ftp://localhost/x", None).await {
            Ok(_) => panic!("ftp must be refused"),
            Err(error) => error,
        };
        assert_eq!(error, "only http and https URLs are supported");
    }

    #[tokio::test]
    async fn a_credential_over_http_is_refused_before_connecting() {
        // Nothing listens here; a refusal must come before any connect.
        let secret = Secret::parse("test-key-0123456789").unwrap();
        let credential = Credential::for_auth(Auth::Bearer, &secret).unwrap();
        let error = match HttpClient::new()
            .get("http://127.0.0.1:1/x", Some(&credential))
            .await
        {
            Ok(_) => panic!("a credential over http must be refused"),
            Err(error) => error,
        };
        assert_eq!(error, "a credential is only sent over https");
        assert!(!error.contains("0123456789"));
    }

    #[tokio::test]
    async fn urls_with_userinfo_are_refused() {
        for url in ["https://user:pw@localhost:1/x", "http://user@127.0.0.1:1/x"] {
            let error = match HttpClient::new().get(url, None).await {
                Ok(_) => panic!("{url} must be refused"),
                Err(error) => error,
            };
            assert_eq!(error, "URLs with a user name or password are not supported");
        }
    }

    #[test]
    fn durations_read_well() {
        assert_eq!(describe(Duration::from_millis(200)), "200 ms");
        assert_eq!(describe(Duration::from_secs(15)), "15 seconds");
        assert_eq!(describe(Duration::from_secs(60)), "1 minute");
        assert_eq!(describe(Duration::from_secs(300)), "5 minutes");
    }

    #[test]
    fn a_credential_debug_shows_only_its_name() {
        let secret = Secret::parse("test-key-0123456789").unwrap();
        let credential = Credential::for_auth(Auth::ApiKeyHeader("x-api-key"), &secret).unwrap();
        let shown = format!("{credential:?}");
        assert!(shown.contains("x-api-key"));
        assert!(!shown.contains("0123456789"));
        assert!(credential.value.is_sensitive());
        let bearer = Credential::for_auth(Auth::Bearer, &secret).unwrap();
        assert_eq!(bearer.value.to_str().unwrap(), "Bearer test-key-0123456789");
        assert!(Credential::for_auth(Auth::None, &secret).is_none());
    }
}
