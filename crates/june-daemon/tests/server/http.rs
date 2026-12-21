use super::*;

pub(super) struct HttpResponse {
    pub(super) status: u16,
    pub(super) headers: HashMap<String, String>,
    pub(super) body: String,
    pub(super) reset: bool,
}

fn parse_response(bytes: &[u8]) -> HttpResponse {
    let text = String::from_utf8_lossy(bytes);
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|status| status.parse().ok())
        .unwrap_or(0);
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    HttpResponse {
        status,
        headers,
        body: body.to_string(),
        reset: false,
    }
}

pub(super) async fn call(
    port: u16,
    path: &str,
    method: &str,
    token: Option<&str>,
    host: Option<&str>,
    body: Option<&str>,
) -> HttpResponse {
    let stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .expect("connect to loopback");
    let (mut reader, mut writer) = stream.into_split();
    let host = host
        .map(str::to_owned)
        .unwrap_or_else(|| format!("127.0.0.1:{port}"));
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
    if let Some(token) = token {
        request.push_str(&format!("x-june-token: {token}\r\n"));
    }
    if let Some(body) = body {
        request.push_str(&format!(
            "content-type: application/json\r\ncontent-length: {}\r\n",
            body.len()
        ));
    }
    request.push_str("\r\n");
    if let Some(body) = body {
        request.push_str(body);
    }
    let bytes = request.into_bytes();
    let writer_task = tokio::spawn(async move {
        let _ = writer.write_all(&bytes).await;
        std::future::pending::<()>().await;
    });
    let mut response = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(10), reader.read_to_end(&mut response))
        .await
        .expect("response timed out");
    writer_task.abort();
    let reset = match read {
        Ok(_) => false,
        // Windows reports the same early close as an abort (os error 10053).
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
            ) =>
        {
            true
        }
        Err(error) => panic!("read response: {error}"),
    };
    let mut parsed = parse_response(&response);
    parsed.reset = reset;
    parsed
}

pub(super) async fn get(port: u16, path: &str) -> HttpResponse {
    call(port, path, "GET", Some(TOKEN), None, None).await
}

pub(super) async fn get_without_token(port: u16, path: &str) -> HttpResponse {
    call(port, path, "GET", None, None, None).await
}

pub(super) async fn post(port: u16, path: &str, body: &str) -> HttpResponse {
    call(port, path, "POST", Some(TOKEN), None, Some(body)).await
}

pub(super) async fn post_to(port: u16, host: &str, path: &str, body: &str) -> HttpResponse {
    call(port, path, "POST", Some(TOKEN), Some(host), Some(body)).await
}
