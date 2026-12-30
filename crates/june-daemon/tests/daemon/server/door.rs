//! Who the daemon lets in, and what answers at each address.

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_is_public_and_says_nothing_private() {
    let fixture = Fixture::new(true).await;
    let response = get_without_token(fixture.port(), "/api/health").await;
    assert_eq!(response.status, 200);
    assert_eq!(
        json(&response),
        serde_json::json!({ "ok": true, "name": "june", "version": "test" })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn api_needs_the_launch_token() {
    let fixture = Fixture::new(true).await;
    assert_eq!(
        get_without_token(fixture.port(), "/api/vault").await.status,
        401
    );
    assert_eq!(
        call(
            fixture.port(),
            "/api/vault",
            "GET",
            Some("wrong"),
            None,
            None
        )
        .await
        .status,
        401
    );
    assert_eq!(get(fixture.port(), "/api/vault").await.status, 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreign_host_is_refused() {
    let fixture = Fixture::new(true).await;
    assert_eq!(
        call(
            fixture.port(),
            "/api/vault",
            "GET",
            Some(TOKEN),
            Some("evil.example:80"),
            None
        )
        .await
        .status,
        403
    );
    assert_eq!(
        call(fixture.port(), "/", "GET", None, Some("evil.example"), None)
            .await
            .status,
        403
    );
    let localhost = format!("localhost:{}", fixture.port());
    assert_eq!(
        call(
            fixture.port(),
            "/api/health",
            "GET",
            None,
            Some(&localhost),
            None
        )
        .await
        .status,
        200
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn security_headers_and_inline_script_hash() {
    let fixture = Fixture::new(true).await;
    let response = get_without_token(fixture.port(), "/").await;
    assert_eq!(response.status, 200);
    assert!(!response.headers.contains_key("access-control-allow-origin"));
    let csp = response
        .headers
        .get("content-security-policy")
        .expect("CSP header");
    assert!(csp.contains("frame-ancestors 'none'"));
    assert!(csp.contains("'sha256-jajxeYVIwRnpYeIdQAnrCVaykHVFfL+sKIgsbVjP93M='"));
    let script_src = csp.split("script-src").nth(1).unwrap_or("");
    let script_src = script_src.split(';').next().unwrap_or("");
    assert!(!script_src.contains("unsafe-inline"));
    assert_eq!(
        response
            .headers
            .get("x-content-type-options")
            .map(String::as_str),
        Some("nosniff")
    );
    assert_eq!(
        response.headers.get("referrer-policy").map(String::as_str),
        Some("no-referrer")
    );
    assert_eq!(
        response.headers.get("cache-control").map(String::as_str),
        Some("no-store")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn static_ui_routes_and_traversal() {
    let fixture = Fixture::new(true).await;
    for path in ["/", "/chat", "/settings/models"] {
        let response = get_without_token(fixture.port(), path).await;
        assert_eq!(response.status, 200, "path {path}");
        assert!(
            response
                .headers
                .get("content-type")
                .is_some_and(|value| value.contains("text/html"))
        );
        assert!(response.body.contains("<title>June</title>"));
    }
    for path in [
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/static/../../secret.txt",
        "/%zz",
    ] {
        let response = get_without_token(fixture.port(), path).await;
        assert_eq!(response.status, 404, "path {path}");
        assert!(!response.body.contains("outside the static folder"));
    }
    let head = call(fixture.port(), "/", "HEAD", None, None, None).await;
    let length = std::fs::read(fixture.static_dir.join("index.html"))
        .unwrap()
        .len()
        .to_string();
    assert_eq!(head.status, 200);
    assert_eq!(head.body, "");
    assert_eq!(
        head.headers.get("content-length").map(String::as_str),
        Some(length.as_str())
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_api_is_json_not_the_page() {
    let fixture = Fixture::new(true).await;
    let response = get(fixture.port(), "/api/nope").await;
    assert_eq!(response.status, 404);
    assert_eq!(json(&response), serde_json::json!({ "error": "not found" }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vault_opens_remembers_and_validates() {
    let mut fixture = Fixture::new(false).await;
    let port = fixture.port();
    let initial = json(&get(port, "/api/vault").await);
    assert_eq!(initial["path"], Value::Null);
    assert_eq!(
        initial["defaultPath"],
        serde_json::json!(fixture.home.join("June").to_string_lossy())
    );

    let relative = post(port, "/api/vault/open", r#"{"path":"June"}"#).await;
    assert_eq!(relative.status, 400);

    let file_path = fixture._root.path.join("secret.txt");
    let file_body = serde_json::json!({ "path": file_path.to_string_lossy() }).to_string();
    let file = post(port, "/api/vault/open", &file_body).await;
    assert_eq!(file.status, 400);
    assert!(
        json(&file)["error"]
            .as_str()
            .unwrap()
            .contains("not a folder")
    );

    // A folder inside a file can never be made: the answer says why.
    let inside = serde_json::json!({ "path": file_path.join("June").to_string_lossy() });
    let inside = post(port, "/api/vault/open", &inside.to_string()).await;
    assert_eq!(inside.status, 400);
    let why = json(&inside)["error"].as_str().unwrap().to_owned();
    assert!(why.starts_with("June cannot use "), "{why}");

    let opened = post(port, "/api/vault/open", r#"{"path":"~/June"}"#).await;
    assert_eq!(opened.status, 200);
    let vault_path = fixture.home.join("June");
    assert_eq!(
        json(&opened)["path"],
        serde_json::json!(vault_path.to_string_lossy())
    );
    let saved: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture.config_dir.join("config.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        saved,
        serde_json::json!({ "vault": vault_path.to_string_lossy() })
    );

    fixture.restart(false).await;
    let restarted = json(&get(fixture.port(), "/api/vault").await);
    assert_eq!(
        restarted["path"],
        serde_json::json!(vault_path.to_string_lossy())
    );

    let not_json = post(fixture.port(), "/api/vault/open", "{not json").await;
    assert_eq!(not_json.status, 400);
    assert_eq!(
        json(&not_json),
        serde_json::json!({ "error": "body is not JSON" })
    );

    let oversized = format!(r#"{{"path":"{}"}}"#, "x".repeat(2_000_000));
    let response = post(fixture.port(), "/api/vault/open", &oversized).await;
    if !response.reset {
        assert_eq!(response.status, 413);
        assert_eq!(
            json(&response),
            serde_json::json!({ "error": "request body too large" })
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_endpoints_need_an_open_vault() {
    let fixture = Fixture::new(false).await;
    let list = get(fixture.port(), "/api/threads").await;
    assert_eq!(list.status, 409);
    assert_eq!(
        json(&list),
        serde_json::json!({ "error": "open a vault first" })
    );
    let detail = get(fixture.port(), "/api/threads/th_01JD3K9V2Q8XN4M6P0R7S5T1WB").await;
    assert_eq!(detail.status, 409);
}
