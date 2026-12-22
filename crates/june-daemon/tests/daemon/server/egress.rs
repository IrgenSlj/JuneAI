//! Requests that belong to no conversation: listing a route's models and
//! checking whether a local route answers. Each has a durable receipt before
//! it leaves, and none leaves without one.

use serde_json::json;

use crate::faults::{Endpoint, break_receipts, receipts};

use super::*;

const LISTING: &str = r#"{"data": [{"id": "m"}]}"#;

async fn fixture() -> (Endpoint, ProviderFixture) {
    let endpoint = Endpoint::start(LISTING).await;
    let fixture = ProviderFixture::new(endpoint.url.clone()).await;
    endpoint.watch(&fixture.vault);
    (endpoint, fixture)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listing_and_a_probe_each_have_a_durable_receipt_before_they_leave() {
    let (endpoint, fixture) = fixture().await;
    let port = fixture.open_vault().await;

    let listing = get(port, "/api/providers/ollama/models").await;
    assert_eq!(json(&listing)["models"], json!(["m"]));
    let info = json(&get(port, "/api/providers/ollama").await);
    assert_eq!(info["running"], true);

    let arrivals = endpoint.arrivals();
    let kinds = ["models.list", "route.probe"];
    assert_eq!(arrivals.len(), kinds.len());
    for (at, (arrival, kind)) in arrivals.iter().zip(kinds).enumerate() {
        assert_eq!(arrival.line, "GET /v1/models");
        assert_eq!(arrival.receipts.len(), at + 1);
        let receipt = &arrival.receipts[at];
        assert_eq!(receipt["kind"], kind);
        assert_eq!(receipt["targets"], json!([]));
        let host = endpoint.url.trim_start_matches("http://");
        assert_eq!(
            receipt["meta"],
            json!({
                "route": "ollama",
                "host": host.trim_end_matches("/v1"),
                "leavesDevice": false,
                "path": "/models",
            })
        );
    }
    // No other route was asked, and no conversation or salt was made.
    assert_eq!(receipts(&fixture.vault).len(), kinds.len());
    for made in ["salts", "threads", "journals"] {
        assert!(!fixture.vault.join(made).exists(), "{made}");
    }
    let verified = json(&post(port, "/api/receipts/verify", "").await);
    assert_eq!(verified["ok"], true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_listing_or_probe_leaves_without_its_receipt() {
    let (endpoint, fixture) = fixture().await;
    // Without a vault there is no log to write to.
    let port = fixture.port();
    let listing = get(port, "/api/providers/ollama/models").await;
    assert_eq!(listing.status, 409, "{}", listing.body);
    let unknown = |response: &HttpResponse| {
        let info = json(response);
        assert_eq!(info["ready"], false);
        assert_eq!(info.get("running"), None, "nobody asked the route");
    };
    unknown(&get(port, "/api/providers/ollama").await);

    fixture.open_vault().await;
    break_receipts(&fixture.vault);
    let listing = get(port, "/api/providers/ollama/models").await;
    assert_eq!(listing.status, 503, "{}", listing.body);
    assert!(
        listing.body.contains("nothing was sent"),
        "{}",
        listing.body
    );
    unknown(&get(port, "/api/providers/ollama").await);

    assert!(endpoint.arrivals().is_empty());
    // A log that cannot be read is not reported as an intact one.
    assert_eq!(post(port, "/api/receipts/verify", "").await.status, 500);
    assert_eq!(get(port, "/api/receipts").await.status, 500);
}
