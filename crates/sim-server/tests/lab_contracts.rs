//! Non-CUDA API/asset regressions: reject invalid work before admission.
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use serde_json::{Value, json};
use sim_server::app::{AppState, router};
use std::{path::PathBuf, process::Command, sync::Arc};
use tower::ServiceExt;

// AppState reads deployment settings at creation. Isolate those settings in
// a child test process instead of mutating process-global environment while
// Rust's other tests may be running concurrently.
fn isolated_environment(test: &str, token: Option<&str>) -> bool {
    const MARKER: &str = "GALAXY_SINGLE_ORIGIN_CONTRACT_TEST";
    if std::env::var(MARKER).ok().as_deref() == Some(test) {
        return true;
    }
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", test, "--nocapture"])
        .env(MARKER, test);
    for name in [
        "SIM_ACCESS_TOKEN",
        "SIM_ALLOWED_ORIGINS",
        "SIM_SESSION_COOKIE_NAME",
        "SIM_GALAXY_URL",
        "SIM_GALAXY_PORT",
    ] {
        command.env_remove(name);
    }
    command.env(
        "SIM_STATIC_DIR",
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("static"),
    );
    if let Some(token) = token {
        command.env("SIM_ACCESS_TOKEN", token);
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "isolated contract failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    false
}

async fn call(
    app: &Router,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Vec<u8>) {
    let mut request = Request::builder().method(method).uri(path);
    let body = if let Some(value) = body {
        request = request.header(header::CONTENT_TYPE, "application/json");
        Body::from(value.to_string())
    } else {
        Body::empty()
    };
    let response = app
        .clone()
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap();
    (
        response.status(),
        to_bytes(response.into_body(), 8 * 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
}

#[tokio::test]
async fn unified_catalog_navigation_and_assets_share_one_router() {
    if !isolated_environment(
        "unified_catalog_navigation_and_assets_share_one_router",
        None,
    ) {
        return;
    }
    let app = router(Arc::new(AppState::new()));
    let (status, body) = call(&app, "GET", "/api/lab/catalog", None).await;
    assert_eq!(status, StatusCode::OK);
    let catalog: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(catalog["version"], 1);
    assert_eq!(catalog["galaxy_url"], "/");
    assert!(catalog["galaxy_port"].is_null());
    assert_eq!(catalog["presets"].as_array().unwrap().len(), 9);
    for id in [
        "gravity-maze-flip",
        "drop-impact-flip",
        "capillary-drop-flip",
    ] {
        let preset = catalog["presets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|preset| preset["id"] == id)
            .expect("missing incompressible experiment");
        assert_eq!(preset["solver_backend"], "cuda_mac_apic");
        assert_eq!(preset["config"]["abi_version"], 2);
    }
    for preset in catalog["presets"].as_array().unwrap() {
        let config: sim_lab_core::LabConfig =
            serde_json::from_value(preset["config"].clone()).unwrap();
        config.validate().unwrap();
        assert_eq!(config.module(), preset["module"].as_str().unwrap());
        assert_eq!(preset["bounds_m"].as_array().unwrap().len(), 6);
    }
    for path in ["/api/lab/sessions", "/api/sessions"] {
        let (status, body) = call(&app, "GET", path, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, b"[]");
    }
    for (path, canvas) in [
        ("/", "preview-canvas"),
        ("/lab/", "field-canvas"),
        ("/lab/?module=aero", "field-canvas"),
        ("/lab/?module=liquid", "field-canvas"),
        ("/singularity/", "singularity-canvas"),
    ] {
        let (status, body) = call(&app, "GET", path, None).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        let html = String::from_utf8(body).unwrap();
        assert!(html.contains(canvas), "{path}");
        for (module, href) in [
            ("galaxy", "/"),
            ("aero", "/lab/?module=aero"),
            ("liquid", "/lab/?module=liquid"),
            ("singularity", "/singularity/"),
        ] {
            assert!(
                html.contains(&format!("data-studio-module=\"{module}\"")),
                "{path}"
            );
            assert!(html.contains(&format!("href=\"{href}\"")), "{path}");
        }
        assert!(html.contains("/studio-nav.css"), "{path}");
        if path == "/singularity/" {
            assert!(html.contains("/singularity/paper-app.mjs"));
            assert!(html.contains("/singularity/paper.css"));
        }
    }
    for (path, content_type) in [
        ("/style.css", "text/css"),
        ("/fallback.mjs", "javascript"),
        ("/studio-nav.css", "text/css"),
        ("/studio-nav.mjs", "javascript"),
        ("/lab/studio.css", "text/css"),
        ("/lab/app.mjs", "javascript"),
        ("/lab/api.mjs", "javascript"),
        ("/lab/protocol.mjs", "javascript"),
        ("/singularity/app.mjs", "javascript"),
        ("/singularity/model.mjs", "javascript"),
        ("/singularity/renderer.mjs", "javascript"),
        ("/singularity/style.css", "text/css"),
        ("/singularity/paper-app.mjs", "javascript"),
        ("/singularity/paper-model.mjs", "javascript"),
        ("/singularity/paper-renderer.mjs", "javascript"),
        ("/singularity/paper.css", "text/css"),
        ("/singularity/paper-profile.json", "application/json"),
        ("/singularity/paper-profile.bin", "application/octet-stream"),
    ] {
        let response = app
            .clone()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        assert!(
            response.headers()[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .contains(content_type),
            "{path}"
        );
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
        assert!(
            !to_bytes(response.into_body(), 8 * 1024 * 1024)
                .await
                .unwrap()
                .is_empty()
        );
    }
    assert_eq!(
        call(&app, "GET", "/api/presets", None).await.0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn unified_origin_authentication_cookie_protects_both_modules() {
    const TEST: &str = "unified_origin_authentication_cookie_protects_both_modules";
    const TOKEN: &str = "single-origin-contract-token";
    if !isolated_environment(TEST, Some(TOKEN)) {
        return;
    }
    let app = router(Arc::new(AppState::new()));
    let (status, health) = call(&app, "GET", "/api/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        serde_json::from_slice::<Value>(&health).unwrap()["authentication_required"],
        true
    );
    // The login shells and their shared assets remain available before login.
    for path in [
        "/",
        "/lab/?module=aero",
        "/lab/?module=liquid",
        "/singularity/",
        "/studio-nav.css",
        "/singularity/paper-app.mjs",
        "/singularity/paper-model.mjs",
        "/singularity/paper-renderer.mjs",
        "/singularity/paper.css",
    ] {
        assert_eq!(
            call(&app, "GET", path, None).await.0,
            StatusCode::OK,
            "{path}"
        );
    }
    let protected = [
        "/api/presets",
        "/api/lab/catalog",
        "/api/singularity/info",
        "/api/singularity/paper",
        "/api/sessions",
        "/api/lab/sessions",
    ];
    for path in protected {
        assert_eq!(
            call(&app, "GET", path, None).await.0,
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
    }
    let protected_frames = [
        "/api/singularity/frame",
        "/api/singularity/pathlines",
        "/api/singularity/paper/frame",
    ];
    for path in protected_frames {
        assert_eq!(
            call(&app, "POST", path, Some(json!({"s": 0}))).await.0,
            StatusCode::UNAUTHORIZED
        );
    }
    assert_eq!(
        call(
            &app,
            "POST",
            "/api/auth",
            Some(json!({"token":"wrong-token"}))
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    let login = app
        .clone()
        .oneshot(
            Request::post("/api/auth")
                .header(header::HOST, "spark.local:8080")
                .header(header::ORIGIN, "http://spark.local:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"token":TOKEN}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(login.status(), StatusCode::NO_CONTENT);
    let set_cookie = login.headers()[header::SET_COOKIE].to_str().unwrap();
    assert!(set_cookie.starts_with("galaxy_session="));
    assert!(set_cookie.contains("Path=/"));
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));
    let cookie = set_cookie.split(';').next().unwrap();
    for path in protected {
        let response = app
            .clone()
            .oneshot(
                Request::get(path)
                    .header(header::COOKIE, cookie)
                    .header(header::HOST, "spark.local:8080")
                    .header(header::ORIGIN, "http://spark.local:8080")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}");
    }
    // Exercise authenticated POST admission without ever submitting valid CUDA work.
    for path in protected_frames {
        for (origin, expected) in [
            ("http://spark.local:8080", StatusCode::BAD_REQUEST),
            ("http://spark.local:8082", StatusCode::FORBIDDEN),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::post(path)
                        .header(header::COOKIE, cookie)
                        .header(header::HOST, "spark.local:8080")
                        .header(header::ORIGIN, origin)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from("{\"s\":-1}"))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "{path}: {origin}");
        }
    }
    for path in [
        "/api/sessions",
        "/api/lab/sessions",
        "/ws/frames/00000000-0000-0000-0000-000000000000",
        "/ws/lab/00000000-0000-0000-0000-000000000000",
        "/api/singularity/info",
        "/api/singularity/paper",
    ] {
        assert_eq!(
            call(&app, "GET", path, None).await.0,
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
        let response = app
            .clone()
            .oneshot(
                Request::get(path)
                    .header(header::COOKIE, cookie)
                    .header(header::HOST, "spark.local:8080")
                    .header(header::ORIGIN, "http://spark.local:8082")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{path}");
    }
    let old_sidecar_cookie = cookie.replacen("galaxy_session=", "field_session=", 1);
    let response = app
        .oneshot(
            Request::get("/api/lab/sessions")
                .header(header::COOKIE, old_sidecar_cookie)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn invalid_laboratory_work_never_enters_either_session_registry() {
    let app = router(Arc::new(AppState::new()));
    let unknown = call(
        &app,
        "POST",
        "/api/lab/sessions",
        Some(json!({"preset_id":"does-not-exist"})),
    )
    .await
    .0;
    assert!(unknown.is_client_error());
    for budget in [0, 262145] {
        assert!(
            call(
                &app,
                "POST",
                "/api/lab/sessions",
                Some(json!({"preset_id":"aero-sphere","preview_budget":budget}))
            )
            .await
            .0
            .is_client_error()
        );
    }
    let liquid = sim_lab_core::catalog().remove(0).config;
    assert!(
        call(
            &app,
            "POST",
            "/api/lab/sessions",
            Some(json!({"preset_id":"aero-sphere","config":liquid}))
        )
        .await
        .0
        .is_client_error()
    );
    let mut oversized = serde_json::to_value(
        sim_lab_core::catalog()
            .into_iter()
            .find(|p| p.id == "aero-sphere")
            .unwrap()
            .config,
    )
    .unwrap();
    oversized["nx"] = json!(u32::MAX);
    assert!(
        call(
            &app,
            "POST",
            "/api/lab/sessions",
            Some(json!({"preset_id":"aero-sphere","config":oversized}))
        )
        .await
        .0
        .is_client_error()
    );
    for path in ["/api/lab/sessions", "/api/sessions"] {
        assert_eq!(call(&app, "GET", path, None).await.1, b"[]");
    }
}

#[tokio::test]
async fn singularity_metadata_and_invalid_requests_do_not_allocate_cuda_or_sessions() {
    if !isolated_environment(
        "singularity_metadata_and_invalid_requests_do_not_allocate_cuda_or_sessions",
        None,
    ) {
        return;
    }
    let app = router(Arc::new(AppState::new()));
    let (status, body) = call(&app, "GET", "/api/singularity/info", None).await;
    assert_eq!(status, StatusCode::OK);
    let info: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["mode"], "prescribed_scaling_illustration");
    assert_eq!(info["pathlines"]["magic"], "SGP1");
    assert!(
        info["limitations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|value| value.as_str().unwrap().contains("singular forcing"))
    );
    let (status, body) = call(&app, "GET", "/api/singularity/paper", None).await;
    assert_eq!(status, StatusCode::OK);
    let paper: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(paper["model"], "paper_inner_core");
    assert_eq!(paper["mode"], "computed_leading_paper_inner_core_animation");
    assert_eq!(paper["magic"], "PCF1");
    assert_eq!(paper["frame_endpoint"], "/api/singularity/paper/frame");
    assert_eq!(paper["full_corrected_ns"], false);
    assert_eq!(paper["theorem_qualified"], false);
    assert_eq!(paper["independent_pde_evolution"], false);
    assert_eq!(paper["qualification"]["transport_export_pass"], true);
    assert_eq!(paper["unforced_raw_ns_probe"]["forcing_subtracted"], false);
    assert_eq!(paper["table"]["binary_sha256"].as_str().unwrap().len(), 64);
    assert!(!paper["limitations"].as_array().unwrap().is_empty());
    for body in [
        json!({"s":-1}),
        json!({"s":12.01}),
        json!({"s":null}),
        json!({"s":0,"lines":0}),
        json!({"s":0,"lines":1024,"vertices_per_line":256}),
        json!({"s":0,"vertices_per_line":257}),
        json!({"s":0,"force":true}),
    ] {
        assert!(
            call(&app, "POST", "/api/singularity/frame", Some(body))
                .await
                .0
                .is_client_error()
        );
    }
    for body in [
        json!({"s":-1}),
        json!({"s":13}),
        json!({"s":0,"count":13}),
        json!({"s":0,"count":1548}),
        json!({"s":0,"vertices_per_line":65}),
        json!({"s":0,"force":true}),
    ] {
        assert!(
            call(&app, "POST", "/api/singularity/pathlines", Some(body))
                .await
                .0
                .is_client_error()
        );
    }
    for body in [
        json!({"s":-1}),
        json!({"s":80.01}),
        json!({"s":null}),
        json!({"s":0,"count":255}),
        json!({"s":0,"count":257}),
        json!({"s":0,"count":8200}),
        json!({"s":0,"vertices_per_line":15}),
        json!({"s":0,"vertices_per_line":49}),
        json!({"s":0,"force":true}),
    ] {
        assert!(
            call(&app, "POST", "/api/singularity/paper/frame", Some(body))
                .await
                .0
                .is_client_error()
        );
    }
    for path in [
        "/api/singularity/frame",
        "/api/singularity/pathlines",
        "/api/singularity/paper/frame",
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(" ".repeat(1025)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let response = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header(header::HOST, "spark.local:8080")
                    .header(header::ORIGIN, "https://untrusted.example")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{\"s\":0}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }
    for path in ["/api/lab/sessions", "/api/sessions"] {
        assert_eq!(call(&app, "GET", path, None).await.1, b"[]");
    }
}

#[tokio::test]
async fn laboratory_mutations_use_existing_cross_origin_protection() {
    let app = router(Arc::new(AppState::new()));
    let response = app
        .oneshot(
            Request::post("/api/lab/sessions")
                .header(header::HOST, "spark.local:8080")
                .header(header::ORIGIN, "https://untrusted.example")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"preset_id":"aero-sphere"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
}
