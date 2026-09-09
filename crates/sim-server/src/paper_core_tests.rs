use super::*;
use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use tower::ServiceExt;

fn request(s: f64) -> FrameRequest {
    FrameRequest {
        s,
        count: 256,
        vertices_per_line: 24,
    }
}

fn fixture_asset() -> Asset {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"PCP1");
    for value in [1u32, 2, 2] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for value in [4.1f64, -0.995, 0.995, 1e-8, 1e18, 15.0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for _ in 0..4 {
        for value in [0.05f32, 0.05, 4.0, -3.3] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let manifest = json!({"schema_version":1,"binary_sha256":format!("{:x}",Sha256::digest(&bytes)),
        "binary_bytes":bytes.len(),"source_provenance":{"fixture":"CPU mock, not physical evidence"},
        "qualification":{"full_corrected_ns":false,"theorem_qualified":false,
            "normalized_profile_checks_pass":true,"transport_export_pass":true},
        "grid":{"ny":2,"neta":2},"parameters":{"h":1e-8,"Lambda":1e18,"log_pstar":15,"j0":0.05},
        "limitations":["Synthetic CPU protocol fixture only"]});
    verify_asset(bytes, &serde_json::to_vec(&manifest).unwrap()).unwrap()
}

fn fixture_frame(request: FrameRequest) -> Frame {
    let current = (request.s / COHORT_INTERVAL).floor() as u64;
    let first = current.saturating_sub(7);
    let mut ids = Vec::new();
    let mut births = Vec::new();
    let mut starts = Vec::new();
    let mut samples = Vec::new();
    for cohort in first..=current {
        let birth = cohort as f64 * COHORT_INTERVAL;
        let start = birth.max(request.s - TRAIL_WINDOW);
        for seed in 0..request.count / 8 {
            ids.push(cohort * 1024 + u64::from(seed));
            births.push(birth);
            starts.push(start);
            for vertex in 0..request.vertices_per_line {
                let sample_s = start
                    + (request.s - start) * f64::from(vertex)
                        / f64::from(request.vertices_per_line - 1);
                samples.push([
                    0.25,
                    -0.5,
                    0.75,
                    3.0,
                    -0.2,
                    13.0,
                    (sample_s - birth) as f32,
                    1.0,
                ]);
            }
        }
    }
    let tau = (-request.s).exp();
    Frame {
        s: request.s,
        tau,
        radial_scale: (tau / 1e18).sqrt(),
        axial_scale: tau.powf(0.5 - 1e-8),
        paths: ids.len() as u32,
        vertices_per_line: request.vertices_per_line,
        requested_count: request.count,
        exited_paths: 0,
        valid_vertices: samples.len() as u32,
        live_heads: ids.len() as u32,
        line_flags: vec![0; ids.len()],
        ids,
        birth_s: births,
        trail_start_s: starts,
        samples,
    }
}

struct Mock {
    calls: Arc<AtomicUsize>,
    threads: Arc<Mutex<Vec<std::thread::ThreadId>>>,
}
impl Backend for Mock {
    fn frame(&mut self, request: FrameRequest) -> anyhow::Result<Frame> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.threads
            .lock()
            .unwrap()
            .push(std::thread::current().id());
        Ok(fixture_frame(request))
    }
}
impl Drop for Mock {
    fn drop(&mut self) {
        self.threads
            .lock()
            .unwrap()
            .push(std::thread::current().id());
    }
}

#[test]
fn request_limits_reject_nonfinite_unknown_and_unbounded_inputs() {
    for s in [0.0, 80.0] {
        assert!(request(s).validate().is_ok());
    }
    for s in [-0.001, 80.001, f64::NAN, f64::INFINITY] {
        assert!(request(s).validate().is_err());
    }
    for count in [0, 255, 257, 8193, u32::MAX] {
        assert!(
            FrameRequest {
                count,
                ..request(0.)
            }
            .validate()
            .is_err()
        );
    }
    for vertices_per_line in [0, 15, 49, u32::MAX] {
        assert!(
            FrameRequest {
                vertices_per_line,
                ..request(0.)
            }
            .validate()
            .is_err()
        );
    }
    assert!(serde_json::from_value::<FrameRequest>(json!({"s":0,"fallback":"gaussian"})).is_err());
    let defaults: FrameRequest = serde_json::from_value(json!({"s":0})).unwrap();
    assert_eq!((defaults.count, defaults.vertices_per_line), (1024, 24));
}

#[test]
fn manifest_digest_shape_and_qualification_fail_closed() {
    let asset = fixture_asset();
    let mut broken = asset.bytes.clone();
    broken[70] ^= 1;
    assert!(verify_asset(broken, &serde_json::to_vec(&asset.manifest).unwrap()).is_err());
    for path in ["full_corrected_ns", "theorem_qualified"] {
        let mut manifest = asset.manifest.clone();
        manifest["qualification"][path] = json!(true);
        assert!(
            verify_asset(asset.bytes.clone(), &serde_json::to_vec(&manifest).unwrap()).is_err()
        );
    }
    for path in ["normalized_profile_checks_pass", "transport_export_pass"] {
        let mut manifest = asset.manifest.clone();
        manifest["qualification"][path] = json!(false);
        assert!(
            verify_asset(asset.bytes.clone(), &serde_json::to_vec(&manifest).unwrap()).is_err()
        );
    }
    for change in [0, 1, 2] {
        let mut bytes = asset.bytes.clone();
        if change == 0 {
            bytes.pop();
        }
        if change == 1 {
            bytes[64..68].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        if change == 2 {
            bytes[76..80].copy_from_slice(&0f32.to_le_bytes());
        }
        let mut manifest = asset.manifest.clone();
        manifest["binary_sha256"] = json!(format!("{:x}", Sha256::digest(&bytes)));
        manifest["binary_bytes"] = json!(bytes.len());
        assert!(verify_asset(bytes, &serde_json::to_vec(&manifest).unwrap()).is_err());
    }
    let mut mismatch = asset.manifest.clone();
    mismatch["parameters"]["Lambda"] = json!(1e17);
    assert!(verify_asset(asset.bytes, &serde_json::to_vec(&mismatch).unwrap()).is_err());
}

#[test]
fn packet_is_aligned_and_labels_computed_leading_scope() {
    let asset = fixture_asset();
    let req = request(80.0);
    let packet = encode_frame(&asset, req, fixture_frame(req), 2.5).unwrap();
    assert_eq!(&packet[..4], b"PCF1");
    let len = u32::from_le_bytes(packet[4..8].try_into().unwrap()) as usize;
    assert_eq!(len % 4, 0);
    assert_eq!(packet.len(), 8 + len + 256 * 24 * 32);
    let header: Value = serde_json::from_slice(&packet[8..8 + len]).unwrap();
    assert_eq!(header["model"], "paper_inner_core");
    assert_eq!(header["full_corrected_ns"], false);
    assert_eq!(header["unforced_raw_ns_probe"]["forcing_subtracted"], false);
    assert_eq!(header["table"]["binary_sha256"], asset.binary_sha256);
    assert!(header["axis_eulerian_uz"].as_f64().unwrap() > 1e15);
    assert!(
        header["limitations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap().contains("underflow"))
    );
    assert_eq!(
        f32::from_le_bytes(packet[8 + len..12 + len].try_into().unwrap()),
        0.25
    );
}

#[test]
fn encoder_rejects_false_clock_identity_history_flags_and_nonfinite_values() {
    let asset = fixture_asset();
    let req = request(1.0);
    for change in 0..11 {
        let mut frame = fixture_frame(req);
        match change {
            0 => frame.tau *= 2.,
            1 => frame.ids[0] = 999,
            2 => frame.birth_s[0] = f64::NAN,
            3 => frame.trail_start_s[0] = 2.,
            4 => frame.line_flags[0] = 2,
            5 => frame.samples[0][0] = f32::INFINITY,
            6 => frame.samples[0][6] = 1.9,
            7 => frame.valid_vertices -= 1,
            8 => {
                frame.samples.pop();
            }
            9 => frame.samples[0][7] = 0.,
            10 => frame.samples[0][0] = 65.,
            _ => unreachable!(),
        }
        assert!(
            encode_frame(&asset, req, frame, 1.0).is_err(),
            "case {change}"
        );
    }
    assert!(encode_frame(&asset, req, fixture_frame(req), f64::NAN).is_err());
    let mut exited = fixture_frame(req);
    for vertex in 20..24 {
        exited.samples[vertex][7] = 0.;
    }
    exited.line_flags[0] = 1;
    exited.exited_paths = 1;
    exited.live_heads -= 1;
    exited.valid_vertices -= 4;
    assert!(encode_frame(&asset, req, exited, 1.).is_ok());
}

#[tokio::test]
async fn metadata_and_invalid_post_never_initialize_gpu_and_cache_verified_bytes() {
    let loads = Arc::new(AtomicUsize::new(0));
    let creates = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let threads = Arc::new(Mutex::new(Vec::new()));
    let registry = PaperCoreRegistry::with_parts(
        {
            let loads = loads.clone();
            Arc::new(move || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(fixture_asset())
            })
        },
        {
            let creates = creates.clone();
            let calls = calls.clone();
            let threads = threads.clone();
            Arc::new(move |bytes| {
                assert_eq!(bytes, fixture_asset().bytes);
                creates.fetch_add(1, Ordering::SeqCst);
                threads.lock().unwrap().push(std::thread::current().id());
                Ok(Box::new(Mock {
                    calls: calls.clone(),
                    threads: threads.clone(),
                }))
            })
        },
        TIMEOUT,
    );
    assert_eq!(
        registry.metadata().await.unwrap()["full_corrected_ns"],
        false
    );
    assert!(registry.metadata().await.is_ok());
    assert!(registry.evaluate(request(-1.)).await.is_err());
    assert_eq!(creates.load(Ordering::SeqCst), 0);
    assert!(registry.0.sender.get().is_none());
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(registry.evaluate(request(0.)).await.is_ok());
    assert!(registry.evaluate(request(0.1)).await.is_ok());
    assert_eq!(creates.load(Ordering::SeqCst), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let caller = std::thread::current().id();
    drop(registry);
    for _ in 0..100 {
        if threads.lock().unwrap().len() == 4 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let observed = threads.lock().unwrap();
    assert_eq!(
        observed.len(),
        4,
        "owner must terminate and drop the backend when the registry is dropped"
    );
    assert!(
        observed
            .iter()
            .all(|id| *id == observed[0] && *id != caller)
    );
}

#[tokio::test]
async fn expired_initialization_does_not_start_frame_and_queued_work_is_cancelled() {
    let calls = Arc::new(AtomicUsize::new(0));
    let threads = Arc::new(Mutex::new(Vec::new()));
    let registry = PaperCoreRegistry::with_parts(
        Arc::new(|| Ok(fixture_asset())),
        {
            let calls = calls.clone();
            let threads = threads.clone();
            Arc::new(move |_| {
                std::thread::sleep(Duration::from_millis(40));
                Ok(Box::new(Mock {
                    calls: calls.clone(),
                    threads: threads.clone(),
                }))
            })
        },
        Duration::from_millis(5),
    );
    let error = registry.evaluate(request(0.)).await.unwrap_err();
    assert_eq!(error.0, StatusCode::GATEWAY_TIMEOUT);
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn queue_two_limit_and_cancelled_work_are_enforced() {
    struct Blocking {
        started: mpsc::Sender<()>,
        release: Arc<(Mutex<bool>, std::sync::Condvar)>,
        calls: Arc<AtomicUsize>,
    }
    impl Backend for Blocking {
        fn frame(&mut self, req: FrameRequest) -> anyhow::Result<Frame> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.send(()).unwrap();
            let (lock, cv) = &*self.release;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cv.wait(released).unwrap();
            }
            Ok(fixture_frame(req))
        }
    }
    struct Release(Arc<(Mutex<bool>, std::sync::Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
    let (started, receive) = mpsc::channel();
    let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let cleanup = Release(release.clone());
    let calls = Arc::new(AtomicUsize::new(0));
    let registry = PaperCoreRegistry::with_parts(
        Arc::new(|| Ok(fixture_asset())),
        {
            let release = release.clone();
            let calls = calls.clone();
            Arc::new(move |_| {
                Ok(Box::new(Blocking {
                    started: started.clone(),
                    release: release.clone(),
                    calls: calls.clone(),
                }))
            })
        },
        TIMEOUT,
    );
    let (reply, first) = oneshot::channel();
    registry
        .sender()
        .unwrap()
        .try_send(Work {
            request: request(0.),
            deadline: Instant::now() + TIMEOUT,
            reply,
        })
        .unwrap();
    receive.recv_timeout(Duration::from_secs(1)).unwrap();
    let mut pending = Vec::new();
    for _ in 0..2 {
        let (reply, recv) = oneshot::channel();
        pending.push(recv);
        registry
            .sender()
            .unwrap()
            .try_send(Work {
                request: request(0.),
                deadline: Instant::now() + TIMEOUT,
                reply,
            })
            .unwrap();
    }
    let (reply, _recv) = oneshot::channel();
    assert!(matches!(
        registry.sender().unwrap().try_send(Work {
            request: request(0.),
            deadline: Instant::now() + TIMEOUT,
            reply
        }),
        Err(mpsc::TrySendError::Full(_))
    ));
    drop(pending);
    drop(cleanup);
    assert!(first.await.unwrap().is_ok());
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn routes_are_cpu_only_for_get_bad_json_and_oversized_posts() {
    let creates = Arc::new(AtomicUsize::new(0));
    let registry = PaperCoreRegistry::with_parts(
        Arc::new(|| Ok(fixture_asset())),
        {
            let creates = creates.clone();
            Arc::new(move |_| {
                creates.fetch_add(1, Ordering::SeqCst);
                anyhow::bail!("no GPU in route test")
            })
        },
        TIMEOUT,
    );
    let mut state = crate::app::AppState::new();
    state.paper_core = registry;
    let router = super::router().with_state(Arc::new(state));
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/singularity/paper")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), MAX_HEADER_BYTES)
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["model"],
        "paper_inner_core"
    );
    for (body, status) in [
        ("{\"s\":81}".to_owned(), StatusCode::BAD_REQUEST),
        (
            "{\"s\":0,\"gaussian\":true}".to_owned(),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (" ".repeat(1025), StatusCode::PAYLOAD_TOO_LARGE),
    ] {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/singularity/paper/frame")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), status);
    }
    assert_eq!(creates.load(Ordering::SeqCst), 0);
}
