// vc4d-server: Axum HTTP/WebSocket API server

mod annotations;
mod auth;
mod db;
mod discovery;
mod mcp;
mod render;
mod render_cache;
mod error;
mod import;
mod inference;
mod resource_manager;
mod routes;
mod state;
mod ws;

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use axum::{
    Router,
    middleware,
    routing::{delete, get, post, put},
};
use clap::Parser;
use tower_http::{
    cors::{Any, CorsLayer},
    trace::TraceLayer,
};

use state::AppState;

#[derive(Parser)]
#[command(name = "vc4d-server", about = "Volume cartographer annotation server")]
struct Args {
    /// Root data directory containing zarr volumes.
    #[arg(long, default_value = ".")]
    data: PathBuf,

    /// TCP port to listen on.
    #[arg(long, default_value_t = 3333)]
    port: u16,

    /// Path for the SQLite database.
    #[arg(long)]
    db: Option<PathBuf>,
}

#[tokio::main]
async fn main() {
    env_logger::init();
    let args = Args::parse();

    let db_path = args.db.unwrap_or_else(|| args.data.join("vc4d.db"));
    let conn = db::open(&db_path).expect("failed to open database");

    let state = AppState::new(conn, args.data);

    if let Err(e) = discovery::discover_volumes(&state) {
        log::warn!("volume discovery error: {e}");
    }

    let app = build_router(state);
    let addr = SocketAddr::from(([0, 0, 0, 0], args.port));
    log::info!("vc4d-server listening on {addr}");

    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind failed");
    axum::serve(listener, app).await.expect("server error");
}

pub fn build_router(state: Arc<AppState>) -> Router {
    // Auth endpoints — no token required.
    let auth_routes = Router::new()
        .route("/auth/register", post(auth::register))
        .route("/auth/login", post(auth::login));

    // All other API endpoints — require a valid JWT.
    let protected = Router::new()
        .route("/health", get(routes::health))
        .route("/auth/me", get(auth::me))
        .route("/volumes", get(routes::list_volumes))
        .route("/volumes/{id}/info", get(routes::get_volume_info))
        .route("/volumes/{id}/chunks/{level}/{coords}", get(routes::get_chunk))
        .route("/volumes/{id}/segments", get(routes::list_segments))
        .route("/volumes/{id}/segments", post(routes::create_segment))
        .route("/volumes/{id}/segments/{sid}", get(routes::get_segment))
        .route("/volumes/{id}/segments/{sid}", delete(routes::delete_segment))
        .route("/volumes/{id}/segments/{sid}/grid", get(routes::get_grid))
        .route("/volumes/{id}/segments/{sid}/grid", put(routes::put_grid))
        .route("/volumes/{id}/segments/{sid}/lock", post(routes::acquire_lock))
        .route("/volumes/{id}/segments/{sid}/lock", delete(routes::release_lock))
        .route("/volumes/{id}/segments/{sid}/fork", post(routes::fork_segment))
        .route("/segments/{sid}/status", put(routes::update_status))
        .route("/segments/{sid}/history", get(routes::list_history))
        .route("/segments/{sid}/diff/{other_sid}", get(routes::segment_diff))
        .route("/volumes/{id}/coverage", get(routes::get_coverage))
        .route("/import/volpkg", post(routes::import_volpkg))
        .route("/volumes/{id}/import/segment", post(routes::import_segment))
        .route("/segments/{sid}/export/tifxyz", get(routes::export_tifxyz))
        .route("/segments/{sid}/export/obj", get(routes::export_obj))
        .route("/models", get(routes::list_models))
        .route("/models", post(routes::register_model))
        .route("/models/{id}/health", get(routes::model_health))
        .route("/inference/ink", post(routes::submit_ink_job))
        .route("/inference/trace", post(routes::submit_trace_job))
        .route("/jobs/{id}", get(routes::get_job))
        .route("/segments/{sid}/annotations", get(annotations::list_annotations))
        .route("/segments/{sid}/annotations", post(annotations::create_annotation))
        .route("/annotations/{aid}", get(annotations::get_annotation))
        .route("/annotations/{aid}", put(annotations::update_annotation))
        .route("/annotations/{aid}", delete(annotations::delete_annotation))
        .route("/annotations/{aid}/glyphs", get(annotations::list_glyphs))
        .route("/annotations/{aid}/glyphs", post(annotations::create_glyph))
        .route("/segments/{sid}/annotations/export/tei", get(annotations::export_tei))
        .route("/segments/{sid}/annotations/export/json", get(annotations::export_json))
        .route("/render/slice", post(routes::render_slice))
        .route("/render/surface", post(routes::render_surface))
        .route("/volumes/{id}/thumbnail", get(routes::render_thumbnail))
        .route("/ws", get(ws::ws_handler))
        .route("/admin/resources", get(routes::get_resources))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth::auth_middleware,
        ));

    let api = Router::new()
        .merge(auth_routes)
        .merge(protected);

    let mcp_router = Router::new()
        .route("/tools/list", post(mcp::tools_list))
        .route("/tools/call", post(mcp::tools_call));

    Router::new()
        .nest("/api/v1", api)
        .nest("/mcp", mcp_router)
        .layer(CorsLayer::new().allow_origin(Any).allow_methods(Any).allow_headers(Any))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::ServiceExt;

    fn test_state() -> Arc<AppState> {
        let conn = db::open(std::path::Path::new(":memory:")).unwrap();
        AppState::new_with_config(
            conn,
            PathBuf::from("/tmp"),
            crate::resource_manager::ResourceConfig::default(),
            crate::auth::AuthConfig { allow_anonymous: true, ..Default::default() },
        )
    }

    fn insert_test_volume(state: &AppState) {
        let db = state.db.lock().unwrap();
        db::upsert_volume(&db, &db::VolumeRow {
            id: "vol1".into(), name: "Test Vol".into(), path: "/tmp/vol1".into(),
            dtype: "uint16".into(), shape: [100, 200, 200], chunk_shape: [64, 64, 64],
            num_levels: 1, voxel_size: 7.91, created_at: String::new(),
        }).unwrap();
    }

    fn insert_test_segment(state: &AppState) {
        let db = state.db.lock().unwrap();
        db::insert_segment(&db, &db::SegmentRow {
            id: "seg1".into(), volume_id: "vol1".into(), name: "s".into(),
            status: "draft".into(), author: Some("alice".into()),
            grid_path: None, mask_path: None, rows: None, cols: None,
            forked_from: None, created_at: String::new(), updated_at: String::new(),
        }).unwrap();
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let app = build_router(test_state());
        let resp = app
            .oneshot(Request::builder().uri("/api/v1/health").body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn list_volumes_empty() {
        let app = build_router(test_state());
        let resp = app
            .oneshot(Request::builder().uri("/api/v1/volumes").body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let list: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(list.as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn volume_not_found() {
        let app = build_router(test_state());
        let resp = app
            .oneshot(Request::builder().uri("/api/v1/volumes/nope/info").body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn create_and_list_segment() {
        let state = test_state();
        insert_test_volume(&state);
        let app = build_router(Arc::clone(&state));

        let create_body = serde_json::json!({ "name": "seg1", "author": "alice" });
        let resp = app.clone()
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/volumes/vol1/segments")
                .header("content-type", "application/json")
                .body(Body::from(create_body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        let resp2 = app
            .oneshot(Request::builder().uri("/api/v1/volumes/vol1/segments").body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp2.into_body(), usize::MAX).await.unwrap();
        let segs: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(segs.as_array().unwrap().len(), 1);
        assert_eq!(segs[0]["name"], "seg1");
        assert_eq!(segs[0]["author"], "alice");
        assert!(!segs[0]["created_at"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn status_transition() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        let app = build_router(Arc::clone(&state));

        let body = serde_json::json!({ "status": "in_review" });
        let resp = app
            .oneshot(Request::builder()
                .method("PUT").uri("/api/v1/segments/seg1/status")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        let db = state.db.lock().unwrap();
        let s = db::get_segment(&db, "seg1").unwrap().unwrap();
        assert_eq!(s.status, "in_review");
    }

    #[tokio::test]
    async fn invalid_status_rejected() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        let app = build_router(Arc::clone(&state));

        let body = serde_json::json!({ "status": "bogus" });
        let resp = app
            .oneshot(Request::builder()
                .method("PUT").uri("/api/v1/segments/seg1/status")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn lock_conflict() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        let app = build_router(Arc::clone(&state));

        let alice = serde_json::json!({ "user_id": "alice" });
        let r1 = app.clone()
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/volumes/vol1/segments/seg1/lock")
                .header("content-type", "application/json")
                .body(Body::from(alice.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(r1.status(), StatusCode::NO_CONTENT);

        let bob = serde_json::json!({ "user_id": "bob" });
        let r2 = app
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/volumes/vol1/segments/seg1/lock")
                .header("content-type", "application/json")
                .body(Body::from(bob.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(r2.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn fork_inherits_source() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        let app = build_router(Arc::clone(&state));

        let body = serde_json::json!({ "name": "seg1-fork", "author": "bob" });
        let resp = app
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/volumes/vol1/segments/seg1/fork")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let fork: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(fork["forked_from"], "seg1");
        assert_eq!(fork["status"], "draft");
    }

    #[tokio::test]
    async fn edit_history_recorded_on_put_grid() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        let app = build_router(Arc::clone(&state));

        // PUT grid with X-Author header.
        let grid_data = b"fake grid bytes 0123456789";
        let r = app.clone()
            .oneshot(Request::builder()
                .method("PUT")
                .uri("/api/v1/volumes/vol1/segments/seg1/grid")
                .header("x-author", "alice")
                .body(Body::from(grid_data.as_slice())).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::NO_CONTENT);

        // History should have one entry.
        let r2 = app
            .oneshot(Request::builder()
                .uri("/api/v1/segments/seg1/history")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r2.into_body(), usize::MAX).await.unwrap();
        let history: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let arr = history.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["author"], "alice");
        assert_eq!(arr[0]["edit_size_bytes"], grid_data.len() as u64);
    }

    #[tokio::test]
    async fn history_pagination() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        // Insert 5 history rows directly.
        {
            let db = state.db.lock().unwrap();
            for i in 0..5u8 {
                db::append_edit_history(&db, "seg1", "alice", &[i; 10]).unwrap();
            }
        }
        let app = build_router(Arc::clone(&state));

        // Limit to 2, offset 1 → rows 1,2.
        let r = app
            .oneshot(Request::builder()
                .uri("/api/v1/segments/seg1/history?offset=1&limit=2")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        let page: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(page.as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn segment_diff_no_grids() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        // A second segment with no grid.
        {
            let db = state.db.lock().unwrap();
            db::insert_segment(&db, &db::SegmentRow {
                id: "seg2".into(), volume_id: "vol1".into(), name: "s2".into(),
                status: "draft".into(), author: None,
                grid_path: None, mask_path: None, rows: None, cols: None,
                forked_from: None, created_at: String::new(), updated_at: String::new(),
            }).unwrap();
        }
        let app = build_router(Arc::clone(&state));

        let r = app
            .oneshot(Request::builder()
                .uri("/api/v1/segments/seg1/diff/seg2")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        let diff: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(diff["segment_a"], "seg1");
        assert_eq!(diff["segment_b"], "seg2");
        assert_eq!(diff["shared_vertices"], 0);
    }

    #[tokio::test]
    async fn coverage_no_segments() {
        let state = test_state();
        insert_test_volume(&state);
        let app = build_router(Arc::clone(&state));

        let r = app
            .oneshot(Request::builder()
                .uri("/api/v1/volumes/vol1/coverage")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        let cov: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(cov["total_slices"], 100u64);  // shape[0] in test_state volume
        assert_eq!(cov["coverage_percent"], 0.0);
        assert_eq!(cov["segmented_slices"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn coverage_with_segment() {
        let state = test_state();
        insert_test_volume(&state);
        // Insert segment with rows=10 and a grid path (just needs to be non-None).
        {
            let db = state.db.lock().unwrap();
            db::insert_segment(&db, &db::SegmentRow {
                id: "seg1".into(), volume_id: "vol1".into(), name: "s".into(),
                status: "draft".into(), author: None,
                grid_path: Some("/tmp/seg1.grid".into()), mask_path: None,
                rows: Some(10), cols: Some(200),
                forked_from: None, created_at: String::new(), updated_at: String::new(),
            }).unwrap();
        }
        let app = build_router(Arc::clone(&state));

        let r = app
            .oneshot(Request::builder()
                .uri("/api/v1/volumes/vol1/coverage")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        let cov: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(cov["segmented_slices"].as_array().unwrap().len(), 10);
        assert!((cov["coverage_percent"].as_f64().unwrap() - 10.0).abs() < 0.01);
    }

    // ── Server-side rendering ─────────────────────────────────────────────

    /// Thumbnail endpoint returns 404 for unknown volume.
    #[tokio::test]
    async fn thumbnail_volume_not_found() {
        let app = build_router(test_state());
        let r = app
            .oneshot(Request::builder()
                .uri("/api/v1/volumes/no-such-vol/thumbnail")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::NOT_FOUND);
    }

    /// Thumbnail for a known volume whose zarr path doesn't exist returns an error (500).
    /// This tests the full HTTP path through render_thumbnail.
    #[tokio::test]
    async fn thumbnail_known_volume_no_zarr_returns_error() {
        let state = test_state();
        insert_test_volume(&state); // path="/tmp/vol1" — no zarr store there
        let app = build_router(Arc::clone(&state));
        let r = app
            .oneshot(Request::builder()
                .uri("/api/v1/volumes/vol1/thumbnail")
                .body(Body::empty()).unwrap())
            .await.unwrap();
        // Either INTERNAL_SERVER_ERROR or NOT_FOUND are acceptable
        // (zarr open fails → error path exercised).
        assert_ne!(r.status(), StatusCode::OK);
    }

    /// Slice render with unknown volume returns 404.
    #[tokio::test]
    async fn render_slice_volume_not_found() {
        let app = build_router(test_state());
        let body = serde_json::json!({
            "volume_id": "no-such-vol",
            "z": 10,
            "level": 0,
        });
        let r = app
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/render/slice")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::NOT_FOUND);
    }

    /// Surface render with unknown segment returns 404.
    #[tokio::test]
    async fn render_surface_segment_not_found() {
        let state = test_state();
        insert_test_volume(&state);
        let app = build_router(Arc::clone(&state));
        let body = serde_json::json!({
            "volume_id": "vol1",
            "segment_id": "no-such-seg",
        });
        let r = app
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/render/surface")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::NOT_FOUND);
    }

    /// Surface render for a segment with no grid returns OK with a PNG placeholder.
    #[tokio::test]
    async fn render_surface_no_grid_returns_placeholder_png() {
        let state = test_state();
        insert_test_volume(&state);
        insert_test_segment(&state);
        let app = build_router(Arc::clone(&state));
        let body = serde_json::json!({
            "volume_id": "vol1",
            "segment_id": "seg1",
        });
        let r = app
            .oneshot(Request::builder()
                .method("POST").uri("/api/v1/render/surface")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())).unwrap())
            .await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let ct = r.headers().get("content-type").unwrap().to_str().unwrap();
        assert!(ct.contains("image/png"), "expected image/png, got: {ct}");
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[0..4], b"\x89PNG");
    }
}
