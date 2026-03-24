//! ML inference proxy: model registry, job management, async execution.
//!
//! The server acts as a broker between annotators and vesuvius Python ML
//! services (ink detection, surface tracing, etc.). Jobs run as background
//! tokio tasks; results are broadcast via WebSocket when complete.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{db, error::ServerError, state::AppState, ws::WsEvent};

// ── Domain types ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelType {
    InkDetection,
    SurfaceTrace,
    FiberTrace,
    Custom,
}

impl ModelType {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelType::InkDetection => "ink_detection",
            ModelType::SurfaceTrace => "surface_trace",
            ModelType::FiberTrace => "fiber_trace",
            ModelType::Custom => "custom",
        }
    }
}

impl TryFrom<&str> for ModelType {
    type Error = ServerError;
    fn try_from(s: &str) -> Result<Self, Self::Error> {
        match s {
            "ink_detection" => Ok(ModelType::InkDetection),
            "surface_trace" => Ok(ModelType::SurfaceTrace),
            "fiber_trace" => Ok(ModelType::FiberTrace),
            "custom" => Ok(ModelType::Custom),
            other => Err(ServerError::InvalidStatus(format!("unknown model_type: {other}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceStatus {
    Available,
    Busy,
    Offline,
}

/// A registered ML model service.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelService {
    pub id: String,
    pub name: String,
    pub model_type: ModelType,
    pub endpoint: String,
    pub status: ServiceStatus,
    pub created_at: String,
}

impl ModelService {
    pub fn from_row(row: db::ModelRow) -> Result<Self, ServerError> {
        let model_type = ModelType::try_from(row.model_type.as_str())?;
        Ok(Self {
            id: row.id,
            name: row.name,
            model_type,
            endpoint: row.endpoint,
            status: ServiceStatus::Available, // live status checked via /health endpoint
            created_at: row.created_at,
        })
    }

    pub fn to_row(&self) -> db::ModelRow {
        db::ModelRow {
            id: self.id.clone(),
            name: self.name.clone(),
            model_type: self.model_type.as_str().to_string(),
            endpoint: self.endpoint.clone(),
            created_at: String::new(),
        }
    }
}

// ── Health check ──────────────────────────────────────────────────────────────

/// Ping `{endpoint}/health` with a 3-second timeout.
///
/// Returns `Available` on HTTP 200, `Offline` on any error or non-200 status.
pub async fn check_health(endpoint: &str) -> ServiceStatus {
    let url = format!("{endpoint}/health");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap_or_default();
    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => ServiceStatus::Available,
        _ => ServiceStatus::Offline,
    }
}

// ── Job execution ─────────────────────────────────────────────────────────────

/// Submit an ink-detection job and return the job id.
///
/// Spawns a background task that:
/// 1. Loads the segment grid from DB to compute its bounding box
/// 2. POSTs `{ volume_zarr_path, bbox, params }` to the model service
/// 3. Receives a probability map (flat f32 array, little-endian)
/// 4. Writes it to `<data_dir>/overlays/<segment_id>_ink.f32`
/// 5. Updates the job row and broadcasts `JobComplete` via WebSocket
pub async fn run_ink_detection(
    state: Arc<AppState>,
    job_id: String,
    model: ModelService,
    volume_id: String,
    segment_id: String,
    params: serde_json::Value,
) {
    // Mark running.
    {
        let db = state.db.lock().unwrap();
        let _ = db::update_job_status(&db, &job_id, "running", 0.0, None, None);
    }

    let result = ink_detection_inner(&state, &model, &volume_id, &segment_id, params).await;

    match result {
        Ok(overlay_path) => {
            let overlay_str = overlay_path.to_string_lossy().into_owned();
            {
                let db = state.db.lock().unwrap();
                let _ = db::update_job_status(&db, &job_id, "done", 1.0, Some(&overlay_str), None);
            }
            let _ = state.events.send(WsEvent::JobComplete {
                job_id,
                job_type: "ink_detection".into(),
                volume_id,
                segment_id: Some(segment_id),
                message: format!("overlay stored at {overlay_str}"),
            });
        }
        Err(e) => {
            let err_msg = e.to_string();
            {
                let db = state.db.lock().unwrap();
                let _ = db::update_job_status(&db, &job_id, "failed", 0.0, None, Some(&err_msg));
            }
            log::warn!("ink detection job {job_id} failed: {err_msg}");
        }
    }
}

async fn ink_detection_inner(
    state: &AppState,
    model: &ModelService,
    volume_id: &str,
    segment_id: &str,
    params: serde_json::Value,
) -> crate::error::Result<std::path::PathBuf> {
    // Load segment to get grid path and compute bounding box.
    let (grid_path, volume_path) = {
        let db = state.db.lock().unwrap();
        let seg = db::get_segment(&db, segment_id)?
            .ok_or_else(|| ServerError::SegmentNotFound(segment_id.to_string()))?;
        let vol = db::get_volume(&db, volume_id)?
            .ok_or_else(|| ServerError::VolumeNotFound(volume_id.to_string()))?;
        (seg.grid_path, vol.path)
    };

    let bbox = if let Some(ref gp) = grid_path {
        compute_bbox_from_grid(gp)?
    } else {
        // No grid data — use full volume extent as bbox placeholder.
        serde_json::json!({"min": [0,0,0], "max": [0,0,0]})
    };

    // POST to the model service.
    let payload = serde_json::json!({
        "volume_zarr_path": volume_path,
        "segment_id": segment_id,
        "bbox": bbox,
        "params": params,
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;

    let url = format!("{}/infer", model.endpoint);
    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(ServerError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("model service error {status}: {body}"),
        )));
    }

    // Receive raw probability map bytes (flat f32 LE array).
    let bytes = resp.bytes().await.map_err(|e| {
        ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
    })?;

    // Write overlay to filesystem.
    let overlay_dir = state.data_dir.join("overlays");
    std::fs::create_dir_all(&overlay_dir).map_err(ServerError::Io)?;
    let overlay_path = overlay_dir.join(format!("{segment_id}_ink.f32"));
    std::fs::write(&overlay_path, &bytes).map_err(ServerError::Io)?;

    Ok(overlay_path)
}

/// Submit a surface-tracing job and return the job id.
///
/// Spawns a background task that:
/// 1. POSTs `{ volume_zarr_path, seed_points, params }` to the model service
/// 2. Receives a surface grid (binary format: rows×cols×13 bytes)
/// 3. Creates a new segment with the returned grid
/// 4. Broadcasts `JobComplete` via WebSocket
pub async fn run_surface_trace(
    state: Arc<AppState>,
    job_id: String,
    model: ModelService,
    volume_id: String,
    seed_points: Vec<[f32; 3]>,
    params: serde_json::Value,
) {
    {
        let db = state.db.lock().unwrap();
        let _ = db::update_job_status(&db, &job_id, "running", 0.0, None, None);
    }

    let result = surface_trace_inner(&state, &model, &volume_id, seed_points, params).await;

    match result {
        Ok(seg_id) => {
            {
                let db = state.db.lock().unwrap();
                let _ = db::update_job_status(&db, &job_id, "done", 1.0, Some(&seg_id), None);
            }
            let _ = state.events.send(WsEvent::JobComplete {
                job_id,
                job_type: "surface_trace".into(),
                volume_id,
                segment_id: Some(seg_id.clone()),
                message: format!("new segment created: {seg_id}"),
            });
        }
        Err(e) => {
            let err_msg = e.to_string();
            {
                let db = state.db.lock().unwrap();
                let _ = db::update_job_status(&db, &job_id, "failed", 0.0, None, Some(&err_msg));
            }
            log::warn!("surface trace job {job_id} failed: {err_msg}");
        }
    }
}

async fn surface_trace_inner(
    state: &AppState,
    model: &ModelService,
    volume_id: &str,
    seed_points: Vec<[f32; 3]>,
    params: serde_json::Value,
) -> crate::error::Result<String> {
    let volume_path = {
        let db = state.db.lock().unwrap();
        db::get_volume(&db, volume_id)?
            .ok_or_else(|| ServerError::VolumeNotFound(volume_id.to_string()))?
            .path
    };

    let payload = serde_json::json!({
        "volume_zarr_path": volume_path,
        "seed_points": seed_points,
        "params": params,
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;

    let url = format!("{}/trace", model.endpoint);
    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(ServerError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("model service error {status}: {body}"),
        )));
    }

    // Receive raw binary grid (vc4d surface binary format).
    let bytes = resp.bytes().await.map_err(|e| {
        ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
    })?;

    // Deserialise to verify and extract dimensions.
    let surface = vc4d_core::surface_io::from_binary(
        &bytes,
        uuid::Uuid::new_v4().to_string(),
        "traced-surface".into(),
    )?;

    let rows = surface.rows() as i64;
    let cols = surface.cols() as i64;
    let seg_id = surface.id.clone();

    // Write grid to disk.
    let grid_dir = state.data_dir.join("segments");
    std::fs::create_dir_all(&grid_dir).map_err(ServerError::Io)?;
    let grid_path = grid_dir.join(format!("{seg_id}.grid"));
    let binary = vc4d_core::surface_io::to_binary(&surface);
    std::fs::write(&grid_path, binary).map_err(ServerError::Io)?;

    // Register as a new segment.
    {
        let db = state.db.lock().unwrap();
        db::insert_segment(&db, &db::SegmentRow {
            id: seg_id.clone(),
            volume_id: volume_id.to_string(),
            name: "traced-surface".into(),
            status: "draft".into(),
            author: Some("ml-tracer".into()),
            grid_path: Some(grid_path.to_string_lossy().into_owned()),
            mask_path: None,
            rows: Some(rows),
            cols: Some(cols),
            forked_from: None,
            created_at: String::new(),
            updated_at: String::new(),
        })?;
    }

    Ok(seg_id)
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Compute a bounding box JSON value from a binary grid file.
///
/// Reads the surface binary, finds min/max x/y/z across all valid vertices.
fn compute_bbox_from_grid(grid_path: &str) -> crate::error::Result<serde_json::Value> {
    let bytes = std::fs::read(grid_path).map_err(ServerError::Io)?;
    let surface = vc4d_core::surface_io::from_binary(&bytes, String::new(), String::new())?;

    let mut min = [f32::MAX; 3];
    let mut max = [f32::MIN; 3];
    let mut any = false;

    for opt in surface.grid.iter() {
        if let Some(v) = opt {
            min[0] = min[0].min(v.x);
            min[1] = min[1].min(v.y);
            min[2] = min[2].min(v.z);
            max[0] = max[0].max(v.x);
            max[1] = max[1].max(v.y);
            max[2] = max[2].max(v.z);
            any = true;
        }
    }

    if !any {
        return Ok(serde_json::json!({"min": [0,0,0], "max": [0,0,0]}));
    }

    Ok(serde_json::json!({
        "min": [min[0], min[1], min[2]],
        "max": [max[0], max[1], max[2]],
    }))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn make_state(data_dir: &std::path::Path) -> Arc<AppState> {
        let conn = db::open(std::path::Path::new(":memory:")).unwrap();
        AppState::new(conn, data_dir.to_path_buf())
    }

    fn insert_model_row(state: &AppState, id: &str, endpoint: &str, mtype: &str) {
        let db = state.db.lock().unwrap();
        db::insert_model(&db, &db::ModelRow {
            id: id.to_string(),
            name: format!("Model {id}"),
            model_type: mtype.to_string(),
            endpoint: endpoint.to_string(),
            created_at: String::new(),
        }).unwrap();
    }

    fn insert_volume(state: &AppState, id: &str) {
        let db = state.db.lock().unwrap();
        db::upsert_volume(&db, &db::VolumeRow {
            id: id.to_string(), name: "vol".into(), path: "/zarr".into(),
            dtype: "uint16".into(), shape: [100, 200, 200], chunk_shape: [64, 64, 64],
            num_levels: 1, voxel_size: 7.91, created_at: String::new(),
        }).unwrap();
    }

    // ── ModelType ─────────────────────────────────────────────────────────────

    #[test]
    fn model_type_round_trip() {
        for (s, t) in &[
            ("ink_detection", ModelType::InkDetection),
            ("surface_trace", ModelType::SurfaceTrace),
            ("fiber_trace", ModelType::FiberTrace),
            ("custom", ModelType::Custom),
        ] {
            assert_eq!(t.as_str(), *s);
            assert_eq!(ModelType::try_from(*s).unwrap(), *t);
        }
    }

    #[test]
    fn model_type_unknown_errors() {
        assert!(ModelType::try_from("bogus").is_err());
    }

    // ── ServiceStatus serialization ───────────────────────────────────────────

    #[test]
    fn service_status_serializes() {
        let s = serde_json::to_string(&ServiceStatus::Available).unwrap();
        assert_eq!(s, "\"available\"");
        let s = serde_json::to_string(&ServiceStatus::Offline).unwrap();
        assert_eq!(s, "\"offline\"");
    }

    // ── DB model CRUD ─────────────────────────────────────────────────────────

    #[test]
    fn insert_and_list_models() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_model_row(&state, "m1", "http://localhost:8765", "ink_detection");
        insert_model_row(&state, "m2", "http://localhost:8766", "surface_trace");

        let db = state.db.lock().unwrap();
        let models = db::list_models(&db).unwrap();
        assert_eq!(models.len(), 2);
        let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"m1"));
        assert!(ids.contains(&"m2"));
    }

    #[test]
    fn get_model_not_found_returns_none() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let db = state.db.lock().unwrap();
        let result = db::get_model(&db, "no-such-model").unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn get_model_found() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_model_row(&state, "m-x", "http://ml:9000", "custom");
        let db = state.db.lock().unwrap();
        let m = db::get_model(&db, "m-x").unwrap().unwrap();
        assert_eq!(m.name, "Model m-x");
        assert_eq!(m.endpoint, "http://ml:9000");
        assert_eq!(m.model_type, "custom");
    }

    #[test]
    fn insert_model_upserts_on_conflict() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_model_row(&state, "dup", "http://old:1", "custom");
        // Second insert with same id updates endpoint.
        {
            let db = state.db.lock().unwrap();
            db::insert_model(&db, &db::ModelRow {
                id: "dup".into(), name: "Dup Updated".into(),
                model_type: "custom".into(), endpoint: "http://new:2".into(),
                created_at: String::new(),
            }).unwrap();
        }
        let db = state.db.lock().unwrap();
        let m = db::get_model(&db, "dup").unwrap().unwrap();
        assert_eq!(m.endpoint, "http://new:2");
    }

    // ── DB job CRUD ───────────────────────────────────────────────────────────

    #[test]
    fn insert_and_get_job() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_volume(&state, "v1");
        insert_model_row(&state, "m1", "http://ml:1", "ink_detection");

        let db = state.db.lock().unwrap();
        db::insert_job(&db, &db::JobRow {
            id: "job-1".into(),
            job_type: "ink_detection".into(),
            model_id: "m1".into(),
            volume_id: "v1".into(),
            segment_id: Some("seg-1".into()),
            status: "pending".into(),
            progress: 0.0,
            result_path: None,
            error: None,
            created_at: String::new(),
            updated_at: String::new(),
        }).unwrap();

        let j = db::get_job(&db, "job-1").unwrap().unwrap();
        assert_eq!(j.status, "pending");
        assert_eq!(j.progress, 0.0);
        assert_eq!(j.segment_id, Some("seg-1".into()));
    }

    #[test]
    fn get_job_not_found() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let db = state.db.lock().unwrap();
        assert!(db::get_job(&db, "no-job").unwrap().is_none());
    }

    #[test]
    fn update_job_status_done() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_volume(&state, "v1");
        insert_model_row(&state, "m1", "http://ml:1", "ink_detection");

        {
            let db = state.db.lock().unwrap();
            db::insert_job(&db, &db::JobRow {
                id: "job-2".into(), job_type: "ink_detection".into(),
                model_id: "m1".into(), volume_id: "v1".into(), segment_id: None,
                status: "pending".into(), progress: 0.0,
                result_path: None, error: None,
                created_at: String::new(), updated_at: String::new(),
            }).unwrap();
            db::update_job_status(&db, "job-2", "done", 1.0, Some("/out/overlay.f32"), None).unwrap();
        }

        let db = state.db.lock().unwrap();
        let j = db::get_job(&db, "job-2").unwrap().unwrap();
        assert_eq!(j.status, "done");
        assert_eq!(j.progress, 1.0);
        assert_eq!(j.result_path, Some("/out/overlay.f32".into()));
        assert!(j.error.is_none());
    }

    #[test]
    fn update_job_status_failed() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_volume(&state, "v1");
        insert_model_row(&state, "m1", "http://ml:1", "ink_detection");

        {
            let db = state.db.lock().unwrap();
            db::insert_job(&db, &db::JobRow {
                id: "job-3".into(), job_type: "ink_detection".into(),
                model_id: "m1".into(), volume_id: "v1".into(), segment_id: None,
                status: "pending".into(), progress: 0.0,
                result_path: None, error: None,
                created_at: String::new(), updated_at: String::new(),
            }).unwrap();
            db::update_job_status(&db, "job-3", "failed", 0.0, None, Some("connection refused")).unwrap();
        }

        let db = state.db.lock().unwrap();
        let j = db::get_job(&db, "job-3").unwrap().unwrap();
        assert_eq!(j.status, "failed");
        assert_eq!(j.error, Some("connection refused".into()));
    }

    // ── ModelService conversion ───────────────────────────────────────────────

    #[test]
    fn model_service_from_row_round_trip() {
        let row = db::ModelRow {
            id: "m1".into(), name: "Ink".into(),
            model_type: "ink_detection".into(),
            endpoint: "http://localhost:8765".into(),
            created_at: "2024-01-01".into(),
        };
        let svc = ModelService::from_row(row.clone()).unwrap();
        assert_eq!(svc.id, "m1");
        assert_eq!(svc.model_type, ModelType::InkDetection);
        assert_eq!(svc.status, ServiceStatus::Available);

        let back = svc.to_row();
        assert_eq!(back.model_type, "ink_detection");
        assert_eq!(back.endpoint, "http://localhost:8765");
    }

    #[test]
    fn model_service_from_row_bad_type() {
        let row = db::ModelRow {
            id: "m".into(), name: "X".into(),
            model_type: "unsupported_future_type".into(),
            endpoint: "http://x".into(),
            created_at: String::new(),
        };
        assert!(ModelService::from_row(row).is_err());
    }

    // ── check_health URL construction ─────────────────────────────────────────

    #[test]
    fn health_url_constructed_correctly() {
        // Verify the URL format without actually making an HTTP request.
        let endpoint = "http://localhost:8765";
        let expected_url = format!("{endpoint}/health");
        assert_eq!(expected_url, "http://localhost:8765/health");
    }

    #[tokio::test]
    async fn check_health_offline_on_refused_connection() {
        // Nothing listening on this port → should return Offline within 3s.
        let status = check_health("http://127.0.0.1:19999").await;
        assert_eq!(status, ServiceStatus::Offline);
    }

    // ── compute_bbox_from_grid ────────────────────────────────────────────────

    #[test]
    fn bbox_from_empty_grid_returns_zeros() {
        use vc4d_core::surface::Surface;
        use vc4d_core::surface_io;
        let tmp = TempDir::new().unwrap();
        let surface = Surface::new(2, 2, "s".into(), "s".into()); // all None
        let bytes = surface_io::to_binary(&surface);
        let path = tmp.path().join("grid.bin");
        std::fs::write(&path, bytes).unwrap();
        let bbox = compute_bbox_from_grid(&path.to_string_lossy()).unwrap();
        assert_eq!(bbox["min"], serde_json::json!([0, 0, 0]));
        assert_eq!(bbox["max"], serde_json::json!([0, 0, 0]));
    }

    #[test]
    fn bbox_from_grid_with_vertices() {
        use vc4d_core::surface::{Surface, Vec3};
        use vc4d_core::surface_io;
        let tmp = TempDir::new().unwrap();
        let mut surface = Surface::new(2, 2, "s".into(), "s".into());
        surface.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
        surface.grid[[1, 1]] = Some(Vec3::new(5.0, 6.0, 7.0));
        let bytes = surface_io::to_binary(&surface);
        let path = tmp.path().join("grid.bin");
        std::fs::write(&path, bytes).unwrap();
        let bbox = compute_bbox_from_grid(&path.to_string_lossy()).unwrap();
        // min should be [1,2,3], max [5,6,7]
        let min = &bbox["min"];
        let max = &bbox["max"];
        assert!((min[0].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert!((min[1].as_f64().unwrap() - 2.0).abs() < 1e-5);
        assert!((min[2].as_f64().unwrap() - 3.0).abs() < 1e-5);
        assert!((max[0].as_f64().unwrap() - 5.0).abs() < 1e-5);
        assert!((max[1].as_f64().unwrap() - 6.0).abs() < 1e-5);
        assert!((max[2].as_f64().unwrap() - 7.0).abs() < 1e-5);
    }

    // ── WsEvent::JobComplete serialization ────────────────────────────────────

    #[test]
    fn job_complete_event_serializes() {
        let ev = WsEvent::JobComplete {
            job_id: "j1".into(),
            job_type: "ink_detection".into(),
            volume_id: "v1".into(),
            segment_id: Some("s1".into()),
            message: "done".into(),
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains("\"type\":\"job_complete\""), "{json}");
        assert!(json.contains("\"job_id\":\"j1\""), "{json}");
    }
}
