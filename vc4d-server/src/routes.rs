//! REST API route handlers — all under /api/v1/

use std::sync::Arc;

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use vc4d_core::chunk::{ChunkKey, ChunkStore};

use crate::{
    db,
    error::ServerError,
    resource_manager::ResourceSnapshot,
    state::AppState,
    ws::WsEvent,
};

// ── Error → HTTP ──────────────────────────────────────────────────────────

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let (status, msg) = match &self {
            ServerError::VolumeNotFound(_)
            | ServerError::SegmentNotFound(_)
            | ServerError::ChunkNotFound { .. } => (StatusCode::NOT_FOUND, self.to_string()),
            ServerError::Locked { .. } => (StatusCode::CONFLICT, self.to_string()),
            ServerError::LockNotHeld { .. } => (StatusCode::FORBIDDEN, self.to_string()),
            ServerError::InvalidStatus(_) => (StatusCode::UNPROCESSABLE_ENTITY, self.to_string()),
            _ => (StatusCode::INTERNAL_SERVER_ERROR, self.to_string()),
        };
        (status, msg).into_response()
    }
}

// ── JSON types ────────────────────────────────────────────────────────────

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
}

#[derive(Serialize)]
pub struct VolumeListItem {
    pub id: String,
    pub name: String,
    pub dtype: String,
    pub shape: [u64; 3],
    pub chunk_shape: [u32; 3],
    pub num_levels: u8,
    pub voxel_size: f64,
    pub created_at: String,
}

#[derive(Serialize)]
pub struct SegmentMeta {
    pub id: String,
    pub volume_id: String,
    pub name: String,
    pub status: String,
    pub author: Option<String>,
    pub rows: Option<i64>,
    pub cols: Option<i64>,
    pub forked_from: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub lock: Option<LockMeta>,
}

#[derive(Serialize)]
pub struct LockMeta {
    pub owner: String,
    pub acquired_at: String,
}

#[derive(Deserialize)]
pub struct CreateSegmentBody {
    pub name: String,
    pub author: Option<String>,
}

#[derive(Deserialize)]
pub struct LockBody {
    pub user_id: String,
}

#[derive(Deserialize)]
pub struct ForkBody {
    pub name: String,
    pub author: Option<String>,
}

#[derive(Deserialize)]
pub struct StatusBody {
    pub status: String,
}

const VALID_STATUSES: &[&str] = &["draft", "in_review", "approved", "canonical"];

// ── Handlers ─────────────────────────────────────────────────────────────

pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

pub async fn list_volumes(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<VolumeListItem>>, ServerError> {
    let db = state.db.lock().unwrap();
    let rows = db::list_volumes(&db)?;
    Ok(Json(rows.into_iter().map(volume_to_json).collect()))
}

pub async fn get_volume_info(
    Path(vid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<VolumeListItem>, ServerError> {
    let db = state.db.lock().unwrap();
    let v = db::get_volume(&db, &vid)?
        .ok_or_else(|| ServerError::VolumeNotFound(vid.clone()))?;
    Ok(Json(volume_to_json(v)))
}

fn volume_to_json(v: db::VolumeRow) -> VolumeListItem {
    VolumeListItem {
        id: v.id,
        name: v.name,
        dtype: v.dtype,
        shape: v.shape,
        chunk_shape: v.chunk_shape,
        num_levels: v.num_levels,
        voxel_size: v.voxel_size,
        created_at: v.created_at,
    }
}

/// GET /api/v1/volumes/{id}/chunks/{level}/{z}.{y}.{x}
pub async fn get_chunk(
    Path((vid, level, coords)): Path<(String, u8, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<impl IntoResponse, ServerError> {
    let parts: Vec<u32> = coords
        .split('.')
        .map(|s| s.parse::<u32>().map_err(|_| ServerError::ChunkNotFound { level, z: 0, y: 0, x: 0 }))
        .collect::<Result<_, _>>()?;
    if parts.len() != 3 {
        return Err(ServerError::ChunkNotFound { level, z: 0, y: 0, x: 0 });
    }
    let (z, y, x) = (parts[0], parts[1], parts[2]);

    let path = {
        let db = state.db.lock().unwrap();
        db::get_volume(&db, &vid)?
            .ok_or_else(|| ServerError::VolumeNotFound(vid.clone()))?
            .path
    };

    let store = state.chunk_store(&vid, &path)?;
    let chunk = store.get(ChunkKey { level, z, y, x })
        .ok_or(ServerError::ChunkNotFound { level, z, y, x })?;

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=31536000, immutable"),
    );
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
    Ok((headers, Bytes::copy_from_slice(&chunk.bytes)))
}

pub async fn list_segments(
    Path(vid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<SegmentMeta>>, ServerError> {
    let db = state.db.lock().unwrap();
    if db::get_volume(&db, &vid)?.is_none() {
        return Err(ServerError::VolumeNotFound(vid));
    }
    let segs = db::list_segments(&db, &vid)?;
    let mut result = Vec::with_capacity(segs.len());
    for s in segs {
        let lock = db::get_lock(&db, &s.id)?.map(lock_to_json);
        result.push(segment_to_json(s, lock));
    }
    Ok(Json(result))
}

pub async fn get_segment(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<SegmentMeta>, ServerError> {
    let db = state.db.lock().unwrap();
    let s = require_segment(&db, &vid, &sid)?;
    let lock = db::get_lock(&db, &s.id)?.map(lock_to_json);
    Ok(Json(segment_to_json(s, lock)))
}

pub async fn create_segment(
    Path(vid): Path<String>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreateSegmentBody>,
) -> Result<(StatusCode, Json<SegmentMeta>), ServerError> {
    let db = state.db.lock().unwrap();
    if db::get_volume(&db, &vid)?.is_none() {
        return Err(ServerError::VolumeNotFound(vid));
    }
    let id = uuid::Uuid::new_v4().to_string();
    let row = db::SegmentRow {
        id: id.clone(),
        volume_id: vid,
        name: body.name,
        status: "draft".into(),
        author: body.author,
        grid_path: None,
        mask_path: None,
        rows: None,
        cols: None,
        forked_from: None,
        created_at: String::new(),
        updated_at: String::new(),
    };
    db::insert_segment(&db, &row)?;
    let s = db::get_segment(&db, &id)?.unwrap();
    Ok((StatusCode::CREATED, Json(segment_to_json(s, None))))
}

pub async fn delete_segment(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<StatusCode, ServerError> {
    let db = state.db.lock().unwrap();
    let s = require_segment(&db, &vid, &sid)?;
    db::delete_segment(&db, &s.id)?;
    Ok(StatusCode::NO_CONTENT)
}

/// PUT /api/v1/segments/{sid}/status — transition segment status
pub async fn update_status(
    Path(sid): Path<String>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<StatusBody>,
) -> Result<StatusCode, ServerError> {
    if !VALID_STATUSES.contains(&body.status.as_str()) {
        return Err(ServerError::InvalidStatus(body.status));
    }
    let db = state.db.lock().unwrap();
    let found = db::update_segment_status(&db, &sid, &body.status)?;
    if found { Ok(StatusCode::NO_CONTENT) } else { Err(ServerError::SegmentNotFound(sid)) }
}

/// GET /api/v1/volumes/{id}/segments/{sid}/grid
pub async fn get_grid(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<impl IntoResponse, ServerError> {
    let grid_path = {
        let db = state.db.lock().unwrap();
        let s = require_segment(&db, &vid, &sid)?;
        s.grid_path.ok_or_else(|| ServerError::SegmentNotFound(sid.clone()))?
    };
    let bytes = tokio::fs::read(&grid_path).await?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
    Ok((headers, Bytes::from(bytes)))
}

/// PUT /api/v1/volumes/{id}/segments/{sid}/grid
///
/// Optional `X-Author` header identifies who made the edit (recorded in history).
pub async fn put_grid(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, ServerError> {
    let author = headers
        .get("x-author")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("anonymous")
        .to_string();

    // Validate segment exists before touching filesystem.
    let grid_path = state.data_dir.join("segments").join(format!("{sid}.grid"));
    {
        let db = state.db.lock().unwrap();
        require_segment(&db, &vid, &sid)?;
    }

    let dir = grid_path.parent().unwrap();
    tokio::fs::create_dir_all(dir).await?;
    tokio::fs::write(&grid_path, &body).await?;

    {
        let db = state.db.lock().unwrap();
        db::update_segment_grid(&db, &sid, &grid_path.to_string_lossy())?;
        db::append_edit_history(&db, &sid, &author, &body)?;
    }

    let _ = state.events.send(WsEvent::SegmentUpdated {
        volume_id: vid,
        segment_id: sid,
        updated_by: author,
    });
    Ok(StatusCode::NO_CONTENT)
}

/// POST /api/v1/volumes/{id}/segments/{sid}/lock
pub async fn acquire_lock(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<LockBody>,
) -> Result<StatusCode, ServerError> {
    let db = state.db.lock().unwrap();
    let s = require_segment(&db, &vid, &sid)?;
    let ok = db::acquire_lock(&db, &s.id, &body.user_id)?;
    if !ok {
        let lock = db::get_lock(&db, &s.id)?.unwrap();
        return Err(ServerError::Locked { owner: lock.owner });
    }
    let _ = state.events.send(WsEvent::LockAcquired {
        volume_id: vid,
        segment_id: sid,
        owner: body.user_id,
    });
    Ok(StatusCode::NO_CONTENT)
}

/// DELETE /api/v1/volumes/{id}/segments/{sid}/lock
pub async fn release_lock(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<LockBody>,
) -> Result<StatusCode, ServerError> {
    let db = state.db.lock().unwrap();
    let s = require_segment(&db, &vid, &sid)?;
    let released = db::release_lock(&db, &s.id, &body.user_id)?;
    if !released {
        return Err(ServerError::LockNotHeld { caller: body.user_id });
    }
    let _ = state.events.send(WsEvent::LockReleased {
        volume_id: vid,
        segment_id: sid,
    });
    Ok(StatusCode::NO_CONTENT)
}

/// POST /api/v1/volumes/{id}/segments/{sid}/fork
pub async fn fork_segment(
    Path((vid, sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<ForkBody>,
) -> Result<(StatusCode, Json<SegmentMeta>), ServerError> {
    let db = state.db.lock().unwrap();
    let src = require_segment(&db, &vid, &sid)?;
    let new_id = uuid::Uuid::new_v4().to_string();
    let row = db::SegmentRow {
        id: new_id.clone(),
        volume_id: vid,
        name: body.name,
        status: "draft".into(),
        author: body.author,
        grid_path: src.grid_path,
        mask_path: None,
        rows: src.rows,
        cols: src.cols,
        forked_from: Some(sid),
        created_at: String::new(),
        updated_at: String::new(),
    };
    db::insert_segment(&db, &row)?;
    let s = db::get_segment(&db, &new_id)?.unwrap();
    Ok((StatusCode::CREATED, Json(segment_to_json(s, None))))
}

// ── Edit history ─────────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct HistoryQuery {
    #[serde(default)]
    pub offset: i64,
    #[serde(default = "default_limit")]
    pub limit: i64,
}

fn default_limit() -> i64 { 50 }

#[derive(Serialize)]
pub struct HistoryItem {
    pub id: i64,
    pub author: String,
    pub created_at: String,
    pub edit_size_bytes: usize,
}

/// GET /api/v1/segments/{sid}/history?offset=0&limit=50
pub async fn list_history(
    Path(sid): Path<String>,
    Query(q): Query<HistoryQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<HistoryItem>>, ServerError> {
    let db = state.db.lock().unwrap();
    // Verify segment exists (not scoped to volume — sid is globally unique).
    if db::get_segment(&db, &sid)?.is_none() {
        return Err(ServerError::SegmentNotFound(sid));
    }
    let rows = db::list_edit_history_paged(&db, &sid, q.offset, q.limit)?;
    let items = rows.into_iter().map(|r| HistoryItem {
        id: r.id,
        author: r.author,
        created_at: r.created_at,
        edit_size_bytes: r.edit_data.len(),
    }).collect();
    Ok(Json(items))
}

// ── Segment diff ──────────────────────────────────────────────────────────

#[derive(Serialize)]
pub struct SegmentDiff {
    pub segment_a: String,
    pub segment_b: String,
    /// Number of grid positions that have data in both segments.
    pub shared_vertices: u64,
    /// Grid positions with data only in segment A.
    pub a_only_vertices: u64,
    /// Grid positions with data only in segment B.
    pub b_only_vertices: u64,
}

/// GET /api/v1/segments/{sid}/diff/{other_sid}
///
/// Structural diff: compares which grid positions have data in each segment's
/// grid file. Each grid file is a raw binary blob; we compare presence of
/// non-zero bytes at each fixed-size record position.
pub async fn segment_diff(
    Path((sid, other_sid)): Path<(String, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<SegmentDiff>, ServerError> {
    let (path_a, path_b) = {
        let db = state.db.lock().unwrap();
        let a = db::get_segment(&db, &sid)?
            .ok_or_else(|| ServerError::SegmentNotFound(sid.clone()))?;
        let b = db::get_segment(&db, &other_sid)?
            .ok_or_else(|| ServerError::SegmentNotFound(other_sid.clone()))?;
        (a.grid_path, b.grid_path)
    };

    let bytes_a = match path_a {
        Some(p) => tokio::fs::read(&p).await.unwrap_or_default(),
        None => vec![],
    };
    let bytes_b = match path_b {
        Some(p) => tokio::fs::read(&p).await.unwrap_or_default(),
        None => vec![],
    };

    let diff = structural_diff(&bytes_a, &bytes_b);
    Ok(Json(SegmentDiff {
        segment_a: sid,
        segment_b: other_sid,
        shared_vertices: diff.0,
        a_only_vertices: diff.1,
        b_only_vertices: diff.2,
    }))
}

/// Compare two byte slices byte-by-byte as presence bitmaps (non-zero = present).
/// Returns (shared, a_only, b_only).
#[inline(always)]
fn structural_diff(a: &[u8], b: &[u8]) -> (u64, u64, u64) {
    let len = a.len().max(b.len());
    let mut shared = 0u64;
    let mut a_only = 0u64;
    let mut b_only = 0u64;
    for i in 0..len {
        let av = a.get(i).copied().unwrap_or(0) != 0;
        let bv = b.get(i).copied().unwrap_or(0) != 0;
        match (av, bv) {
            (true, true) => shared += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => {}
        }
    }
    (shared, a_only, b_only)
}

// ── Coverage ──────────────────────────────────────────────────────────────

#[derive(Serialize)]
pub struct CoverageResponse {
    pub total_slices: u64,
    /// Z-indices covered by at least one segment.
    pub segmented_slices: Vec<u64>,
    pub coverage_percent: f64,
}

/// GET /api/v1/volumes/{id}/coverage
///
/// Reports which Z-slices of the volume have at least one segment covering them.
/// Uses `rows` and `cols` from the segments table as a proxy for bounding box;
/// if those aren't set, counts the segment as covering Z=0 (unknown coverage).
pub async fn get_coverage(
    Path(vid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<CoverageResponse>, ServerError> {
    let db = state.db.lock().unwrap();
    let vol = db::get_volume(&db, &vid)?
        .ok_or_else(|| ServerError::VolumeNotFound(vid.clone()))?;
    let segs = db::list_segments(&db, &vid)?;

    let total_slices = vol.shape[0]; // Z dimension

    // For each segment that has grid data, mark its Z range as covered.
    // Without geometric data we approximate: a segment with rows/cols set
    // is assumed to cover Z slices proportional to its row count vs volume depth.
    // Segments without grid data are excluded.
    use std::collections::BTreeSet;
    let mut covered: BTreeSet<u64> = BTreeSet::new();

    for seg in &segs {
        if seg.grid_path.is_some() {
            if let (Some(rows), Some(_cols)) = (seg.rows, seg.cols) {
                // Heuristic: treat rows as spanning Z slices (surface rows ≈ Z extent).
                let z_span = (rows as u64).min(total_slices);
                for z in 0..z_span {
                    covered.insert(z);
                }
            } else {
                // Grid exists but dimensions unknown — mark Z=0 as covered.
                covered.insert(0);
            }
        }
    }

    let segmented_slices: Vec<u64> = covered.into_iter().collect();
    let coverage_percent = if total_slices > 0 {
        segmented_slices.len() as f64 / total_slices as f64 * 100.0
    } else {
        0.0
    };

    Ok(Json(CoverageResponse { total_slices, segmented_slices, coverage_percent }))
}

// ── Helpers ───────────────────────────────────────────────────────────────

fn require_segment(
    db: &rusqlite::Connection,
    vid: &str,
    sid: &str,
) -> Result<db::SegmentRow, ServerError> {
    db::get_segment(db, sid)?
        .filter(|s| s.volume_id == vid)
        .ok_or_else(|| ServerError::SegmentNotFound(sid.to_string()))
}

fn segment_to_json(s: db::SegmentRow, lock: Option<LockMeta>) -> SegmentMeta {
    SegmentMeta {
        id: s.id,
        volume_id: s.volume_id,
        name: s.name,
        status: s.status,
        author: s.author,
        rows: s.rows,
        cols: s.cols,
        forked_from: s.forked_from,
        created_at: s.created_at,
        updated_at: s.updated_at,
        lock,
    }
}

fn lock_to_json(l: db::LockRow) -> LockMeta {
    LockMeta { owner: l.owner, acquired_at: l.acquired_at }
}

// ── Import/Export ──────────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct ImportVolpkgBody {
    pub path: String,
}

#[derive(Deserialize)]
pub struct ImportSegmentBody {
    pub path: String,
    pub author: String,
}

#[derive(Serialize)]
pub struct ImportReportJson {
    pub volumes_imported: usize,
    pub segments_imported: usize,
    pub errors: Vec<String>,
}

#[derive(Serialize)]
pub struct ExportResponse {
    pub path: String,
}

/// POST /api/v1/import/volpkg
pub async fn import_volpkg(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ImportVolpkgBody>,
) -> Result<Json<ImportReportJson>, ServerError> {
    let path = std::path::PathBuf::from(&body.path);
    let report = tokio::task::spawn_blocking(move || {
        crate::import::import_volpkg(&state, &path)
    }).await.map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    Ok(Json(ImportReportJson {
        volumes_imported: report.volumes_imported,
        segments_imported: report.segments_imported,
        errors: report.errors,
    }))
}

/// POST /api/v1/volumes/{id}/import/segment
pub async fn import_segment(
    Path(vid): Path<String>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<ImportSegmentBody>,
) -> Result<Json<serde_json::Value>, ServerError> {
    let path = std::path::PathBuf::from(&body.path);
    let author = body.author.clone();
    let seg_id = tokio::task::spawn_blocking(move || {
        crate::import::import_tifxyz_segment(&state, &vid, &path, &author)
    }).await.map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    Ok(Json(serde_json::json!({ "id": seg_id })))
}

/// GET /api/v1/segments/{sid}/export/tifxyz
pub async fn export_tifxyz(
    Path(sid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<ExportResponse>, ServerError> {
    let out = tokio::task::spawn_blocking(move || {
        crate::import::export_tifxyz(&state, &sid)
    }).await.map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    Ok(Json(ExportResponse { path: out.to_string_lossy().into_owned() }))
}

/// GET /api/v1/segments/{sid}/export/obj
pub async fn export_obj(
    Path(sid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<ExportResponse>, ServerError> {
    let out = tokio::task::spawn_blocking(move || {
        crate::import::export_obj(&state, &sid)
    }).await.map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    Ok(Json(ExportResponse { path: out.to_string_lossy().into_owned() }))
}

// ── ML Inference ──────────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct RegisterModelBody {
    pub id: String,
    pub name: String,
    pub model_type: String,
    pub endpoint: String,
}

#[derive(Deserialize)]
pub struct InkJobBody {
    pub model_id: String,
    pub volume_id: String,
    pub segment_id: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

#[derive(Deserialize)]
pub struct TraceJobBody {
    pub model_id: String,
    pub volume_id: String,
    pub seed_points: Vec<[f32; 3]>,
    #[serde(default)]
    pub params: serde_json::Value,
}

#[derive(Serialize)]
pub struct JobIdResponse {
    pub job_id: String,
}

#[derive(Serialize)]
pub struct JobStatusResponse {
    pub id: String,
    pub job_type: String,
    pub status: String,
    pub progress: f64,
    pub result_path: Option<String>,
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// GET /api/v1/models
pub async fn list_models(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<crate::inference::ModelService>>, ServerError> {
    let db = state.db.lock().unwrap();
    let rows = db::list_models(&db)?;
    let models = rows.into_iter()
        .filter_map(|r| crate::inference::ModelService::from_row(r).ok())
        .collect();
    Ok(Json(models))
}

/// POST /api/v1/models
pub async fn register_model(
    State(state): State<Arc<AppState>>,
    Json(body): Json<RegisterModelBody>,
) -> Result<(StatusCode, Json<crate::inference::ModelService>), ServerError> {
    let model_type = crate::inference::ModelType::try_from(body.model_type.as_str())?;
    let svc = crate::inference::ModelService {
        id: body.id.clone(),
        name: body.name,
        model_type,
        endpoint: body.endpoint,
        status: crate::inference::ServiceStatus::Available,
        created_at: String::new(),
    };
    let db = state.db.lock().unwrap();
    db::insert_model(&db, &svc.to_row())?;
    let row = db::get_model(&db, &svc.id)?.unwrap();
    let refreshed = crate::inference::ModelService::from_row(row)?;
    Ok((StatusCode::CREATED, Json(refreshed)))
}

/// GET /api/v1/models/{id}/health
pub async fn model_health(
    Path(mid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, ServerError> {
    let row = {
        let db = state.db.lock().unwrap();
        db::get_model(&db, &mid)?
            .ok_or_else(|| ServerError::SegmentNotFound(format!("model {mid}")))?
    };
    let status = crate::inference::check_health(&row.endpoint).await;
    Ok(Json(serde_json::json!({ "id": mid, "status": status })))
}

/// POST /api/v1/inference/ink
pub async fn submit_ink_job(
    State(state): State<Arc<AppState>>,
    Json(body): Json<InkJobBody>,
) -> Result<(StatusCode, Json<JobIdResponse>), ServerError> {
    let model_row = {
        let db = state.db.lock().unwrap();
        db::get_model(&db, &body.model_id)?
            .ok_or_else(|| ServerError::SegmentNotFound(format!("model {}", body.model_id)))?
    };
    let model = crate::inference::ModelService::from_row(model_row)?;

    let job_id = uuid::Uuid::new_v4().to_string();
    {
        let db = state.db.lock().unwrap();
        db::insert_job(&db, &db::JobRow {
            id: job_id.clone(),
            job_type: "ink_detection".into(),
            model_id: body.model_id,
            volume_id: body.volume_id.clone(),
            segment_id: Some(body.segment_id.clone()),
            status: "pending".into(),
            progress: 0.0,
            result_path: None,
            error: None,
            created_at: String::new(),
            updated_at: String::new(),
        })?;
    }

    let state_clone = Arc::clone(&state);
    let jid = job_id.clone();
    let vid = body.volume_id;
    let sid = body.segment_id;
    let params = body.params;
    tokio::spawn(async move {
        crate::inference::run_ink_detection(state_clone, jid, model, vid, sid, params).await;
    });

    Ok((StatusCode::ACCEPTED, Json(JobIdResponse { job_id })))
}

/// POST /api/v1/inference/trace
pub async fn submit_trace_job(
    State(state): State<Arc<AppState>>,
    Json(body): Json<TraceJobBody>,
) -> Result<(StatusCode, Json<JobIdResponse>), ServerError> {
    let model_row = {
        let db = state.db.lock().unwrap();
        db::get_model(&db, &body.model_id)?
            .ok_or_else(|| ServerError::SegmentNotFound(format!("model {}", body.model_id)))?
    };
    let model = crate::inference::ModelService::from_row(model_row)?;

    let job_id = uuid::Uuid::new_v4().to_string();
    {
        let db = state.db.lock().unwrap();
        db::insert_job(&db, &db::JobRow {
            id: job_id.clone(),
            job_type: "surface_trace".into(),
            model_id: body.model_id,
            volume_id: body.volume_id.clone(),
            segment_id: None,
            status: "pending".into(),
            progress: 0.0,
            result_path: None,
            error: None,
            created_at: String::new(),
            updated_at: String::new(),
        })?;
    }

    let state_clone = Arc::clone(&state);
    let jid = job_id.clone();
    let vid = body.volume_id;
    let seeds = body.seed_points;
    let params = body.params;
    tokio::spawn(async move {
        crate::inference::run_surface_trace(state_clone, jid, model, vid, seeds, params).await;
    });

    Ok((StatusCode::ACCEPTED, Json(JobIdResponse { job_id })))
}

/// GET /api/v1/jobs/{id}
pub async fn get_job(
    Path(jid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<JobStatusResponse>, ServerError> {
    let db = state.db.lock().unwrap();
    let j = db::get_job(&db, &jid)?
        .ok_or_else(|| ServerError::SegmentNotFound(format!("job {jid}")))?;
    Ok(Json(JobStatusResponse {
        id: j.id,
        job_type: j.job_type,
        status: j.status,
        progress: j.progress,
        result_path: j.result_path,
        error: j.error,
        created_at: j.created_at,
        updated_at: j.updated_at,
    }))
}

/// GET /api/v1/admin/resources
pub async fn get_resources(
    State(state): State<Arc<AppState>>,
) -> Json<ResourceSnapshot> {
    Json(state.resources.snapshot())
}

// ── Server-side rendering ─────────────────────────────────────────────────

/// Return a `(HeaderMap, Arc<Vec<u8>>)` PNG response.
fn png_response(data: std::sync::Arc<Vec<u8>>) -> impl IntoResponse {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    (headers, data.as_ref().clone())
}

/// POST /api/v1/render/slice
///
/// Render a Z slice from a volume as a PNG image. Results are cached.
pub async fn render_slice(
    State(state): State<Arc<AppState>>,
    Json(params): Json<crate::render::SliceRenderParams>,
) -> Result<impl IntoResponse, ServerError> {
    use crate::render_cache::RenderCache;
    let (wc, ww) = crate::render::default_window("uint16"); // placeholder for key; actual window resolved in render_slice
    let key = RenderCache::slice_key(
        &params.volume_id,
        params.z as u64,
        params.level,
        params.window_center.unwrap_or(wc),
        params.window_width.unwrap_or(ww),
    );
    if let Some(cached) = state.render_cache.get(&key) {
        return Ok(png_response(cached));
    }
    let png = tokio::task::spawn_blocking({
        let state = Arc::clone(&state);
        move || crate::render::render_slice(&state, &params)
    })
    .await
    .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    state.render_cache.put(key, png.clone());
    Ok(png_response(std::sync::Arc::new(png)))
}

/// POST /api/v1/render/surface
///
/// Render a surface segment as a PNG texture image. Results are cached.
pub async fn render_surface(
    State(state): State<Arc<AppState>>,
    Json(params): Json<crate::render::SurfaceRenderParams>,
) -> Result<impl IntoResponse, ServerError> {
    use crate::render_cache::RenderCache;
    let key = RenderCache::surface_key(&params.volume_id, &params.segment_id, &params.composite_method);
    if let Some(cached) = state.render_cache.get(&key) {
        return Ok(png_response(cached));
    }
    let png = tokio::task::spawn_blocking({
        let state = Arc::clone(&state);
        move || crate::render::render_surface(&state, &params)
    })
    .await
    .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    state.render_cache.put(key, png.clone());
    Ok(png_response(std::sync::Arc::new(png)))
}

/// GET /api/v1/volumes/{id}/thumbnail
///
/// Return a low-resolution preview PNG of the volume. Result is cached.
pub async fn render_thumbnail(
    Path(vid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<impl IntoResponse, ServerError> {
    use crate::render_cache::RenderCache;
    let key = RenderCache::thumbnail_key(&vid);
    if let Some(cached) = state.render_cache.get(&key) {
        return Ok(png_response(cached));
    }
    let png = tokio::task::spawn_blocking({
        let state = Arc::clone(&state);
        move || crate::render::render_thumbnail(&state, &vid)
    })
    .await
    .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))??;
    state.render_cache.put(key, png.clone());
    Ok(png_response(std::sync::Arc::new(png)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // ── structural_diff ────────────────────────────────────────────────────

    #[test]
    fn diff_empty_slices() {
        let (shared, a_only, b_only) = structural_diff(&[], &[]);
        assert_eq!((shared, a_only, b_only), (0, 0, 0));
    }

    #[test]
    fn diff_identical_slices() {
        let data = [1u8, 0, 2, 0, 3];
        let (shared, a_only, b_only) = structural_diff(&data, &data);
        // 3 non-zero bytes in each → all shared
        assert_eq!(shared, 3);
        assert_eq!(a_only, 0);
        assert_eq!(b_only, 0);
    }

    #[test]
    fn diff_disjoint_slices() {
        let a = [1u8, 0, 0, 0];
        let b = [0u8, 1, 0, 0];
        let (shared, a_only, b_only) = structural_diff(&a, &b);
        assert_eq!(shared, 0);
        assert_eq!(a_only, 1);
        assert_eq!(b_only, 1);
    }

    #[test]
    fn diff_a_longer_than_b() {
        let a = [1u8, 2, 3, 4];
        let b = [1u8, 2];
        let (shared, a_only, b_only) = structural_diff(&a, &b);
        // Bytes 0,1 overlap (non-zero in both), bytes 2,3 only in a.
        assert_eq!(shared, 2);
        assert_eq!(a_only, 2);
        assert_eq!(b_only, 0);
    }

    #[test]
    fn diff_b_longer_than_a() {
        let a = [1u8, 0];
        let b = [0u8, 0, 5, 6];
        let (shared, a_only, b_only) = structural_diff(&a, &b);
        // byte 0: a=1(present), b=0(absent) → a_only
        // byte 1: both 0 → nothing
        // byte 2: a absent (0), b=5 → b_only
        // byte 3: a absent (0), b=6 → b_only
        assert_eq!(shared, 0);
        assert_eq!(a_only, 1);
        assert_eq!(b_only, 2);
    }

    #[test]
    fn diff_all_zeros_nothing_counted() {
        let a = [0u8; 100];
        let b = [0u8; 100];
        let (shared, a_only, b_only) = structural_diff(&a, &b);
        assert_eq!((shared, a_only, b_only), (0, 0, 0));
    }

    #[test]
    fn diff_totals_equal_max_len_nonzero() {
        let a = [1u8, 0, 1, 0, 1];
        let b = [0u8, 1, 1, 0, 0];
        let (shared, a_only, b_only) = structural_diff(&a, &b);
        // All non-zero bytes in a or b: 3 (a) + 2 (b), overlapping at index 2.
        // shared=1, a_only=2, b_only=1
        assert_eq!(shared, 1);
        assert_eq!(a_only, 2);
        assert_eq!(b_only, 1);
        // shared + a_only = all non-zero in a (3)
        assert_eq!(shared + a_only, 3);
        // shared + b_only = all non-zero in b (2)
        assert_eq!(shared + b_only, 2);
    }

    proptest! {
        #[test]
        fn diff_consistency(
            a in proptest::collection::vec(0u8..2, 0..64),
            b in proptest::collection::vec(0u8..2, 0..64),
        ) {
            let (shared, a_only, b_only) = structural_diff(&a, &b);
            // shared + a_only == count of non-zero bytes in a
            let a_count = a.iter().filter(|&&x| x != 0).count() as u64;
            let b_count = b.iter().filter(|&&x| x != 0).count() as u64;
            prop_assert_eq!(shared + a_only, a_count, "a total mismatch");
            prop_assert_eq!(shared + b_only, b_count, "b total mismatch");
        }
    }

    // ── VALID_STATUSES ─────────────────────────────────────────────────────

    #[test]
    fn valid_statuses_contains_all_workflow_states() {
        for &s in &["draft", "in_review", "approved", "canonical"] {
            assert!(VALID_STATUSES.contains(&s), "{s} missing from VALID_STATUSES");
        }
    }

    #[test]
    fn invalid_status_rejected() {
        assert!(!VALID_STATUSES.contains(&"published"));
        assert!(!VALID_STATUSES.contains(&"deleted"));
        assert!(!VALID_STATUSES.contains(&""));
    }

    // ── default_limit ──────────────────────────────────────────────────────

    #[test]
    fn default_limit_is_50() {
        assert_eq!(default_limit(), 50);
    }
}
