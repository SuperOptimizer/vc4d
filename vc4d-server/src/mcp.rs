//! Model Context Protocol (MCP) server — exposes vc4d capabilities as tools
//! that AI agents can call via JSON-RPC-style HTTP.
//!
//! Routes:
//!   POST /mcp/tools/list  → list all registered tools
//!   POST /mcp/tools/call  → { name, arguments } → result
//!
//! Each tool calls into the existing DB layer directly rather than making
//! HTTP round-trips through the REST handlers.

use std::sync::Arc;

use axum::{Json, extract::State, http::StatusCode, response::IntoResponse};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{db, error::ServerError, state::AppState};

// ── MCP protocol types ────────────────────────────────────────────────────

#[derive(Serialize, Clone)]
pub struct McpTool {
    pub name: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
}

#[derive(Deserialize)]
pub struct McpToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Serialize)]
pub struct McpToolResult {
    pub content: Vec<McpContent>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum McpContent {
    Text { text: String },
    Image { data: String, mime_type: String },
}

#[derive(Serialize)]
pub struct McpToolListResponse {
    pub tools: Vec<McpTool>,
}

impl McpToolResult {
    fn text(s: impl Into<String>) -> Self {
        McpToolResult { content: vec![McpContent::Text { text: s.into() }] }
    }

    fn json(v: &impl Serialize) -> Self {
        Self::text(serde_json::to_string_pretty(v).unwrap_or_default())
    }

    fn error(msg: impl Into<String>) -> Self {
        Self::text(format!("Error: {}", msg.into()))
    }
}

// ── Tool registry ─────────────────────────────────────────────────────────

fn schema_obj(properties: &[(&str, &str, bool)]) -> Value {
    // properties: (name, type, required)
    let mut props = serde_json::Map::new();
    let mut required: Vec<Value> = Vec::new();
    for (name, typ, req) in properties {
        props.insert(name.to_string(), serde_json::json!({ "type": typ }));
        if *req {
            required.push(Value::String(name.to_string()));
        }
    }
    serde_json::json!({
        "type": "object",
        "properties": props,
        "required": required
    })
}

fn all_tools() -> Vec<McpTool> {
    vec![
        McpTool {
            name: "vc4d_list_volumes",
            description: "List all volumes with metadata (id, name, shape, dtype, levels).",
            input_schema: schema_obj(&[]),
        },
        McpTool {
            name: "vc4d_volume_info",
            description: "Get detailed metadata for a specific volume.",
            input_schema: schema_obj(&[("id", "string", true)]),
        },
        McpTool {
            name: "vc4d_read_slice",
            description: "Read a Z slice from a volume and return it as a base64-encoded PNG image.",
            input_schema: schema_obj(&[
                ("volume_id", "string", true),
                ("z", "integer", true),
                ("level", "integer", false),
                ("window_center", "number", false),
                ("window_width", "number", false),
                ("colormap", "string", false),
            ]),
        },
        McpTool {
            name: "vc4d_list_segments",
            description: "List all segments for a volume with their status.",
            input_schema: schema_obj(&[("volume_id", "string", true)]),
        },
        McpTool {
            name: "vc4d_segment_info",
            description: "Get metadata for a specific segment including dimensions and status.",
            input_schema: schema_obj(&[("segment_id", "string", true)]),
        },
        McpTool {
            name: "vc4d_segment_coverage",
            description: "Get coverage map for a volume: which Z-slices have been segmented.",
            input_schema: schema_obj(&[("volume_id", "string", true)]),
        },
        McpTool {
            name: "vc4d_list_annotations",
            description: "List scholarly text annotations for a segment.",
            input_schema: schema_obj(&[
                ("segment_id", "string", true),
                ("author", "string", false),
                ("confidence", "string", false),
            ]),
        },
        McpTool {
            name: "vc4d_add_annotation",
            description: "Create a new scholarly text annotation on a segment surface region.",
            input_schema: schema_obj(&[
                ("segment_id", "string", true),
                ("author", "string", true),
                ("row_start", "integer", true),
                ("col_start", "integer", true),
                ("row_end", "integer", true),
                ("col_end", "integer", true),
                ("transcription", "string", false),
                ("translation", "string", false),
                ("confidence", "string", false),
            ]),
        },
        McpTool {
            name: "vc4d_export_tei",
            description: "Export all annotations for a segment as TEI XML.",
            input_schema: schema_obj(&[("segment_id", "string", true)]),
        },
        McpTool {
            name: "vc4d_compute_metrics",
            description: "Compute surface metrics for a segment: vertex count, row/col dimensions.",
            input_schema: schema_obj(&[("segment_id", "string", true)]),
        },
        McpTool {
            name: "vc4d_ink_detect",
            description: "Submit an ink detection job for a segment.",
            input_schema: schema_obj(&[
                ("volume_id", "string", true),
                ("segment_id", "string", true),
                ("model_id", "string", true),
            ]),
        },
        McpTool {
            name: "vc4d_job_status",
            description: "Check the status and progress of a background job.",
            input_schema: schema_obj(&[("job_id", "string", true)]),
        },
        McpTool {
            name: "vc4d_server_status",
            description: "Get server status: active users per volume, registered models, job counts.",
            input_schema: schema_obj(&[]),
        },
    ]
}

// ── Handlers ─────────────────────────────────────────────────────────────

/// POST /mcp/tools/list
pub async fn tools_list() -> Json<McpToolListResponse> {
    Json(McpToolListResponse { tools: all_tools() })
}

/// POST /mcp/tools/call
pub async fn tools_call(
    State(state): State<Arc<AppState>>,
    Json(call): Json<McpToolCall>,
) -> impl IntoResponse {
    let result = dispatch(&state, &call.name, &call.arguments).await;
    (StatusCode::OK, Json(result))
}

async fn dispatch(
    state: &Arc<AppState>,
    name: &str,
    args: &Value,
) -> McpToolResult {
    match name {
        "vc4d_list_volumes" => tool_list_volumes(state),
        "vc4d_volume_info" => tool_volume_info(state, args),
        "vc4d_read_slice"  => tool_read_slice(state, args),
        "vc4d_list_segments" => tool_list_segments(state, args),
        "vc4d_segment_info" => tool_segment_info(state, args),
        "vc4d_segment_coverage" => tool_segment_coverage(state, args),
        "vc4d_list_annotations" => tool_list_annotations(state, args),
        "vc4d_add_annotation" => tool_add_annotation(state, args),
        "vc4d_export_tei" => tool_export_tei(state, args),
        "vc4d_compute_metrics" => tool_compute_metrics(state, args),
        "vc4d_ink_detect" => tool_ink_detect(Arc::clone(state), args).await,
        "vc4d_job_status" => tool_job_status(state, args),
        "vc4d_server_status" => tool_server_status(state),
        unknown => McpToolResult::error(format!("unknown tool '{unknown}'")),
    }
}

// ── Argument helpers ──────────────────────────────────────────────────────

fn require_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, McpToolResult> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| McpToolResult::error(format!("missing required argument '{key}'")))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str())
}

fn opt_i64(args: &Value, key: &str) -> Option<i64> {
    args.get(key).and_then(|v| v.as_i64())
}

fn require_i64(args: &Value, key: &str) -> Result<i64, McpToolResult> {
    opt_i64(args, key)
        .ok_or_else(|| McpToolResult::error(format!("missing required integer argument '{key}'")))
}

// ── Tool implementations ──────────────────────────────────────────────────

fn tool_list_volumes(state: &AppState) -> McpToolResult {
    let db = state.db.lock().unwrap();
    match db::list_volumes(&db) {
        Ok(rows) => {
            let items: Vec<_> = rows.into_iter().map(|v| serde_json::json!({
                "id": v.id,
                "name": v.name,
                "dtype": v.dtype,
                "shape": v.shape,
                "num_levels": v.num_levels,
                "voxel_size_nm": v.voxel_size,
            })).collect();
            McpToolResult::json(&items)
        }
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_volume_info(state: &AppState, args: &Value) -> McpToolResult {
    let id = match require_str(args, "id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    match db::get_volume(&db, id) {
        Ok(Some(v)) => McpToolResult::json(&serde_json::json!({
            "id": v.id,
            "name": v.name,
            "dtype": v.dtype,
            "shape": { "z": v.shape[0], "y": v.shape[1], "x": v.shape[2] },
            "chunk_shape": { "z": v.chunk_shape[0], "y": v.chunk_shape[1], "x": v.chunk_shape[2] },
            "num_levels": v.num_levels,
            "voxel_size_nm": v.voxel_size,
            "created_at": v.created_at,
        })),
        Ok(None) => McpToolResult::error(ServerError::VolumeNotFound(id.into()).to_string()),
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_read_slice(state: &AppState, args: &Value) -> McpToolResult {
    use base64::Engine as _;

    let volume_id = match require_str(args, "volume_id") {
        Ok(s) => s.to_string(),
        Err(e) => return e,
    };
    let z = match args.get("z").and_then(|v| v.as_u64()) {
        Some(v) => v as u32,
        None => return McpToolResult::error("missing required integer argument 'z'"),
    };
    let level = args.get("level").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
    let window_center = args.get("window_center").and_then(|v| v.as_f64()).map(|v| v as f32);
    let window_width  = args.get("window_width").and_then(|v| v.as_f64()).map(|v| v as f32);
    let colormap = args.get("colormap")
        .and_then(|v| v.as_str())
        .unwrap_or("gray")
        .to_string();

    let params = crate::render::SliceRenderParams {
        volume_id,
        z,
        level,
        window_center,
        window_width,
        colormap,
    };

    match crate::render::render_slice(state, &params) {
        Ok(png_bytes) => {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
            McpToolResult {
                content: vec![McpContent::Image {
                    data: b64,
                    mime_type: "image/png".into(),
                }],
            }
        }
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_list_segments(state: &AppState, args: &Value) -> McpToolResult {
    let vid = match require_str(args, "volume_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    if matches!(db::get_volume(&db, vid), Ok(None)) {
        return McpToolResult::error(ServerError::VolumeNotFound(vid.into()).to_string());
    }
    match db::list_segments(&db, vid) {
        Ok(rows) => {
            let items: Vec<_> = rows.into_iter().map(|s| serde_json::json!({
                "id": s.id,
                "name": s.name,
                "status": s.status,
                "author": s.author,
                "rows": s.rows,
                "cols": s.cols,
                "created_at": s.created_at,
            })).collect();
            McpToolResult::json(&items)
        }
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_segment_info(state: &AppState, args: &Value) -> McpToolResult {
    let sid = match require_str(args, "segment_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    match db::get_segment(&db, sid) {
        Ok(Some(s)) => McpToolResult::json(&serde_json::json!({
            "id": s.id,
            "volume_id": s.volume_id,
            "name": s.name,
            "status": s.status,
            "author": s.author,
            "rows": s.rows,
            "cols": s.cols,
            "forked_from": s.forked_from,
            "has_grid": s.grid_path.is_some(),
            "has_mask": s.mask_path.is_some(),
            "created_at": s.created_at,
            "updated_at": s.updated_at,
        })),
        Ok(None) => McpToolResult::error(ServerError::SegmentNotFound(sid.into()).to_string()),
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_segment_coverage(state: &AppState, args: &Value) -> McpToolResult {
    let vid = match require_str(args, "volume_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    let vol = match db::get_volume(&db, vid) {
        Ok(Some(v)) => v,
        Ok(None) => return McpToolResult::error(ServerError::VolumeNotFound(vid.into()).to_string()),
        Err(e) => return McpToolResult::error(e.to_string()),
    };
    let segs = match db::list_segments(&db, vid) {
        Ok(s) => s,
        Err(e) => return McpToolResult::error(e.to_string()),
    };

    let total_slices = vol.shape[0];
    use std::collections::BTreeSet;
    let mut covered: BTreeSet<u64> = BTreeSet::new();
    for seg in &segs {
        if seg.grid_path.is_some() {
            if let (Some(rows), Some(_)) = (seg.rows, seg.cols) {
                let z_span = (rows as u64).min(total_slices);
                for z in 0..z_span {
                    covered.insert(z);
                }
            } else {
                covered.insert(0);
            }
        }
    }
    let segmented_count = covered.len() as u64;
    let coverage_pct = if total_slices > 0 {
        segmented_count as f64 / total_slices as f64 * 100.0
    } else {
        0.0
    };
    McpToolResult::json(&serde_json::json!({
        "volume_id": vid,
        "total_slices": total_slices,
        "segmented_slices": segmented_count,
        "coverage_percent": coverage_pct,
        "total_segments": segs.len(),
    }))
}

fn tool_list_annotations(state: &AppState, args: &Value) -> McpToolResult {
    let sid = match require_str(args, "segment_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let author = opt_str(args, "author");
    let confidence = opt_str(args, "confidence");

    let db = state.db.lock().unwrap();
    match db::list_text_annotations(&db, sid, author, confidence) {
        Ok(rows) => {
            let items: Vec<_> = rows.into_iter().map(|a| serde_json::json!({
                "id": a.id,
                "author": a.author,
                "region": {
                    "row_start": a.row_start,
                    "col_start": a.col_start,
                    "row_end": a.row_end,
                    "col_end": a.col_end,
                },
                "transcription": a.transcription,
                "translation": a.translation,
                "confidence": a.confidence,
                "created_at": a.created_at,
            })).collect();
            McpToolResult::json(&items)
        }
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_add_annotation(state: &AppState, args: &Value) -> McpToolResult {
    let segment_id = match require_str(args, "segment_id") {
        Ok(s) => s.to_string(),
        Err(e) => return e,
    };
    let author = match require_str(args, "author") {
        Ok(s) => s.to_string(),
        Err(e) => return e,
    };
    let row_start = match require_i64(args, "row_start") { Ok(v) => v, Err(e) => return e };
    let col_start = match require_i64(args, "col_start") { Ok(v) => v, Err(e) => return e };
    let row_end   = match require_i64(args, "row_end")   { Ok(v) => v, Err(e) => return e };
    let col_end   = match require_i64(args, "col_end")   { Ok(v) => v, Err(e) => return e };
    let transcription = opt_str(args, "transcription").map(|s| s.to_string());
    let translation   = opt_str(args, "translation").map(|s| s.to_string());
    let confidence = opt_str(args, "confidence").unwrap_or("possible").to_string();

    let db = state.db.lock().unwrap();
    // Verify segment exists.
    match db::get_segment(&db, &segment_id) {
        Ok(None) => return McpToolResult::error(
            ServerError::SegmentNotFound(segment_id.clone()).to_string()
        ),
        Err(e) => return McpToolResult::error(e.to_string()),
        Ok(Some(_)) => {}
    }
    let id = uuid::Uuid::new_v4().to_string();
    let row = db::TextAnnotationRow {
        id: id.clone(),
        segment_id,
        author,
        row_start,
        col_start,
        row_end,
        col_end,
        transcription,
        translation,
        commentary: None,
        confidence,
        tags: None,
        refs: None,
        created_at: String::new(),
        updated_at: String::new(),
    };
    match db::insert_text_annotation(&db, &row) {
        Ok(()) => McpToolResult::json(&serde_json::json!({ "id": id, "created": true })),
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_export_tei(state: &AppState, args: &Value) -> McpToolResult {
    let sid = match require_str(args, "segment_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    let annotations = match db::list_text_annotations(&db, sid, None, None) {
        Ok(rows) => rows,
        Err(e) => return McpToolResult::error(e.to_string()),
    };

    // Build minimal TEI document.
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader><fileDesc><titleStmt><title>vc4d Annotations</title></titleStmt></fileDesc></teiHeader>
  <text><body>
"#,
    );
    for a in &annotations {
        xml.push_str(&format!(
            "    <ab xml:id=\"{}\" corresp=\"segment:{}\"><orig>{}</orig></ab>\n",
            a.id,
            a.segment_id,
            a.transcription.as_deref().unwrap_or(""),
        ));
    }
    xml.push_str("  </body></text>\n</TEI>\n");
    McpToolResult { content: vec![McpContent::Text { text: xml }] }
}

fn tool_compute_metrics(state: &AppState, args: &Value) -> McpToolResult {
    let sid = match require_str(args, "segment_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    match db::get_segment(&db, sid) {
        Ok(Some(s)) => {
            let vertex_count = s.rows.unwrap_or(0) * s.cols.unwrap_or(0);
            McpToolResult::json(&serde_json::json!({
                "segment_id": sid,
                "rows": s.rows,
                "cols": s.cols,
                "vertex_count": vertex_count,
                "has_grid": s.grid_path.is_some(),
                "has_mask": s.mask_path.is_some(),
                "status": s.status,
            }))
        }
        Ok(None) => McpToolResult::error(ServerError::SegmentNotFound(sid.into()).to_string()),
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

async fn tool_ink_detect(state: Arc<AppState>, args: &Value) -> McpToolResult {
    let volume_id  = match require_str(args, "volume_id")  { Ok(s) => s.to_string(), Err(e) => return e };
    let segment_id = match require_str(args, "segment_id") { Ok(s) => s.to_string(), Err(e) => return e };
    let model_id   = match require_str(args, "model_id")   { Ok(s) => s.to_string(), Err(e) => return e };

    let (job_id, model_svc) = {
        let db = state.db.lock().unwrap();
        // Validate volume exists.
        match db::get_volume(&db, &volume_id) {
            Ok(None) => return McpToolResult::error(ServerError::VolumeNotFound(volume_id).to_string()),
            Err(e) => return McpToolResult::error(e.to_string()),
            Ok(Some(_)) => {}
        }
        // Load model row and convert to ModelService.
        let model_row = match db::get_model(&db, &model_id) {
            Ok(Some(m)) => m,
            Ok(None) => return McpToolResult::error(format!("model '{model_id}' not found")),
            Err(e) => return McpToolResult::error(e.to_string()),
        };
        let model_svc = match crate::inference::ModelService::from_row(model_row) {
            Ok(m) => m,
            Err(e) => return McpToolResult::error(e.to_string()),
        };

        let job_id = uuid::Uuid::new_v4().to_string();
        let job = db::JobRow {
            id: job_id.clone(),
            job_type: "ink_detection".into(),
            model_id: model_id.clone(),
            volume_id: volume_id.clone(),
            segment_id: Some(segment_id.clone()),
            status: "pending".into(),
            progress: 0.0,
            result_path: None,
            error: None,
            created_at: String::new(),
            updated_at: String::new(),
        };
        if let Err(e) = db::insert_job(&db, &job) {
            return McpToolResult::error(e.to_string());
        }
        (job_id, model_svc)
    };

    let params = serde_json::json!({});
    tokio::spawn(crate::inference::run_ink_detection(
        Arc::clone(&state), job_id.clone(), model_svc, volume_id, segment_id, params,
    ));
    McpToolResult::json(&serde_json::json!({ "job_id": job_id, "status": "pending" }))
}

fn tool_job_status(state: &AppState, args: &Value) -> McpToolResult {
    let job_id = match require_str(args, "job_id") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let db = state.db.lock().unwrap();
    match db::get_job(&db, job_id) {
        Ok(Some(j)) => McpToolResult::json(&serde_json::json!({
            "job_id": j.id,
            "job_type": j.job_type,
            "status": j.status,
            "progress": j.progress,
            "result_path": j.result_path,
            "error": j.error,
            "created_at": j.created_at,
            "updated_at": j.updated_at,
        })),
        Ok(None) => McpToolResult::error(format!("job '{job_id}' not found")),
        Err(e) => McpToolResult::error(e.to_string()),
    }
}

fn tool_server_status(state: &AppState) -> McpToolResult {
    let presence = state.presence.lock().unwrap();
    let active_users: Vec<_> = presence.iter().map(|(vid, sessions)| {
        serde_json::json!({
            "volume_id": vid,
            "user_count": sessions.len(),
            "users": sessions.iter().map(|s| &s.user_id).collect::<Vec<_>>(),
        })
    }).collect();
    drop(presence);

    let db = state.db.lock().unwrap();
    let model_count = db::list_models(&db).map(|m| m.len()).unwrap_or(0);

    McpToolResult::json(&serde_json::json!({
        "active_volumes": active_users,
        "registered_models": model_count,
    }))
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_state() -> Arc<AppState> {
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        AppState::new(conn, PathBuf::from("/tmp"))
    }

    fn insert_volume(state: &AppState) {
        let db = state.db.lock().unwrap();
        db::upsert_volume(&db, &db::VolumeRow {
            id: "vol1".into(),
            name: "Test Volume".into(),
            path: "/data/vol1".into(),
            dtype: "uint16".into(),
            shape: [500, 768, 768],
            chunk_shape: [64, 64, 64],
            num_levels: 3,
            voxel_size: 7.91,
            created_at: String::new(),
        }).unwrap();
    }

    fn insert_segment(state: &AppState) {
        let db = state.db.lock().unwrap();
        db::insert_segment(&db, &db::SegmentRow {
            id: "seg1".into(),
            volume_id: "vol1".into(),
            name: "Test Segment".into(),
            status: "draft".into(),
            author: Some("alice".into()),
            grid_path: None,
            mask_path: None,
            rows: Some(100),
            cols: Some(200),
            forked_from: None,
            created_at: String::new(),
            updated_at: String::new(),
        }).unwrap();
    }

    // ── tools/list ────────────────────────────────────────────────────────

    #[test]
    fn tools_list_returns_all_registered() {
        let tools = all_tools();
        let names: Vec<&str> = tools.iter().map(|t| t.name).collect();
        assert!(names.contains(&"vc4d_list_volumes"));
        assert!(names.contains(&"vc4d_volume_info"));
        assert!(names.contains(&"vc4d_list_segments"));
        assert!(names.contains(&"vc4d_segment_info"));
        assert!(names.contains(&"vc4d_segment_coverage"));
        assert!(names.contains(&"vc4d_list_annotations"));
        assert!(names.contains(&"vc4d_add_annotation"));
        assert!(names.contains(&"vc4d_export_tei"));
        assert!(names.contains(&"vc4d_compute_metrics"));
        assert!(names.contains(&"vc4d_ink_detect"));
        assert!(names.contains(&"vc4d_job_status"));
        assert!(names.contains(&"vc4d_server_status"));
        assert!(names.contains(&"vc4d_read_slice"));
        assert_eq!(tools.len(), 13);
    }

    #[test]
    fn all_tools_have_non_empty_descriptions() {
        for t in all_tools() {
            assert!(!t.description.is_empty(), "tool '{}' has empty description", t.name);
        }
    }

    // ── unknown tool ──────────────────────────────────────────────────────

    #[tokio::test]
    async fn unknown_tool_returns_error() {
        let state = test_state();
        let result = dispatch(&state, "vc4d_does_not_exist", &serde_json::json!({})).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text content"),
        };
        assert!(text.contains("unknown tool"), "got: {text}");
    }

    // ── vc4d_list_volumes ─────────────────────────────────────────────────

    #[tokio::test]
    async fn list_volumes_empty() {
        let state = test_state();
        let result = dispatch(&state, "vc4d_list_volumes", &serde_json::json!({})).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let arr: Vec<Value> = serde_json::from_str(&text).unwrap();
        assert!(arr.is_empty());
    }

    #[tokio::test]
    async fn list_volumes_returns_json_array() {
        let state = test_state();
        insert_volume(&state);
        let result = dispatch(&state, "vc4d_list_volumes", &serde_json::json!({})).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let arr: Vec<Value> = serde_json::from_str(&text).unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], "vol1");
        assert_eq!(arr[0]["name"], "Test Volume");
    }

    // ── vc4d_volume_info ──────────────────────────────────────────────────

    #[tokio::test]
    async fn volume_info_valid_id() {
        let state = test_state();
        insert_volume(&state);
        let result = dispatch(
            &state,
            "vc4d_volume_info",
            &serde_json::json!({ "id": "vol1" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["id"], "vol1");
        assert_eq!(v["dtype"], "uint16");
        assert_eq!(v["num_levels"], 3);
        assert_eq!(v["shape"]["z"], 500);
    }

    #[tokio::test]
    async fn volume_info_missing_id_arg_errors() {
        let state = test_state();
        let result = dispatch(&state, "vc4d_volume_info", &serde_json::json!({})).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("missing required argument"), "got: {text}");
    }

    #[tokio::test]
    async fn volume_info_not_found_errors() {
        let state = test_state();
        let result = dispatch(
            &state,
            "vc4d_volume_info",
            &serde_json::json!({ "id": "no-such-vol" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("Error"), "got: {text}");
    }

    // ── vc4d_list_segments ────────────────────────────────────────────────

    #[tokio::test]
    async fn list_segments_returns_segments() {
        let state = test_state();
        insert_volume(&state);
        insert_segment(&state);
        let result = dispatch(
            &state,
            "vc4d_list_segments",
            &serde_json::json!({ "volume_id": "vol1" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let arr: Vec<Value> = serde_json::from_str(&text).unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], "seg1");
        assert_eq!(arr[0]["status"], "draft");
    }

    #[tokio::test]
    async fn list_segments_missing_volume_id_errors() {
        let state = test_state();
        let result = dispatch(&state, "vc4d_list_segments", &serde_json::json!({})).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("missing required argument"), "got: {text}");
    }

    // ── vc4d_segment_info ─────────────────────────────────────────────────

    #[tokio::test]
    async fn segment_info_valid() {
        let state = test_state();
        insert_volume(&state);
        insert_segment(&state);
        let result = dispatch(
            &state,
            "vc4d_segment_info",
            &serde_json::json!({ "segment_id": "seg1" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["id"], "seg1");
        assert_eq!(v["rows"], 100);
        assert_eq!(v["cols"], 200);
        assert_eq!(v["has_grid"], false);
    }

    // ── vc4d_server_status ────────────────────────────────────────────────

    #[tokio::test]
    async fn server_status_returns_info() {
        let state = test_state();
        let result = dispatch(&state, "vc4d_server_status", &serde_json::json!({})).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let v: Value = serde_json::from_str(&text).unwrap();
        assert!(v.get("active_volumes").is_some());
        assert!(v.get("registered_models").is_some());
        assert_eq!(v["registered_models"], 0);
    }

    // ── vc4d_compute_metrics ──────────────────────────────────────────────

    #[tokio::test]
    async fn compute_metrics_vertex_count() {
        let state = test_state();
        insert_volume(&state);
        insert_segment(&state);
        let result = dispatch(
            &state,
            "vc4d_compute_metrics",
            &serde_json::json!({ "segment_id": "seg1" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let v: Value = serde_json::from_str(&text).unwrap();
        // rows=100, cols=200 → vertex_count=20000
        assert_eq!(v["vertex_count"], 20000i64);
    }

    // ── vc4d_add_annotation ───────────────────────────────────────────────

    #[tokio::test]
    async fn add_annotation_creates_and_lists() {
        let state = test_state();
        insert_volume(&state);
        insert_segment(&state);

        let create_result = dispatch(&state, "vc4d_add_annotation", &serde_json::json!({
            "segment_id": "seg1",
            "author": "dr.smith",
            "row_start": 10,
            "col_start": 20,
            "row_end": 50,
            "col_end": 100,
            "transcription": "ΚΑΛΟΣ",
            "confidence": "probable",
        })).await;
        let create_text = match &create_result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let created: Value = serde_json::from_str(&create_text).unwrap();
        assert_eq!(created["created"], true);
        let ann_id = created["id"].as_str().unwrap().to_string();

        // List should return the new annotation.
        let list_result = dispatch(&state, "vc4d_list_annotations", &serde_json::json!({
            "segment_id": "seg1",
        })).await;
        let list_text = match &list_result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let arr: Vec<Value> = serde_json::from_str(&list_text).unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], ann_id);
        assert_eq!(arr[0]["author"], "dr.smith");
        assert_eq!(arr[0]["region"]["row_start"], 10);
    }

    #[tokio::test]
    async fn add_annotation_missing_arg_errors() {
        let state = test_state();
        // Missing row_start.
        let result = dispatch(&state, "vc4d_add_annotation", &serde_json::json!({
            "segment_id": "seg1",
            "author": "dr.smith",
            "col_start": 20,
            "row_end": 50,
            "col_end": 100,
        })).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("missing required"), "got: {text}");
    }

    // ── vc4d_export_tei ───────────────────────────────────────────────────

    #[tokio::test]
    async fn export_tei_produces_xml() {
        let state = test_state();
        insert_volume(&state);
        insert_segment(&state);
        // Insert one annotation.
        {
            let db = state.db.lock().unwrap();
            db::insert_text_annotation(&db, &db::TextAnnotationRow {
                id: "ann1".into(),
                segment_id: "seg1".into(),
                author: "alice".into(),
                row_start: 0, col_start: 0, row_end: 10, col_end: 10,
                transcription: Some("ΑΒΓ".into()),
                translation: None, commentary: None,
                confidence: "certain".into(),
                tags: None, refs: None,
                created_at: String::new(), updated_at: String::new(),
            }).unwrap();
        }
        let result = dispatch(
            &state,
            "vc4d_export_tei",
            &serde_json::json!({ "segment_id": "seg1" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("<?xml"), "missing XML declaration: {text}");
        assert!(text.contains("<TEI"), "missing TEI element: {text}");
        assert!(text.contains("ΑΒΓ"), "missing transcription: {text}");
    }

    // ── vc4d_job_status ───────────────────────────────────────────────────

    #[tokio::test]
    async fn job_status_not_found_errors() {
        let state = test_state();
        let result = dispatch(
            &state,
            "vc4d_job_status",
            &serde_json::json!({ "job_id": "no-such-job" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("not found"), "got: {text}");
    }

    #[tokio::test]
    async fn job_status_found() {
        let state = test_state();
        insert_volume(&state);
        {
            let db = state.db.lock().unwrap();
            db::insert_model(&db, &db::ModelRow {
                id: "m1".into(),
                name: "test".into(),
                model_type: "InkDetection".into(),
                endpoint: "http://localhost:9000".into(),
                created_at: String::new(),
            }).unwrap();
            db::insert_job(&db, &db::JobRow {
                id: "job1".into(),
                job_type: "ink_detection".into(),
                model_id: "m1".into(),
                volume_id: "vol1".into(),
                segment_id: None,
                status: "pending".into(),
                progress: 0.0,
                result_path: None,
                error: None,
                created_at: String::new(),
                updated_at: String::new(),
            }).unwrap();
            // Transition to done state.
            db::update_job_status(&db, "job1", "done", 1.0, Some("/tmp/result.f32"), None).unwrap();
        }
        let result = dispatch(
            &state,
            "vc4d_job_status",
            &serde_json::json!({ "job_id": "job1" }),
        ).await;
        let text = match &result.content[0] {
            McpContent::Text { text } => text.clone(),
            _ => panic!("expected text"),
        };
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["status"], "done");
        assert_eq!(v["progress"], 1.0);
    }
}
