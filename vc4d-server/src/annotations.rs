//! Scholarly annotation endpoints: text annotations and per-glyph annotations.
//!
//! Text annotations mark rectangular regions on a segment surface with
//! transcription, translation, commentary, confidence, and tags.
//! Glyph annotations are child records of a text annotation, giving per-character
//! detail with alternative readings.

use std::sync::Arc;

use axum::{
    Json,
    extract::{Path, Query, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};

use crate::{db, error::ServerError, state::AppState};

// ── JSON request/response types ───────────────────────────────────────────────

#[derive(Deserialize)]
pub struct CreateTextAnnotationBody {
    pub author: String,
    pub row_start: i64,
    pub col_start: i64,
    pub row_end: i64,
    pub col_end: i64,
    pub transcription: Option<String>,
    pub translation: Option<String>,
    pub commentary: Option<String>,
    #[serde(default = "default_confidence")]
    pub confidence: String,
    pub tags: Option<Vec<String>>,
    pub refs: Option<Vec<String>>,
}

#[derive(Deserialize)]
pub struct UpdateTextAnnotationBody {
    pub row_start: Option<i64>,
    pub col_start: Option<i64>,
    pub row_end: Option<i64>,
    pub col_end: Option<i64>,
    pub transcription: Option<String>,
    pub translation: Option<String>,
    pub commentary: Option<String>,
    pub confidence: Option<String>,
    pub tags: Option<Vec<String>>,
    pub refs: Option<Vec<String>>,
}

#[derive(Deserialize)]
pub struct CreateGlyphBody {
    pub author: String,
    pub character: String,
    pub alternatives: Option<Vec<String>>,
    #[serde(default = "default_confidence")]
    pub confidence: String,
    pub row: i64,
    pub col: i64,
    pub note: Option<String>,
}

fn default_confidence() -> String { "possible".into() }

#[derive(Deserialize)]
pub struct AnnotationFilter {
    pub author: Option<String>,
    pub confidence: Option<String>,
}

#[derive(Serialize)]
pub struct TextAnnotationJson {
    pub id: String,
    pub segment_id: String,
    pub author: String,
    pub row_start: i64,
    pub col_start: i64,
    pub row_end: i64,
    pub col_end: i64,
    pub transcription: Option<String>,
    pub translation: Option<String>,
    pub commentary: Option<String>,
    pub confidence: String,
    pub tags: Vec<String>,
    pub refs: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Serialize)]
pub struct GlyphAnnotationJson {
    pub id: String,
    pub annotation_id: String,
    pub author: String,
    pub character: String,
    pub alternatives: Vec<String>,
    pub confidence: String,
    pub row: i64,
    pub col: i64,
    pub note: Option<String>,
    pub created_at: String,
}

// ── Conversion helpers ────────────────────────────────────────────────────────

fn text_ann_to_json(r: db::TextAnnotationRow) -> TextAnnotationJson {
    TextAnnotationJson {
        id: r.id,
        segment_id: r.segment_id,
        author: r.author,
        row_start: r.row_start,
        col_start: r.col_start,
        row_end: r.row_end,
        col_end: r.col_end,
        transcription: r.transcription,
        translation: r.translation,
        commentary: r.commentary,
        confidence: r.confidence,
        tags: parse_json_str_array(r.tags.as_deref()),
        refs: parse_json_str_array(r.refs.as_deref()),
        created_at: r.created_at,
        updated_at: r.updated_at,
    }
}

fn glyph_to_json(g: db::GlyphAnnotationRow) -> GlyphAnnotationJson {
    GlyphAnnotationJson {
        id: g.id,
        annotation_id: g.annotation_id,
        author: g.author,
        character: g.character,
        alternatives: parse_json_str_array(g.alternatives.as_deref()),
        confidence: g.confidence,
        row: g.row,
        col: g.col,
        note: g.note,
        created_at: g.created_at,
    }
}

/// Deserialize a stored JSON array string (e.g. `["a","b"]`) to `Vec<String>`.
/// Returns empty vec on parse failure or if input is None.
fn parse_json_str_array(s: Option<&str>) -> Vec<String> {
    s.and_then(|v| serde_json::from_str::<Vec<String>>(v).ok())
        .unwrap_or_default()
}

/// Serialize a Vec<String> to a compact JSON array string for storage.
fn vec_to_json_array(v: &[String]) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "[]".into())
}

// ── Handlers ─────────────────────────────────────────────────────────────────

/// GET /api/v1/segments/{sid}/annotations?author=X&confidence=Y
pub async fn list_annotations(
    Path(sid): Path<String>,
    Query(filter): Query<AnnotationFilter>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<TextAnnotationJson>>, ServerError> {
    let db = state.db.lock().unwrap();
    if db::get_segment(&db, &sid)?.is_none() {
        return Err(ServerError::SegmentNotFound(sid));
    }
    let rows = db::list_text_annotations(
        &db,
        &sid,
        filter.author.as_deref(),
        filter.confidence.as_deref(),
    )?;
    Ok(Json(rows.into_iter().map(text_ann_to_json).collect()))
}

/// POST /api/v1/segments/{sid}/annotations
pub async fn create_annotation(
    Path(sid): Path<String>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreateTextAnnotationBody>,
) -> Result<(StatusCode, Json<TextAnnotationJson>), ServerError> {
    validate_confidence(&body.confidence)?;
    let id = uuid::Uuid::new_v4().to_string();
    {
        let db = state.db.lock().unwrap();
        if db::get_segment(&db, &sid)?.is_none() {
            return Err(ServerError::SegmentNotFound(sid));
        }
        db::insert_text_annotation(&db, &db::TextAnnotationRow {
            id: id.clone(),
            segment_id: sid,
            author: body.author,
            row_start: body.row_start,
            col_start: body.col_start,
            row_end: body.row_end,
            col_end: body.col_end,
            transcription: body.transcription,
            translation: body.translation,
            commentary: body.commentary,
            confidence: body.confidence,
            tags: body.tags.as_deref().map(vec_to_json_array),
            refs: body.refs.as_deref().map(vec_to_json_array),
            created_at: String::new(),
            updated_at: String::new(),
        })?;
    }
    let db = state.db.lock().unwrap();
    let row = db::get_text_annotation(&db, &id)?.unwrap();
    Ok((StatusCode::CREATED, Json(text_ann_to_json(row))))
}

/// GET /api/v1/annotations/{aid}
pub async fn get_annotation(
    Path(aid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<TextAnnotationJson>, ServerError> {
    let db = state.db.lock().unwrap();
    let row = db::get_text_annotation(&db, &aid)?
        .ok_or_else(|| ServerError::SegmentNotFound(format!("annotation {aid}")))?;
    Ok(Json(text_ann_to_json(row)))
}

/// PUT /api/v1/annotations/{aid}
pub async fn update_annotation(
    Path(aid): Path<String>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<UpdateTextAnnotationBody>,
) -> Result<Json<TextAnnotationJson>, ServerError> {
    if let Some(ref c) = body.confidence {
        validate_confidence(c)?;
    }
    let db = state.db.lock().unwrap();
    let existing = db::get_text_annotation(&db, &aid)?
        .ok_or_else(|| ServerError::SegmentNotFound(format!("annotation {aid}")))?;

    let updated = db::TextAnnotationRow {
        row_start:     body.row_start.unwrap_or(existing.row_start),
        col_start:     body.col_start.unwrap_or(existing.col_start),
        row_end:       body.row_end.unwrap_or(existing.row_end),
        col_end:       body.col_end.unwrap_or(existing.col_end),
        transcription: body.transcription.or(existing.transcription),
        translation:   body.translation.or(existing.translation),
        commentary:    body.commentary.or(existing.commentary),
        confidence:    body.confidence.unwrap_or(existing.confidence),
        tags: match body.tags {
            Some(ref v) => Some(vec_to_json_array(v)),
            None => existing.tags,
        },
        refs: match body.refs {
            Some(ref v) => Some(vec_to_json_array(v)),
            None => existing.refs,
        },
        ..existing
    };
    db::update_text_annotation(&db, &updated)?;
    let refreshed = db::get_text_annotation(&db, &aid)?.unwrap();
    Ok(Json(text_ann_to_json(refreshed)))
}

/// DELETE /api/v1/annotations/{aid}
pub async fn delete_annotation(
    Path(aid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<StatusCode, ServerError> {
    let db = state.db.lock().unwrap();
    if !db::delete_text_annotation(&db, &aid)? {
        return Err(ServerError::SegmentNotFound(format!("annotation {aid}")));
    }
    Ok(StatusCode::NO_CONTENT)
}

/// GET /api/v1/annotations/{aid}/glyphs
pub async fn list_glyphs(
    Path(aid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<GlyphAnnotationJson>>, ServerError> {
    let db = state.db.lock().unwrap();
    if db::get_text_annotation(&db, &aid)?.is_none() {
        return Err(ServerError::SegmentNotFound(format!("annotation {aid}")));
    }
    let rows = db::list_glyph_annotations(&db, &aid)?;
    Ok(Json(rows.into_iter().map(glyph_to_json).collect()))
}

/// POST /api/v1/annotations/{aid}/glyphs
pub async fn create_glyph(
    Path(aid): Path<String>,
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreateGlyphBody>,
) -> Result<(StatusCode, Json<GlyphAnnotationJson>), ServerError> {
    validate_confidence(&body.confidence)?;
    let id = uuid::Uuid::new_v4().to_string();
    {
        let db = state.db.lock().unwrap();
        if db::get_text_annotation(&db, &aid)?.is_none() {
            return Err(ServerError::SegmentNotFound(format!("annotation {aid}")));
        }
        db::insert_glyph_annotation(&db, &db::GlyphAnnotationRow {
            id: id.clone(),
            annotation_id: aid,
            author: body.author,
            character: body.character,
            alternatives: body.alternatives.as_deref().map(vec_to_json_array),
            confidence: body.confidence,
            row: body.row,
            col: body.col,
            note: body.note,
            created_at: String::new(),
        })?;
    }
    let db = state.db.lock().unwrap();
    let g = db::get_glyph_annotation(&db, &id)?.unwrap();
    Ok((StatusCode::CREATED, Json(glyph_to_json(g))))
}

// ── Export ────────────────────────────────────────────────────────────────────

/// GET /api/v1/segments/{sid}/annotations/export/tei
///
/// Returns a TEI XML document for all annotations on the segment.
pub async fn export_tei(
    Path(sid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, ServerError> {
    let (seg_name, annotations) = {
        let db = state.db.lock().unwrap();
        let seg = db::get_segment(&db, &sid)?
            .ok_or_else(|| ServerError::SegmentNotFound(sid.clone()))?;
        let anns = db::list_text_annotations(&db, &sid, None, None)?;
        (seg.name, anns)
    };

    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<TEI xmlns=\"http://www.tei-c.org/ns/1.0\">\n");
    xml.push_str("  <teiHeader>\n");
    xml.push_str("    <fileDesc><titleStmt><title>");
    xml_escape_into(&mut xml, &seg_name);
    xml.push_str("</title></titleStmt></fileDesc>\n");
    xml.push_str("  </teiHeader>\n");
    xml.push_str("  <text><body>\n");

    for ann in &annotations {
        // Fetch glyphs for each annotation.
        let glyphs = {
            let db = state.db.lock().unwrap();
            db::list_glyph_annotations(&db, &ann.id).unwrap_or_default()
        };

        xml.push_str("    <ab");
        xml.push_str(&format!(
            " xml:id=\"{}\" resp=\"{}\" cert=\"{}\"",
            ann.id, ann.author, tei_cert(&ann.confidence)
        ));
        xml.push_str(&format!(
            " corresp=\"rows:{}-{} cols:{}-{}\"",
            ann.row_start, ann.row_end, ann.col_start, ann.col_end
        ));
        xml.push_str(">\n");

        if let Some(ref t) = ann.transcription {
            xml.push_str("      <orig>");
            xml_escape_into(&mut xml, t);
            xml.push_str("</orig>\n");
        }
        if let Some(ref t) = ann.translation {
            xml.push_str("      <reg>");
            xml_escape_into(&mut xml, t);
            xml.push_str("</reg>\n");
        }
        if let Some(ref c) = ann.commentary {
            xml.push_str("      <note type=\"commentary\">");
            xml_escape_into(&mut xml, c);
            xml.push_str("</note>\n");
        }

        for g in &glyphs {
            xml.push_str(&format!(
                "      <c resp=\"{}\" cert=\"{}\" n=\"{},{}\">",
                g.author, tei_cert(&g.confidence), g.row, g.col
            ));
            xml_escape_into(&mut xml, &g.character);
            xml.push_str("</c>\n");
        }

        xml.push_str("    </ab>\n");
    }

    xml.push_str("  </body></text>\n");
    xml.push_str("</TEI>\n");

    Ok((
        [(header::CONTENT_TYPE, "application/xml; charset=utf-8")],
        xml,
    ).into_response())
}

/// GET /api/v1/segments/{sid}/annotations/export/json
pub async fn export_json(
    Path(sid): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, ServerError> {
    let (seg_name, annotations) = {
        let db = state.db.lock().unwrap();
        let seg = db::get_segment(&db, &sid)?
            .ok_or_else(|| ServerError::SegmentNotFound(sid.clone()))?;
        let anns = db::list_text_annotations(&db, &sid, None, None)?;
        (seg.name, anns)
    };

    let mut ann_json = Vec::new();
    for ann in annotations {
        let glyphs = {
            let db = state.db.lock().unwrap();
            db::list_glyph_annotations(&db, &ann.id).unwrap_or_default()
        };
        let glyphs_json: Vec<_> = glyphs.into_iter().map(glyph_to_json).collect();
        let mut obj = serde_json::to_value(text_ann_to_json(ann)).unwrap();
        obj["glyphs"] = serde_json::to_value(glyphs_json).unwrap();
        ann_json.push(obj);
    }

    Ok(Json(serde_json::json!({
        "segment_id": sid,
        "segment_name": seg_name,
        "annotations": ann_json,
    })))
}

// ── Helpers ───────────────────────────────────────────────────────────────────

const VALID_CONFIDENCES: &[&str] = &["possible", "likely", "certain"];

fn validate_confidence(c: &str) -> Result<(), ServerError> {
    if VALID_CONFIDENCES.contains(&c) {
        Ok(())
    } else {
        Err(ServerError::InvalidStatus(format!("invalid confidence: {c}")))
    }
}

/// Map confidence to TEI @cert attribute value.
fn tei_cert(confidence: &str) -> &str {
    match confidence {
        "certain" => "high",
        "likely"  => "medium",
        _         => "low",
    }
}

/// Append an XML-escaped version of `s` to `buf`.
fn xml_escape_into(buf: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&'  => buf.push_str("&amp;"),
            '<'  => buf.push_str("&lt;"),
            '>'  => buf.push_str("&gt;"),
            '"'  => buf.push_str("&quot;"),
            '\'' => buf.push_str("&apos;"),
            c    => buf.push(c),
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Unit tests for pure helpers ───────────────────────────────────────────

    #[test]
    fn parse_json_str_array_valid() {
        let v = parse_json_str_array(Some(r#"["a","b","c"]"#));
        assert_eq!(v, vec!["a", "b", "c"]);
    }

    #[test]
    fn parse_json_str_array_empty_string() {
        let v = parse_json_str_array(Some("[]"));
        assert!(v.is_empty());
    }

    #[test]
    fn parse_json_str_array_none() {
        let v = parse_json_str_array(None);
        assert!(v.is_empty());
    }

    #[test]
    fn parse_json_str_array_invalid_falls_back() {
        let v = parse_json_str_array(Some("not json"));
        assert!(v.is_empty());
    }

    #[test]
    fn vec_to_json_array_roundtrip() {
        let input = vec!["greek".to_string(), "ink".to_string()];
        let json = vec_to_json_array(&input);
        let back = parse_json_str_array(Some(&json));
        assert_eq!(back, input);
    }

    #[test]
    fn xml_escape_into_special_chars() {
        let mut buf = String::new();
        xml_escape_into(&mut buf, "a & b < c > d \" e '");
        assert_eq!(buf, "a &amp; b &lt; c &gt; d &quot; e &apos;");
    }

    #[test]
    fn xml_escape_into_plain() {
        let mut buf = String::new();
        xml_escape_into(&mut buf, "hello world");
        assert_eq!(buf, "hello world");
    }

    #[test]
    fn tei_cert_mapping() {
        assert_eq!(tei_cert("certain"), "high");
        assert_eq!(tei_cert("likely"), "medium");
        assert_eq!(tei_cert("possible"), "low");
        assert_eq!(tei_cert("unknown"), "low");
    }

    #[test]
    fn validate_confidence_valid() {
        assert!(validate_confidence("possible").is_ok());
        assert!(validate_confidence("likely").is_ok());
        assert!(validate_confidence("certain").is_ok());
    }

    #[test]
    fn validate_confidence_invalid() {
        assert!(validate_confidence("maybe").is_err());
        assert!(validate_confidence("").is_err());
    }

    // ── DB-level tests ────────────────────────────────────────────────────────

    fn setup() -> rusqlite::Connection {
        let conn = db::open(std::path::Path::new(":memory:")).unwrap();
        db::upsert_volume(&conn, &db::VolumeRow {
            id: "v1".into(), name: "V".into(), path: "/p".into(), dtype: "uint16".into(),
            shape: [100, 200, 200], chunk_shape: [64, 64, 64], num_levels: 1, voxel_size: 7.91,
            created_at: String::new(),
        }).unwrap();
        db::insert_segment(&conn, &db::SegmentRow {
            id: "s1".into(), volume_id: "v1".into(), name: "Seg".into(),
            status: "draft".into(), author: None,
            grid_path: None, mask_path: None, rows: None, cols: None,
            forked_from: None, created_at: String::new(), updated_at: String::new(),
        }).unwrap();
        conn
    }

    fn make_ann(id: &str) -> db::TextAnnotationRow {
        db::TextAnnotationRow {
            id: id.to_string(),
            segment_id: "s1".into(),
            author: "alice".into(),
            row_start: 10, col_start: 20, row_end: 30, col_end: 40,
            transcription: Some("ΑΒΓΔ".into()),
            translation: Some("ABCD".into()),
            commentary: None,
            confidence: "likely".into(),
            tags: Some(r#"["greek"]"#.into()),
            refs: None,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    #[test]
    fn text_annotation_insert_get_delete() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap();

        let got = db::get_text_annotation(&conn, "a1").unwrap().unwrap();
        assert_eq!(got.author, "alice");
        assert_eq!(got.row_start, 10);
        assert_eq!(got.transcription.as_deref(), Some("ΑΒΓΔ"));
        assert!(!got.created_at.is_empty());

        assert!(db::delete_text_annotation(&conn, "a1").unwrap());
        assert!(db::get_text_annotation(&conn, "a1").unwrap().is_none());
    }

    #[test]
    fn text_annotation_delete_nonexistent_returns_false() {
        let conn = setup();
        assert!(!db::delete_text_annotation(&conn, "no-such").unwrap());
    }

    #[test]
    fn text_annotation_update() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap();
        let mut row = db::get_text_annotation(&conn, "a1").unwrap().unwrap();
        row.transcription = Some("ΕΖΗΘ".into());
        row.confidence = "certain".into();
        assert!(db::update_text_annotation(&conn, &row).unwrap());
        let updated = db::get_text_annotation(&conn, "a1").unwrap().unwrap();
        assert_eq!(updated.transcription.as_deref(), Some("ΕΖΗΘ"));
        assert_eq!(updated.confidence, "certain");
    }

    #[test]
    fn text_annotation_list_no_filter() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap();
        let mut a2 = make_ann("a2");
        a2.author = "bob".into();
        db::insert_text_annotation(&conn, &a2).unwrap();
        let list = db::list_text_annotations(&conn, "s1", None, None).unwrap();
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn text_annotation_list_filter_by_author() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap();
        let mut a2 = make_ann("a2");
        a2.author = "bob".into();
        db::insert_text_annotation(&conn, &a2).unwrap();
        let list = db::list_text_annotations(&conn, "s1", Some("alice"), None).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].author, "alice");
    }

    #[test]
    fn text_annotation_list_filter_by_confidence() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap(); // likely
        let mut a2 = make_ann("a2");
        a2.confidence = "certain".into();
        db::insert_text_annotation(&conn, &a2).unwrap();
        let list = db::list_text_annotations(&conn, "s1", None, Some("certain")).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].confidence, "certain");
    }

    #[test]
    fn text_annotation_list_filter_both() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap(); // alice/likely
        let mut a2 = make_ann("a2");
        a2.author = "alice".into();
        a2.confidence = "certain".into();
        db::insert_text_annotation(&conn, &a2).unwrap();
        let list = db::list_text_annotations(&conn, "s1", Some("alice"), Some("certain")).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "a2");
    }

    #[test]
    fn glyph_annotation_crud() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap();

        let g = db::GlyphAnnotationRow {
            id: "g1".into(),
            annotation_id: "a1".into(),
            author: "alice".into(),
            character: "Α".into(),
            alternatives: Some(r#"["α","Α"]"#.into()),
            confidence: "certain".into(),
            row: 10, col: 20,
            note: Some("clear".into()),
            created_at: String::new(),
        };
        db::insert_glyph_annotation(&conn, &g).unwrap();

        let got = db::get_glyph_annotation(&conn, "g1").unwrap().unwrap();
        assert_eq!(got.character, "Α");
        assert_eq!(got.confidence, "certain");

        let list = db::list_glyph_annotations(&conn, "a1").unwrap();
        assert_eq!(list.len(), 1);

        assert!(db::delete_glyph_annotation(&conn, "g1").unwrap());
        assert!(db::list_glyph_annotations(&conn, "a1").unwrap().is_empty());
    }

    #[test]
    fn glyph_cascade_deletes_with_annotation() {
        let conn = setup();
        db::insert_text_annotation(&conn, &make_ann("a1")).unwrap();
        db::insert_glyph_annotation(&conn, &db::GlyphAnnotationRow {
            id: "g1".into(), annotation_id: "a1".into(), author: "alice".into(),
            character: "Β".into(), alternatives: None, confidence: "possible".into(),
            row: 1, col: 1, note: None, created_at: String::new(),
        }).unwrap();
        // Deleting the annotation should cascade-delete glyph.
        db::delete_text_annotation(&conn, "a1").unwrap();
        assert!(db::list_glyph_annotations(&conn, "a1").unwrap().is_empty());
    }
}
