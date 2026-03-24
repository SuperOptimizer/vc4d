//! SQLite database — canonical source of truth for segments, locks, edit history.
//!
//! Volumes are discovered from the filesystem on startup and registered here.
//! Surface grid files live on disk; this DB indexes paths and metadata.
//! All queries go through here — routes never scan directories.

use rusqlite::{Connection, OptionalExtension, params};

use crate::error::Result;

/// Initialize (or open) the database and run schema migrations.
pub fn open(path: &std::path::Path) -> Result<Connection> {
    let conn = Connection::open(path)?;
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")?;
    migrate(&conn)?;
    Ok(conn)
}

fn migrate(conn: &Connection) -> Result<()> {
    conn.execute_batch("
        CREATE TABLE IF NOT EXISTS volumes (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            path        TEXT NOT NULL,
            shape_z     INTEGER NOT NULL,
            shape_y     INTEGER NOT NULL,
            shape_x     INTEGER NOT NULL,
            chunk_z     INTEGER NOT NULL,
            chunk_y     INTEGER NOT NULL,
            chunk_x     INTEGER NOT NULL,
            num_levels  INTEGER NOT NULL,
            voxel_size  REAL NOT NULL,
            dtype       TEXT NOT NULL,
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS segments (
            id          TEXT PRIMARY KEY,
            volume_id   TEXT NOT NULL REFERENCES volumes(id) ON DELETE CASCADE,
            name        TEXT NOT NULL,
            status      TEXT NOT NULL DEFAULT 'draft',
            author      TEXT,
            grid_path   TEXT,
            mask_path   TEXT,
            rows        INTEGER,
            cols        INTEGER,
            forked_from TEXT REFERENCES segments(id),
            created_at  TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS segments_volume_idx ON segments(volume_id);

        CREATE TABLE IF NOT EXISTS edit_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id  TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
            author      TEXT NOT NULL,
            edit_data   BLOB NOT NULL,
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS edit_history_segment_idx ON edit_history(segment_id);

        CREATE TABLE IF NOT EXISTS locks (
            segment_id  TEXT PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
            owner       TEXT NOT NULL,
            acquired_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS models (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            model_type  TEXT NOT NULL,
            endpoint    TEXT NOT NULL,
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS jobs (
            id          TEXT PRIMARY KEY,
            job_type    TEXT NOT NULL,
            model_id    TEXT NOT NULL,
            volume_id   TEXT NOT NULL,
            segment_id  TEXT,
            status      TEXT NOT NULL DEFAULT 'pending',
            progress    REAL NOT NULL DEFAULT 0.0,
            result_path TEXT,
            error       TEXT,
            created_at  TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS text_annotations (
            id          TEXT PRIMARY KEY,
            segment_id  TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
            author      TEXT NOT NULL,
            row_start   INTEGER NOT NULL,
            col_start   INTEGER NOT NULL,
            row_end     INTEGER NOT NULL,
            col_end     INTEGER NOT NULL,
            transcription TEXT,
            translation TEXT,
            commentary  TEXT,
            confidence  TEXT NOT NULL DEFAULT 'possible',
            tags        TEXT,
            refs        TEXT,
            created_at  TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS text_annotations_segment_idx ON text_annotations(segment_id);

        CREATE TABLE IF NOT EXISTS users (
            id          TEXT PRIMARY KEY,
            username    TEXT NOT NULL UNIQUE,
            email       TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role        TEXT NOT NULL DEFAULT 'annotator',
            created_at  TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS users_username_idx ON users(username);

        CREATE TABLE IF NOT EXISTS glyph_annotations (
            id              TEXT PRIMARY KEY,
            annotation_id   TEXT NOT NULL REFERENCES text_annotations(id) ON DELETE CASCADE,
            author          TEXT NOT NULL,
            character       TEXT NOT NULL,
            alternatives    TEXT,
            confidence      TEXT NOT NULL DEFAULT 'possible',
            row             INTEGER NOT NULL,
            col             INTEGER NOT NULL,
            note            TEXT,
            created_at      TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS glyph_annotations_annotation_idx ON glyph_annotations(annotation_id);
    ")?;
    Ok(())
}

// ── Volumes ────────────────────────────────────────────────────────────────

/// Register or update a volume row (upsert by id).
pub fn upsert_volume(conn: &Connection, v: &VolumeRow) -> Result<()> {
    conn.execute(
        "INSERT INTO volumes (id, name, path, dtype,
             shape_z, shape_y, shape_x,
             chunk_z, chunk_y, chunk_x,
             num_levels, voxel_size)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)
         ON CONFLICT(id) DO UPDATE SET
             name=excluded.name, path=excluded.path, dtype=excluded.dtype,
             shape_z=excluded.shape_z, shape_y=excluded.shape_y, shape_x=excluded.shape_x,
             chunk_z=excluded.chunk_z, chunk_y=excluded.chunk_y, chunk_x=excluded.chunk_x,
             num_levels=excluded.num_levels, voxel_size=excluded.voxel_size",
        params![
            v.id, v.name, v.path, v.dtype,
            v.shape[0] as i64, v.shape[1] as i64, v.shape[2] as i64,
            v.chunk_shape[0] as i64, v.chunk_shape[1] as i64, v.chunk_shape[2] as i64,
            v.num_levels as i64, v.voxel_size,
        ],
    )?;
    Ok(())
}

pub fn list_volumes(conn: &Connection) -> Result<Vec<VolumeRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, name, path, dtype,
                shape_z, shape_y, shape_x,
                chunk_z, chunk_y, chunk_x,
                num_levels, voxel_size, created_at
         FROM volumes ORDER BY name"
    )?;
    let rows = stmt.query_map([], row_to_volume)?.collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

pub fn get_volume(conn: &Connection, id: &str) -> Result<Option<VolumeRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, name, path, dtype,
                shape_z, shape_y, shape_x,
                chunk_z, chunk_y, chunk_x,
                num_levels, voxel_size, created_at
         FROM volumes WHERE id=?1"
    )?;
    let mut rows = stmt.query_map([id], row_to_volume)?;
    Ok(rows.next().transpose()?)
}

fn row_to_volume(r: &rusqlite::Row<'_>) -> rusqlite::Result<VolumeRow> {
    Ok(VolumeRow {
        id: r.get(0)?,
        name: r.get(1)?,
        path: r.get(2)?,
        dtype: r.get(3)?,
        shape: [r.get::<_, i64>(4)? as u64, r.get::<_, i64>(5)? as u64, r.get::<_, i64>(6)? as u64],
        chunk_shape: [r.get::<_, i64>(7)? as u32, r.get::<_, i64>(8)? as u32, r.get::<_, i64>(9)? as u32],
        num_levels: r.get::<_, i64>(10)? as u8,
        voxel_size: r.get(11)?,
        created_at: r.get(12)?,
    })
}

// ── Segments ───────────────────────────────────────────────────────────────

const SEGMENT_COLS: &str =
    "id, volume_id, name, status, author, grid_path, mask_path,
     rows, cols, forked_from, created_at, updated_at";

pub fn insert_segment(conn: &Connection, s: &SegmentRow) -> Result<()> {
    conn.execute(
        "INSERT INTO segments (id, volume_id, name, status, author, grid_path, mask_path,
                               rows, cols, forked_from)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
        params![
            s.id, s.volume_id, s.name, s.status, s.author,
            s.grid_path, s.mask_path, s.rows, s.cols, s.forked_from,
        ],
    )?;
    Ok(())
}

pub fn list_segments(conn: &Connection, volume_id: &str) -> Result<Vec<SegmentRow>> {
    let sql = format!("SELECT {SEGMENT_COLS} FROM segments WHERE volume_id=?1 ORDER BY name");
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([volume_id], row_to_segment)?.collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

pub fn get_segment(conn: &Connection, id: &str) -> Result<Option<SegmentRow>> {
    let sql = format!("SELECT {SEGMENT_COLS} FROM segments WHERE id=?1");
    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query_map([id], row_to_segment)?;
    Ok(rows.next().transpose()?)
}

pub fn delete_segment(conn: &Connection, id: &str) -> Result<bool> {
    let n = conn.execute("DELETE FROM segments WHERE id=?1", [id])?;
    Ok(n > 0)
}

pub fn update_segment_grid(conn: &Connection, id: &str, grid_path: &str) -> Result<()> {
    conn.execute(
        "UPDATE segments SET grid_path=?1, updated_at=datetime('now') WHERE id=?2",
        params![grid_path, id],
    )?;
    Ok(())
}

/// Valid status transitions: draft → in_review → approved → canonical.
/// Returns false if `id` not found.
pub fn update_segment_status(conn: &Connection, id: &str, status: &str) -> Result<bool> {
    let n = conn.execute(
        "UPDATE segments SET status=?1, updated_at=datetime('now') WHERE id=?2",
        params![status, id],
    )?;
    Ok(n > 0)
}

fn row_to_segment(r: &rusqlite::Row<'_>) -> rusqlite::Result<SegmentRow> {
    Ok(SegmentRow {
        id: r.get(0)?,
        volume_id: r.get(1)?,
        name: r.get(2)?,
        status: r.get(3)?,
        author: r.get(4)?,
        grid_path: r.get(5)?,
        mask_path: r.get(6)?,
        rows: r.get(7)?,
        cols: r.get(8)?,
        forked_from: r.get(9)?,
        created_at: r.get(10)?,
        updated_at: r.get(11)?,
    })
}

// ── Edit history ───────────────────────────────────────────────────────────

/// Append a batch of serialized edits to the history log.
pub fn append_edit_history(conn: &Connection, segment_id: &str, author: &str, edit_data: &[u8]) -> Result<()> {
    conn.execute(
        "INSERT INTO edit_history (segment_id, author, edit_data) VALUES (?1,?2,?3)",
        params![segment_id, author, edit_data],
    )?;
    Ok(())
}

pub fn list_edit_history(conn: &Connection, segment_id: &str) -> Result<Vec<EditHistoryRow>> {
    list_edit_history_paged(conn, segment_id, 0, i64::MAX)
}

pub fn list_edit_history_paged(
    conn: &Connection,
    segment_id: &str,
    offset: i64,
    limit: i64,
) -> Result<Vec<EditHistoryRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, segment_id, author, edit_data, created_at
         FROM edit_history WHERE segment_id=?1 ORDER BY id LIMIT ?2 OFFSET ?3"
    )?;
    let rows = stmt.query_map(params![segment_id, limit, offset], |r| {
        Ok(EditHistoryRow {
            id: r.get(0)?,
            segment_id: r.get(1)?,
            author: r.get(2)?,
            edit_data: r.get(3)?,
            created_at: r.get(4)?,
        })
    })?.collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

// ── Locks ──────────────────────────────────────────────────────────────────

/// Acquire lock on `segment_id` for `owner`.
/// Returns true if acquired or already owned by this owner; false if locked by another.
pub fn acquire_lock(conn: &Connection, segment_id: &str, owner: &str) -> Result<bool> {
    let existing: Option<String> = conn
        .query_row("SELECT owner FROM locks WHERE segment_id=?1", [segment_id], |r| r.get(0))
        .optional()?;
    match existing {
        Some(o) if o == owner => Ok(true),
        Some(_) => Ok(false),
        None => {
            conn.execute(
                "INSERT INTO locks (segment_id, owner) VALUES (?1,?2)",
                params![segment_id, owner],
            )?;
            Ok(true)
        }
    }
}

pub fn release_lock(conn: &Connection, segment_id: &str, owner: &str) -> Result<bool> {
    let n = conn.execute(
        "DELETE FROM locks WHERE segment_id=?1 AND owner=?2",
        params![segment_id, owner],
    )?;
    Ok(n > 0)
}

pub fn get_lock(conn: &Connection, segment_id: &str) -> Result<Option<LockRow>> {
    conn.query_row(
        "SELECT segment_id, owner, acquired_at FROM locks WHERE segment_id=?1",
        [segment_id],
        |r| Ok(LockRow { segment_id: r.get(0)?, owner: r.get(1)?, acquired_at: r.get(2)? }),
    ).optional().map_err(Into::into)
}

// ── Row types ──────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct VolumeRow {
    pub id: String,
    pub name: String,
    pub path: String,
    pub dtype: String,
    pub shape: [u64; 3],
    pub chunk_shape: [u32; 3],
    pub num_levels: u8,
    pub voxel_size: f64,
    pub created_at: String,
}

#[derive(Clone, Debug)]
pub struct SegmentRow {
    pub id: String,
    pub volume_id: String,
    pub name: String,
    /// draft | in_review | approved | canonical
    pub status: String,
    pub author: Option<String>,
    pub grid_path: Option<String>,
    pub mask_path: Option<String>,
    pub rows: Option<i64>,
    pub cols: Option<i64>,
    pub forked_from: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Clone, Debug)]
pub struct EditHistoryRow {
    pub id: i64,
    pub segment_id: String,
    pub author: String,
    pub edit_data: Vec<u8>,
    pub created_at: String,
}

#[derive(Clone, Debug)]
pub struct LockRow {
    pub segment_id: String,
    pub owner: String,
    pub acquired_at: String,
}

#[derive(Clone, Debug)]
pub struct ModelRow {
    pub id: String,
    pub name: String,
    pub model_type: String,
    pub endpoint: String,
    pub created_at: String,
}

#[derive(Clone, Debug)]
pub struct JobRow {
    pub id: String,
    pub job_type: String,
    pub model_id: String,
    pub volume_id: String,
    pub segment_id: Option<String>,
    /// pending | running | done | failed
    pub status: String,
    pub progress: f64,
    pub result_path: Option<String>,
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

// ── Models ──────────────────────────────────────────────────────────────────

pub fn insert_model(conn: &Connection, m: &ModelRow) -> Result<()> {
    conn.execute(
        "INSERT INTO models (id, name, model_type, endpoint) VALUES (?1,?2,?3,?4)
         ON CONFLICT(id) DO UPDATE SET name=excluded.name, endpoint=excluded.endpoint",
        params![m.id, m.name, m.model_type, m.endpoint],
    )?;
    Ok(())
}

pub fn list_models(conn: &Connection) -> Result<Vec<ModelRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, name, model_type, endpoint, created_at FROM models ORDER BY name"
    )?;
    let rows = stmt.query_map([], |r| Ok(ModelRow {
        id: r.get(0)?,
        name: r.get(1)?,
        model_type: r.get(2)?,
        endpoint: r.get(3)?,
        created_at: r.get(4)?,
    }))?.collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

pub fn get_model(conn: &Connection, id: &str) -> Result<Option<ModelRow>> {
    conn.query_row(
        "SELECT id, name, model_type, endpoint, created_at FROM models WHERE id=?1",
        [id],
        |r| Ok(ModelRow {
            id: r.get(0)?,
            name: r.get(1)?,
            model_type: r.get(2)?,
            endpoint: r.get(3)?,
            created_at: r.get(4)?,
        }),
    ).optional().map_err(Into::into)
}

// ── Jobs ────────────────────────────────────────────────────────────────────

pub fn insert_job(conn: &Connection, j: &JobRow) -> Result<()> {
    conn.execute(
        "INSERT INTO jobs (id, job_type, model_id, volume_id, segment_id)
         VALUES (?1,?2,?3,?4,?5)",
        params![j.id, j.job_type, j.model_id, j.volume_id, j.segment_id],
    )?;
    Ok(())
}

pub fn get_job(conn: &Connection, id: &str) -> Result<Option<JobRow>> {
    conn.query_row(
        "SELECT id, job_type, model_id, volume_id, segment_id,
                status, progress, result_path, error, created_at, updated_at
         FROM jobs WHERE id=?1",
        [id],
        row_to_job,
    ).optional().map_err(Into::into)
}

pub fn update_job_status(
    conn: &Connection,
    id: &str,
    status: &str,
    progress: f64,
    result_path: Option<&str>,
    error: Option<&str>,
) -> Result<()> {
    conn.execute(
        "UPDATE jobs SET status=?1, progress=?2, result_path=?3, error=?4,
                         updated_at=datetime('now')
         WHERE id=?5",
        params![status, progress, result_path, error, id],
    )?;
    Ok(())
}

fn row_to_job(r: &rusqlite::Row<'_>) -> rusqlite::Result<JobRow> {
    Ok(JobRow {
        id: r.get(0)?,
        job_type: r.get(1)?,
        model_id: r.get(2)?,
        volume_id: r.get(3)?,
        segment_id: r.get(4)?,
        status: r.get(5)?,
        progress: r.get(6)?,
        result_path: r.get(7)?,
        error: r.get(8)?,
        created_at: r.get(9)?,
        updated_at: r.get(10)?,
    })
}

// ── Users ────────────────────────────────────────────────────────────────────

pub fn insert_user(conn: &Connection, u: &UserRow) -> Result<()> {
    conn.execute(
        "INSERT INTO users (id, username, email, password_hash, role)
         VALUES (?1,?2,?3,?4,?5)",
        params![u.id, u.username, u.email, u.password_hash, u.role],
    )?;
    Ok(())
}

pub fn get_user_by_username(conn: &Connection, username: &str) -> Result<Option<UserRow>> {
    conn.query_row(
        "SELECT id, username, email, password_hash, role, created_at, updated_at
         FROM users WHERE username=?1",
        [username],
        row_to_user,
    ).optional().map_err(Into::into)
}

pub fn get_user_by_id(conn: &Connection, id: &str) -> Result<Option<UserRow>> {
    conn.query_row(
        "SELECT id, username, email, password_hash, role, created_at, updated_at
         FROM users WHERE id=?1",
        [id],
        row_to_user,
    ).optional().map_err(Into::into)
}

fn row_to_user(r: &rusqlite::Row<'_>) -> rusqlite::Result<UserRow> {
    Ok(UserRow {
        id: r.get(0)?,
        username: r.get(1)?,
        email: r.get(2)?,
        password_hash: r.get(3)?,
        role: r.get(4)?,
        created_at: r.get(5)?,
        updated_at: r.get(6)?,
    })
}

// ── Annotation row types ────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct UserRow {
    pub id: String,
    pub username: String,
    pub email: String,
    pub password_hash: String,
    /// admin | annotator | viewer
    pub role: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Clone, Debug)]
pub struct TextAnnotationRow {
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
    /// possible | likely | certain
    pub confidence: String,
    /// JSON array string, e.g. `["greek","ink"]`
    pub tags: Option<String>,
    /// JSON array string of external refs
    pub refs: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Clone, Debug)]
pub struct GlyphAnnotationRow {
    pub id: String,
    pub annotation_id: String,
    pub author: String,
    pub character: String,
    /// JSON array of alternative characters
    pub alternatives: Option<String>,
    pub confidence: String,
    pub row: i64,
    pub col: i64,
    pub note: Option<String>,
    pub created_at: String,
}

// ── Text annotation CRUD ────────────────────────────────────────────────────

const TEXT_ANN_COLS: &str =
    "id, segment_id, author, row_start, col_start, row_end, col_end,
     transcription, translation, commentary, confidence, tags, refs,
     created_at, updated_at";

pub fn insert_text_annotation(conn: &Connection, a: &TextAnnotationRow) -> Result<()> {
    conn.execute(
        "INSERT INTO text_annotations
         (id, segment_id, author, row_start, col_start, row_end, col_end,
          transcription, translation, commentary, confidence, tags, refs)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
        params![
            a.id, a.segment_id, a.author,
            a.row_start, a.col_start, a.row_end, a.col_end,
            a.transcription, a.translation, a.commentary,
            a.confidence, a.tags, a.refs,
        ],
    )?;
    Ok(())
}

pub fn list_text_annotations(
    conn: &Connection,
    segment_id: &str,
    author_filter: Option<&str>,
    confidence_filter: Option<&str>,
) -> Result<Vec<TextAnnotationRow>> {
    let sql = format!(
        "SELECT {TEXT_ANN_COLS} FROM text_annotations WHERE segment_id=?1
         {}{}
         ORDER BY row_start, col_start",
        if author_filter.is_some() { "AND author=?2 " } else { "" },
        if confidence_filter.is_some() {
            if author_filter.is_some() { "AND confidence=?3 " } else { "AND confidence=?2 " }
        } else { "" },
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = match (author_filter, confidence_filter) {
        (Some(a), Some(c)) => stmt.query_map(params![segment_id, a, c], row_to_text_ann)?,
        (Some(a), None)    => stmt.query_map(params![segment_id, a], row_to_text_ann)?,
        (None, Some(c))    => stmt.query_map(params![segment_id, c], row_to_text_ann)?,
        (None, None)       => stmt.query_map(params![segment_id], row_to_text_ann)?,
    };
    rows.collect::<rusqlite::Result<_>>().map_err(Into::into)
}

pub fn get_text_annotation(conn: &Connection, id: &str) -> Result<Option<TextAnnotationRow>> {
    let sql = format!("SELECT {TEXT_ANN_COLS} FROM text_annotations WHERE id=?1");
    conn.query_row(&sql, [id], row_to_text_ann).optional().map_err(Into::into)
}

pub fn update_text_annotation(conn: &Connection, a: &TextAnnotationRow) -> Result<bool> {
    let n = conn.execute(
        "UPDATE text_annotations SET
             transcription=?1, translation=?2, commentary=?3,
             confidence=?4, tags=?5, refs=?6,
             row_start=?7, col_start=?8, row_end=?9, col_end=?10,
             updated_at=datetime('now')
         WHERE id=?11",
        params![
            a.transcription, a.translation, a.commentary,
            a.confidence, a.tags, a.refs,
            a.row_start, a.col_start, a.row_end, a.col_end,
            a.id,
        ],
    )?;
    Ok(n > 0)
}

pub fn delete_text_annotation(conn: &Connection, id: &str) -> Result<bool> {
    let n = conn.execute("DELETE FROM text_annotations WHERE id=?1", [id])?;
    Ok(n > 0)
}

fn row_to_text_ann(r: &rusqlite::Row<'_>) -> rusqlite::Result<TextAnnotationRow> {
    Ok(TextAnnotationRow {
        id: r.get(0)?,
        segment_id: r.get(1)?,
        author: r.get(2)?,
        row_start: r.get(3)?,
        col_start: r.get(4)?,
        row_end: r.get(5)?,
        col_end: r.get(6)?,
        transcription: r.get(7)?,
        translation: r.get(8)?,
        commentary: r.get(9)?,
        confidence: r.get(10)?,
        tags: r.get(11)?,
        refs: r.get(12)?,
        created_at: r.get(13)?,
        updated_at: r.get(14)?,
    })
}

// ── Glyph annotation CRUD ───────────────────────────────────────────────────

const GLYPH_COLS: &str =
    "id, annotation_id, author, character, alternatives, confidence, row, col, note, created_at";

pub fn insert_glyph_annotation(conn: &Connection, g: &GlyphAnnotationRow) -> Result<()> {
    conn.execute(
        "INSERT INTO glyph_annotations
         (id, annotation_id, author, character, alternatives, confidence, row, col, note)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
        params![
            g.id, g.annotation_id, g.author, g.character,
            g.alternatives, g.confidence, g.row, g.col, g.note,
        ],
    )?;
    Ok(())
}

pub fn list_glyph_annotations(
    conn: &Connection,
    annotation_id: &str,
) -> Result<Vec<GlyphAnnotationRow>> {
    let sql = format!(
        "SELECT {GLYPH_COLS} FROM glyph_annotations WHERE annotation_id=?1 ORDER BY row, col"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([annotation_id], row_to_glyph)?
        .collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

pub fn get_glyph_annotation(conn: &Connection, id: &str) -> Result<Option<GlyphAnnotationRow>> {
    let sql = format!("SELECT {GLYPH_COLS} FROM glyph_annotations WHERE id=?1");
    conn.query_row(&sql, [id], row_to_glyph).optional().map_err(Into::into)
}

pub fn delete_glyph_annotation(conn: &Connection, id: &str) -> Result<bool> {
    let n = conn.execute("DELETE FROM glyph_annotations WHERE id=?1", [id])?;
    Ok(n > 0)
}

fn row_to_glyph(r: &rusqlite::Row<'_>) -> rusqlite::Result<GlyphAnnotationRow> {
    Ok(GlyphAnnotationRow {
        id: r.get(0)?,
        annotation_id: r.get(1)?,
        author: r.get(2)?,
        character: r.get(3)?,
        alternatives: r.get(4)?,
        confidence: r.get(5)?,
        row: r.get(6)?,
        col: r.get(7)?,
        note: r.get(8)?,
        created_at: r.get(9)?,
    })
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn mem_db() -> Connection {
        open(std::path::Path::new(":memory:")).unwrap()
    }

    fn test_volume() -> VolumeRow {
        VolumeRow {
            id: "vol1".into(), name: "Test".into(), path: "/tmp".into(), dtype: "uint16".into(),
            shape: [100, 200, 200], chunk_shape: [64, 64, 64], num_levels: 1, voxel_size: 7.91,
            created_at: String::new(),
        }
    }

    #[test]
    fn upsert_and_list_volume() {
        let conn = mem_db();
        upsert_volume(&conn, &test_volume()).unwrap();
        let list = list_volumes(&conn).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "vol1");
        assert!(!list[0].created_at.is_empty());
    }

    #[test]
    fn segment_crud() {
        let conn = mem_db();
        upsert_volume(&conn, &test_volume()).unwrap();

        let seg = SegmentRow {
            id: "s1".into(), volume_id: "vol1".into(), name: "Seg".into(),
            status: "draft".into(), author: Some("alice".into()),
            grid_path: None, mask_path: None, rows: None, cols: None,
            forked_from: None, created_at: String::new(), updated_at: String::new(),
        };
        insert_segment(&conn, &seg).unwrap();

        let got = get_segment(&conn, "s1").unwrap().unwrap();
        assert_eq!(got.name, "Seg");
        assert_eq!(got.author, Some("alice".into()));
        assert!(!got.created_at.is_empty());

        update_segment_status(&conn, "s1", "in_review").unwrap();
        let got2 = get_segment(&conn, "s1").unwrap().unwrap();
        assert_eq!(got2.status, "in_review");

        assert!(delete_segment(&conn, "s1").unwrap());
        assert!(get_segment(&conn, "s1").unwrap().is_none());
    }

    #[test]
    fn lock_conflict() {
        let conn = mem_db();
        upsert_volume(&conn, &test_volume()).unwrap();
        let seg = SegmentRow {
            id: "s1".into(), volume_id: "vol1".into(), name: "S".into(),
            status: "draft".into(), author: None, grid_path: None, mask_path: None,
            rows: None, cols: None, forked_from: None,
            created_at: String::new(), updated_at: String::new(),
        };
        insert_segment(&conn, &seg).unwrap();

        assert!(acquire_lock(&conn, "s1", "alice").unwrap());
        assert!(!acquire_lock(&conn, "s1", "bob").unwrap());    // conflict
        assert!(acquire_lock(&conn, "s1", "alice").unwrap());   // idempotent
        assert!(release_lock(&conn, "s1", "alice").unwrap());
        assert!(acquire_lock(&conn, "s1", "bob").unwrap());     // now available
    }

    #[test]
    fn edit_history() {
        let conn = mem_db();
        upsert_volume(&conn, &test_volume()).unwrap();
        let seg = SegmentRow {
            id: "s1".into(), volume_id: "vol1".into(), name: "S".into(),
            status: "draft".into(), author: None, grid_path: None, mask_path: None,
            rows: None, cols: None, forked_from: None,
            created_at: String::new(), updated_at: String::new(),
        };
        insert_segment(&conn, &seg).unwrap();
        append_edit_history(&conn, "s1", "alice", b"edit1").unwrap();
        append_edit_history(&conn, "s1", "alice", b"edit2").unwrap();
        let history = list_edit_history(&conn, "s1").unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].edit_data, b"edit1");
    }
}
