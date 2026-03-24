//! Import/export: convert VolumePkg data and tifxyz segments into vc4d format.

use std::path::{Path, PathBuf};

use vc4d_core::surface_io::{self, tifxyz};

use crate::{db, error::Result, error::ServerError, state::AppState};

// ── Public types ──────────────────────────────────────────────────────────────

/// Summary of a completed import operation.
#[derive(Debug, Default)]
pub struct ImportReport {
    pub volumes_imported: usize,
    pub segments_imported: usize,
    pub errors: Vec<String>,
}

// ── VolumePkg import ──────────────────────────────────────────────────────────

/// Import a volume-cartographer VolumePkg directory into the vc4d database.
///
/// Reads `config.json` at the volpkg root to extract the name, then scans
/// `paths/` (legacy) and `segments/` for tifxyz segment directories, and
/// `volumes/` for zarr volume stores. Volumes are registered via upsert;
/// segments are imported with their meta.json name and uuid.
pub fn import_volpkg(state: &AppState, volpkg_path: &Path) -> Result<ImportReport> {
    let mut report = ImportReport::default();

    if !volpkg_path.is_dir() {
        return Err(ServerError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("volpkg directory not found: {}", volpkg_path.display()),
        )));
    }

    // Scan volumes/ — find zarr stores and register them.
    let volumes_dir = volpkg_path.join("volumes");
    if volumes_dir.is_dir() {
        for entry in std::fs::read_dir(&volumes_dir)
            .map_err(ServerError::Io)?
            .flatten()
        {
            if !entry.path().is_dir() {
                continue;
            }
            match import_volume_dir(state, &entry.path()) {
                Ok(()) => report.volumes_imported += 1,
                Err(e) => report.errors.push(format!(
                    "volume {}: {e}",
                    entry.path().display()
                )),
            }
        }
    }

    // Scan both paths/ (legacy) and segments/ for tifxyz segment directories.
    for seg_root in &["paths", "segments"] {
        let seg_dir = volpkg_path.join(seg_root);
        if !seg_dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&seg_dir)
            .map_err(ServerError::Io)?
            .flatten()
        {
            if !entry.path().is_dir() {
                continue;
            }
            match import_segment_dir(state, &entry.path()) {
                Ok(_) => report.segments_imported += 1,
                Err(e) => report.errors.push(format!(
                    "segment {}: {e}",
                    entry.path().display()
                )),
            }
        }
    }

    Ok(report)
}

/// Register one zarr volume directory in the DB (thin wrapper around volume open + upsert).
fn import_volume_dir(state: &AppState, path: &Path) -> Result<()> {
    use vc4d_core::volume::open_volume;
    let vol = open_volume(path)?;
    let row = db::VolumeRow {
        id: vol.info.id.clone(),
        name: vol.info.name.clone(),
        path: path.to_string_lossy().into_owned(),
        dtype: vol.info.dtype.clone(),
        shape: vol.info.shape,
        chunk_shape: vol.info.chunk_shape,
        num_levels: vol.info.num_levels,
        voxel_size: vol.info.voxel_size,
        created_at: String::new(),
    };
    let db = state.db.lock().unwrap();
    db::upsert_volume(&db, &row)?;
    Ok(())
}

/// Import one tifxyz segment directory into the DB, without tying it to a volume.
///
/// The segment must contain `meta.json` with an `id` field used as segment uuid.
/// If the segment is already registered (same id), this is a no-op.
fn import_segment_dir(state: &AppState, dir: &Path) -> Result<String> {
    // Read meta.json to extract uuid and name.
    let (seg_id, seg_name, rows, cols) = read_meta_json(dir)?;

    // Try to find which volume this segment belongs to (meta.json may contain volume_id).
    let volume_id = read_meta_json_str(dir, "volume").unwrap_or_default();

    {
        let db = state.db.lock().unwrap();
        // Skip if already imported.
        if db::get_segment(&db, &seg_id)?.is_some() {
            return Ok(seg_id);
        }
        // Volume must exist in DB for the FK constraint; if not, record without volume
        // (the volume may not be imported yet — caller can retry after volumes are in).
        if !volume_id.is_empty() {
            if db::get_volume(&db, &volume_id)?.is_none() {
                return Err(ServerError::VolumeNotFound(volume_id));
            }
        }
        if volume_id.is_empty() {
            // Can't register without a volume — skip but don't error; let caller handle.
            return Ok(seg_id);
        }
        let row = db::SegmentRow {
            id: seg_id.clone(),
            volume_id,
            name: seg_name,
            status: "canonical".into(), // imported from a volpkg = canonical
            author: None,
            grid_path: Some(dir.to_string_lossy().into_owned()),
            mask_path: None,
            rows: Some(rows as i64),
            cols: Some(cols as i64),
            forked_from: None,
            created_at: String::new(),
            updated_at: String::new(),
        };
        db::insert_segment(&db, &row)?;
    }

    Ok(seg_id)
}

// ── Tifxyz import ─────────────────────────────────────────────────────────────

/// Import a tifxyz segment directory into a specific volume.
///
/// Converts the tifxyz grid to the vc4d binary grid format and writes it to
/// `<data_dir>/segments/<new_id>.grid`. Returns the new segment id.
pub fn import_tifxyz_segment(
    state: &AppState,
    volume_id: &str,
    tifxyz_dir: &Path,
    author: &str,
) -> Result<String> {
    // Verify volume exists.
    {
        let db = state.db.lock().unwrap();
        if db::get_volume(&db, volume_id)?.is_none() {
            return Err(ServerError::VolumeNotFound(volume_id.to_string()));
        }
    }

    // Load from tifxyz.
    let surface = tifxyz::load(tifxyz_dir)?;
    let rows = surface.rows();
    let cols = surface.cols();
    let seg_id = surface.id.clone();
    let seg_name = surface.name.clone();

    // Serialise to binary grid.
    let binary = surface_io::to_binary(&surface);

    // Write to disk.
    let grid_path = state
        .data_dir
        .join("segments")
        .join(format!("{seg_id}.grid"));
    if let Some(parent) = grid_path.parent() {
        std::fs::create_dir_all(parent).map_err(ServerError::Io)?;
    }
    std::fs::write(&grid_path, &binary).map_err(ServerError::Io)?;

    // Register in DB (upsert-style: skip if id already present).
    {
        let db = state.db.lock().unwrap();
        if db::get_segment(&db, &seg_id)?.is_none() {
            let row = db::SegmentRow {
                id: seg_id.clone(),
                volume_id: volume_id.to_string(),
                name: seg_name,
                status: "canonical".into(),
                author: Some(author.to_string()),
                grid_path: Some(grid_path.to_string_lossy().into_owned()),
                mask_path: None,
                rows: Some(rows as i64),
                cols: Some(cols as i64),
                forked_from: None,
                created_at: String::new(),
                updated_at: String::new(),
            };
            db::insert_segment(&db, &row)?;
        } else {
            // Already present — update the grid path and dimensions.
            db::update_segment_grid(&db, &seg_id, &grid_path.to_string_lossy())?;
        }
    }

    Ok(seg_id)
}

// ── Export ────────────────────────────────────────────────────────────────────

/// Export a segment's grid as a tifxyz directory.
///
/// Writes to `<data_dir>/exports/<segment_id>/tifxyz/` and returns that path.
pub fn export_tifxyz(state: &AppState, segment_id: &str) -> Result<PathBuf> {
    let (grid_path, seg_name, rows, cols) = {
        let db = state.db.lock().unwrap();
        let s = db::get_segment(&db, segment_id)?
            .ok_or_else(|| ServerError::SegmentNotFound(segment_id.to_string()))?;
        let gp = s.grid_path.ok_or_else(|| {
            ServerError::SegmentNotFound(format!("{segment_id} (no grid)"))
        })?;
        (gp, s.name, s.rows.unwrap_or(0) as usize, s.cols.unwrap_or(0) as usize)
    };

    let binary = std::fs::read(&grid_path).map_err(ServerError::Io)?;
    let surface = surface_io::from_binary(&binary, segment_id.to_string(), seg_name)?;

    let out_dir = state
        .data_dir
        .join("exports")
        .join(segment_id)
        .join("tifxyz");
    tifxyz::save(&surface, &out_dir)?;
    let _ = (rows, cols); // dimensions come from the surface itself
    Ok(out_dir)
}

/// Export a segment's grid as an OBJ mesh file.
///
/// Writes to `<data_dir>/exports/<segment_id>/mesh.obj` and returns that path.
pub fn export_obj(state: &AppState, segment_id: &str) -> Result<PathBuf> {
    let (grid_path, seg_name) = {
        let db = state.db.lock().unwrap();
        let s = db::get_segment(&db, segment_id)?
            .ok_or_else(|| ServerError::SegmentNotFound(segment_id.to_string()))?;
        let gp = s.grid_path.ok_or_else(|| {
            ServerError::SegmentNotFound(format!("{segment_id} (no grid)"))
        })?;
        (gp, s.name)
    };

    let binary = std::fs::read(&grid_path).map_err(ServerError::Io)?;
    let surface = surface_io::from_binary(&binary, segment_id.to_string(), seg_name)?;

    let out_dir = state.data_dir.join("exports").join(segment_id);
    std::fs::create_dir_all(&out_dir).map_err(ServerError::Io)?;
    let obj_path = out_dir.join("mesh.obj");
    write_obj(&surface, &obj_path)?;
    Ok(obj_path)
}

/// Write a surface grid as a Wavefront OBJ file.
///
/// Only valid (non-None) vertices are emitted. Quad faces are triangulated.
fn write_obj(surface: &vc4d_core::surface::Surface, path: &Path) -> Result<()> {
    use std::fmt::Write as FmtWrite;
    use std::io::Write;

    let rows = surface.rows();
    let cols = surface.cols();

    // Build a flat index map: grid position → 1-based OBJ vertex index (0 = absent).
    let mut idx_map = vec![0u32; rows * cols];
    let mut vertex_lines = String::new();
    let mut next_idx = 1u32;

    for r in 0..rows {
        for c in 0..cols {
            if let Some(v) = surface.grid[[r, c]] {
                let _ = writeln!(vertex_lines, "v {} {} {}", v.x, v.y, v.z);
                idx_map[r * cols + c] = next_idx;
                next_idx += 1;
            }
        }
    }

    // Build faces: each quad (r,c)-(r,c+1)-(r+1,c+1)-(r+1,c) split into 2 triangles.
    let mut face_lines = String::new();
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let i00 = idx_map[r * cols + c];
            let i01 = idx_map[r * cols + c + 1];
            let i10 = idx_map[(r + 1) * cols + c];
            let i11 = idx_map[(r + 1) * cols + c + 1];
            // Only emit face if all four corners present.
            if i00 != 0 && i01 != 0 && i10 != 0 && i11 != 0 {
                let _ = writeln!(face_lines, "f {i00} {i01} {i11}");
                let _ = writeln!(face_lines, "f {i00} {i11} {i10}");
            }
        }
    }

    let mut f = std::fs::File::create(path).map_err(ServerError::Io)?;
    writeln!(f, "# vc4d export: {}", surface.name).map_err(ServerError::Io)?;
    f.write_all(vertex_lines.as_bytes()).map_err(ServerError::Io)?;
    f.write_all(face_lines.as_bytes()).map_err(ServerError::Io)?;
    Ok(())
}

// ── meta.json helpers ─────────────────────────────────────────────────────────

/// Read id, name, rows, cols from a tifxyz meta.json.
fn read_meta_json(dir: &Path) -> Result<(String, String, usize, usize)> {
    let data = std::fs::read_to_string(dir.join("meta.json")).map_err(|e| {
        ServerError::Io(std::io::Error::new(
            e.kind(),
            format!("failed to read meta.json in {}: {e}", dir.display()),
        ))
    })?;
    let v: serde_json::Value = serde_json::from_str(&data).map_err(ServerError::Json)?;
    let id = v["id"].as_str().unwrap_or("").to_string();
    let name = v["name"].as_str().unwrap_or("").to_string();
    let rows = v["rows"].as_u64().unwrap_or(0) as usize;
    let cols = v["cols"].as_u64().unwrap_or(0) as usize;
    if id.is_empty() {
        return Err(ServerError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("meta.json missing 'id' in {}", dir.display()),
        )));
    }
    Ok((id, name, rows, cols))
}

/// Optionally read a string field from meta.json (does not fail if absent).
fn read_meta_json_str(dir: &Path, key: &str) -> Option<String> {
    let data = std::fs::read_to_string(dir.join("meta.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&data).ok()?;
    v[key].as_str().map(|s| s.to_string())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    /// Create a minimal in-memory AppState with a temp data_dir.
    fn make_state(data_dir: &Path) -> std::sync::Arc<AppState> {
        let conn = db::open(std::path::Path::new(":memory:")).unwrap();
        AppState::new(conn, data_dir.to_path_buf())
    }

    /// Insert a volume directly into state's DB.
    fn insert_volume(state: &AppState, id: &str) {
        let db = state.db.lock().unwrap();
        db::upsert_volume(&db, &db::VolumeRow {
            id: id.to_string(),
            name: "test vol".into(),
            path: "/fake/path".into(),
            dtype: "uint16".into(),
            shape: [100, 200, 200],
            chunk_shape: [64, 64, 64],
            num_levels: 1,
            voxel_size: 7.91,
            created_at: String::new(),
        }).unwrap();
    }

    /// Write a minimal tifxyz meta.json.
    fn write_meta(dir: &Path, id: &str, name: &str, rows: usize, cols: usize) {
        let json = format!(
            r#"{{"id":"{id}","name":"{name}","rows":{rows},"cols":{cols}}}"#
        );
        fs::write(dir.join("meta.json"), json).unwrap();
    }

    /// Write a minimal tifxyz meta.json with volume_id.
    fn write_meta_with_volume(
        dir: &Path,
        id: &str,
        name: &str,
        rows: usize,
        cols: usize,
        volume_id: &str,
    ) {
        let json = format!(
            r#"{{"id":"{id}","name":"{name}","rows":{rows},"cols":{cols},"volume":"{volume_id}"}}"#
        );
        fs::write(dir.join("meta.json"), json).unwrap();
    }

    // ── read_meta_json ────────────────────────────────────────────────────────

    #[test]
    fn read_meta_json_parses_fields() {
        let tmp = TempDir::new().unwrap();
        write_meta(tmp.path(), "seg-abc", "My Segment", 64, 128);
        let (id, name, rows, cols) = read_meta_json(tmp.path()).unwrap();
        assert_eq!(id, "seg-abc");
        assert_eq!(name, "My Segment");
        assert_eq!(rows, 64);
        assert_eq!(cols, 128);
    }

    #[test]
    fn read_meta_json_missing_file_errors() {
        let tmp = TempDir::new().unwrap();
        assert!(read_meta_json(tmp.path()).is_err());
    }

    #[test]
    fn read_meta_json_missing_id_errors() {
        let tmp = TempDir::new().unwrap();
        fs::write(tmp.path().join("meta.json"), r#"{"name":"X","rows":1,"cols":1}"#).unwrap();
        assert!(read_meta_json(tmp.path()).is_err());
    }

    #[test]
    fn read_meta_json_str_optional_field() {
        let tmp = TempDir::new().unwrap();
        write_meta_with_volume(tmp.path(), "s1", "S", 1, 1, "vol-x");
        let v = read_meta_json_str(tmp.path(), "volume");
        assert_eq!(v, Some("vol-x".into()));
    }

    #[test]
    fn read_meta_json_str_missing_returns_none() {
        let tmp = TempDir::new().unwrap();
        write_meta(tmp.path(), "s1", "S", 1, 1);
        let v = read_meta_json_str(tmp.path(), "volume");
        assert_eq!(v, None);
    }

    // ── import_volpkg ─────────────────────────────────────────────────────────

    #[test]
    fn import_volpkg_nonexistent_errors() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let result = import_volpkg(&state, Path::new("/no/such/volpkg"));
        assert!(result.is_err());
    }

    #[test]
    fn import_volpkg_empty_dir_no_imports() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let report = import_volpkg(&state, tmp.path()).unwrap();
        assert_eq!(report.volumes_imported, 0);
        assert_eq!(report.segments_imported, 0);
    }

    #[test]
    fn import_volpkg_segment_with_known_volume() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());

        // Pre-register a volume.
        insert_volume(&state, "vol-1");

        // Build a minimal volpkg with a segments/ dir.
        let seg_dir = tmp.path().join("segments").join("seg-001");
        fs::create_dir_all(&seg_dir).unwrap();
        write_meta_with_volume(&seg_dir, "seg-001", "First Seg", 10, 20, "vol-1");

        let report = import_volpkg(&state, tmp.path()).unwrap();
        assert_eq!(report.segments_imported, 1);
        assert!(report.errors.is_empty(), "unexpected errors: {:?}", report.errors);

        // Verify in DB.
        let db = state.db.lock().unwrap();
        let s = db::get_segment(&db, "seg-001").unwrap();
        assert!(s.is_some());
        let s = s.unwrap();
        assert_eq!(s.name, "First Seg");
        assert_eq!(s.volume_id, "vol-1");
        assert_eq!(s.rows, Some(10));
        assert_eq!(s.cols, Some(20));
        assert_eq!(s.status, "canonical");
    }

    #[test]
    fn import_volpkg_segment_unknown_volume_recorded_as_error() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());

        // Segment references a volume that isn't in the DB.
        let seg_dir = tmp.path().join("paths").join("seg-999");
        fs::create_dir_all(&seg_dir).unwrap();
        write_meta_with_volume(&seg_dir, "seg-999", "X", 5, 5, "vol-missing");

        let report = import_volpkg(&state, tmp.path()).unwrap();
        // The segment import fails (volume not found) → recorded as error.
        assert_eq!(report.segments_imported, 0);
        assert!(!report.errors.is_empty());
    }

    #[test]
    fn import_volpkg_segment_idempotent() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_volume(&state, "vol-2");

        let seg_dir = tmp.path().join("segments").join("seg-dup");
        fs::create_dir_all(&seg_dir).unwrap();
        write_meta_with_volume(&seg_dir, "seg-dup", "Dup", 8, 8, "vol-2");

        // Import twice — second call should be no-op (no duplicate error).
        let r1 = import_volpkg(&state, tmp.path()).unwrap();
        let r2 = import_volpkg(&state, tmp.path()).unwrap();
        assert_eq!(r1.segments_imported, 1);
        // Second import: segment already exists → treated as no-op, counted.
        assert!(r2.errors.is_empty(), "second import errors: {:?}", r2.errors);
    }

    #[test]
    fn import_volpkg_paths_dir_scanned() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_volume(&state, "vol-3");

        // Use legacy paths/ dir instead of segments/.
        let seg_dir = tmp.path().join("paths").join("seg-legacy");
        fs::create_dir_all(&seg_dir).unwrap();
        write_meta_with_volume(&seg_dir, "seg-legacy", "Legacy", 4, 4, "vol-3");

        let report = import_volpkg(&state, tmp.path()).unwrap();
        assert_eq!(report.segments_imported, 1);
    }

    // ── write_obj ─────────────────────────────────────────────────────────────

    #[test]
    fn write_obj_empty_surface_produces_header_only() {
        use vc4d_core::surface::Surface;
        let tmp = TempDir::new().unwrap();
        let surface = Surface::new(0, 0, "s".into(), "test".into());
        let path = tmp.path().join("mesh.obj");
        write_obj(&surface, &path).unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert!(content.starts_with("# vc4d export:"));
    }

    #[test]
    fn write_obj_single_vertex() {
        use vc4d_core::surface::Surface;
        use vc4d_core::surface::Vec3;
        let tmp = TempDir::new().unwrap();
        let mut surface = Surface::new(1, 1, "s".into(), "test".into());
        surface.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
        let path = tmp.path().join("mesh.obj");
        write_obj(&surface, &path).unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert!(content.contains("v 1 2 3"), "vertex missing in:\n{content}");
        // 1x1 grid has no complete quad — no faces.
        assert!(!content.contains("f "), "no faces expected for 1x1 grid");
    }

    #[test]
    fn write_obj_full_2x2_grid_produces_two_faces() {
        use vc4d_core::surface::Surface;
        use vc4d_core::surface::Vec3;
        let tmp = TempDir::new().unwrap();
        let mut surface = Surface::new(2, 2, "s".into(), "test".into());
        surface.grid[[0, 0]] = Some(Vec3::new(0.0, 0.0, 0.0));
        surface.grid[[0, 1]] = Some(Vec3::new(1.0, 0.0, 0.0));
        surface.grid[[1, 0]] = Some(Vec3::new(0.0, 1.0, 0.0));
        surface.grid[[1, 1]] = Some(Vec3::new(1.0, 1.0, 0.0));
        let path = tmp.path().join("mesh.obj");
        write_obj(&surface, &path).unwrap();
        let content = fs::read_to_string(&path).unwrap();
        let face_count = content.lines().filter(|l| l.starts_with("f ")).count();
        assert_eq!(face_count, 2, "2x2 full grid → 2 triangles; got:\n{content}");
    }

    #[test]
    fn write_obj_partial_quad_no_face() {
        use vc4d_core::surface::Surface;
        use vc4d_core::surface::Vec3;
        let tmp = TempDir::new().unwrap();
        let mut surface = Surface::new(2, 2, "s".into(), "test".into());
        // Only 3 of 4 corners — quad is incomplete, no face emitted.
        surface.grid[[0, 0]] = Some(Vec3::new(0.0, 0.0, 0.0));
        surface.grid[[0, 1]] = Some(Vec3::new(1.0, 0.0, 0.0));
        surface.grid[[1, 0]] = Some(Vec3::new(0.0, 1.0, 0.0));
        // grid[[1,1]] is None
        let path = tmp.path().join("mesh.obj");
        write_obj(&surface, &path).unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert!(!content.contains("f "), "incomplete quad should not produce face");
    }

    // ── import_tifxyz_segment ─────────────────────────────────────────────────

    #[test]
    fn import_tifxyz_segment_volume_not_found() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let seg_dir = tmp.path().join("seg");
        fs::create_dir_all(&seg_dir).unwrap();
        let result = import_tifxyz_segment(&state, "nonexistent-vol", &seg_dir, "alice");
        assert!(matches!(result, Err(ServerError::VolumeNotFound(_))));
    }

    // ── export_tifxyz / export_obj ────────────────────────────────────────────

    #[test]
    fn export_tifxyz_segment_not_found() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let result = export_tifxyz(&state, "no-such-seg");
        assert!(matches!(result, Err(ServerError::SegmentNotFound(_))));
    }

    #[test]
    fn export_obj_segment_not_found() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        let result = export_obj(&state, "no-such-seg");
        assert!(matches!(result, Err(ServerError::SegmentNotFound(_))));
    }

    #[test]
    fn export_tifxyz_and_obj_round_trip() {
        use vc4d_core::surface::Surface;
        use vc4d_core::surface::Vec3;
        use vc4d_core::surface_io;

        let tmp = TempDir::new().unwrap();
        let state = make_state(tmp.path());
        insert_volume(&state, "vol-rt");

        // Build a small 2x3 surface and write its binary grid.
        let mut surface = Surface::new(2, 3, "seg-rt".into(), "RT Seg".into());
        for r in 0..2 {
            for c in 0..3 {
                surface.grid[[r, c]] = Some(Vec3::new(r as f32, c as f32, 0.5));
            }
        }
        let binary = surface_io::to_binary(&surface);

        let grid_dir = tmp.path().join("segments");
        fs::create_dir_all(&grid_dir).unwrap();
        let grid_path = grid_dir.join("seg-rt.grid");
        fs::write(&grid_path, &binary).unwrap();

        // Register the segment in DB.
        {
            let db = state.db.lock().unwrap();
            db::insert_segment(&db, &db::SegmentRow {
                id: "seg-rt".into(),
                volume_id: "vol-rt".into(),
                name: "RT Seg".into(),
                status: "canonical".into(),
                author: None,
                grid_path: Some(grid_path.to_string_lossy().into_owned()),
                mask_path: None,
                rows: Some(2),
                cols: Some(3),
                forked_from: None,
                created_at: String::new(),
                updated_at: String::new(),
            }).unwrap();
        }

        // Export tifxyz.
        let tifxyz_dir = export_tifxyz(&state, "seg-rt").unwrap();
        assert!(tifxyz_dir.join("x.tif").exists());
        assert!(tifxyz_dir.join("y.tif").exists());
        assert!(tifxyz_dir.join("z.tif").exists());
        assert!(tifxyz_dir.join("meta.json").exists());

        // Export OBJ.
        let obj_path = export_obj(&state, "seg-rt").unwrap();
        assert!(obj_path.exists());
        let obj = fs::read_to_string(&obj_path).unwrap();
        // 2x3 grid = 6 vertices, (2-1)*(3-1) = 2 full quads = 4 triangles.
        let vertex_count = obj.lines().filter(|l| l.starts_with("v ")).count();
        let face_count = obj.lines().filter(|l| l.starts_with("f ")).count();
        assert_eq!(vertex_count, 6);
        assert_eq!(face_count, 4);
    }
}
