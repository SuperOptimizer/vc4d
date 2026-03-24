//! Volume discovery: scan a directory tree for zarr stores and register them.

use std::path::Path;

use vc4d_core::volume::open_volume;

use crate::{db, error::Result, state::AppState};

/// Walk `data_dir` recursively looking for zarr stores (directories containing
/// `.zarray` or `.zattrs`). For each found, open the volume metadata and
/// upsert into the DB.
pub fn discover_volumes(state: &AppState) -> Result<()> {
    let paths = find_zarr_roots(&state.data_dir);
    log::info!("discovered {} zarr store(s) under {}", paths.len(), state.data_dir.display());

    let db = state.db.lock().unwrap();
    for path in paths {
        match open_volume(&path) {
            Ok(vol) => {
                let row = db::VolumeRow {
                    id: vol.info.id.clone(),
                    name: vol.info.name.clone(),
                    path: path.to_string_lossy().into_owned(),
                    dtype: vol.info.dtype.clone(),
                    shape: vol.info.shape,
                    chunk_shape: vol.info.chunk_shape,
                    num_levels: vol.info.num_levels,
                    voxel_size: vol.info.voxel_size,
                    created_at: String::new(), // DB fills via DEFAULT
                };
                if let Err(e) = db::upsert_volume(&db, &row) {
                    log::warn!("failed to register volume at {}: {e}", path.display());
                } else {
                    log::info!("registered volume '{}' (id={})", vol.info.name, vol.info.id);
                }
            }
            Err(e) => {
                log::warn!("skipping {}: {e}", path.display());
            }
        }
    }
    Ok(())
}

/// Return candidate zarr root directories.
///
/// A directory is a zarr root if it directly contains `.zarray`, `.zattrs`,
/// or `zarr.json`.
fn find_zarr_roots(base: &Path) -> Vec<std::path::PathBuf> {
    let mut roots = Vec::new();
    if !base.is_dir() {
        return roots;
    }
    walk(base, &mut roots);
    roots
}

fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };

    let mut is_zarr = false;
    let mut subdirs = Vec::new();

    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if matches!(name.as_ref(), ".zarray" | ".zattrs" | "zarr.json") {
            is_zarr = true;
        } else if entry.path().is_dir() {
            subdirs.push(entry.path());
        }
    }

    if is_zarr {
        out.push(dir.to_path_buf());
        // Don't descend into zarr internals.
    } else {
        for sub in subdirs {
            walk(&sub, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn create_file(dir: &Path, name: &str) {
        fs::write(dir.join(name), b"").unwrap();
    }

    fn make_subdir(dir: &Path, name: &str) -> std::path::PathBuf {
        let sub = dir.join(name);
        fs::create_dir_all(&sub).unwrap();
        sub
    }

    #[test]
    fn empty_dir_no_roots() {
        let tmp = TempDir::new().unwrap();
        let roots = find_zarr_roots(tmp.path());
        assert!(roots.is_empty());
    }

    #[test]
    fn nonexistent_dir_no_roots() {
        let roots = find_zarr_roots(Path::new("/nonexistent/path/that/does/not/exist"));
        assert!(roots.is_empty());
    }

    #[test]
    fn dotfile_zarray_is_zarr_root() {
        let tmp = TempDir::new().unwrap();
        create_file(tmp.path(), ".zarray");
        let roots = find_zarr_roots(tmp.path());
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0], tmp.path());
    }

    #[test]
    fn dotfile_zattrs_is_zarr_root() {
        let tmp = TempDir::new().unwrap();
        create_file(tmp.path(), ".zattrs");
        let roots = find_zarr_roots(tmp.path());
        assert_eq!(roots.len(), 1);
    }

    #[test]
    fn zarr_json_is_zarr_root() {
        let tmp = TempDir::new().unwrap();
        create_file(tmp.path(), "zarr.json");
        let roots = find_zarr_roots(tmp.path());
        assert_eq!(roots.len(), 1);
    }

    #[test]
    fn nested_zarr_root_discovered() {
        let tmp = TempDir::new().unwrap();
        let sub = make_subdir(tmp.path(), "vol1");
        create_file(&sub, ".zattrs");
        let roots = find_zarr_roots(tmp.path());
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0], sub);
    }

    #[test]
    fn multiple_sibling_zarr_roots_discovered() {
        let tmp = TempDir::new().unwrap();
        let vol1 = make_subdir(tmp.path(), "vol1");
        let vol2 = make_subdir(tmp.path(), "vol2");
        create_file(&vol1, ".zarray");
        create_file(&vol2, "zarr.json");
        let mut roots = find_zarr_roots(tmp.path());
        roots.sort();
        assert_eq!(roots.len(), 2);
    }

    #[test]
    fn zarr_internals_not_double_counted() {
        // A zarr root that contains subdirs should not descend into them.
        let tmp = TempDir::new().unwrap();
        let zarr = make_subdir(tmp.path(), "vol");
        create_file(&zarr, ".zarray");
        // Create a subdir inside the zarr store (chunk directory).
        let chunk_dir = make_subdir(&zarr, "0");
        create_file(&chunk_dir, ".zarray"); // Inner .zarray should be ignored.
        let roots = find_zarr_roots(tmp.path());
        // Should find only the top-level zarr root, not the inner one.
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0], zarr);
    }

    #[test]
    fn deeply_nested_zarr_root() {
        let tmp = TempDir::new().unwrap();
        let a = make_subdir(tmp.path(), "a");
        let b = make_subdir(&a, "b");
        let c = make_subdir(&b, "c");
        create_file(&c, "zarr.json");
        let roots = find_zarr_roots(tmp.path());
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0], c);
    }
}
