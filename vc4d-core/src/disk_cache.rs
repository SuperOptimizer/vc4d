//! Persistent on-disk chunk cache.
//!
//! Stores raw (already-compressed) chunk bytes in a directory tree:
//!
//! ```text
//! {root}/
//!   {level}/
//!     {z}_{y}_{x}.chunk
//! ```
//!
//! Used as the second tier between RAM (`LruChunkCache`) and remote storage.

#![cfg(not(target_arch = "wasm32"))]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::chunk::ChunkKey;
use crate::error::Result;

pub struct DiskCache {
    root: PathBuf,
    max_bytes: u64,
    current_bytes: AtomicU64,
}

impl DiskCache {
    /// Open (or create) a disk cache rooted at `root`.
    ///
    /// Scans existing files on open to initialise `current_bytes`.
    pub fn new(root: PathBuf, max_bytes: u64) -> Result<Self> {
        std::fs::create_dir_all(&root)?;
        let current_bytes = scan_bytes(&root);
        Ok(Self {
            root,
            max_bytes,
            current_bytes: AtomicU64::new(current_bytes),
        })
    }

    /// Get raw chunk bytes from disk. Returns `None` if not present.
    pub fn get(&self, key: ChunkKey) -> Option<Vec<u8>> {
        let path = self.chunk_path(key);
        std::fs::read(path).ok()
    }

    /// Store raw chunk bytes on disk.
    pub fn put(&self, key: ChunkKey, data: &[u8]) -> Result<()> {
        let path = self.chunk_path(key);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // If already present, subtract old size before overwriting.
        if let Ok(meta) = std::fs::metadata(&path) {
            self.current_bytes.fetch_sub(meta.len(), Ordering::Relaxed);
        }
        std::fs::write(&path, data)?;
        self.current_bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Returns `true` if the chunk file exists on disk.
    pub fn contains(&self, key: ChunkKey) -> bool {
        self.chunk_path(key).exists()
    }

    /// Current disk usage in bytes (approximate — updated atomically on put/clear).
    pub fn bytes_used(&self) -> u64 {
        self.current_bytes.load(Ordering::Relaxed)
    }

    /// Evict oldest files (by mtime) until disk usage is below `max_bytes`.
    ///
    /// Returns the number of files evicted.
    pub fn evict_to_budget(&self) -> Result<usize> {
        if self.bytes_used() <= self.max_bytes {
            return Ok(0);
        }

        // Collect all chunk files with their mtime and size.
        let mut entries: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
        for entry in walkdir(&self.root) {
            let path = entry;
            if let Ok(meta) = std::fs::metadata(&path) {
                if meta.is_file() {
                    let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    entries.push((mtime, meta.len(), path));
                }
            }
        }

        // Sort oldest first.
        entries.sort_by_key(|(mtime, _, _)| *mtime);

        let mut evicted = 0;
        for (_, size, path) in entries {
            if self.bytes_used() <= self.max_bytes {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                self.current_bytes.fetch_sub(size, Ordering::Relaxed);
                evicted += 1;
            }
        }
        Ok(evicted)
    }

    /// Remove all cached files and reset byte counter.
    pub fn clear(&self) -> Result<()> {
        for entry in walkdir(&self.root) {
            let path = entry;
            if std::fs::metadata(&path).map(|m| m.is_file()).unwrap_or(false) {
                std::fs::remove_file(path)?;
            }
        }
        // Re-scan to get accurate count (should be 0).
        self.current_bytes.store(scan_bytes(&self.root), Ordering::Relaxed);
        Ok(())
    }

    /// Build the filesystem path for a chunk key.
    ///
    /// Layout: `{root}/{level}/{z}_{y}_{x}.chunk`
    fn chunk_path(&self, key: ChunkKey) -> PathBuf {
        self.root
            .join(key.level.to_string())
            .join(format!("{}_{}_{}.chunk", key.z, key.y, key.x))
    }
}

/// Walk a directory tree, yielding file paths (non-recursive readdir loop).
fn walkdir(root: &std::path::Path) -> Vec<PathBuf> {
    let mut result = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                result.push(path);
            }
        }
    }
    result
}

/// Sum the sizes of all files under `root`.
fn scan_bytes(root: &std::path::Path) -> u64 {
    walkdir(root)
        .into_iter()
        .filter_map(|p| std::fs::metadata(&p).ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn key(level: u8, z: u32, y: u32, x: u32) -> ChunkKey {
        ChunkKey { level, z, y, x }
    }

    #[test]
    fn put_then_get_returns_same_data() {
        let dir = tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        let data = b"hello chunk".to_vec();
        cache.put(key(0, 1, 2, 3), &data).unwrap();
        let got = cache.get(key(0, 1, 2, 3)).unwrap();
        assert_eq!(got, data);
    }

    #[test]
    fn contains_true_after_put_false_before() {
        let dir = tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        let k = key(0, 0, 0, 0);
        assert!(!cache.contains(k));
        cache.put(k, b"data").unwrap();
        assert!(cache.contains(k));
    }

    #[test]
    fn bytes_used_increases_after_put() {
        let dir = tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        assert_eq!(cache.bytes_used(), 0);
        cache.put(key(0, 0, 0, 0), &vec![0u8; 100]).unwrap();
        assert_eq!(cache.bytes_used(), 100);
        cache.put(key(0, 0, 0, 1), &vec![0u8; 200]).unwrap();
        assert_eq!(cache.bytes_used(), 300);
    }

    #[test]
    fn evict_to_budget_removes_oldest() {
        let dir = tempdir().unwrap();
        // Budget of 150 bytes; we'll write 3 × 100 bytes.
        let cache = DiskCache::new(dir.path().to_path_buf(), 150).unwrap();

        cache.put(key(0, 0, 0, 0), &vec![1u8; 100]).unwrap();
        // Small sleep to ensure distinct mtime ordering.
        std::thread::sleep(std::time::Duration::from_millis(10));
        cache.put(key(0, 0, 0, 1), &vec![2u8; 100]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        cache.put(key(0, 0, 0, 2), &vec![3u8; 100]).unwrap();

        assert_eq!(cache.bytes_used(), 300);
        let evicted = cache.evict_to_budget().unwrap();
        assert!(evicted >= 2, "expected ≥2 evictions, got {evicted}");
        assert!(cache.bytes_used() <= 150, "bytes={}", cache.bytes_used());
    }

    #[test]
    fn clear_empties_everything() {
        let dir = tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        cache.put(key(0, 0, 0, 0), b"aaa").unwrap();
        cache.put(key(1, 1, 1, 1), b"bbb").unwrap();
        cache.clear().unwrap();
        assert_eq!(cache.bytes_used(), 0);
        assert!(!cache.contains(key(0, 0, 0, 0)));
        assert!(!cache.contains(key(1, 1, 1, 1)));
    }

    #[test]
    fn file_path_matches_expected_layout() {
        let dir = tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        let k = key(2, 10, 20, 30);
        cache.put(k, b"x").unwrap();

        let expected = dir.path().join("2").join("10_20_30.chunk");
        assert!(expected.exists(), "expected file at {}", expected.display());
    }

    #[test]
    fn open_existing_dir_scans_bytes() {
        let dir = tempdir().unwrap();
        // Pre-populate before opening cache.
        let level_dir = dir.path().join("0");
        std::fs::create_dir_all(&level_dir).unwrap();
        std::fs::write(level_dir.join("0_0_0.chunk"), vec![0u8; 500]).unwrap();

        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        assert_eq!(cache.bytes_used(), 500);
    }

    #[test]
    fn get_missing_key_returns_none() {
        let dir = tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf(), 1024 * 1024).unwrap();
        assert!(cache.get(key(0, 99, 99, 99)).is_none());
    }
}
