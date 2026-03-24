//! In-memory cache for pre-rendered PNG images.
//!
//! Keys encode render parameters so repeated requests skip re-rendering.
//! Eviction is LRU-by-insertion: when `max_entries` is reached the oldest
//! entry (first in HashMap iteration order via insertion-ordered LinkedHashMap
//! logic) is dropped. Since we use a plain HashMap here and want minimal
//! dependencies, eviction drops the smallest-key entry when the limit is hit —
//! simple and predictable for server-side thumbnail workloads.
//!
//! Thread-safe via `RwLock`: concurrent reads are allowed; writes are
//! serialized. `current_bytes` uses `AtomicU64` for lock-free stat reads.

use std::{
    collections::HashMap,
    sync::{Arc, RwLock, atomic::{AtomicU64, Ordering}},
    time::Instant,
};

struct CachedRender {
    data: Arc<Vec<u8>>,
    #[allow(dead_code)]
    created_at: Instant,
    size: u64,
}

/// Caches rendered PNG images keyed by a deterministic string derived from
/// render parameters.
pub struct RenderCache {
    cache: RwLock<HashMap<String, CachedRender>>,
    max_entries: usize,
    max_bytes: u64,
    current_bytes: AtomicU64,
}

impl RenderCache {
    pub fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            cache: RwLock::new(HashMap::new()),
            max_entries,
            max_bytes,
            current_bytes: AtomicU64::new(0),
        }
    }

    /// Returns a cached render for `key`, or `None` on a miss.
    pub fn get(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        let cache = self.cache.read().unwrap();
        cache.get(key).map(|e| Arc::clone(&e.data))
    }

    /// Store `data` under `key`.  Evicts entries when limits are exceeded.
    pub fn put(&self, key: String, data: Vec<u8>) {
        let size = data.len() as u64;
        let entry = CachedRender {
            data: Arc::new(data),
            created_at: Instant::now(),
            size,
        };

        let mut cache = self.cache.write().unwrap();

        // If the key already exists, replace it and adjust byte counter.
        if let Some(old) = cache.remove(&key) {
            self.current_bytes.fetch_sub(old.size, Ordering::Relaxed);
        }

        // Evict until both limits are satisfied.
        while cache.len() >= self.max_entries
            || self.current_bytes.load(Ordering::Relaxed) + size > self.max_bytes
        {
            if cache.is_empty() {
                break;
            }
            // Remove the lexicographically-smallest key (deterministic eviction).
            let evict_key = cache.keys().min().cloned().expect("non-empty");
            if let Some(evicted) = cache.remove(&evict_key) {
                self.current_bytes.fetch_sub(evicted.size, Ordering::Relaxed);
            }
        }

        self.current_bytes.fetch_add(size, Ordering::Relaxed);
        cache.insert(key, entry);
    }

    /// Remove all cache entries whose key contains `volume_id` as a component.
    pub fn invalidate_volume(&self, volume_id: &str) {
        let prefix = format!("vol:{volume_id}:");
        let mut cache = self.cache.write().unwrap();
        let to_remove: Vec<String> = cache
            .keys()
            .filter(|k| k.starts_with(&prefix))
            .cloned()
            .collect();
        for k in to_remove {
            if let Some(e) = cache.remove(&k) {
                self.current_bytes.fetch_sub(e.size, Ordering::Relaxed);
            }
        }
    }

    /// Remove all cache entries whose key contains `segment_id` as a component.
    pub fn invalidate_segment(&self, segment_id: &str) {
        let needle = format!(":seg:{segment_id}:");
        let mut cache = self.cache.write().unwrap();
        let to_remove: Vec<String> = cache
            .keys()
            .filter(|k| k.contains(&needle))
            .cloned()
            .collect();
        for k in to_remove {
            if let Some(e) = cache.remove(&k) {
                self.current_bytes.fetch_sub(e.size, Ordering::Relaxed);
            }
        }
    }

    /// Returns `(entry_count, total_bytes)`.
    pub fn stats(&self) -> (usize, u64) {
        let count = self.cache.read().unwrap().len();
        let bytes = self.current_bytes.load(Ordering::Relaxed);
        (count, bytes)
    }

    // ── Key builders ──────────────────────────────────────────────────────

    /// Cache key for a rendered slice.
    ///
    /// `wc` and `ww` are quantized to 2 decimal places so floating-point
    /// representations that differ only in rounding noise still hit the same
    /// cache entry.
    pub fn slice_key(volume_id: &str, z: u64, level: u8, wc: f32, ww: f32) -> String {
        format!(
            "vol:{volume_id}:slice:z{z}:l{level}:wc{:.2}:ww{:.2}",
            wc, ww
        )
    }

    /// Cache key for a volume thumbnail.
    pub fn thumbnail_key(volume_id: &str) -> String {
        format!("vol:{volume_id}:thumbnail")
    }

    /// Cache key for a surface render.
    pub fn surface_key(volume_id: &str, segment_id: &str, method: &str) -> String {
        format!("vol:{volume_id}:seg:{segment_id}:surface:{method}")
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cache(max_entries: usize, max_bytes: u64) -> RenderCache {
        RenderCache::new(max_entries, max_bytes)
    }

    // ── Basic put/get ─────────────────────────────────────────────────────

    #[test]
    fn cache_miss_returns_none() {
        let c = make_cache(10, 1_000_000);
        assert!(c.get("no-such-key").is_none());
    }

    #[test]
    fn put_then_get_returns_same_data() {
        let c = make_cache(10, 1_000_000);
        let data = vec![0x89u8, b'P', b'N', b'G', 1, 2, 3];
        c.put("k1".into(), data.clone());
        let got = c.get("k1").expect("should be cached");
        assert_eq!(got.as_ref(), &data);
    }

    #[test]
    fn put_same_key_replaces_old_value() {
        let c = make_cache(10, 1_000_000);
        c.put("k".into(), vec![1, 2, 3]);
        c.put("k".into(), vec![9, 8, 7, 6]);
        let got = c.get("k").unwrap();
        assert_eq!(got.as_ref(), &[9u8, 8, 7, 6]);
    }

    // ── Stats ─────────────────────────────────────────────────────────────

    #[test]
    fn stats_reflect_current_state() {
        let c = make_cache(10, 1_000_000);
        assert_eq!(c.stats(), (0, 0));
        c.put("a".into(), vec![1, 2, 3]);   // 3 bytes
        c.put("b".into(), vec![4, 5]);       // 2 bytes
        assert_eq!(c.stats(), (2, 5));
    }

    #[test]
    fn stats_after_replacement_correct() {
        let c = make_cache(10, 1_000_000);
        c.put("x".into(), vec![0u8; 10]);
        assert_eq!(c.stats(), (1, 10));
        // Replace with smaller value.
        c.put("x".into(), vec![0u8; 4]);
        assert_eq!(c.stats(), (1, 4));
    }

    // ── Eviction ─────────────────────────────────────────────────────────

    #[test]
    fn eviction_on_entry_limit() {
        let c = make_cache(2, 1_000_000);
        c.put("z".into(), vec![1]);
        c.put("a".into(), vec![2]);
        assert_eq!(c.stats().0, 2);
        // Third entry triggers eviction of lexicographically smallest key ("a").
        c.put("m".into(), vec![3]);
        assert_eq!(c.stats().0, 2);
        assert!(c.get("a").is_none(), "smallest key should be evicted");
    }

    #[test]
    fn eviction_on_byte_limit() {
        // max 5 bytes, insert 3-byte entry then 4-byte entry → first evicted.
        let c = make_cache(1000, 5);
        c.put("first".into(), vec![1, 2, 3]);   // 3 bytes
        c.put("second".into(), vec![4, 5, 6, 7]); // 4 bytes → exceeds 5
        assert_eq!(c.stats().0, 1);
        assert!(c.get("first").is_none());
        assert!(c.get("second").is_some());
    }

    // ── Key generation ────────────────────────────────────────────────────

    #[test]
    fn slice_key_is_deterministic() {
        let k1 = RenderCache::slice_key("vol1", 42, 2, 32767.5, 65535.0);
        let k2 = RenderCache::slice_key("vol1", 42, 2, 32767.5, 65535.0);
        assert_eq!(k1, k2);
    }

    #[test]
    fn slice_key_differs_on_params() {
        let k1 = RenderCache::slice_key("vol1", 10, 0, 128.0, 256.0);
        let k2 = RenderCache::slice_key("vol1", 11, 0, 128.0, 256.0);
        let k3 = RenderCache::slice_key("vol1", 10, 1, 128.0, 256.0);
        let k4 = RenderCache::slice_key("vol1", 10, 0, 64.0,  256.0);
        let k5 = RenderCache::slice_key("vol2", 10, 0, 128.0, 256.0);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
        assert_ne!(k1, k5);
    }

    #[test]
    fn thumbnail_key_is_deterministic() {
        assert_eq!(RenderCache::thumbnail_key("vol1"), RenderCache::thumbnail_key("vol1"));
    }

    #[test]
    fn thumbnail_key_differs_by_volume() {
        assert_ne!(RenderCache::thumbnail_key("vol1"), RenderCache::thumbnail_key("vol2"));
    }

    #[test]
    fn surface_key_is_deterministic() {
        let k1 = RenderCache::surface_key("v", "s", "mean");
        let k2 = RenderCache::surface_key("v", "s", "mean");
        assert_eq!(k1, k2);
    }

    #[test]
    fn surface_key_differs_on_method() {
        let k1 = RenderCache::surface_key("v", "s", "mean");
        let k2 = RenderCache::surface_key("v", "s", "max");
        assert_ne!(k1, k2);
    }

    // ── Volume invalidation ───────────────────────────────────────────────

    #[test]
    fn invalidate_volume_removes_matching_entries() {
        let c = make_cache(100, 1_000_000);
        let k_thumb = RenderCache::thumbnail_key("vol1");
        let k_slice = RenderCache::slice_key("vol1", 5, 0, 128.0, 256.0);
        let k_other = RenderCache::thumbnail_key("vol2");
        c.put(k_thumb.clone(), vec![1]);
        c.put(k_slice.clone(), vec![2]);
        c.put(k_other.clone(), vec![3]);

        c.invalidate_volume("vol1");

        assert!(c.get(&k_thumb).is_none(), "thumbnail should be invalidated");
        assert!(c.get(&k_slice).is_none(), "slice should be invalidated");
        assert!(c.get(&k_other).is_some(), "vol2 entry should survive");
    }

    #[test]
    fn invalidate_volume_updates_stats() {
        let c = make_cache(100, 1_000_000);
        c.put(RenderCache::thumbnail_key("vol1"), vec![1, 2, 3]);
        c.put(RenderCache::thumbnail_key("vol2"), vec![4, 5]);
        assert_eq!(c.stats(), (2, 5));
        c.invalidate_volume("vol1");
        assert_eq!(c.stats(), (1, 2));
    }

    // ── Segment invalidation ──────────────────────────────────────────────

    #[test]
    fn invalidate_segment_removes_matching_entries() {
        let c = make_cache(100, 1_000_000);
        let k_surf = RenderCache::surface_key("vol1", "seg1", "mean");
        let k_other_seg = RenderCache::surface_key("vol1", "seg2", "mean");
        let k_thumb = RenderCache::thumbnail_key("vol1");
        c.put(k_surf.clone(), vec![1]);
        c.put(k_other_seg.clone(), vec![2]);
        c.put(k_thumb.clone(), vec![3]);

        c.invalidate_segment("seg1");

        assert!(c.get(&k_surf).is_none(), "seg1 surface should be gone");
        assert!(c.get(&k_other_seg).is_some(), "seg2 surface should survive");
        assert!(c.get(&k_thumb).is_some(), "thumbnail should survive");
    }

    #[test]
    fn invalidate_nonexistent_segment_is_no_op() {
        let c = make_cache(10, 1_000_000);
        c.put("some-key".into(), vec![1, 2]);
        c.invalidate_segment("ghost");
        assert_eq!(c.stats(), (1, 2));
    }

    // ── Volume key prefix used by slice and thumbnail keys ─────────────────

    #[test]
    fn slice_key_starts_with_volume_prefix() {
        let k = RenderCache::slice_key("myvol", 0, 0, 0.0, 1.0);
        assert!(k.starts_with("vol:myvol:"), "key: {k}");
    }

    #[test]
    fn thumbnail_key_starts_with_volume_prefix() {
        let k = RenderCache::thumbnail_key("myvol");
        assert!(k.starts_with("vol:myvol:"), "key: {k}");
    }

    #[test]
    fn surface_key_contains_segment_needle() {
        let k = RenderCache::surface_key("v", "seg42", "mean");
        assert!(k.contains(":seg:seg42:"), "key: {k}");
    }
}
