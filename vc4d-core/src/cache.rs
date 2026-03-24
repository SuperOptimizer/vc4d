use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::chunk::{ChunkData, ChunkKey, ChunkStore};

/// Statistics for a `LruChunkCache`.
pub struct CacheStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub evictions: AtomicU64,
    pub bytes_used: AtomicUsize,
    pub bytes_budget: usize,
}

impl CacheStats {
    fn new(bytes_budget: usize) -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_used: AtomicUsize::new(0),
            bytes_budget,
        }
    }
}

struct CacheEntry {
    data: Arc<ChunkData>,
    /// Generation at insertion time; stale entries can be skipped during prefetch.
    curr_generation: u64,
}

struct Inner {
    map: HashMap<ChunkKey, CacheEntry>,
    /// LRU order: front = most recently used, back = oldest.
    order: VecDeque<ChunkKey>,
}

/// Thread-safe LRU chunk cache with byte-budget eviction and progressive
/// resolution fallback.
///
/// Uses a single `RwLock<Inner>` so map and order stay consistent without
/// deadlocks from separate locks.
pub struct LruChunkCache<S: ChunkStore> {
    store: S,
    inner: RwLock<Inner>,
    bytes_used: AtomicUsize,
    budget: usize,
    stats: CacheStats,
    /// Incremented on viewport change to cancel stale prefetch work.
    curr_generation: AtomicU64,
}

impl<S: ChunkStore> LruChunkCache<S> {
    pub fn new(store: S, budget_bytes: usize) -> Self {
        Self {
            store,
            inner: RwLock::new(Inner {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
            bytes_used: AtomicUsize::new(0),
            budget: budget_bytes,
            stats: CacheStats::new(budget_bytes),
            curr_generation: AtomicU64::new(0),
        }
    }

    /// Get a chunk, checking the cache first and falling back to the store.
    #[inline(always)]
    pub fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>> {
        // Fast path: read lock only.
        {
            let inner = self.inner.read().ok()?;
            if let Some(entry) = inner.map.get(&key) {
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
                let data = Arc::clone(&entry.data);
                drop(inner);
                // Promote to front under write lock.
                self.promote(key);
                return Some(data);
            }
        }

        // Cache miss — fetch from store.
        self.stats.misses.fetch_add(1, Ordering::Relaxed);
        let data = self.store.get(key)?;
        self.insert(key, Arc::clone(&data));
        Some(data)
    }

    /// Return the best available data for a spatial position.
    ///
    /// Tries the exact requested level first, then falls back to coarser levels
    /// up to `max_level`. Returns `(data, actual_level)`.
    ///
    /// Note: the caller is responsible for interpreting coarser-level chunk
    /// coordinates relative to the finer level (2^Δlevel scaling).
    pub fn get_best_available(
        &self,
        key: ChunkKey,
        max_level: u8,
    ) -> Option<(Arc<ChunkData>, u8)> {
        if let Some(data) = self.get(key) {
            return Some((data, key.level));
        }
        for level in (key.level + 1)..=max_level {
            let coarse_key = ChunkKey { level, ..key };
            if let Some(data) = self.get(coarse_key) {
                return Some((data, level));
            }
        }
        None
    }

    /// Queue background prefetch for chunks in a ring around `center`.
    ///
    /// Increments the curr_generation first so any prior prefetch work can detect
    /// it's stale and exit early. On WASM this is a no-op (no threads).
    pub fn prefetch_ring(&self, center: ChunkKey, radius: u32) {
        let curr_gen = self.curr_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = (center, radius, curr_gen); // suppress unused warnings on WASM

        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;

            let keys = ring_keys(center, radius);
            // Filter to keys not already cached before spawning.
            let needed: Vec<ChunkKey> = {
                let inner = match self.inner.read() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                keys.into_iter()
                    .filter(|k| !inner.map.contains_key(k))
                    .collect()
            };

            // Safety: we need 'static for rayon spawn. We use a raw pointer
            // cast here only because LruChunkCache is Send+Sync and the
            // pointer stays valid for the scope of this function due to the
            // join below. We use scope to avoid the 'static requirement.
            rayon::scope(|s| {
                for key in needed {
                    s.spawn(move |_| {
                        // Check if curr_generation has advanced (viewport moved).
                        if self.curr_generation.load(Ordering::Acquire) != curr_gen {
                            return;
                        }
                        if let Some(data) = self.store.get(key) {
                            if self.curr_generation.load(Ordering::Acquire) == curr_gen {
                                self.insert(key, data);
                            }
                        }
                    });
                }
            });
        }
    }

    /// Signal that the viewport has moved, cancelling in-flight prefetch.
    pub fn invalidate_prefetch(&self) {
        self.curr_generation.fetch_add(1, Ordering::AcqRel);
    }

    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    // --- internals ---

    fn insert(&self, key: ChunkKey, data: Arc<ChunkData>) {
        let chunk_bytes = data.bytes.len();
        let curr_gen = self.curr_generation.load(Ordering::Relaxed);

        let mut inner = match self.inner.write() {
            Ok(g) => g,
            Err(_) => return,
        };

        // If already present (race between two threads), just promote.
        if inner.map.contains_key(&key) {
            promote_in_order(&mut inner.order, key);
            return;
        }

        inner.map.insert(key, CacheEntry { data, curr_generation: curr_gen });
        inner.order.push_front(key);
        let new_used = self.bytes_used.fetch_add(chunk_bytes, Ordering::Relaxed) + chunk_bytes;
        self.stats.bytes_used.store(new_used, Ordering::Relaxed);

        // Evict from back until under budget.
        while self.bytes_used.load(Ordering::Relaxed) > self.budget {
            let Some(oldest) = inner.order.pop_back() else { break };
            if let Some(evicted) = inner.map.remove(&oldest) {
                let evicted_bytes = evicted.data.bytes.len();
                self.bytes_used.fetch_sub(evicted_bytes, Ordering::Relaxed);
                self.stats
                    .bytes_used
                    .fetch_sub(evicted_bytes, Ordering::Relaxed);
                self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn promote(&self, key: ChunkKey) {
        if let Ok(mut inner) = self.inner.write() {
            promote_in_order(&mut inner.order, key);
        }
    }
}

fn promote_in_order(order: &mut VecDeque<ChunkKey>, key: ChunkKey) {
    if order.front() == Some(&key) {
        return; // already at front
    }
    if let Some(pos) = order.iter().position(|k| *k == key) {
        order.remove(pos);
        order.push_front(key);
    }
}

/// Generate ChunkKeys in a cubic ring of `radius` around `center`.
fn ring_keys(center: ChunkKey, radius: u32) -> Vec<ChunkKey> {
    let r = radius as i64;
    let mut keys = Vec::new();
    for dz in -r..=r {
        for dy in -r..=r {
            for dx in -r..=r {
                // Skip the exact center (it was already requested).
                if dz == 0 && dy == 0 && dx == 0 {
                    continue;
                }
                let z = center.z as i64 + dz;
                let y = center.y as i64 + dy;
                let x = center.x as i64 + dx;
                if z >= 0 && y >= 0 && x >= 0 {
                    keys.push(ChunkKey {
                        level: center.level,
                        z: z as u32,
                        y: y as u32,
                        x: x as u32,
                    });
                }
            }
        }
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::MemoryChunkStore;

    fn make_chunk(size: usize) -> Arc<ChunkData> {
        Arc::new(ChunkData {
            bytes: vec![0u8; size],
            shape: [4, 4, 4],
            element_size: 1,
        })
    }

    fn key(level: u8, z: u32, y: u32, x: u32) -> ChunkKey {
        ChunkKey { level, z, y, x }
    }

    /// A MemoryChunkStore pre-loaded with chunks for testing.
    fn loaded_store(entries: Vec<(ChunkKey, Arc<ChunkData>)>) -> MemoryChunkStore {
        use std::collections::HashMap;
        let map: HashMap<ChunkKey, Arc<ChunkData>> = entries.into_iter().collect();
        MemoryChunkStore::from_map(map)
    }

    #[test]
    fn get_returns_cached_chunk() {
        let store = MemoryChunkStore::new();
        let cache: LruChunkCache<MemoryChunkStore> =
            LruChunkCache::new(store, 1024 * 1024);

        let k = key(0, 0, 0, 0);
        let chunk = make_chunk(64);
        cache.insert(k, Arc::clone(&chunk));

        let result = cache.get(k).unwrap();
        assert_eq!(result.bytes.len(), 64);
        assert_eq!(cache.stats().hits.load(Ordering::Relaxed), 1);
        assert_eq!(cache.stats().misses.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn miss_fetches_from_store() {
        let k = key(0, 1, 0, 0);
        let chunk = make_chunk(32);
        let store = loaded_store(vec![(k, Arc::clone(&chunk))]);
        let cache = LruChunkCache::new(store, 1024 * 1024);

        let result = cache.get(k).unwrap();
        assert_eq!(result.bytes.len(), 32);
        assert_eq!(cache.stats().misses.load(Ordering::Relaxed), 1);
        // Second access is a cache hit.
        cache.get(k);
        assert_eq!(cache.stats().hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn evicts_oldest_when_over_budget() {
        let store = MemoryChunkStore::new();
        // Budget: 2 chunks of 64 bytes each.
        let cache = LruChunkCache::new(store, 128);

        let k0 = key(0, 0, 0, 0);
        let k1 = key(0, 0, 0, 1);
        let k2 = key(0, 0, 0, 2);

        cache.insert(k0, make_chunk(64));
        cache.insert(k1, make_chunk(64));
        // k0 is oldest. k2 push should evict k0.
        cache.insert(k2, make_chunk(64));

        assert_eq!(cache.stats().evictions.load(Ordering::Relaxed), 1);
        assert!(cache.get(k0).is_none(), "k0 should have been evicted");
        assert!(cache.get(k1).is_some());
        assert!(cache.get(k2).is_some());
    }

    #[test]
    fn lru_promotes_on_access() {
        let store = MemoryChunkStore::new();
        let cache = LruChunkCache::new(store, 128);

        let k0 = key(0, 0, 0, 0);
        let k1 = key(0, 0, 0, 1);
        let k2 = key(0, 0, 0, 2);

        cache.insert(k0, make_chunk(64));
        cache.insert(k1, make_chunk(64));
        // Access k0 — promotes it to MRU.
        cache.get(k0);
        // Insert k2 — should evict k1 (now oldest), not k0.
        cache.insert(k2, make_chunk(64));

        assert_eq!(cache.stats().evictions.load(Ordering::Relaxed), 1);
        assert!(cache.get(k1).is_none(), "k1 should have been evicted");
        assert!(cache.get(k0).is_some());
        assert!(cache.get(k2).is_some());
    }

    #[test]
    fn get_best_available_exact_level() {
        let k = key(0, 0, 0, 0);
        let chunk = make_chunk(64);
        let store = loaded_store(vec![(k, Arc::clone(&chunk))]);
        let cache = LruChunkCache::new(store, 1024 * 1024);

        let (data, level) = cache.get_best_available(k, 3).unwrap();
        assert_eq!(level, 0);
        assert_eq!(data.bytes.len(), 64);
    }

    #[test]
    fn get_best_available_falls_back_to_coarser() {
        // Only level 2 is available.
        let coarse_key = key(2, 0, 0, 0);
        let chunk = make_chunk(8);
        let store = loaded_store(vec![(coarse_key, Arc::clone(&chunk))]);
        let cache = LruChunkCache::new(store, 1024 * 1024);

        let fine_key = key(0, 0, 0, 0);
        let (data, level) = cache.get_best_available(fine_key, 3).unwrap();
        assert_eq!(level, 2);
        assert_eq!(data.bytes.len(), 8);
    }

    #[test]
    fn get_best_available_returns_none_when_empty() {
        let store = MemoryChunkStore::new();
        let cache = LruChunkCache::new(store, 1024 * 1024);
        assert!(cache.get_best_available(key(0, 0, 0, 0), 3).is_none());
    }

    #[test]
    fn stats_track_bytes_used() {
        let store = MemoryChunkStore::new();
        let cache = LruChunkCache::new(store, 1024 * 1024);

        cache.insert(key(0, 0, 0, 0), make_chunk(100));
        cache.insert(key(0, 0, 0, 1), make_chunk(200));
        assert_eq!(
            cache.stats().bytes_used.load(Ordering::Relaxed),
            300
        );
    }

    #[test]
    fn invalidate_prefetch_increments_curr_generation() {
        let store = MemoryChunkStore::new();
        let cache = LruChunkCache::new(store, 1024 * 1024);
        let g0 = cache.curr_generation.load(Ordering::Relaxed);
        cache.invalidate_prefetch();
        let g1 = cache.curr_generation.load(Ordering::Relaxed);
        assert!(g1 > g0);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn thread_safety_concurrent_reads_writes() {
        use std::thread;

        let store = MemoryChunkStore::new();
        let cache = Arc::new(LruChunkCache::new(store, 1024 * 1024));

        let mut handles = vec![];
        for i in 0u32..8 {
            let c = Arc::clone(&cache);
            handles.push(thread::spawn(move || {
                let k = key(0, i, 0, 0);
                c.insert(k, make_chunk(64));
                c.get(k);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        // All 8 chunks should be present (budget is large).
        for i in 0u32..8 {
            assert!(cache.get(key(0, i, 0, 0)).is_some());
        }
    }

    // --- property tests ---

    use proptest::prelude::*;

    proptest! {
        /// bytes_used never exceeds budget after any sequence of inserts.
        #[test]
        fn prop_bytes_never_exceed_budget(
            budget in 64usize..4096,
            chunk_size in 1usize..256,
            n_chunks in 1usize..50,
        ) {
            let store = MemoryChunkStore::new();
            let cache = LruChunkCache::new(store, budget);

            for i in 0u32..n_chunks as u32 {
                cache.insert(key(0, i, 0, 0), make_chunk(chunk_size));
            }

            let used = cache.bytes_used.load(Ordering::Relaxed);
            prop_assert!(
                used <= budget,
                "bytes_used={used} exceeded budget={budget}"
            );
        }

        /// hits + misses == total get() calls.
        #[test]
        fn prop_hit_miss_sum_equals_gets(n in 1usize..20) {
            let store = MemoryChunkStore::new();
            let cache = LruChunkCache::new(store, 1024 * 1024);

            // Pre-insert half.
            for i in 0u32..n as u32 / 2 {
                cache.insert(key(0, i, 0, 0), make_chunk(8));
            }
            // Get all — some hit, some miss (miss returns None from empty store).
            for i in 0u32..n as u32 {
                let _ = cache.get(key(0, i, 0, 0));
            }

            let hits = cache.stats().hits.load(Ordering::Relaxed);
            let misses = cache.stats().misses.load(Ordering::Relaxed);
            prop_assert_eq!(hits + misses, n as u64);
        }
    }
}
