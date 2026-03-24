use std::collections::HashMap;
use std::sync::Arc;

/// Key identifying a rendered tile.
#[derive(Clone, Copy, Hash, Eq, PartialEq, Debug)]
pub struct TileKey {
    pub level: u8,
    pub z: u32,
    pub x: u32,
    pub y: u32,
}

/// A rendered tile: RGBA8 pixel data at a fixed resolution.
pub struct Tile {
    pub width: u32,
    pub height: u32,
    /// RGBA8, row-major.
    pub data: Vec<u8>,
}

// ── LRU implementation ────────────────────────────────────────────────────────
//
// Uses a doubly-linked list stored in a Vec<Node> with free-list recycling,
// plus a HashMap<TileKey, NodeIdx> for O(1) lookup.
//
// List invariant: head = MRU, tail = LRU.

type NodeIdx = usize;
const NULL: NodeIdx = usize::MAX;

struct Node {
    key: TileKey,
    tile: Arc<Tile>,
    prev: NodeIdx, // toward MRU (head)
    next: NodeIdx, // toward LRU (tail)
}

/// LRU tile cache with a fixed capacity (number of tiles).
pub struct TileCache {
    capacity: usize,
    map: HashMap<TileKey, NodeIdx>,
    nodes: Vec<Node>,
    free: Vec<NodeIdx>, // recycled node slots
    head: NodeIdx,      // MRU end
    tail: NodeIdx,      // LRU end
}

impl TileCache {
    /// Create a new cache with the given capacity (in number of tiles).
    ///
    /// Panics if `capacity` is 0.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "TileCache capacity must be > 0");
        Self {
            capacity,
            map: HashMap::with_capacity(capacity + 1),
            nodes: Vec::with_capacity(capacity),
            free: Vec::new(),
            head: NULL,
            tail: NULL,
        }
    }

    /// Look up a tile. Promotes it to MRU on hit.
    pub fn get(&mut self, key: &TileKey) -> Option<Arc<Tile>> {
        let idx = *self.map.get(key)?;
        self.move_to_head(idx);
        Some(Arc::clone(&self.nodes[idx].tile))
    }

    /// Insert or update a tile. Evicts the LRU tile when at capacity.
    pub fn put(&mut self, key: TileKey, tile: Arc<Tile>) {
        if let Some(&idx) = self.map.get(&key) {
            // Update existing entry and promote to MRU.
            self.nodes[idx].tile = tile;
            self.move_to_head(idx);
            return;
        }

        // Evict LRU if at capacity.
        if self.map.len() >= self.capacity {
            self.evict_tail();
        }

        // Allocate a node slot (reuse from free list if available).
        let idx = if let Some(i) = self.free.pop() {
            self.nodes[i] = Node { key, tile, prev: NULL, next: NULL };
            i
        } else {
            let i = self.nodes.len();
            self.nodes.push(Node { key, tile, prev: NULL, next: NULL });
            i
        };

        self.map.insert(key, idx);
        self.push_head(idx);
    }

    /// Remove a specific tile from the cache.
    pub fn invalidate(&mut self, key: &TileKey) {
        if let Some(idx) = self.map.remove(key) {
            self.unlink(idx);
            self.free.push(idx);
        }
    }

    /// Remove all tiles.
    pub fn clear(&mut self) {
        self.map.clear();
        self.nodes.clear();
        self.free.clear();
        self.head = NULL;
        self.tail = NULL;
    }

    /// Number of tiles currently cached.
    pub fn len(&self) -> usize { self.map.len() }

    /// True if no tiles are cached.
    pub fn is_empty(&self) -> bool { self.map.is_empty() }

    /// Maximum number of tiles this cache can hold.
    pub fn capacity(&self) -> usize { self.capacity }

    // ── private helpers ──────────────────────────────────────────────────────

    /// Unlink node `idx` from the list without freeing or touching the map.
    fn unlink(&mut self, idx: NodeIdx) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != NULL { self.nodes[prev].next = next; } else { self.head = next; }
        if next != NULL { self.nodes[next].prev = prev; } else { self.tail = prev; }
        self.nodes[idx].prev = NULL;
        self.nodes[idx].next = NULL;
    }

    /// Insert node `idx` at the head (MRU end).
    fn push_head(&mut self, idx: NodeIdx) {
        self.nodes[idx].prev = NULL;
        self.nodes[idx].next = self.head;
        if self.head != NULL { self.nodes[self.head].prev = idx; }
        self.head = idx;
        if self.tail == NULL { self.tail = idx; }
    }

    /// Move an already-linked node to the head.
    fn move_to_head(&mut self, idx: NodeIdx) {
        if self.head == idx { return; }
        self.unlink(idx);
        self.push_head(idx);
    }

    /// Evict the tail (LRU) node.
    fn evict_tail(&mut self) {
        if self.tail == NULL { return; }
        let idx = self.tail;
        let key = self.nodes[idx].key;
        self.map.remove(&key);
        self.unlink(idx);
        self.free.push(idx);
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn key(x: u32) -> TileKey { TileKey { level: 0, z: 0, x, y: 0 } }

    fn tile(v: u8) -> Arc<Tile> {
        Arc::new(Tile { width: 1, height: 1, data: vec![v, v, v, 255] })
    }

    // ── unit tests ────────────────────────────────────────────────────────────

    #[test]
    fn new_is_empty() {
        let c = TileCache::new(4);
        assert!(c.is_empty());
        assert_eq!(c.len(), 0);
        assert_eq!(c.capacity(), 4);
    }

    #[test]
    fn put_and_get_roundtrip() {
        let mut c = TileCache::new(4);
        c.put(key(1), tile(42));
        let t = c.get(&key(1)).unwrap();
        assert_eq!(t.data[0], 42);
    }

    #[test]
    fn get_missing_returns_none() {
        let mut c = TileCache::new(4);
        assert!(c.get(&key(99)).is_none());
    }

    #[test]
    fn lru_eviction_basic() {
        // Insert capacity+1; first inserted should be evicted.
        let mut c = TileCache::new(3);
        c.put(key(1), tile(1));
        c.put(key(2), tile(2));
        c.put(key(3), tile(3));
        c.put(key(4), tile(4)); // evicts key(1)
        assert!(c.get(&key(1)).is_none(), "key(1) should have been evicted");
        assert!(c.get(&key(2)).is_some());
        assert!(c.get(&key(3)).is_some());
        assert!(c.get(&key(4)).is_some());
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn get_promotes_to_mru() {
        // Insert A, B, C; access A; insert D → B (now LRU) evicted, not A.
        let mut c = TileCache::new(3);
        c.put(key(1), tile(1)); // A — LRU
        c.put(key(2), tile(2)); // B
        c.put(key(3), tile(3)); // C — MRU
        c.get(&key(1));         // A promoted to MRU; B becomes LRU
        c.put(key(4), tile(4)); // evicts B (LRU)
        assert!(c.get(&key(2)).is_none(), "key(2) should be evicted");
        assert!(c.get(&key(1)).is_some(), "key(1) should still be present");
        assert!(c.get(&key(3)).is_some());
        assert!(c.get(&key(4)).is_some());
    }

    #[test]
    fn put_update_promotes_to_mru() {
        let mut c = TileCache::new(3);
        c.put(key(1), tile(1));
        c.put(key(2), tile(2));
        c.put(key(3), tile(3));
        c.put(key(1), tile(99)); // update key(1) → MRU; key(2) becomes LRU
        c.put(key(4), tile(4)); // evicts key(2)
        assert!(c.get(&key(2)).is_none());
        let t = c.get(&key(1)).unwrap();
        assert_eq!(t.data[0], 99, "updated tile value should be visible");
    }

    #[test]
    fn invalidate_removes_entry() {
        let mut c = TileCache::new(4);
        c.put(key(1), tile(1));
        c.put(key(2), tile(2));
        c.invalidate(&key(1));
        assert!(c.get(&key(1)).is_none());
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn invalidate_missing_key_is_noop() {
        let mut c = TileCache::new(4);
        c.put(key(1), tile(1));
        c.invalidate(&key(99)); // should not panic or corrupt state
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn clear_empties_cache() {
        let mut c = TileCache::new(4);
        for i in 0..4 { c.put(key(i), tile(i as u8)); }
        c.clear();
        assert!(c.is_empty());
        assert_eq!(c.len(), 0);
        // Cache should be usable after clear.
        c.put(key(0), tile(0));
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn capacity_preserved_after_operations() {
        let mut c = TileCache::new(5);
        for i in 0..10 { c.put(key(i), tile(0)); }
        assert_eq!(c.capacity(), 5);
        assert_eq!(c.len(), 5);
    }

    #[test]
    fn arc_tile_outlives_cache_eviction() {
        let mut c = TileCache::new(2);
        c.put(key(1), tile(7));
        let held = c.get(&key(1)).unwrap(); // caller holds a reference
        c.put(key(2), tile(2));
        c.put(key(3), tile(3)); // evicts key(1) from cache
        assert!(c.get(&key(1)).is_none(), "evicted from cache");
        assert_eq!(held.data[0], 7, "Arc still valid after eviction");
    }

    #[test]
    fn capacity_1_works() {
        let mut c = TileCache::new(1);
        c.put(key(1), tile(1));
        c.put(key(2), tile(2));
        assert!(c.get(&key(1)).is_none());
        assert!(c.get(&key(2)).is_some());
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn invalidate_then_reinsert() {
        let mut c = TileCache::new(2);
        c.put(key(1), tile(1));
        c.put(key(2), tile(2));
        c.invalidate(&key(1));
        c.put(key(1), tile(99)); // re-insert into freed slot
        assert_eq!(c.get(&key(1)).unwrap().data[0], 99);
        assert_eq!(c.len(), 2);
    }

    // ── property tests ────────────────────────────────────────────────────────

    proptest! {
        // Any sequence of puts within capacity → all inserted keys retrievable.
        #[test]
        fn prop_within_capacity_all_retrievable(
            n in 1usize..16,
            keys in proptest::collection::vec(0u32..64, 1..16),
        ) {
            let mut c = TileCache::new(n.max(keys.len()));
            for &k in &keys {
                c.put(key(k), tile(k as u8));
            }
            // Deduplicate keys (last write wins, all should be present).
            let mut seen = std::collections::HashSet::new();
            for &k in &keys { seen.insert(k); }
            prop_assert_eq!(c.len(), seen.len().min(c.capacity()));
            // All unique keys should be retrievable (capacity >= keys.len()).
            for &k in &seen {
                prop_assert!(c.get(&key(k)).is_some(), "key {k} missing");
            }
        }

        // len() never exceeds capacity() after arbitrary puts.
        #[test]
        fn prop_len_never_exceeds_capacity(
            capacity in 1usize..8,
            ops in proptest::collection::vec(0u32..32, 0..32),
        ) {
            let mut c = TileCache::new(capacity);
            for k in ops {
                c.put(key(k), tile(0));
                prop_assert!(c.len() <= c.capacity());
            }
        }

        // get() on a just-put key always returns Some.
        #[test]
        fn prop_get_after_put_returns_some(k in 0u32..1000) {
            let mut c = TileCache::new(4);
            c.put(key(k), tile(1));
            prop_assert!(c.get(&key(k)).is_some());
        }
    }
}
