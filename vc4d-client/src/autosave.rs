#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

pub struct PendingEdit {
    pub segment_id: String,
    pub edits: Vec<u8>, // MessagePack-serialized SurfaceEdits
    pub timestamp: f64,
    pub synced: bool,
}

/// Manages autosave and offline edit queueing.
/// Edits are stored in-memory and can be persisted to IndexedDB
/// so they survive tab crashes/refreshes.
pub struct AutosaveManager {
    interval_ms: u32,
    pending_edits: Vec<PendingEdit>,
    last_save_time: f64, // performance.now()
}

impl AutosaveManager {
    pub fn new(interval_ms: u32) -> Self {
        Self {
            interval_ms,
            pending_edits: Vec::new(),
            last_save_time: 0.0,
        }
    }

    /// Queue an edit for saving. Returns immediately.
    pub fn queue_edit(&mut self, segment_id: &str, edits: &[u8]) {
        self.pending_edits.push(PendingEdit {
            segment_id: segment_id.to_owned(),
            edits: edits.to_vec(),
            timestamp: 0.0, // caller sets timestamp via now parameter if needed
            synced: false,
        });
    }

    /// Queue an edit with an explicit timestamp (e.g. performance.now()).
    pub fn queue_edit_at(&mut self, segment_id: &str, edits: &[u8], now: f64) {
        self.pending_edits.push(PendingEdit {
            segment_id: segment_id.to_owned(),
            edits: edits.to_vec(),
            timestamp: now,
            synced: false,
        });
    }

    /// Check if it's time to save. Called every frame.
    pub fn should_save(&self, now: f64) -> bool {
        now - self.last_save_time >= self.interval_ms as f64
    }

    /// Record that a save occurred at `now`.
    pub fn record_save(&mut self, now: f64) {
        self.last_save_time = now;
    }

    /// Get all unsynced edits for uploading to server.
    pub fn unsynced_edits(&self) -> Vec<&PendingEdit> {
        self.pending_edits.iter().filter(|e| !e.synced).collect()
    }

    /// Mark edits as synced after server confirmation.
    /// All edits with timestamp <= `up_to_timestamp` are marked synced.
    pub fn mark_synced(&mut self, up_to_timestamp: f64) {
        for edit in &mut self.pending_edits {
            if edit.timestamp <= up_to_timestamp {
                edit.synced = true;
            }
        }
    }

    /// Count of edits not yet confirmed by the server.
    pub fn unsaved_count(&self) -> usize {
        self.pending_edits.iter().filter(|e| !e.synced).count()
    }
}

// --- IndexedDB persistence ---
// These functions require a browser environment and cannot be tested natively.

/// Save pending edits to IndexedDB for crash recovery.
#[cfg(target_arch = "wasm32")]
pub async fn persist_to_indexeddb(_edits: &[PendingEdit]) -> Result<(), JsValue> {
    // TODO: implement via web_sys IdbOpenDbRequest / IdbObjectStore
    // Stub: real implementation requires IndexedDB feature in web-sys
    Ok(())
}

/// Load pending edits from IndexedDB on startup.
#[cfg(target_arch = "wasm32")]
pub async fn load_from_indexeddb() -> Result<Vec<PendingEdit>, JsValue> {
    // TODO: implement via web_sys IdbOpenDbRequest / IdbObjectStore
    Ok(Vec::new())
}

/// Clear synced edits from IndexedDB.
#[cfg(target_arch = "wasm32")]
pub async fn clear_synced(_up_to: f64) -> Result<(), JsValue> {
    // TODO: implement via web_sys IdbOpenDbRequest / IdbObjectStore
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // --- initial state ---

    #[test]
    fn new_manager_has_zero_unsaved() {
        let m = AutosaveManager::new(30_000);
        assert_eq!(m.unsaved_count(), 0);
    }

    #[test]
    fn new_manager_unsynced_edits_empty() {
        let m = AutosaveManager::new(30_000);
        assert!(m.unsynced_edits().is_empty());
    }

    // --- queue_edit ---

    #[test]
    fn queue_edit_increments_unsaved_count() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit("seg-1", b"edit1");
        assert_eq!(m.unsaved_count(), 1);
        m.queue_edit("seg-1", b"edit2");
        assert_eq!(m.unsaved_count(), 2);
    }

    #[test]
    fn queue_edit_stores_segment_id_and_bytes() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit("seg-abc", b"payload");
        let unsynced = m.unsynced_edits();
        assert_eq!(unsynced.len(), 1);
        assert_eq!(unsynced[0].segment_id, "seg-abc");
        assert_eq!(unsynced[0].edits, b"payload");
    }

    #[test]
    fn queue_edit_empty_bytes_is_valid() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit("seg-1", b"");
        assert_eq!(m.unsaved_count(), 1);
    }

    // --- should_save ---

    #[test]
    fn should_save_false_before_interval() {
        let m = AutosaveManager::new(30_000);
        // last_save_time = 0.0, now = 1000ms — interval is 30s, not elapsed
        assert!(!m.should_save(1_000.0));
    }

    #[test]
    fn should_save_true_after_interval() {
        let m = AutosaveManager::new(30_000);
        assert!(m.should_save(30_000.0));
        assert!(m.should_save(60_000.0));
    }

    #[test]
    fn should_save_true_at_exact_interval() {
        let m = AutosaveManager::new(30_000);
        // At exactly interval_ms elapsed, should save.
        assert!(m.should_save(30_000.0));
    }

    #[test]
    fn record_save_resets_timer() {
        let mut m = AutosaveManager::new(30_000);
        m.record_save(30_000.0);
        // Now "now" would need to be 60_000 to trigger another save.
        assert!(!m.should_save(30_001.0));
        assert!(m.should_save(60_000.0));
    }

    #[test]
    fn should_save_respects_custom_interval() {
        let m = AutosaveManager::new(5_000);
        assert!(!m.should_save(4_999.0));
        assert!(m.should_save(5_000.0));
    }

    // --- mark_synced ---

    #[test]
    fn mark_synced_reduces_unsaved_count() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("seg-1", b"e1", 1000.0);
        m.queue_edit_at("seg-1", b"e2", 2000.0);
        assert_eq!(m.unsaved_count(), 2);

        m.mark_synced(1000.0);
        assert_eq!(m.unsaved_count(), 1);
    }

    #[test]
    fn mark_synced_up_to_marks_all_lte() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("s", b"a", 100.0);
        m.queue_edit_at("s", b"b", 200.0);
        m.queue_edit_at("s", b"c", 300.0);

        m.mark_synced(200.0);

        // 100 and 200 are synced, 300 is not
        assert_eq!(m.unsaved_count(), 1);
        let unsynced = m.unsynced_edits();
        assert_eq!(unsynced.len(), 1);
        assert_eq!(unsynced[0].timestamp, 300.0);
    }

    #[test]
    fn mark_synced_future_timestamp_syncs_all() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("s", b"a", 100.0);
        m.queue_edit_at("s", b"b", 200.0);

        m.mark_synced(f64::MAX);
        assert_eq!(m.unsaved_count(), 0);
        assert!(m.unsynced_edits().is_empty());
    }

    #[test]
    fn mark_synced_past_timestamp_syncs_nothing() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("s", b"a", 100.0);

        m.mark_synced(0.0); // before all edits
        assert_eq!(m.unsaved_count(), 1);
    }

    #[test]
    fn mark_synced_idempotent() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("s", b"a", 100.0);
        m.mark_synced(100.0);
        m.mark_synced(100.0); // second call — no panic
        assert_eq!(m.unsaved_count(), 0);
    }

    // --- unsynced_edits ---

    #[test]
    fn unsynced_edits_excludes_synced() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("s", b"a", 1.0);
        m.queue_edit_at("s", b"b", 2.0);
        m.mark_synced(1.0);

        let unsynced = m.unsynced_edits();
        assert_eq!(unsynced.len(), 1);
        assert_eq!(unsynced[0].edits, b"b");
    }

    #[test]
    fn unsynced_edits_preserves_order() {
        let mut m = AutosaveManager::new(30_000);
        m.queue_edit_at("s", b"first", 1.0);
        m.queue_edit_at("s", b"second", 2.0);
        m.queue_edit_at("s", b"third", 3.0);

        let unsynced = m.unsynced_edits();
        assert_eq!(unsynced[0].edits, b"first");
        assert_eq!(unsynced[1].edits, b"second");
        assert_eq!(unsynced[2].edits, b"third");
    }

    // --- property tests ---

    proptest! {
        /// Queuing N edits results in unsaved_count == N.
        #[test]
        fn prop_queue_n_gives_count_n(n in 0usize..50) {
            let mut m = AutosaveManager::new(30_000);
            for i in 0..n {
                m.queue_edit("seg", &[i as u8]);
            }
            prop_assert_eq!(m.unsaved_count(), n);
        }

        /// After mark_synced(f64::MAX), unsaved_count is always 0.
        #[test]
        fn prop_mark_synced_all_gives_zero(n in 1usize..20) {
            let mut m = AutosaveManager::new(30_000);
            for i in 0..n {
                m.queue_edit_at("seg", &[i as u8], i as f64 * 100.0);
            }
            m.mark_synced(f64::MAX);
            prop_assert_eq!(m.unsaved_count(), 0);
        }

        /// should_save is false for any now < interval_ms, true for any now >= interval_ms.
        #[test]
        fn prop_should_save_threshold(interval in 1u32..60_000, now in 0.0f64..120_000.0) {
            let m = AutosaveManager::new(interval);
            let expected = now >= interval as f64;
            prop_assert_eq!(m.should_save(now), expected);
        }
    }
}
