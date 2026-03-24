use crate::autosave::PendingEdit;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SyncState {
    Online,
    Reconnecting,
    Offline,
}

#[derive(Debug)]
pub enum SyncError {
    NetworkError(String),
    ServerError(u16, String),
    ConflictError(String),
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SyncError::NetworkError(s) => write!(f, "network error: {s}"),
            SyncError::ServerError(code, s) => write!(f, "server error {code}: {s}"),
            SyncError::ConflictError(s) => write!(f, "conflict: {s}"),
        }
    }
}

const MAX_BACKOFF_MS: u64 = 30_000;
const MAX_RETRIES: u32 = 6; // after this many failures → Offline

/// Manages synchronization between local edits and the server.
pub struct SyncEngine {
    server_url: String,
    state: SyncState,
    retry_count: u32,
    retry_backoff_ms: u64,
}

impl SyncEngine {
    pub fn new(server_url: String) -> Self {
        Self {
            server_url,
            state: SyncState::Online,
            retry_count: 0,
            retry_backoff_ms: 1_000,
        }
    }

    /// Check server health. Returns true if reachable.
    /// Stub — real implementation uses fetch() on wasm32.
    pub fn is_server_available(&self) -> bool {
        self.state == SyncState::Online
    }

    /// Sync pending edits to server. Returns number synced.
    /// Stub — real implementation POSTs via fetch() on wasm32.
    pub fn sync_edits(&mut self, edits: &[PendingEdit]) -> Result<usize, SyncError> {
        if self.state == SyncState::Offline {
            return Err(SyncError::NetworkError("offline".into()));
        }
        // In the stub, accept all unsynced edits as "synced"
        let count = edits.iter().filter(|e| !e.synced).count();
        Ok(count)
    }

    /// Handle connection state transitions based on whether the server is reachable.
    pub fn update_state(&mut self, server_reachable: bool) {
        match self.state {
            SyncState::Online => {
                if !server_reachable {
                    self.state = SyncState::Reconnecting;
                    self.retry_count = 1;
                    self.retry_backoff_ms = 1_000;
                }
            }
            SyncState::Reconnecting => {
                if server_reachable {
                    self.state = SyncState::Online;
                    self.retry_count = 0;
                    self.retry_backoff_ms = 1_000;
                } else {
                    self.retry_count += 1;
                    self.retry_backoff_ms = (1_000u64 << (self.retry_count - 1)).min(MAX_BACKOFF_MS);
                    if self.retry_count > MAX_RETRIES {
                        self.state = SyncState::Offline;
                    }
                }
            }
            SyncState::Offline => {
                if server_reachable {
                    // Manual reconnect path: move back to Reconnecting for re-check
                    self.state = SyncState::Reconnecting;
                    self.retry_count = 0;
                    self.retry_backoff_ms = 1_000;
                }
            }
        }
    }

    pub fn state(&self) -> SyncState {
        self.state
    }

    /// Current retry delay in ms (exponential, capped at 30s).
    pub fn retry_delay_ms(&self) -> u64 {
        self.retry_backoff_ms
    }

    /// Force a transition to Reconnecting (e.g. user clicks "reconnect" button).
    pub fn manual_reconnect(&mut self) {
        if self.state == SyncState::Offline {
            self.state = SyncState::Reconnecting;
            self.retry_count = 0;
            self.retry_backoff_ms = 1_000;
        }
    }

    pub fn server_url(&self) -> &str {
        &self.server_url
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn make_engine() -> SyncEngine {
        SyncEngine::new("http://localhost:3000".into())
    }

    fn make_pending(synced: bool) -> PendingEdit {
        PendingEdit {
            segment_id: "seg".into(),
            edits: vec![1, 2, 3],
            timestamp: 1000.0,
            synced,
        }
    }

    // --- initial state ---

    #[test]
    fn new_engine_is_online() {
        assert_eq!(make_engine().state(), SyncState::Online);
    }

    #[test]
    fn new_engine_backoff_is_one_second() {
        assert_eq!(make_engine().retry_delay_ms(), 1_000);
    }

    #[test]
    fn new_engine_is_server_available() {
        assert!(make_engine().is_server_available());
    }

    #[test]
    fn server_url_stored() {
        let e = SyncEngine::new("https://vc4d.example.com".into());
        assert_eq!(e.server_url(), "https://vc4d.example.com");
    }

    // --- state transitions ---

    #[test]
    fn online_to_reconnecting_on_unreachable() {
        let mut e = make_engine();
        e.update_state(false);
        assert_eq!(e.state(), SyncState::Reconnecting);
    }

    #[test]
    fn online_stays_online_when_reachable() {
        let mut e = make_engine();
        e.update_state(true);
        assert_eq!(e.state(), SyncState::Online);
    }

    #[test]
    fn reconnecting_to_online_when_reachable() {
        let mut e = make_engine();
        e.update_state(false); // → Reconnecting
        e.update_state(true);  // → Online
        assert_eq!(e.state(), SyncState::Online);
    }

    #[test]
    fn reconnecting_to_offline_after_max_retries() {
        let mut e = make_engine();
        // Drive through all retries
        for _ in 0..=MAX_RETRIES as usize + 1 {
            e.update_state(false);
        }
        assert_eq!(e.state(), SyncState::Offline);
    }

    #[test]
    fn offline_to_reconnecting_on_reachable() {
        let mut e = make_engine();
        for _ in 0..=MAX_RETRIES as usize + 1 {
            e.update_state(false);
        }
        assert_eq!(e.state(), SyncState::Offline);
        e.update_state(true);
        assert_eq!(e.state(), SyncState::Reconnecting);
    }

    #[test]
    fn manual_reconnect_from_offline() {
        let mut e = make_engine();
        for _ in 0..=MAX_RETRIES as usize + 1 {
            e.update_state(false);
        }
        assert_eq!(e.state(), SyncState::Offline);
        e.manual_reconnect();
        assert_eq!(e.state(), SyncState::Reconnecting);
    }

    #[test]
    fn manual_reconnect_from_online_is_noop() {
        let mut e = make_engine();
        e.manual_reconnect();
        assert_eq!(e.state(), SyncState::Online);
    }

    #[test]
    fn recovery_resets_retry_count() {
        let mut e = make_engine();
        e.update_state(false);
        e.update_state(false);
        e.update_state(true); // recovered
        // Backoff should be reset
        assert_eq!(e.retry_delay_ms(), 1_000);
    }

    // --- exponential backoff ---

    #[test]
    fn backoff_sequence() {
        let mut e = make_engine();
        e.update_state(false); // → Reconnecting, retry_count=1, backoff=1s
        assert_eq!(e.retry_delay_ms(), 1_000);
        e.update_state(false); // retry_count=2, backoff=2s
        assert_eq!(e.retry_delay_ms(), 2_000);
        e.update_state(false); // 4s
        assert_eq!(e.retry_delay_ms(), 4_000);
        e.update_state(false); // 8s
        assert_eq!(e.retry_delay_ms(), 8_000);
        e.update_state(false); // 16s
        assert_eq!(e.retry_delay_ms(), 16_000);
        e.update_state(false); // 30s (capped)
        assert_eq!(e.retry_delay_ms(), 30_000);
    }

    #[test]
    fn backoff_never_exceeds_max() {
        let mut e = make_engine();
        for _ in 0..20 {
            e.update_state(false);
        }
        assert!(e.retry_delay_ms() <= MAX_BACKOFF_MS);
    }

    // --- sync_edits ---

    #[test]
    fn sync_edits_online_counts_unsynced() {
        let mut e = make_engine();
        let edits = vec![make_pending(false), make_pending(false), make_pending(true)];
        let n = e.sync_edits(&edits).unwrap();
        assert_eq!(n, 2);
    }

    #[test]
    fn sync_edits_empty_returns_zero() {
        let mut e = make_engine();
        assert_eq!(e.sync_edits(&[]).unwrap(), 0);
    }

    #[test]
    fn sync_edits_all_synced_returns_zero() {
        let mut e = make_engine();
        let edits = vec![make_pending(true), make_pending(true)];
        assert_eq!(e.sync_edits(&edits).unwrap(), 0);
    }

    #[test]
    fn sync_edits_offline_returns_error() {
        let mut e = make_engine();
        for _ in 0..=MAX_RETRIES as usize + 1 {
            e.update_state(false);
        }
        assert!(matches!(e.state(), SyncState::Offline));
        let edits = vec![make_pending(false)];
        assert!(matches!(e.sync_edits(&edits), Err(SyncError::NetworkError(_))));
    }

    // --- SyncError display ---

    #[test]
    fn sync_error_display_network() {
        let e = SyncError::NetworkError("timeout".into());
        assert!(e.to_string().contains("timeout"));
    }

    #[test]
    fn sync_error_display_server() {
        let e = SyncError::ServerError(503, "unavailable".into());
        let s = e.to_string();
        assert!(s.contains("503"));
        assert!(s.contains("unavailable"));
    }

    #[test]
    fn sync_error_display_conflict() {
        let e = SyncError::ConflictError("locked by user42".into());
        assert!(e.to_string().contains("locked by user42"));
    }

    // --- property tests ---

    proptest! {
        /// Backoff never exceeds MAX_BACKOFF_MS regardless of retry count.
        #[test]
        fn prop_backoff_bounded(n_failures in 1usize..50) {
            let mut e = make_engine();
            for _ in 0..n_failures {
                e.update_state(false);
            }
            prop_assert!(e.retry_delay_ms() <= MAX_BACKOFF_MS);
        }

        /// sync_edits count equals number of unsynced edits (when online).
        #[test]
        fn prop_sync_count_equals_unsynced(
            n_unsynced in 0usize..20,
            n_synced in 0usize..20,
        ) {
            let mut e = make_engine();
            let mut edits: Vec<PendingEdit> = (0..n_unsynced).map(|_| make_pending(false)).collect();
            edits.extend((0..n_synced).map(|_| make_pending(true)));
            let result = e.sync_edits(&edits).unwrap();
            prop_assert_eq!(result, n_unsynced);
        }
    }
}
