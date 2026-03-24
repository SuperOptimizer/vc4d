//! Shared server state, held in `Arc<AppState>`.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

use tokio::sync::broadcast;
use vc4d_core::chunk::ZarrsChunkStore;

use crate::auth::AuthConfig;
use crate::render_cache::RenderCache;
use crate::resource_manager::{ResourceConfig, ResourceManager};
use crate::ws::WsEvent;

/// A connected WebSocket session tracked for presence.
#[derive(Clone, Debug)]
pub struct UserSession {
    pub user_id: String,
    pub volume_id: String,
    pub connected_at: Instant,
}

/// Top-level shared state — one per server process.
pub struct AppState {
    /// SQLite connection (Mutex because rusqlite::Connection is not Send+Sync).
    pub db: Mutex<rusqlite::Connection>,
    /// Open zarr chunk stores, keyed by volume id.
    pub stores: Mutex<HashMap<String, Arc<ZarrsChunkStore>>>,
    /// Root data directory.
    pub data_dir: PathBuf,
    /// Broadcast channel for real-time WebSocket events.
    pub events: broadcast::Sender<WsEvent>,
    /// Presence map: volume_id → active sessions.
    pub presence: Mutex<HashMap<String, Vec<UserSession>>>,
    /// Adaptive resource budgets (cache, jobs, prefetch threads).
    pub resources: Arc<ResourceManager>,
    /// In-memory cache for pre-rendered PNG images.
    pub render_cache: RenderCache,
    /// JWT authentication configuration.
    pub auth_config: AuthConfig,
}

impl AppState {
    pub fn new(db: rusqlite::Connection, data_dir: PathBuf) -> Arc<Self> {
        Self::new_with_config(db, data_dir, ResourceConfig::default(), AuthConfig::default())
    }

    pub fn new_with_config(
        db: rusqlite::Connection,
        data_dir: PathBuf,
        resource_config: ResourceConfig,
        auth_config: AuthConfig,
    ) -> Arc<Self> {
        let (events, _) = broadcast::channel(256);
        Arc::new(Self {
            db: Mutex::new(db),
            stores: Mutex::new(HashMap::new()),
            data_dir,
            events,
            presence: Mutex::new(HashMap::new()),
            resources: ResourceManager::new(resource_config),
            render_cache: RenderCache::new(512, 256 * 1024 * 1024), // 512 entries, 256 MiB
            auth_config,
        })
    }

    /// Get or open the ZarrsChunkStore for a volume.
    pub fn chunk_store(&self, volume_id: &str, path: &str) -> crate::error::Result<Arc<ZarrsChunkStore>> {
        let mut stores = self.stores.lock().unwrap();
        if let Some(s) = stores.get(volume_id) {
            return Ok(s.clone());
        }
        let store = Arc::new(ZarrsChunkStore::open(std::path::Path::new(path))?);
        stores.insert(volume_id.to_string(), store.clone());
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn in_memory_state() -> Arc<AppState> {
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        AppState::new(conn, PathBuf::from("/tmp"))
    }

    #[test]
    fn new_state_has_empty_stores_and_presence() {
        let state = in_memory_state();
        assert!(state.stores.lock().unwrap().is_empty());
        assert!(state.presence.lock().unwrap().is_empty());
    }

    #[test]
    fn broadcast_channel_works() {
        let state = in_memory_state();
        let mut rx = state.events.subscribe();
        state.events.send(crate::ws::WsEvent::LockReleased {
            volume_id: "v".into(),
            segment_id: "s".into(),
        }).unwrap();
        let event = rx.try_recv().expect("should have an event");
        assert!(matches!(event, crate::ws::WsEvent::LockReleased { .. }));
    }

    #[test]
    fn data_dir_stored_correctly() {
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        let state = AppState::new(conn, PathBuf::from("/data/volumes"));
        assert_eq!(state.data_dir, PathBuf::from("/data/volumes"));
    }

    #[test]
    fn chunk_store_open_error_on_missing_path() {
        let state = in_memory_state();
        // Opening a non-existent path should return an error.
        let result = state.chunk_store("vol-missing", "/no/such/zarr/store");
        assert!(result.is_err(), "expected error for missing zarr store");
    }
}

