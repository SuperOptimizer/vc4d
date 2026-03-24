use std::sync::Arc;

use crate::chunk::{ChunkData, ChunkKey, ChunkStore};
use crate::error::{Result, Vc4dError};

/// Configuration for an HTTP chunk store.
#[derive(Clone, Debug)]
pub struct HttpStoreConfig {
    /// Base URL of the volume endpoint, e.g.
    /// `"https://server.example.com/api/v1/volumes/vol1"`.
    pub base_url: String,
    /// Optional Bearer token for Authorization header.
    pub auth_token: Option<String>,
}

impl HttpStoreConfig {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self { base_url: base_url.into(), auth_token: None }
    }

    pub fn with_auth(mut self, token: impl Into<String>) -> Self {
        self.auth_token = Some(token.into());
        self
    }
}

/// Platform-agnostic synchronous chunk fetcher.
///
/// Returns `Ok(None)` for 404, `Err` for transport/protocol errors.
pub trait ChunkFetcher: Send + Sync {
    fn fetch(&self, url: &str) -> Result<Option<Vec<u8>>>;
}

/// A `ChunkStore` that fetches chunks from a vc4d-server over HTTP.
///
/// The server returns raw decompressed chunk bytes at:
/// ```text
/// GET {base_url}/chunks/{level}/{z}.{y}.{x}
/// ```
///
/// Wrap with `LruChunkCache` for caching and progressive resolution:
/// ```ignore
/// let store = HttpChunkStore::new(config, UreqFetcher::new(None));
/// let cache = LruChunkCache::new(store, 256 * 1024 * 1024);
/// ```
pub struct HttpChunkStore<F: ChunkFetcher> {
    config: HttpStoreConfig,
    fetcher: F,
}

impl<F: ChunkFetcher> HttpChunkStore<F> {
    pub fn new(config: HttpStoreConfig, fetcher: F) -> Self {
        Self { config, fetcher }
    }

    pub fn chunk_url(&self, key: ChunkKey) -> String {
        format!(
            "{}/chunks/{}/{}.{}.{}",
            self.config.base_url, key.level, key.z, key.y, key.x
        )
    }
}

impl<F: ChunkFetcher> ChunkStore for HttpChunkStore<F> {
    fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>> {
        let url = self.chunk_url(key);
        let bytes = self.fetcher.fetch(&url).ok()??;
        // Shape and element_size are not embedded in the wire format.
        // Callers that need them should obtain them from VolumeInfo.
        Some(Arc::new(ChunkData {
            bytes,
            shape: [0, 0, 0],
            element_size: 0,
        }))
    }

    fn put(&self, _key: ChunkKey, _data: Arc<ChunkData>) {
        // Read-only.
    }

    fn prefetch(&self, keys: &[ChunkKey]) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            // Parallel prefetch; discard results here — use LruChunkCache to retain.
            let _ = keys.par_iter().map(|&key| self.get(key)).collect::<Vec<_>>();
        }
        #[cfg(target_arch = "wasm32")]
        let _ = keys;
    }
}

/// `ChunkFetcher` backed by `ureq` (synchronous, no tokio).
/// Native-only; the WASM fetcher will be added by the client team.
#[cfg(not(target_arch = "wasm32"))]
pub struct UreqFetcher {
    auth_token: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
impl UreqFetcher {
    pub fn new(auth_token: Option<String>) -> Self {
        Self { auth_token }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ChunkFetcher for UreqFetcher {
    fn fetch(&self, url: &str) -> Result<Option<Vec<u8>>> {
        let mut req = ureq::get(url);
        if let Some(token) = &self.auth_token {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        match req.call() {
            Ok(mut resp) => {
                let bytes = resp
                    .body_mut()
                    .read_to_vec()
                    .map_err(|e| Vc4dError::HttpFetch(e.to_string()))?;
                Ok(Some(bytes))
            }
            Err(ureq::Error::StatusCode(404)) => Ok(None),
            Err(e) => Err(Vc4dError::HttpFetch(e.to_string())),
        }
    }
}

/// Convenience constructor: native `HttpChunkStore` backed by `UreqFetcher`.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_store(config: HttpStoreConfig) -> HttpChunkStore<UreqFetcher> {
    let fetcher = UreqFetcher::new(config.auth_token.clone());
    HttpChunkStore::new(config, fetcher)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockFetcher {
        entries: std::collections::HashMap<String, Vec<u8>>,
    }

    impl MockFetcher {
        fn new(entries: Vec<(ChunkKey, Vec<u8>)>, base_url: &str) -> Self {
            let map = entries
                .into_iter()
                .map(|(k, v)| {
                    let url = format!(
                        "{}/chunks/{}/{}.{}.{}",
                        base_url, k.level, k.z, k.y, k.x
                    );
                    (url, v)
                })
                .collect();
            Self { entries: map }
        }
    }

    impl ChunkFetcher for MockFetcher {
        fn fetch(&self, url: &str) -> Result<Option<Vec<u8>>> {
            Ok(self.entries.get(url).cloned())
        }
    }

    const BASE: &str = "http://localhost:3333/api/v1/volumes/vol1";

    fn store_with(entries: Vec<(ChunkKey, Vec<u8>)>) -> HttpChunkStore<MockFetcher> {
        HttpChunkStore::new(
            HttpStoreConfig::new(BASE),
            MockFetcher::new(entries, BASE),
        )
    }

    fn key(level: u8, z: u32, y: u32, x: u32) -> ChunkKey {
        ChunkKey { level, z, y, x }
    }

    #[test]
    fn url_construction() {
        let store = store_with(vec![]);
        assert_eq!(
            store.chunk_url(key(2, 10, 20, 30)),
            "http://localhost:3333/api/v1/volumes/vol1/chunks/2/10.20.30"
        );
    }

    #[test]
    fn url_construction_level_zero() {
        let store = store_with(vec![]);
        assert_eq!(
            store.chunk_url(key(0, 0, 0, 0)),
            "http://localhost:3333/api/v1/volumes/vol1/chunks/0/0.0.0"
        );
    }

    #[test]
    fn get_known_key_returns_bytes() {
        let k = key(0, 0, 0, 0);
        let expected = vec![1u8, 2, 3, 4];
        let store = store_with(vec![(k, expected.clone())]);

        let chunk = store.get(k).expect("should return chunk");
        assert_eq!(chunk.bytes, expected);
    }

    #[test]
    fn get_unknown_key_returns_none() {
        assert!(store_with(vec![]).get(key(0, 9, 9, 9)).is_none());
    }

    #[test]
    fn get_multiple_keys_and_levels() {
        let k0 = key(0, 1, 2, 3);
        let k1 = key(1, 0, 1, 1);
        let store = store_with(vec![
            (k0, vec![10u8; 64]),
            (k1, vec![20u8; 8]),
        ]);
        assert_eq!(store.get(k0).unwrap().bytes.len(), 64);
        assert_eq!(store.get(k1).unwrap().bytes.len(), 8);
        assert!(store.get(key(0, 9, 9, 9)).is_none());
    }

    #[test]
    fn config_with_auth() {
        let cfg = HttpStoreConfig::new("http://host/api")
            .with_auth("tok123");
        assert_eq!(cfg.auth_token.as_deref(), Some("tok123"));
    }

    #[test]
    fn fetcher_error_becomes_none_via_get() {
        struct ErrFetcher;
        impl ChunkFetcher for ErrFetcher {
            fn fetch(&self, _url: &str) -> Result<Option<Vec<u8>>> {
                Err(Vc4dError::HttpFetch("connection refused".into()))
            }
        }
        let store = HttpChunkStore::new(HttpStoreConfig::new(BASE), ErrFetcher);
        // get() converts Err → None via .ok()?
        assert!(store.get(key(0, 0, 0, 0)).is_none());
    }

    /// Skipped unless a real server is running locally.
    #[test]
    #[ignore]
    #[cfg(not(target_arch = "wasm32"))]
    fn integration_native_fetcher() {
        let config = HttpStoreConfig::new("http://localhost:3333/api/v1/volumes/vol1");
        let store = native_store(config);
        let _ = store.get(key(0, 0, 0, 0));
    }
}
