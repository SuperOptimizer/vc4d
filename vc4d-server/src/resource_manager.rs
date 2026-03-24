//! Adaptive resource budget manager.
//!
//! Budgets for chunk cache size, concurrent jobs, and prefetch threads scale
//! with the number of active WebSocket sessions so a lightly-loaded server
//! stays quiet and a busy server allocates more RAM/CPU automatically.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

/// Scaling configuration — all sizes in megabytes or counts.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ResourceConfig {
    /// Cache bytes to allocate per connected user (e.g. 256 MB).
    pub base_cache_mb_per_user: u32,
    /// Absolute ceiling on the cache budget (e.g. 8 GB).
    pub max_cache_mb: u32,
    /// Cache floor even when no users are connected (e.g. 128 MB).
    pub min_cache_mb: u32,
    /// Concurrent job slots granted per user.
    pub base_jobs_per_user: u32,
    /// Absolute ceiling on concurrent job slots.
    pub max_concurrent_jobs: u32,
    /// Prefetch threads granted per user.
    pub base_prefetch_threads_per_user: u32,
    /// Absolute ceiling on prefetch threads.
    pub max_prefetch_threads: u32,
}

impl Default for ResourceConfig {
    fn default() -> Self {
        Self {
            base_cache_mb_per_user: 256,
            max_cache_mb: 8192,
            min_cache_mb: 128,
            base_jobs_per_user: 2,
            max_concurrent_jobs: 16,
            base_prefetch_threads_per_user: 2,
            max_prefetch_threads: 8,
        }
    }
}

/// A snapshot of the current resource budgets for monitoring / health endpoints.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ResourceSnapshot {
    pub active_users: u32,
    pub cache_budget_mb: u64,
    pub job_slots: u32,
    pub prefetch_threads: u32,
}

/// Manages server resource budgets that adapt to current load.
///
/// All fields use atomics so budgets can be read from any thread without
/// locking. `user_connected` / `user_disconnected` update the counters and
/// immediately recalculate budgets.
pub struct ResourceManager {
    active_sessions: AtomicU32,

    // Dynamic budgets — updated by recalculate()
    pub chunk_cache_budget: AtomicU64, // bytes
    pub max_concurrent_jobs: AtomicU32,
    pub prefetch_threads: AtomicU32,

    // Static config
    base_cache_mb: u32,
    max_cache_mb: u32,
    min_cache_mb: u32,
    base_job_slots: u32,
    max_job_slots: u32,
    base_prefetch_per_user: u32,
    max_prefetch: u32,
}

impl ResourceManager {
    pub fn new(config: ResourceConfig) -> Arc<Self> {
        let mgr = Arc::new(Self {
            active_sessions: AtomicU32::new(0),
            chunk_cache_budget: AtomicU64::new(config.min_cache_mb as u64 * 1024 * 1024),
            max_concurrent_jobs: AtomicU32::new(1),
            prefetch_threads: AtomicU32::new(1),
            base_cache_mb: config.base_cache_mb_per_user,
            max_cache_mb: config.max_cache_mb,
            min_cache_mb: config.min_cache_mb,
            base_job_slots: config.base_jobs_per_user,
            max_job_slots: config.max_concurrent_jobs,
            base_prefetch_per_user: config.base_prefetch_threads_per_user,
            max_prefetch: config.max_prefetch_threads,
        });
        // Set initial job/prefetch budgets consistent with 0 users.
        mgr.recalculate();
        mgr
    }

    /// Called when a user connects. Scales up resources.
    pub fn user_connected(&self) {
        self.active_sessions.fetch_add(1, Ordering::AcqRel);
        self.recalculate();
    }

    /// Called when a user disconnects. Scales down resources.
    pub fn user_disconnected(&self) {
        // Saturating so a spurious disconnect never wraps to u32::MAX.
        self.active_sessions.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            Some(n.saturating_sub(1))
        }).ok();
        self.recalculate();
    }

    /// Current number of active users.
    pub fn active_users(&self) -> u32 {
        self.active_sessions.load(Ordering::Acquire)
    }

    /// Recalculate budgets based on active users.
    ///
    /// - Cache: `clamp(base_per_user * users, min_cache_mb, max_cache_mb)` converted to bytes.
    /// - Jobs:  `clamp(base_per_user * users, 1, max_jobs)`.
    /// - Prefetch threads: `clamp(base_per_user * users, 1, max_prefetch)`.
    fn recalculate(&self) {
        let users = self.active_sessions.load(Ordering::Acquire);

        let cache_mb = (self.base_cache_mb as u64)
            .saturating_mul(users as u64)
            .clamp(self.min_cache_mb as u64, self.max_cache_mb as u64);
        self.chunk_cache_budget.store(cache_mb * 1024 * 1024, Ordering::Release);

        let jobs = (self.base_job_slots as u64)
            .saturating_mul(users as u64)
            .clamp(1, self.max_job_slots as u64) as u32;
        self.max_concurrent_jobs.store(jobs, Ordering::Release);

        let prefetch = (self.base_prefetch_per_user as u64)
            .saturating_mul(users as u64)
            .clamp(1, self.max_prefetch as u64) as u32;
        self.prefetch_threads.store(prefetch, Ordering::Release);
    }

    /// Get current resource snapshot for monitoring.
    pub fn snapshot(&self) -> ResourceSnapshot {
        ResourceSnapshot {
            active_users: self.active_users(),
            cache_budget_mb: self.chunk_cache_budget.load(Ordering::Acquire) / (1024 * 1024),
            job_slots: self.max_concurrent_jobs.load(Ordering::Acquire),
            prefetch_threads: self.prefetch_threads.load(Ordering::Acquire),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mgr() -> Arc<ResourceManager> {
        ResourceManager::new(ResourceConfig::default())
    }

    // ── Budget calculations ───────────────────────────────────────────────

    #[test]
    fn zero_users_gives_min_cache_and_floor_slots() {
        let m = mgr();
        let s = m.snapshot();
        assert_eq!(s.active_users, 0);
        assert_eq!(s.cache_budget_mb, ResourceConfig::default().min_cache_mb as u64);
        // job_slots and prefetch floor at 1
        assert_eq!(s.job_slots, 1);
        assert_eq!(s.prefetch_threads, 1);
    }

    #[test]
    fn one_user_gives_base_resources() {
        let m = mgr();
        m.user_connected();
        let s = m.snapshot();
        let cfg = ResourceConfig::default();
        assert_eq!(s.active_users, 1);
        assert_eq!(s.cache_budget_mb, cfg.base_cache_mb_per_user as u64);
        assert_eq!(s.job_slots, cfg.base_jobs_per_user);
        assert_eq!(s.prefetch_threads, cfg.base_prefetch_threads_per_user);
    }

    #[test]
    fn many_users_clamps_at_max() {
        // Use a config where a small number of users overflows the max.
        let cfg = ResourceConfig {
            base_cache_mb_per_user: 512,
            max_cache_mb: 1024,
            min_cache_mb: 128,
            base_jobs_per_user: 4,
            max_concurrent_jobs: 8,
            base_prefetch_threads_per_user: 4,
            max_prefetch_threads: 6,
        };
        let m = ResourceManager::new(cfg.clone());
        for _ in 0..10 {
            m.user_connected();
        }
        let s = m.snapshot();
        assert_eq!(s.active_users, 10);
        // 10 * 512 = 5120 MB > max 1024 → clamped
        assert_eq!(s.cache_budget_mb, cfg.max_cache_mb as u64);
        // 10 * 4 = 40 > max 8 → clamped
        assert_eq!(s.job_slots, cfg.max_concurrent_jobs);
        // 10 * 4 = 40 > max 6 → clamped
        assert_eq!(s.prefetch_threads, cfg.max_prefetch_threads);
    }

    // ── Connect/disconnect cycles ────────────────────────────────────────

    #[test]
    fn connect_disconnect_cycle_returns_to_min() {
        let m = mgr();
        m.user_connected();
        m.user_connected();
        assert_eq!(m.active_users(), 2);

        m.user_disconnected();
        m.user_disconnected();
        let s = m.snapshot();
        assert_eq!(s.active_users, 0);
        assert_eq!(s.cache_budget_mb, ResourceConfig::default().min_cache_mb as u64);
        assert_eq!(s.job_slots, 1);
    }

    #[test]
    fn spurious_disconnect_does_not_underflow() {
        let m = mgr();
        // Disconnect with zero users should not panic or wrap.
        m.user_disconnected();
        assert_eq!(m.active_users(), 0);
    }

    #[test]
    fn interleaved_connect_disconnect() {
        let m = mgr();
        m.user_connected();  // 1
        m.user_connected();  // 2
        m.user_disconnected(); // 1
        m.user_connected();  // 2
        assert_eq!(m.active_users(), 2);
        let s = m.snapshot();
        let cfg = ResourceConfig::default();
        assert_eq!(s.cache_budget_mb, cfg.base_cache_mb_per_user as u64 * 2);
    }

    // ── Default config ────────────────────────────────────────────────────

    #[test]
    fn default_config_has_sensible_values() {
        let cfg = ResourceConfig::default();
        assert!(cfg.min_cache_mb < cfg.max_cache_mb);
        assert!(cfg.base_cache_mb_per_user <= cfg.max_cache_mb);
        assert!(cfg.base_jobs_per_user <= cfg.max_concurrent_jobs);
        assert!(cfg.base_prefetch_threads_per_user <= cfg.max_prefetch_threads);
        assert!(cfg.min_cache_mb > 0);
        assert!(cfg.max_concurrent_jobs > 0);
        assert!(cfg.max_prefetch_threads > 0);
    }

    // ── Snapshot ─────────────────────────────────────────────────────────

    #[test]
    fn snapshot_reflects_current_state() {
        let m = mgr();
        m.user_connected();
        m.user_connected();
        m.user_connected();
        let s = m.snapshot();
        assert_eq!(s.active_users, m.active_users());
        assert_eq!(
            s.cache_budget_mb,
            m.chunk_cache_budget.load(Ordering::Acquire) / (1024 * 1024),
        );
        assert_eq!(s.job_slots, m.max_concurrent_jobs.load(Ordering::Acquire));
        assert_eq!(s.prefetch_threads, m.prefetch_threads.load(Ordering::Acquire));
    }

    #[test]
    fn snapshot_serializes_to_json() {
        let s = ResourceSnapshot {
            active_users: 3,
            cache_budget_mb: 768,
            job_slots: 6,
            prefetch_threads: 6,
        };
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("active_users"));
        assert!(json.contains("cache_budget_mb"));
    }
}
