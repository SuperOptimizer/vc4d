/// A single chunk fetch measurement.
struct BandwidthSample {
    bytes: usize,
    duration_ms: f64,
    #[allow(dead_code)]
    timestamp: f64,
}

/// Tracks network performance and adapts quality settings.
pub struct BandwidthAdapter {
    samples: Vec<BandwidthSample>,
    max_samples: usize,

    /// Pyramid level to request (0 = full res, higher = coarser).
    pub target_level: u8,
    /// How many chunks ahead to prefetch.
    pub prefetch_radius: u32,
    /// Fraction of C4D stream to use for progressive rendering (0.0–1.0).
    pub progressive_truncation: f32,
}

// Thresholds (bytes/sec)
const FAST_BW: f64 = 5_000_000.0; // 5 MB/s — full res, large prefetch
const SLOW_BW: f64 = 500_000.0; // 500 KB/s — drop to coarser level
const MIN_SAMPLES: usize = 2; // need at least this many to adapt

impl BandwidthAdapter {
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
            max_samples: 20,
            target_level: 0,
            prefetch_radius: 2,
            progressive_truncation: 1.0,
        }
    }

    /// Record a completed chunk fetch.
    pub fn record_fetch(&mut self, bytes: usize, duration_ms: f64, now: f64) {
        if self.samples.len() >= self.max_samples {
            self.samples.remove(0);
        }
        self.samples.push(BandwidthSample { bytes, duration_ms, timestamp: now });
    }

    /// Estimated bandwidth in bytes/sec from recent samples.
    /// Returns 0.0 if no samples.
    pub fn estimated_bandwidth(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let total_bytes: usize = self.samples.iter().map(|s| s.bytes).sum();
        let total_ms: f64 = self.samples.iter().map(|s| s.duration_ms).sum();
        if total_ms <= 0.0 {
            return 0.0;
        }
        total_bytes as f64 / (total_ms / 1000.0)
    }

    /// Estimated RTT in milliseconds (average duration across samples).
    /// Returns 0.0 if no samples.
    pub fn estimated_rtt(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let total_ms: f64 = self.samples.iter().map(|s| s.duration_ms).sum();
        total_ms / self.samples.len() as f64
    }

    /// Adapt settings based on recent measurements.
    /// No-ops if too few samples to be confident.
    pub fn adapt(&mut self) {
        if self.samples.len() < MIN_SAMPLES {
            return;
        }
        let bw = self.estimated_bandwidth();
        if bw >= FAST_BW {
            self.target_level = 0;
            self.prefetch_radius = 4;
            self.progressive_truncation = 1.0;
        } else if bw >= SLOW_BW {
            self.target_level = 1;
            self.prefetch_radius = 2;
            self.progressive_truncation = 0.75;
        } else {
            // Very slow — coarser level, minimal prefetch, aggressive truncation
            self.target_level = 2;
            self.prefetch_radius = 1;
            self.progressive_truncation = 0.5;
        }
    }

    /// True if bandwidth is above the fast threshold.
    pub fn is_fast(&self) -> bool {
        self.samples.len() >= MIN_SAMPLES && self.estimated_bandwidth() >= FAST_BW
    }

    /// True if bandwidth is below the slow threshold.
    pub fn is_slow(&self) -> bool {
        self.samples.len() >= MIN_SAMPLES && self.estimated_bandwidth() < SLOW_BW
    }
}

impl Default for BandwidthAdapter {
    fn default() -> Self {
        Self::new()
    }
}

// Target FPS thresholds
const TARGET_FPS: f64 = 60.0;
const SLOW_FPS: f64 = 30.0;

/// Tracks render frame times and adapts quality settings.
pub struct FrameAdapter {
    frame_times: Vec<f64>, // last N frame times in ms
    max_samples: usize,

    pub reduce_resolution: bool,
    pub skip_overlays: bool,
    pub skip_postprocess: bool,
}

impl FrameAdapter {
    pub fn new() -> Self {
        Self {
            frame_times: Vec::new(),
            max_samples: 30,
            reduce_resolution: false,
            skip_overlays: false,
            skip_postprocess: false,
        }
    }

    pub fn record_frame(&mut self, frame_time_ms: f64) {
        if self.frame_times.len() >= self.max_samples {
            self.frame_times.remove(0);
        }
        self.frame_times.push(frame_time_ms);
    }

    /// Average FPS based on recorded frame times.
    /// Returns 0.0 if no samples.
    pub fn average_fps(&self) -> f64 {
        if self.frame_times.is_empty() {
            return 0.0;
        }
        let avg_ms = self.frame_times.iter().sum::<f64>() / self.frame_times.len() as f64;
        if avg_ms <= 0.0 {
            return 0.0;
        }
        1000.0 / avg_ms
    }

    /// Adapt quality flags based on average FPS.
    pub fn adapt(&mut self) {
        if self.frame_times.len() < 2 {
            return;
        }
        let fps = self.average_fps();
        if fps >= TARGET_FPS {
            // Fast enough — full quality
            self.reduce_resolution = false;
            self.skip_overlays = false;
            self.skip_postprocess = false;
        } else if fps >= SLOW_FPS {
            // Moderate — drop postprocessing only
            self.reduce_resolution = false;
            self.skip_overlays = false;
            self.skip_postprocess = true;
        } else {
            // Too slow — reduce everything
            self.reduce_resolution = true;
            self.skip_overlays = true;
            self.skip_postprocess = true;
        }
    }
}

impl Default for FrameAdapter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // --- BandwidthAdapter: empty state ---

    #[test]
    fn empty_bandwidth_is_zero() {
        let a = BandwidthAdapter::new();
        assert_eq!(a.estimated_bandwidth(), 0.0);
    }

    #[test]
    fn empty_rtt_is_zero() {
        let a = BandwidthAdapter::new();
        assert_eq!(a.estimated_rtt(), 0.0);
    }

    #[test]
    fn empty_is_not_fast_or_slow() {
        let a = BandwidthAdapter::new();
        assert!(!a.is_fast());
        assert!(!a.is_slow());
    }

    #[test]
    fn new_defaults() {
        let a = BandwidthAdapter::new();
        assert_eq!(a.target_level, 0);
        assert_eq!(a.prefetch_radius, 2);
        assert!((a.progressive_truncation - 1.0).abs() < f32::EPSILON);
    }

    // --- BandwidthAdapter: record_fetch + estimates ---

    #[test]
    fn single_fetch_bandwidth() {
        let mut a = BandwidthAdapter::new();
        // 1 MB in 200ms → 5 MB/s
        a.record_fetch(1_000_000, 200.0, 0.0);
        let bw = a.estimated_bandwidth();
        assert!((bw - 5_000_000.0).abs() < 1.0, "bw={bw}");
    }

    #[test]
    fn single_fetch_rtt() {
        let mut a = BandwidthAdapter::new();
        a.record_fetch(100, 50.0, 0.0);
        assert!((a.estimated_rtt() - 50.0).abs() < 1e-9);
    }

    #[test]
    fn multiple_fetches_averaged() {
        let mut a = BandwidthAdapter::new();
        // Two equal fetches: 500 KB in 100ms each → 5 MB/s total
        a.record_fetch(500_000, 100.0, 0.0);
        a.record_fetch(500_000, 100.0, 100.0);
        let bw = a.estimated_bandwidth();
        assert!((bw - 5_000_000.0).abs() < 1.0, "bw={bw}");
    }

    #[test]
    fn samples_capped_at_max() {
        let mut a = BandwidthAdapter::new();
        for i in 0..25 {
            a.record_fetch(100, 10.0, i as f64);
        }
        assert_eq!(a.samples.len(), a.max_samples);
    }

    // --- BandwidthAdapter: adapt ---

    fn make_fast_adapter() -> BandwidthAdapter {
        let mut a = BandwidthAdapter::new();
        // 10 MB in 1000ms → 10 MB/s (above FAST_BW)
        for i in 0..5 {
            a.record_fetch(10_000_000, 1000.0, i as f64 * 1100.0);
        }
        a
    }

    fn make_slow_adapter() -> BandwidthAdapter {
        let mut a = BandwidthAdapter::new();
        // 50 KB in 1000ms → 50 KB/s (below SLOW_BW)
        for i in 0..5 {
            a.record_fetch(50_000, 1000.0, i as f64 * 1100.0);
        }
        a
    }

    fn make_medium_adapter() -> BandwidthAdapter {
        let mut a = BandwidthAdapter::new();
        // 1 MB in 1000ms → 1 MB/s (between SLOW_BW and FAST_BW)
        for i in 0..5 {
            a.record_fetch(1_000_000, 1000.0, i as f64 * 1100.0);
        }
        a
    }

    #[test]
    fn fast_bandwidth_is_fast() {
        let a = make_fast_adapter();
        assert!(a.is_fast());
        assert!(!a.is_slow());
    }

    #[test]
    fn slow_bandwidth_is_slow() {
        let a = make_slow_adapter();
        assert!(a.is_slow());
        assert!(!a.is_fast());
    }

    #[test]
    fn fast_adapt_sets_level_zero() {
        let mut a = make_fast_adapter();
        a.adapt();
        assert_eq!(a.target_level, 0);
        assert!(a.prefetch_radius >= 3);
        assert!((a.progressive_truncation - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn slow_adapt_sets_high_level() {
        let mut a = make_slow_adapter();
        a.adapt();
        assert!(a.target_level >= 2, "expected level ≥ 2, got {}", a.target_level);
        assert_eq!(a.prefetch_radius, 1);
        assert!(a.progressive_truncation <= 0.5);
    }

    #[test]
    fn medium_adapt_sets_intermediate_level() {
        let mut a = make_medium_adapter();
        a.adapt();
        assert_eq!(a.target_level, 1);
        assert_eq!(a.prefetch_radius, 2);
    }

    #[test]
    fn adapt_no_op_with_single_sample() {
        let mut a = BandwidthAdapter::new();
        a.record_fetch(50_000, 1000.0, 0.0);
        let level_before = a.target_level;
        a.adapt();
        assert_eq!(a.target_level, level_before); // unchanged — too few samples
    }

    // --- FrameAdapter: empty state ---

    #[test]
    fn empty_fps_is_zero() {
        let fa = FrameAdapter::new();
        assert_eq!(fa.average_fps(), 0.0);
    }

    #[test]
    fn new_frame_adapter_full_quality() {
        let fa = FrameAdapter::new();
        assert!(!fa.reduce_resolution);
        assert!(!fa.skip_overlays);
        assert!(!fa.skip_postprocess);
    }

    // --- FrameAdapter: record + fps ---

    #[test]
    fn fps_from_16ms_frames() {
        let mut fa = FrameAdapter::new();
        for _ in 0..10 {
            fa.record_frame(16.667);
        }
        let fps = fa.average_fps();
        assert!((fps - 60.0).abs() < 1.0, "fps={fps}");
    }

    #[test]
    fn fps_from_33ms_frames() {
        let mut fa = FrameAdapter::new();
        for _ in 0..10 {
            fa.record_frame(33.333);
        }
        let fps = fa.average_fps();
        assert!((fps - 30.0).abs() < 1.0, "fps={fps}");
    }

    #[test]
    fn frame_samples_capped() {
        let mut fa = FrameAdapter::new();
        for _ in 0..40 {
            fa.record_frame(16.0);
        }
        assert_eq!(fa.frame_times.len(), fa.max_samples);
    }

    // --- FrameAdapter: adapt ---

    #[test]
    fn fast_frames_full_quality() {
        let mut fa = FrameAdapter::new();
        for _ in 0..10 {
            fa.record_frame(16.0); // ~62 fps
        }
        fa.adapt();
        assert!(!fa.reduce_resolution);
        assert!(!fa.skip_overlays);
        assert!(!fa.skip_postprocess);
    }

    #[test]
    fn slow_frames_reduce_all() {
        let mut fa = FrameAdapter::new();
        for _ in 0..10 {
            fa.record_frame(50.0); // ~20 fps
        }
        fa.adapt();
        assert!(fa.reduce_resolution);
        assert!(fa.skip_overlays);
        assert!(fa.skip_postprocess);
    }

    #[test]
    fn medium_frames_skip_postprocess_only() {
        let mut fa = FrameAdapter::new();
        for _ in 0..10 {
            fa.record_frame(25.0); // ~40 fps — between 30 and 60
        }
        fa.adapt();
        assert!(!fa.reduce_resolution);
        assert!(!fa.skip_overlays);
        assert!(fa.skip_postprocess);
    }

    #[test]
    fn adapt_no_op_with_single_frame() {
        let mut fa = FrameAdapter::new();
        fa.record_frame(100.0); // only 1 sample
        fa.adapt();
        // Should not change defaults — need ≥ 2 samples
        assert!(!fa.reduce_resolution);
    }

    // --- property tests ---

    proptest! {
        /// Bandwidth estimate is non-negative for any valid inputs.
        #[test]
        fn prop_bandwidth_nonnegative(
            bytes in 1usize..10_000_000,
            duration_ms in 1.0f64..10_000.0,
        ) {
            let mut a = BandwidthAdapter::new();
            a.record_fetch(bytes, duration_ms, 0.0);
            prop_assert!(a.estimated_bandwidth() >= 0.0);
        }

        /// FPS is non-negative for any positive frame time.
        #[test]
        fn prop_fps_nonnegative(frame_ms in 1.0f64..500.0) {
            let mut fa = FrameAdapter::new();
            for _ in 0..5 {
                fa.record_frame(frame_ms);
            }
            prop_assert!(fa.average_fps() >= 0.0);
        }

        /// After N fetches, samples.len() <= max_samples.
        #[test]
        fn prop_samples_never_exceed_max(n in 1usize..100) {
            let mut a = BandwidthAdapter::new();
            for i in 0..n {
                a.record_fetch(1000, 10.0, i as f64);
            }
            prop_assert!(a.samples.len() <= a.max_samples);
        }
    }
}
