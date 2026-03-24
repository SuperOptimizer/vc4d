/// Volume statistics and histogram computation.
///
/// All functions operate on raw byte slices with a configurable element size
/// (1 = u8, 2 = u16, 4 = f32). Values are read as little-endian.

// ---------------------------------------------------------------------------
// Element reading
// ---------------------------------------------------------------------------

#[inline]
fn read_value(data: &[u8], voxel: usize, element_size: u8) -> f64 {
    let off = voxel * element_size as usize;
    match element_size {
        1 => data[off] as f64,
        2 => u16::from_le_bytes([data[off], data[off + 1]]) as f64,
        4 => f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f64,
        _ => data[off] as f64,
    }
}

#[inline]
fn voxel_count(data: &[u8], element_size: u8) -> usize {
    data.len() / element_size as usize
}

// ---------------------------------------------------------------------------
// Histogram
// ---------------------------------------------------------------------------

/// Histogram of voxel values with summary statistics.
pub struct VolumeHistogram {
    /// Counts per bin.
    pub bins: Vec<u64>,
    /// Bin edge values (len = bins.len() + 1). `bin_edges[i]..bin_edges[i+1]` is bin i.
    pub bin_edges: Vec<f64>,
    /// Total number of voxels included.
    pub total_voxels: u64,
    /// Minimum voxel value observed.
    pub min_value: f64,
    /// Maximum voxel value observed.
    pub max_value: f64,
    /// Population mean.
    pub mean: f64,
    /// Population standard deviation.
    pub std_dev: f64,
}

/// Compute a histogram from raw voxel data.
///
/// `element_size`: bytes per voxel (1 = u8, 2 = u16, 4 = f32).
/// `num_bins`: number of histogram bins (clamped to at least 1).
///
/// When all voxels have the same value, all counts land in the single bin
/// spanning `[value, value]` and `std_dev` is 0.
pub fn compute_histogram(data: &[u8], element_size: u8, num_bins: usize) -> VolumeHistogram {
    let num_bins = num_bins.max(1);
    let n = voxel_count(data, element_size);

    if n == 0 {
        let edges = vec![0.0, 0.0];
        return VolumeHistogram {
            bins: vec![0; num_bins],
            bin_edges: edges,
            total_voxels: 0,
            min_value: 0.0,
            max_value: 0.0,
            mean: 0.0,
            std_dev: 0.0,
        };
    }

    // Single-pass: min, max, sum, sum-of-squares
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for i in 0..n {
        let v = read_value(data, i, element_size);
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
        sum += v;
        sum_sq += v * v;
    }

    let mean = sum / n as f64;
    let variance = (sum_sq / n as f64) - mean * mean;
    let std_dev = variance.max(0.0).sqrt();

    // Build bin edges
    let range = max_v - min_v;
    let bin_edges: Vec<f64> = if range == 0.0 {
        // All values identical: one degenerate bin
        (0..=num_bins).map(|i| min_v + i as f64).collect()
    } else {
        (0..=num_bins)
            .map(|i| min_v + (i as f64 / num_bins as f64) * range)
            .collect()
    };

    // Fill bins
    let mut bins = vec![0u64; num_bins];
    for i in 0..n {
        let v = read_value(data, i, element_size);
        let bin = if range == 0.0 {
            0
        } else {
            let frac = (v - min_v) / range;
            // Clamp last value into final bin
            ((frac * num_bins as f64) as usize).min(num_bins - 1)
        };
        bins[bin] += 1;
    }

    VolumeHistogram {
        bins,
        bin_edges,
        total_voxels: n as u64,
        min_value: min_v,
        max_value: max_v,
        mean,
        std_dev,
    }
}

/// Suggest a window (width) and level (center) from the histogram using
/// percentile-based windowing.
///
/// `low_pct` and `high_pct` are in [0, 100]. Returns `(window, level)` as f32.
/// Window = high_value - low_value; level = (high_value + low_value) / 2.
pub fn auto_window_level(hist: &VolumeHistogram, low_pct: f64, high_pct: f64) -> (f32, f32) {
    let low_pct  = low_pct.clamp(0.0, 100.0);
    let high_pct = high_pct.clamp(0.0, 100.0);

    if hist.total_voxels == 0 {
        return (1.0, 0.5);
    }

    let low_val  = percentile_from_hist(hist, low_pct);
    let high_val = percentile_from_hist(hist, high_pct);

    let window = (high_val - low_val).max(1e-6) as f32;
    let level  = ((high_val + low_val) / 2.0) as f32;
    (window, level)
}

/// Interpolate the value at a given percentile from a histogram.
fn percentile_from_hist(hist: &VolumeHistogram, pct: f64) -> f64 {
    let target = (pct / 100.0 * hist.total_voxels as f64).round() as u64;
    let mut cumulative = 0u64;
    for (i, &count) in hist.bins.iter().enumerate() {
        cumulative += count;
        if cumulative >= target || i + 1 == hist.bins.len() {
            // Interpolate within this bin
            let lo = hist.bin_edges[i];
            let hi = hist.bin_edges[i + 1];
            return (lo + hi) / 2.0;
        }
    }
    hist.max_value
}

// ---------------------------------------------------------------------------
// Region statistics
// ---------------------------------------------------------------------------

/// Detailed statistics for a volume region.
pub struct RegionStats {
    pub voxel_count: u64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub median: f64,
    /// [p1, p25, p50, p75, p99]
    pub percentiles: [f64; 5],
}

/// Compute detailed statistics for a raw byte region.
///
/// Computes exact percentiles by sorting a copy of the values.
/// For large volumes, consider sampling before calling this.
pub fn compute_region_stats(data: &[u8], element_size: u8) -> RegionStats {
    let n = voxel_count(data, element_size);

    if n == 0 {
        return RegionStats {
            voxel_count: 0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std_dev: 0.0,
            median: 0.0,
            percentiles: [0.0; 5],
        };
    }

    // Collect all values
    let mut values: Vec<f64> = (0..n).map(|i| read_value(data, i, element_size)).collect();

    // Stats via single pass
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &values {
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
        sum += v;
        sum_sq += v * v;
    }
    let mean = sum / n as f64;
    let variance = (sum_sq / n as f64) - mean * mean;
    let std_dev = variance.max(0.0).sqrt();

    // Sort for exact percentiles
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let pct = |p: f64| -> f64 {
        if n == 1 { return values[0]; }
        let idx_f = p / 100.0 * (n - 1) as f64;
        let lo = idx_f.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = idx_f - lo as f64;
        values[lo] * (1.0 - frac) + values[hi] * frac
    };

    let median = pct(50.0);
    let percentiles = [pct(1.0), pct(25.0), pct(50.0), pct(75.0), pct(99.0)];

    RegionStats {
        voxel_count: n as u64,
        min: min_v,
        max: max_v,
        mean,
        std_dev,
        median,
        percentiles,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // Histogram
    // -----------------------------------------------------------------------

    #[test]
    fn histogram_bin_counts_sum_to_total() {
        let data: Vec<u8> = (0u8..=255).collect();
        let hist = compute_histogram(&data, 1, 16);
        let bin_sum: u64 = hist.bins.iter().sum();
        assert_eq!(bin_sum, hist.total_voxels);
        assert_eq!(hist.total_voxels, 256);
    }

    #[test]
    fn histogram_correct_min_max() {
        let data: Vec<u8> = vec![10, 50, 200, 100, 5];
        let hist = compute_histogram(&data, 1, 8);
        assert_eq!(hist.min_value, 5.0);
        assert_eq!(hist.max_value, 200.0);
    }

    #[test]
    fn histogram_correct_mean() {
        // Mean of 0,1,2,3,4 = 2.0
        let data: Vec<u8> = vec![0, 1, 2, 3, 4];
        let hist = compute_histogram(&data, 1, 4);
        assert!((hist.mean - 2.0).abs() < 1e-10, "mean={}", hist.mean);
    }

    #[test]
    fn histogram_correct_std_dev() {
        // Population std of [0,2,4] = sqrt(8/3) ≈ 1.633
        let data: Vec<u8> = vec![0, 2, 4];
        let hist = compute_histogram(&data, 1, 4);
        let expected = (8.0f64 / 3.0).sqrt();
        assert!(
            (hist.std_dev - expected).abs() < 1e-6,
            "std_dev={} expected={expected}", hist.std_dev
        );
    }

    #[test]
    fn histogram_uniform_data_one_bin() {
        let data = vec![42u8; 100];
        let hist = compute_histogram(&data, 1, 8);
        assert_eq!(hist.min_value, 42.0);
        assert_eq!(hist.max_value, 42.0);
        assert_eq!(hist.std_dev, 0.0);
        // All 100 counts must land somewhere (in first bin for uniform data)
        let bin_sum: u64 = hist.bins.iter().sum();
        assert_eq!(bin_sum, 100);
    }

    #[test]
    fn histogram_bin_edges_count() {
        let data: Vec<u8> = (0u8..100).collect();
        let hist = compute_histogram(&data, 1, 10);
        assert_eq!(hist.bin_edges.len(), 11); // num_bins + 1
        assert_eq!(hist.bins.len(), 10);
    }

    #[test]
    fn histogram_u16_values() {
        // Two u16 values: 0x0000 and 0xFFFF
        let data: Vec<u8> = vec![0x00, 0x00, 0xFF, 0xFF];
        let hist = compute_histogram(&data, 2, 4);
        assert_eq!(hist.min_value, 0.0);
        assert_eq!(hist.max_value, 65535.0);
        assert_eq!(hist.total_voxels, 2);
        assert!((hist.mean - 32767.5).abs() < 1.0, "mean={}", hist.mean);
    }

    #[test]
    fn histogram_empty_data() {
        let hist = compute_histogram(&[], 1, 8);
        assert_eq!(hist.total_voxels, 0);
        let bin_sum: u64 = hist.bins.iter().sum();
        assert_eq!(bin_sum, 0);
    }

    // -----------------------------------------------------------------------
    // auto_window_level
    // -----------------------------------------------------------------------

    #[test]
    fn auto_window_level_uniform_data() {
        let data = vec![128u8; 256];
        let hist = compute_histogram(&data, 1, 8);
        let (window, level) = auto_window_level(&hist, 1.0, 99.0);
        // Uniform: window should be small, level near 128
        assert!(window >= 0.0, "window={window}");
        assert!((level - 128.0).abs() < 5.0, "level={level}");
    }

    #[test]
    fn auto_window_level_full_range() {
        // 0..=255 uniform: 1st pct ≈ 2.55, 99th pct ≈ 252.45
        let data: Vec<u8> = (0u8..=255).collect();
        let hist = compute_histogram(&data, 1, 64);
        let (window, level) = auto_window_level(&hist, 1.0, 99.0);
        // Window should be large, level near 128
        assert!(window > 200.0, "window={window} should be large for 0..255");
        assert!((level - 128.0).abs() < 15.0, "level={level}");
    }

    #[test]
    fn auto_window_level_low_greater_than_high_clamped() {
        let data: Vec<u8> = (0u8..=255).collect();
        let hist = compute_histogram(&data, 1, 8);
        // Inverted percentiles: should clamp to valid range
        let (window, _level) = auto_window_level(&hist, 99.0, 1.0);
        assert!(window >= 0.0); // result may be degenerate but shouldn't panic
    }

    #[test]
    fn auto_window_level_empty_histogram() {
        let hist = compute_histogram(&[], 1, 8);
        let (window, level) = auto_window_level(&hist, 1.0, 99.0);
        assert!(window > 0.0);
        assert!(level >= 0.0);
    }

    // -----------------------------------------------------------------------
    // RegionStats
    // -----------------------------------------------------------------------

    #[test]
    fn region_stats_known_values() {
        // [0, 1, 2, 3, 4] → mean=2, std=sqrt(2)
        let data: Vec<u8> = vec![0, 1, 2, 3, 4];
        let stats = compute_region_stats(&data, 1);
        assert_eq!(stats.voxel_count, 5);
        assert_eq!(stats.min, 0.0);
        assert_eq!(stats.max, 4.0);
        assert!((stats.mean - 2.0).abs() < 1e-10, "mean={}", stats.mean);
        let expected_std = 2.0f64.sqrt();
        assert!(
            (stats.std_dev - expected_std).abs() < 1e-6,
            "std_dev={} expected={expected_std}", stats.std_dev
        );
    }

    #[test]
    fn region_stats_median_odd_count() {
        let data: Vec<u8> = vec![3, 1, 4, 1, 5];
        let stats = compute_region_stats(&data, 1);
        // Sorted: [1,1,3,4,5] → median=3
        assert!((stats.median - 3.0).abs() < 1e-10, "median={}", stats.median);
    }

    #[test]
    fn region_stats_median_even_count() {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let stats = compute_region_stats(&data, 1);
        // Sorted: [1,2,3,4] → median=2.5
        assert!((stats.median - 2.5).abs() < 1e-10, "median={}", stats.median);
    }

    #[test]
    fn region_stats_percentiles_ordered() {
        let data: Vec<u8> = (0u8..=100).collect();
        let stats = compute_region_stats(&data, 1);
        let [p1, p25, p50, p75, p99] = stats.percentiles;
        assert!(p1  <= p25, "p1={p1} p25={p25}");
        assert!(p25 <= p50, "p25={p25} p50={p50}");
        assert!(p50 <= p75, "p50={p50} p75={p75}");
        assert!(p75 <= p99, "p75={p75} p99={p99}");
    }

    #[test]
    fn region_stats_percentiles_values() {
        // 101 voxels 0..=100: p1=1, p25=25, p50=50, p75=75, p99=99
        let data: Vec<u8> = (0u8..=100).collect();
        let stats = compute_region_stats(&data, 1);
        let [p1, p25, p50, p75, p99] = stats.percentiles;
        assert!((p1  - 1.0).abs()  < 1.5, "p1={p1}");
        assert!((p25 - 25.0).abs() < 1.5, "p25={p25}");
        assert!((p50 - 50.0).abs() < 1.5, "p50={p50}");
        assert!((p75 - 75.0).abs() < 1.5, "p75={p75}");
        assert!((p99 - 99.0).abs() < 1.5, "p99={p99}");
    }

    #[test]
    fn region_stats_empty_data() {
        let stats = compute_region_stats(&[], 1);
        assert_eq!(stats.voxel_count, 0);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.std_dev, 0.0);
    }

    #[test]
    fn region_stats_single_voxel() {
        let data = vec![77u8];
        let stats = compute_region_stats(&data, 1);
        assert_eq!(stats.voxel_count, 1);
        assert_eq!(stats.min, 77.0);
        assert_eq!(stats.max, 77.0);
        assert_eq!(stats.mean, 77.0);
        assert_eq!(stats.std_dev, 0.0);
        assert_eq!(stats.median, 77.0);
        for &p in &stats.percentiles {
            assert_eq!(p, 77.0);
        }
    }

    #[test]
    fn region_stats_u16_data() {
        // Two u16 values: 1000 and 3000
        let v1 = 1000u16.to_le_bytes();
        let v2 = 3000u16.to_le_bytes();
        let data = [v1[0], v1[1], v2[0], v2[1]];
        let stats = compute_region_stats(&data, 2);
        assert_eq!(stats.voxel_count, 2);
        assert_eq!(stats.min, 1000.0);
        assert_eq!(stats.max, 3000.0);
        assert!((stats.mean - 2000.0).abs() < 1e-6, "mean={}", stats.mean);
        assert!((stats.median - 2000.0).abs() < 1.0, "median={}", stats.median);
    }
}
