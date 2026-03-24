use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, Vc4dError};

/// Label values for ink detection annotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Label {
    Background = 0,
    Ink = 1,
    NoInk = 2,
    Ignore = 255,
}

impl Label {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Background),
            1 => Some(Self::Ink),
            2 => Some(Self::NoInk),
            255 => Some(Self::Ignore),
            _ => None,
        }
    }
}

/// A 3D label volume for painting ink/no-ink annotations on volume slices.
/// Stored as a sparse map — only painted voxels consume memory.
pub struct LabelVolume {
    labels: HashMap<[u32; 3], u8>,
    shape: [u32; 3],
}

impl LabelVolume {
    pub fn new(shape: [u32; 3]) -> Self {
        Self {
            labels: HashMap::new(),
            shape,
        }
    }

    /// Paint a spherical brush stroke at a position.
    /// Voxels outside the volume bounds are silently skipped.
    pub fn paint(&mut self, center: [u32; 3], radius: u32, label: Label) {
        let r = radius as i64;
        let [cz, cy, cx] = [center[0] as i64, center[1] as i64, center[2] as i64];
        let r2 = r * r;

        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dz * dz + dy * dy + dx * dx <= r2 {
                        let z = cz + dz;
                        let y = cy + dy;
                        let x = cx + dx;
                        if z >= 0
                            && y >= 0
                            && x >= 0
                            && z < self.shape[0] as i64
                            && y < self.shape[1] as i64
                            && x < self.shape[2] as i64
                        {
                            self.labels
                                .insert([z as u32, y as u32, x as u32], label as u8);
                        }
                    }
                }
            }
        }
    }

    /// Paint along a line between two points (for drag strokes).
    /// Uses Bresenham-style stepping: samples along the longest axis.
    pub fn paint_line(&mut self, from: [u32; 3], to: [u32; 3], radius: u32, label: Label) {
        let [fz, fy, fx] = [from[0] as i64, from[1] as i64, from[2] as i64];
        let [tz, ty, tx] = [to[0] as i64, to[1] as i64, to[2] as i64];

        let dz = tz - fz;
        let dy = ty - fy;
        let dx = tx - fx;
        let steps = dz.abs().max(dy.abs()).max(dx.abs());

        if steps == 0 {
            self.paint(from, radius, label);
            return;
        }

        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let z = (fz as f64 + dz as f64 * t).round() as i64;
            let y = (fy as f64 + dy as f64 * t).round() as i64;
            let x = (fx as f64 + dx as f64 * t).round() as i64;
            // paint() handles bounds checking
            self.paint(
                [z.max(0) as u32, y.max(0) as u32, x.max(0) as u32],
                radius,
                label,
            );
        }
    }

    /// Get label at a voxel. Returns `None` if unpainted.
    pub fn get(&self, pos: [u32; 3]) -> Option<Label> {
        self.labels.get(&pos).and_then(|&v| Label::from_u8(v))
    }

    /// Get all painted voxels as a flat mask for a given z-slice.
    /// Returns a `width * height` u8 array (row-major) where 0 = unpainted.
    pub fn slice_mask(&self, z: u32) -> Vec<u8> {
        let h = self.shape[1] as usize;
        let w = self.shape[2] as usize;
        let mut mask = vec![0u8; w * h];
        for (&[vz, vy, vx], &val) in &self.labels {
            if vz == z {
                let idx = vy as usize * w + vx as usize;
                if idx < mask.len() {
                    mask[idx] = val;
                }
            }
        }
        mask
    }

    /// Count painted voxels per label.
    pub fn stats(&self) -> HashMap<Label, usize> {
        let mut counts: HashMap<Label, usize> = HashMap::new();
        for &v in self.labels.values() {
            if let Some(label) = Label::from_u8(v) {
                *counts.entry(label).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Export painted region as a dense u8 array for ML training.
    /// `bbox_min` and `bbox_max` are inclusive on min, exclusive on max.
    /// Unpainted voxels are 0.
    pub fn export_dense(&self, bbox_min: [u32; 3], bbox_max: [u32; 3]) -> Vec<u8> {
        let sz = (bbox_max[0].saturating_sub(bbox_min[0])) as usize;
        let sy = (bbox_max[1].saturating_sub(bbox_min[1])) as usize;
        let sx = (bbox_max[2].saturating_sub(bbox_min[2])) as usize;
        let total = sz * sy * sx;
        if total == 0 {
            return Vec::new();
        }
        let mut out = vec![0u8; total];
        for (&[vz, vy, vx], &val) in &self.labels {
            if vz >= bbox_min[0]
                && vy >= bbox_min[1]
                && vx >= bbox_min[2]
                && vz < bbox_max[0]
                && vy < bbox_max[1]
                && vx < bbox_max[2]
            {
                let iz = (vz - bbox_min[0]) as usize;
                let iy = (vy - bbox_min[1]) as usize;
                let ix = (vx - bbox_min[2]) as usize;
                out[iz * sy * sx + iy * sx + ix] = val;
            }
        }
        out
    }

    /// Serialize to compact binary (sparse format).
    ///
    /// Format: `magic(4) | shape(12) | count(4) | entries(count * 13)`
    /// Each entry: `z(4) y(4) x(4) label(1)` — all little-endian.
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.labels.len() as u32;
        let mut out = Vec::with_capacity(20 + count as usize * 13);
        out.extend_from_slice(b"LBL\x01");
        for &dim in &self.shape {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&count.to_le_bytes());
        for (&[z, y, x], &val) in &self.labels {
            out.extend_from_slice(&z.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
            out.push(val);
        }
        out
    }

    /// Deserialize from compact binary produced by [`to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 20 {
            return Err(Vc4dError::Serialization(
                "label volume data too short".into(),
            ));
        }
        if &data[0..4] != b"LBL\x01" {
            return Err(Vc4dError::Serialization(
                "bad magic bytes for label volume".into(),
            ));
        }
        let shape = [
            u32::from_le_bytes(data[4..8].try_into().unwrap()),
            u32::from_le_bytes(data[8..12].try_into().unwrap()),
            u32::from_le_bytes(data[12..16].try_into().unwrap()),
        ];
        let count = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        let needed = 20 + count * 13;
        if data.len() < needed {
            return Err(Vc4dError::Serialization(format!(
                "label volume truncated: need {needed}, got {}",
                data.len()
            )));
        }
        let mut labels = HashMap::with_capacity(count);
        for i in 0..count {
            let off = 20 + i * 13;
            let z = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let y = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
            let x = u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap());
            let val = data[off + 12];
            labels.insert([z, y, x], val);
        }
        Ok(Self { labels, shape })
    }

    /// Clear all labels.
    pub fn clear(&mut self) {
        self.labels.clear();
    }

    /// Number of painted voxels.
    pub fn painted_count(&self) -> usize {
        self.labels.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- basic get/set ---

    #[test]
    fn unpainted_voxel_returns_none() {
        let vol = LabelVolume::new([10, 10, 10]);
        assert_eq!(vol.get([5, 5, 5]), None);
    }

    #[test]
    fn paint_single_point_radius_zero() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([5, 5, 5], 0, Label::Ink);
        assert_eq!(vol.get([5, 5, 5]), Some(Label::Ink));
        assert_eq!(vol.get([5, 5, 6]), None);
    }

    #[test]
    fn paint_overwrites_existing_label() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([3, 3, 3], 0, Label::Ink);
        vol.paint([3, 3, 3], 0, Label::NoInk);
        assert_eq!(vol.get([3, 3, 3]), Some(Label::NoInk));
    }

    #[test]
    fn all_label_variants_round_trip_via_get() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        for (i, label) in [Label::Background, Label::Ink, Label::NoInk, Label::Ignore]
            .into_iter()
            .enumerate()
        {
            let pos = [0, 0, i as u32];
            vol.paint(pos, 0, label);
            assert_eq!(vol.get(pos), Some(label));
        }
    }

    // --- sphere painting ---

    #[test]
    fn paint_sphere_radius_1_correct_count() {
        let mut vol = LabelVolume::new([20, 20, 20]);
        vol.paint([10, 10, 10], 1, Label::Ink);
        // radius-1 sphere: center + 6 face neighbors = 7 voxels (l2 ≤ 1)
        assert_eq!(vol.painted_count(), 7);
    }

    #[test]
    fn paint_sphere_all_within_radius() {
        let mut vol = LabelVolume::new([30, 30, 30]);
        let center = [15u32, 15, 15];
        let radius = 3u32;
        vol.paint(center, radius, Label::Ink);
        let r2 = (radius * radius) as i64;
        for (&[z, y, x], _) in &vol.labels {
            let dz = z as i64 - center[0] as i64;
            let dy = y as i64 - center[1] as i64;
            let dx = x as i64 - center[2] as i64;
            assert!(dz * dz + dy * dy + dx * dx <= r2);
        }
    }

    #[test]
    fn paint_sphere_clamps_at_boundary() {
        let mut vol = LabelVolume::new([5, 5, 5]);
        // center at corner, radius extends out of bounds
        vol.paint([0, 0, 0], 3, Label::Ink);
        // no panics, all painted voxels must be inside shape
        for &[z, y, x] in vol.labels.keys() {
            assert!(z < 5 && y < 5 && x < 5);
        }
    }

    // --- line painting ---

    #[test]
    fn paint_line_single_point() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint_line([5, 5, 5], [5, 5, 5], 0, Label::Ink);
        assert_eq!(vol.get([5, 5, 5]), Some(Label::Ink));
        assert_eq!(vol.painted_count(), 1);
    }

    #[test]
    fn paint_line_endpoints_labeled() {
        let mut vol = LabelVolume::new([20, 20, 20]);
        vol.paint_line([2, 2, 2], [8, 2, 2], 0, Label::Ink);
        assert_eq!(vol.get([2, 2, 2]), Some(Label::Ink));
        assert_eq!(vol.get([8, 2, 2]), Some(Label::Ink));
    }

    #[test]
    fn paint_line_intermediate_points_labeled() {
        let mut vol = LabelVolume::new([20, 20, 20]);
        vol.paint_line([0, 0, 0], [10, 0, 0], 0, Label::Ink);
        // every z from 0..=10 along the line must be labeled
        for z in 0u32..=10 {
            assert_eq!(vol.get([z, 0, 0]), Some(Label::Ink), "missing z={z}");
        }
    }

    #[test]
    fn paint_line_diagonal() {
        let mut vol = LabelVolume::new([20, 20, 20]);
        vol.paint_line([0, 0, 0], [5, 5, 5], 0, Label::NoInk);
        // at least endpoints must be set
        assert_eq!(vol.get([0, 0, 0]), Some(Label::NoInk));
        assert_eq!(vol.get([5, 5, 5]), Some(Label::NoInk));
        // at least 6 intermediate points (steps = max(5,5,5) = 5 → 6 samples)
        assert!(vol.painted_count() >= 6);
    }

    // --- slice_mask ---

    #[test]
    fn slice_mask_empty_z() {
        let vol = LabelVolume::new([10, 4, 4]);
        let mask = vol.slice_mask(0);
        assert_eq!(mask.len(), 16);
        assert!(mask.iter().all(|&v| v == 0));
    }

    #[test]
    fn slice_mask_correct_position() {
        let mut vol = LabelVolume::new([10, 8, 8]);
        vol.paint([3, 2, 5], 0, Label::Ink);
        let mask = vol.slice_mask(3);
        // row-major: idx = y*width + x = 2*8 + 5 = 21
        assert_eq!(mask[21], Label::Ink as u8);
        // other slices must be zero
        assert!(vol.slice_mask(2).iter().all(|&v| v == 0));
    }

    #[test]
    fn slice_mask_dimensions() {
        let vol = LabelVolume::new([5, 7, 11]);
        let mask = vol.slice_mask(0);
        assert_eq!(mask.len(), 7 * 11);
    }

    // --- stats ---

    #[test]
    fn stats_empty_volume() {
        let vol = LabelVolume::new([10, 10, 10]);
        assert!(vol.stats().is_empty());
    }

    #[test]
    fn stats_counts_correctly() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([0, 0, 0], 0, Label::Ink);
        vol.paint([0, 0, 1], 0, Label::Ink);
        vol.paint([0, 0, 2], 0, Label::NoInk);
        let s = vol.stats();
        assert_eq!(s[&Label::Ink], 2);
        assert_eq!(s[&Label::NoInk], 1);
        assert!(!s.contains_key(&Label::Background));
    }

    // --- export_dense ---

    #[test]
    fn export_dense_empty_bbox() {
        let vol = LabelVolume::new([10, 10, 10]);
        assert!(vol.export_dense([0, 0, 0], [0, 0, 0]).is_empty());
    }

    #[test]
    fn export_dense_correct_values() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([2, 3, 4], 0, Label::Ink);
        // export bbox [2,3,4] → [3,4,5] (1x1x1)
        let dense = vol.export_dense([2, 3, 4], [3, 4, 5]);
        assert_eq!(dense.len(), 1);
        assert_eq!(dense[0], Label::Ink as u8);
    }

    #[test]
    fn export_dense_unpainted_is_zero() {
        let vol = LabelVolume::new([10, 10, 10]);
        let dense = vol.export_dense([0, 0, 0], [3, 3, 3]);
        assert_eq!(dense.len(), 27);
        assert!(dense.iter().all(|&v| v == 0));
    }

    #[test]
    fn export_dense_correct_size() {
        let vol = LabelVolume::new([20, 20, 20]);
        let dense = vol.export_dense([0, 0, 0], [4, 5, 6]);
        assert_eq!(dense.len(), 4 * 5 * 6);
    }

    #[test]
    fn export_dense_voxels_outside_bbox_excluded() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([0, 0, 0], 0, Label::Ink); // inside bbox [0,0,0]→[2,2,2]
        vol.paint([5, 5, 5], 0, Label::NoInk); // outside
        let dense = vol.export_dense([0, 0, 0], [2, 2, 2]);
        // only [0,0,0] is inside the 2x2x2 bbox
        assert_eq!(dense[0], Label::Ink as u8);
        assert!(dense[1..].iter().all(|&v| v == 0));
    }

    // --- serialization ---

    #[test]
    fn round_trip_empty() {
        let vol = LabelVolume::new([8, 16, 32]);
        let bytes = vol.to_bytes();
        let vol2 = LabelVolume::from_bytes(&bytes).unwrap();
        assert_eq!(vol2.shape, [8, 16, 32]);
        assert_eq!(vol2.painted_count(), 0);
    }

    #[test]
    fn round_trip_with_labels() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([1, 2, 3], 0, Label::Ink);
        vol.paint([4, 5, 6], 0, Label::NoInk);
        vol.paint([7, 8, 9], 0, Label::Ignore);
        let bytes = vol.to_bytes();
        let vol2 = LabelVolume::from_bytes(&bytes).unwrap();
        assert_eq!(vol2.get([1, 2, 3]), Some(Label::Ink));
        assert_eq!(vol2.get([4, 5, 6]), Some(Label::NoInk));
        assert_eq!(vol2.get([7, 8, 9]), Some(Label::Ignore));
        assert_eq!(vol2.painted_count(), vol.painted_count());
    }

    #[test]
    fn from_bytes_bad_magic_errors() {
        let mut bytes = LabelVolume::new([1, 1, 1]).to_bytes();
        bytes[0] = b'X';
        assert!(LabelVolume::from_bytes(&bytes).is_err());
    }

    #[test]
    fn from_bytes_too_short_errors() {
        assert!(LabelVolume::from_bytes(&[0u8; 5]).is_err());
    }

    #[test]
    fn from_bytes_truncated_entries_errors() {
        let vol = LabelVolume::new([10, 10, 10]);
        let mut bytes = vol.to_bytes();
        // claim 5 entries but provide no entry data
        bytes[16..20].copy_from_slice(&5u32.to_le_bytes());
        assert!(LabelVolume::from_bytes(&bytes).is_err());
    }

    // --- clear ---

    #[test]
    fn clear_empties_everything() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([5, 5, 5], 2, Label::Ink);
        assert!(vol.painted_count() > 0);
        vol.clear();
        assert_eq!(vol.painted_count(), 0);
        assert_eq!(vol.get([5, 5, 5]), None);
    }

    // --- painted_count ---

    #[test]
    fn painted_count_zero_on_new() {
        assert_eq!(LabelVolume::new([10, 10, 10]).painted_count(), 0);
    }

    #[test]
    fn painted_count_increases_with_paint() {
        let mut vol = LabelVolume::new([10, 10, 10]);
        vol.paint([0, 0, 0], 0, Label::Ink);
        vol.paint([9, 9, 9], 0, Label::NoInk);
        assert_eq!(vol.painted_count(), 2);
    }

    // --- proptest ---

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_paint_point_always_readable(
            z in 0u32..10, y in 0u32..10, x in 0u32..10,
        ) {
            let mut vol = LabelVolume::new([10, 10, 10]);
            vol.paint([z, y, x], 0, Label::Ink);
            prop_assert_eq!(vol.get([z, y, x]), Some(Label::Ink));
        }

        #[test]
        fn prop_round_trip_preserves_count(
            positions in proptest::collection::vec(
                (0u32..8, 0u32..8, 0u32..8),
                0..20usize,
            ),
        ) {
            let mut vol = LabelVolume::new([8, 8, 8]);
            for (z, y, x) in positions {
                vol.paint([z, y, x], 0, Label::Ink);
            }
            let bytes = vol.to_bytes();
            let vol2 = LabelVolume::from_bytes(&bytes).unwrap();
            prop_assert_eq!(vol.painted_count(), vol2.painted_count());
        }

        #[test]
        fn prop_export_dense_size(
            z0 in 0u32..8, y0 in 0u32..8, x0 in 0u32..8,
            dz in 0u32..4, dy in 0u32..4, dx in 0u32..4,
        ) {
            let vol = LabelVolume::new([12, 12, 12]);
            let min = [z0, y0, x0];
            let max = [z0 + dz, y0 + dy, x0 + dx];
            let dense = vol.export_dense(min, max);
            prop_assert_eq!(dense.len(), dz as usize * dy as usize * dx as usize);
        }
    }
}
