/// Point collections for anchors, corrections, and annotations.
///
/// Annotators place seed points to guide segmentation. Points live in
/// named collections (e.g., "anchors", "corrections", "fiber markers").

use crate::{
    error::{Result, Vc4dError},
    surface::Surface,
};

// ---------------------------------------------------------------------------
// AnnotatedPoint / PointCollection
// ---------------------------------------------------------------------------

/// A single annotated 3D point.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AnnotatedPoint {
    pub id: u64,
    pub position: [f32; 3],
    pub collection_id: String,
    pub label: Option<String>,
    pub author: Option<String>,
    pub timestamp: u64, // unix epoch seconds
}

/// A named collection of 3D points.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PointCollection {
    pub id: String,
    pub name: String,
    pub color: [f32; 3],
    pub points: Vec<AnnotatedPoint>,
    next_id: u64,
}

impl PointCollection {
    pub fn new(id: String, name: String) -> Self {
        Self {
            id,
            name,
            color: [1.0, 1.0, 0.0], // default: yellow
            points: Vec::new(),
            next_id: 1,
        }
    }

    /// Add a point at `position` and return its assigned id.
    pub fn add_point(&mut self, position: [f32; 3]) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.points.push(AnnotatedPoint {
            id,
            position,
            collection_id: self.id.clone(),
            label: None,
            author: None,
            timestamp: 0,
        });
        id
    }

    /// Remove the point with the given id. Returns `true` if found and removed.
    pub fn remove_point(&mut self, id: u64) -> bool {
        if let Some(pos) = self.points.iter().position(|p| p.id == id) {
            self.points.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Find the nearest point within `max_distance` of `position`.
    /// Returns `None` if the collection is empty or all points are farther than `max_distance`.
    pub fn find_nearest(&self, position: [f32; 3], max_distance: f32) -> Option<&AnnotatedPoint> {
        let max_dist_sq = max_distance * max_distance;
        self.points
            .iter()
            .map(|p| {
                let dx = p.position[0] - position[0];
                let dy = p.position[1] - position[1];
                let dz = p.position[2] - position[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                (dist_sq, p)
            })
            .filter(|(dist_sq, _)| *dist_sq <= max_dist_sq)
            .min_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, p)| p)
    }

    /// Serialize to JSON bytes.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Deserialize from JSON bytes.
    pub fn from_json(data: &[u8]) -> Result<Self> {
        serde_json::from_slice(data).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Correction / CorrectionSet
// ---------------------------------------------------------------------------

/// A displacement correction: "the surface vertex at (grid_row, grid_col)
/// should be at `target_position` in world space."
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Correction {
    pub grid_row: u32,
    pub grid_col: u32,
    pub target_position: [f32; 3],
}

/// Collection of corrections for a surface.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CorrectionSet {
    pub corrections: Vec<Correction>,
}

impl CorrectionSet {
    /// Add (or replace) a correction at (row, col).
    pub fn add(&mut self, row: u32, col: u32, target: [f32; 3]) {
        // Replace if one already exists at this grid location.
        if let Some(existing) = self.corrections.iter_mut().find(|c| c.grid_row == row && c.grid_col == col) {
            existing.target_position = target;
        } else {
            self.corrections.push(Correction { grid_row: row, grid_col: col, target_position: target });
        }
    }

    /// Remove the correction nearest to (row, col) in grid space.
    /// Returns `true` if one was found and removed.
    pub fn remove_nearest(&mut self, row: u32, col: u32) -> bool {
        if self.corrections.is_empty() {
            return false;
        }
        let idx = self.corrections
            .iter()
            .enumerate()
            .min_by_key(|(_, c)| {
                let dr = c.grid_row as i64 - row as i64;
                let dc = c.grid_col as i64 - col as i64;
                dr * dr + dc * dc
            })
            .map(|(i, _)| i)
            .unwrap();
        self.corrections.swap_remove(idx);
        true
    }

    /// Apply all corrections to the surface: set each referenced vertex
    /// to its target position. Out-of-bounds corrections are silently skipped.
    pub fn apply_to_surface(&self, surface: &mut Surface) {
        for c in &self.corrections {
            let r = c.grid_row as usize;
            let col = c.grid_col as usize;
            if r < surface.rows() && col < surface.cols() {
                let [x, y, z] = c.target_position;
                surface.grid[[r, col]] = Some(nalgebra::Vector3::new(x, y, z));
            }
        }
    }

    /// Serialize to JSON bytes.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Deserialize from JSON bytes.
    pub fn from_json(data: &[u8]) -> Result<Self> {
        serde_json::from_slice(data).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    fn make_collection() -> PointCollection {
        PointCollection::new("col-1".into(), "Test".into())
    }

    // --- PointCollection ---

    #[test]
    fn add_remove_points() {
        let mut col = make_collection();
        let id1 = col.add_point([1.0, 2.0, 3.0]);
        let id2 = col.add_point([4.0, 5.0, 6.0]);
        assert_eq!(col.points.len(), 2);

        assert!(col.remove_point(id1));
        assert_eq!(col.points.len(), 1);
        assert_eq!(col.points[0].id, id2);

        // Removing a non-existent id returns false
        assert!(!col.remove_point(id1));
    }

    #[test]
    fn add_point_ids_are_unique() {
        let mut col = make_collection();
        let ids: Vec<u64> = (0..10).map(|_| col.add_point([0.0, 0.0, 0.0])).collect();
        let mut deduped = ids.clone();
        deduped.sort_unstable();
        deduped.dedup();
        assert_eq!(ids.len(), deduped.len(), "ids must be unique");
    }

    #[test]
    fn find_nearest_returns_closest() {
        let mut col = make_collection();
        col.add_point([0.0, 0.0, 0.0]);
        col.add_point([10.0, 0.0, 0.0]);
        col.add_point([3.0, 0.0, 0.0]);

        let found = col.find_nearest([2.5, 0.0, 0.0], 5.0);
        assert!(found.is_some());
        assert_eq!(found.unwrap().position, [3.0, 0.0, 0.0]);
    }

    #[test]
    fn find_nearest_none_when_too_far() {
        let mut col = make_collection();
        col.add_point([100.0, 0.0, 0.0]);

        let found = col.find_nearest([0.0, 0.0, 0.0], 5.0);
        assert!(found.is_none());
    }

    #[test]
    fn find_nearest_empty_collection() {
        let col = make_collection();
        assert!(col.find_nearest([0.0, 0.0, 0.0], 100.0).is_none());
    }

    #[test]
    fn collection_json_roundtrip() {
        let mut col = make_collection();
        let id = col.add_point([1.0, 2.0, 3.0]);
        col.points[0].label = Some("anchor".into());
        col.points[0].author = Some("user1".into());

        let json = col.to_json().unwrap();
        let recovered = PointCollection::from_json(&json).unwrap();

        assert_eq!(recovered.id, col.id);
        assert_eq!(recovered.name, col.name);
        assert_eq!(recovered.points.len(), 1);
        assert_eq!(recovered.points[0].id, id);
        assert_eq!(recovered.points[0].position, [1.0, 2.0, 3.0]);
        assert_eq!(recovered.points[0].label, Some("anchor".into()));
    }

    #[test]
    fn empty_collection_json_roundtrip() {
        let col = make_collection();
        let json = col.to_json().unwrap();
        let recovered = PointCollection::from_json(&json).unwrap();
        assert_eq!(recovered.points.len(), 0);
        assert_eq!(recovered.id, col.id);
    }

    #[test]
    fn from_json_bad_data_returns_error() {
        let result = PointCollection::from_json(b"not json");
        assert!(result.is_err());
    }

    // --- CorrectionSet ---

    #[test]
    fn add_and_remove_correction() {
        let mut cs = CorrectionSet::default();
        cs.add(5, 10, [1.0, 2.0, 3.0]);
        assert_eq!(cs.corrections.len(), 1);

        assert!(cs.remove_nearest(5, 10));
        assert!(cs.corrections.is_empty());
    }

    #[test]
    fn add_replaces_existing_at_same_location() {
        let mut cs = CorrectionSet::default();
        cs.add(1, 2, [0.0, 0.0, 0.0]);
        cs.add(1, 2, [9.0, 9.0, 9.0]);
        assert_eq!(cs.corrections.len(), 1);
        assert_eq!(cs.corrections[0].target_position, [9.0, 9.0, 9.0]);
    }

    #[test]
    fn remove_nearest_picks_closest_in_grid() {
        let mut cs = CorrectionSet::default();
        cs.add(0, 0, [0.0, 0.0, 0.0]);
        cs.add(10, 10, [1.0, 1.0, 1.0]);

        // Remove nearest to (1,1) — should remove (0,0)
        assert!(cs.remove_nearest(1, 1));
        assert_eq!(cs.corrections.len(), 1);
        assert_eq!(cs.corrections[0].grid_row, 10);
    }

    #[test]
    fn remove_nearest_empty_returns_false() {
        let mut cs = CorrectionSet::default();
        assert!(!cs.remove_nearest(0, 0));
    }

    #[test]
    fn apply_to_surface_sets_vertices() {
        let mut surface = Surface::new(4, 4, "s1".into(), "test".into());
        let mut cs = CorrectionSet::default();
        cs.add(1, 2, [5.0, 6.0, 7.0]);
        cs.add(3, 3, [8.0, 9.0, 10.0]);
        cs.apply_to_surface(&mut surface);

        let v = surface.grid[[1, 2]].unwrap();
        assert!((v.x - 5.0).abs() < 1e-6);
        assert!((v.y - 6.0).abs() < 1e-6);
        assert!((v.z - 7.0).abs() < 1e-6);

        let v2 = surface.grid[[3, 3]].unwrap();
        assert!((v2.x - 8.0).abs() < 1e-6);
    }

    #[test]
    fn apply_to_surface_out_of_bounds_skipped() {
        let mut surface = Surface::new(2, 2, "s1".into(), "test".into());
        let mut cs = CorrectionSet::default();
        cs.add(99, 99, [1.0, 2.0, 3.0]); // out of bounds
        // Should not panic
        cs.apply_to_surface(&mut surface);
        // All cells remain None
        assert!(surface.grid.iter().all(|v| v.is_none()));
    }

    #[test]
    fn correction_set_json_roundtrip() {
        let mut cs = CorrectionSet::default();
        cs.add(1, 2, [3.0, 4.0, 5.0]);
        cs.add(6, 7, [8.0, 9.0, 10.0]);

        let json = cs.to_json().unwrap();
        let recovered = CorrectionSet::from_json(&json).unwrap();

        assert_eq!(recovered.corrections.len(), 2);
        assert_eq!(recovered.corrections[0].grid_row, 1);
        assert_eq!(recovered.corrections[0].target_position, [3.0, 4.0, 5.0]);
    }

    #[test]
    fn empty_correction_set_json_roundtrip() {
        let cs = CorrectionSet::default();
        let json = cs.to_json().unwrap();
        let recovered = CorrectionSet::from_json(&json).unwrap();
        assert!(recovered.corrections.is_empty());
    }
}
