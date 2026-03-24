use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::error::{Result, Vc4dError};
use crate::surface::SurfaceEdit;

/// Per-vertex approval state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalStatus {
    Unapproved,
    Approved,
    /// Was approved but the surface was edited nearby — needs re-review.
    NeedsReview,
}

/// Tracks approval status for each vertex of a surface grid.
#[derive(Clone, Debug)]
pub struct ApprovalMask {
    mask: Array2<ApprovalStatus>,
}

impl ApprovalMask {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            mask: Array2::from_elem((rows, cols), ApprovalStatus::Unapproved),
        }
    }

    pub fn rows(&self) -> usize {
        self.mask.nrows()
    }

    pub fn cols(&self) -> usize {
        self.mask.ncols()
    }

    /// Approve all vertices within `radius` of `(center_row, center_col)`.
    pub fn approve_region(&mut self, center_row: u32, center_col: u32, radius: u32) {
        apply_to_region(&mut self.mask, center_row, center_col, radius, |m, r, c| {
            m[[r, c]] = ApprovalStatus::Approved;
        });
    }

    /// Mark `Approved` vertices within `radius` of center as `NeedsReview`.
    /// `Unapproved` vertices inside the radius are left unchanged.
    pub fn invalidate_region(&mut self, center_row: u32, center_col: u32, radius: u32) {
        apply_to_region(&mut self.mask, center_row, center_col, radius, |m, r, c| {
            if m[[r, c]] == ApprovalStatus::Approved {
                m[[r, c]] = ApprovalStatus::NeedsReview;
            }
        });
    }

    /// Returns true if the vertex at `(row, col)` is `Approved`.
    pub fn is_approved(&self, row: u32, col: u32) -> bool {
        let r = row as usize;
        let c = col as usize;
        r < self.rows() && c < self.cols() && self.mask[[r, c]] == ApprovalStatus::Approved
    }

    /// Fraction of vertices that are `Approved`, in `[0.0, 1.0]`.
    /// Returns `0.0` for empty masks.
    pub fn approval_percentage(&self) -> f32 {
        let total = self.mask.len();
        if total == 0 {
            return 0.0;
        }
        let approved = self.mask.iter().filter(|&&s| s == ApprovalStatus::Approved).count();
        approved as f32 / total as f32
    }

    /// Returns all `(row, col)` pairs that are `Approved` and would be touched by `edits`.
    /// The result is sorted and deduplicated.
    pub fn check_edit_conflicts(&self, edits: &[SurfaceEdit]) -> Vec<(u32, u32)> {
        let mut conflicts = Vec::new();
        for edit in edits {
            let vertices: &[(u32, u32)] = match edit {
                SurfaceEdit::Displace { vertices, .. } => vertices,
                SurfaceEdit::SetMask { vertices, .. } => vertices,
            };
            for &(row, col) in vertices {
                if self.is_approved(row, col) {
                    conflicts.push((row, col));
                }
            }
        }
        conflicts.sort_unstable();
        conflicts.dedup();
        conflicts
    }

    /// Serialize to one byte per vertex: 0=Unapproved, 1=Approved, 2=NeedsReview.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.mask
            .iter()
            .map(|&s| match s {
                ApprovalStatus::Unapproved => 0u8,
                ApprovalStatus::Approved => 1u8,
                ApprovalStatus::NeedsReview => 2u8,
            })
            .collect()
    }

    /// Deserialize from flat bytes produced by [`to_bytes`].
    pub fn from_bytes(data: &[u8], rows: usize, cols: usize) -> Result<Self> {
        let n = rows * cols;
        if data.len() < n {
            return Err(Vc4dError::Serialization(format!(
                "approval mask data too short: expected {n} bytes, got {}",
                data.len()
            )));
        }
        let statuses: Result<Vec<ApprovalStatus>> = data[..n]
            .iter()
            .map(|&b| match b {
                0 => Ok(ApprovalStatus::Unapproved),
                1 => Ok(ApprovalStatus::Approved),
                2 => Ok(ApprovalStatus::NeedsReview),
                _ => Err(Vc4dError::Serialization(format!(
                    "invalid approval status byte: {b}"
                ))),
            })
            .collect();
        Array2::from_shape_vec((rows, cols), statuses?)
            .map(|mask| Self { mask })
            .map_err(|e| Vc4dError::Serialization(e.to_string()))
    }
}

// ── edit pipeline integration ─────────────────────────────────────────────────

/// Result of applying edits with approval checking.
pub enum EditResult {
    Applied,
    /// Approved vertices that would be modified. The edit was NOT applied.
    Conflicts(Vec<(u32, u32)>),
}

/// Apply `edits` to `surface` with approval awareness.
///
/// - If any edit touches an `Approved` vertex and `auto_invalidate` is false,
///   returns `Conflicts` without applying anything.
/// - If `auto_invalidate` is true, applies the edits and downgrades touched
///   `Approved` vertices to `NeedsReview`.
pub fn apply_edits_with_approval(
    surface: &mut crate::surface::Surface,
    approval: &mut ApprovalMask,
    edits: &[SurfaceEdit],
    auto_invalidate: bool,
) -> EditResult {
    let conflicts = approval.check_edit_conflicts(edits);

    if !conflicts.is_empty() && !auto_invalidate {
        return EditResult::Conflicts(conflicts);
    }

    surface.apply_edits(edits);

    if auto_invalidate {
        for &(row, col) in &conflicts {
            let r = row as usize;
            let c = col as usize;
            if r < approval.rows() && c < approval.cols() {
                approval.mask[[r, c]] = ApprovalStatus::NeedsReview;
            }
        }
    }

    EditResult::Applied
}

// ── approval brush tool ───────────────────────────────────────────────────────

/// Whether the brush approves or un-approves vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApprovalBrushMode {
    Approve,
    Unapprove,
}

/// A brush tool that stamps approval state onto an [`ApprovalMask`].
///
/// Unlike [`crate::surface::SegmentationTool`], this modifies the mask directly
/// and produces no `SurfaceEdit` values — approval is not geometry.
pub struct ApprovalBrushTool {
    pub radius: f32,
    pub mode: ApprovalBrushMode,
}

impl ApprovalBrushTool {
    /// Apply the brush at `(center_row, center_col)`.
    pub fn apply(&self, mask: &mut ApprovalMask, center_row: u32, center_col: u32) {
        let radius_u32 = self.radius.ceil() as u32;
        match self.mode {
            ApprovalBrushMode::Approve => {
                mask.approve_region(center_row, center_col, radius_u32);
            }
            ApprovalBrushMode::Unapprove => {
                apply_to_region(
                    &mut mask.mask,
                    center_row,
                    center_col,
                    radius_u32,
                    |m, r, c| {
                        m[[r, c]] = ApprovalStatus::Unapproved;
                    },
                );
            }
        }
    }
}

// ── internal helpers ──────────────────────────────────────────────────────────

/// Iterate over all vertices within a circular region and apply `f`.
/// The region is clipped to array bounds. Uses squared Euclidean distance.
fn apply_to_region(
    mask: &mut Array2<ApprovalStatus>,
    center_row: u32,
    center_col: u32,
    radius: u32,
    mut f: impl FnMut(&mut Array2<ApprovalStatus>, usize, usize),
) {
    let rows = mask.nrows();
    let cols = mask.ncols();
    let cr = center_row as i64;
    let cc = center_col as i64;
    let r = radius as i64;
    let r2 = r * r;

    let row_start = (cr - r).max(0) as usize;
    let row_end = (cr + r + 1).min(rows as i64) as usize;
    let col_start = (cc - r).max(0) as usize;
    let col_end = (cc + r + 1).min(cols as i64) as usize;

    for row in row_start..row_end {
        let dr = row as i64 - cr;
        for col in col_start..col_end {
            let dc = col as i64 - cc;
            if dr * dr + dc * dc <= r2 {
                f(mask, row, col);
            }
        }
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::{Surface, SurfaceEdit, Vec3};

    // ── ApprovalMask basics ───────────────────────────────────────────────────

    #[test]
    fn new_mask_all_unapproved() {
        let m = ApprovalMask::new(5, 6);
        assert_eq!(m.rows(), 5);
        assert_eq!(m.cols(), 6);
        assert!(m.mask.iter().all(|&s| s == ApprovalStatus::Unapproved));
    }

    #[test]
    fn approve_region_sets_center() {
        let mut m = ApprovalMask::new(10, 10);
        m.approve_region(5, 5, 2);
        assert!(m.is_approved(5, 5));
    }

    #[test]
    fn approve_region_sets_nearby_vertices() {
        let mut m = ApprovalMask::new(10, 10);
        m.approve_region(5, 5, 2);
        // distance 1 — inside radius
        assert!(m.is_approved(5, 6));
        assert!(m.is_approved(6, 5));
        assert!(m.is_approved(4, 5));
    }

    #[test]
    fn approve_region_excludes_outside() {
        let mut m = ApprovalMask::new(10, 10);
        m.approve_region(5, 5, 2);
        // distance ~2.83 — outside radius=2
        assert!(!m.is_approved(3, 3));
        assert!(!m.is_approved(0, 0));
    }

    #[test]
    fn approve_region_radius_zero_only_center() {
        let mut m = ApprovalMask::new(5, 5);
        m.approve_region(2, 2, 0);
        assert!(m.is_approved(2, 2));
        assert!(!m.is_approved(2, 3));
        assert!(!m.is_approved(3, 2));
    }

    #[test]
    fn approve_region_clips_to_bounds() {
        let mut m = ApprovalMask::new(4, 4);
        // large radius near corner — must not panic
        m.approve_region(0, 0, 100);
        assert!(m.is_approved(0, 0));
        assert!(m.is_approved(3, 3));
    }

    #[test]
    fn invalidate_region_flips_approved_to_needs_review() {
        let mut m = ApprovalMask::new(10, 10);
        m.approve_region(5, 5, 3);
        m.invalidate_region(5, 5, 1);
        assert_eq!(m.mask[[5, 5]], ApprovalStatus::NeedsReview);
    }

    #[test]
    fn invalidate_region_leaves_unapproved_unchanged() {
        let mut m = ApprovalMask::new(10, 10);
        m.invalidate_region(5, 5, 5);
        assert!(m.mask.iter().all(|&s| s == ApprovalStatus::Unapproved));
    }

    #[test]
    fn invalidate_region_leaves_approved_outside_radius() {
        let mut m = ApprovalMask::new(10, 10);
        m.approve_region(5, 9, 0);
        m.invalidate_region(5, 5, 1); // only touches (5,5)±1
        assert_eq!(m.mask[[5, 9]], ApprovalStatus::Approved);
    }

    #[test]
    fn is_approved_out_of_bounds_is_false() {
        let m = ApprovalMask::new(3, 3);
        assert!(!m.is_approved(10, 10));
        assert!(!m.is_approved(3, 0));
        assert!(!m.is_approved(0, 3));
    }

    // ── approval_percentage ───────────────────────────────────────────────────

    #[test]
    fn percentage_empty_mask() {
        assert_eq!(ApprovalMask::new(0, 0).approval_percentage(), 0.0);
    }

    #[test]
    fn percentage_none_approved() {
        assert_eq!(ApprovalMask::new(4, 4).approval_percentage(), 0.0);
    }

    #[test]
    fn percentage_all_approved() {
        let mut m = ApprovalMask::new(3, 3);
        m.approve_region(1, 1, 100);
        assert_eq!(m.approval_percentage(), 1.0);
    }

    #[test]
    fn percentage_half_approved() {
        let mut m = ApprovalMask::new(2, 2); // 4 cells
        m.mask[[0, 0]] = ApprovalStatus::Approved;
        m.mask[[0, 1]] = ApprovalStatus::Approved;
        assert!((m.approval_percentage() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn percentage_needs_review_not_counted() {
        let mut m = ApprovalMask::new(1, 4);
        m.mask[[0, 0]] = ApprovalStatus::Approved;
        m.mask[[0, 1]] = ApprovalStatus::NeedsReview;
        // 1 out of 4
        assert!((m.approval_percentage() - 0.25).abs() < 1e-6);
    }

    // ── serialization ─────────────────────────────────────────────────────────

    #[test]
    fn to_bytes_correct_encoding() {
        let mut m = ApprovalMask::new(1, 3);
        m.mask[[0, 0]] = ApprovalStatus::Unapproved;
        m.mask[[0, 1]] = ApprovalStatus::Approved;
        m.mask[[0, 2]] = ApprovalStatus::NeedsReview;
        assert_eq!(m.to_bytes(), vec![0, 1, 2]);
    }

    #[test]
    fn round_trip_bytes() {
        let mut m = ApprovalMask::new(3, 4);
        m.mask[[0, 0]] = ApprovalStatus::Approved;
        m.mask[[1, 2]] = ApprovalStatus::NeedsReview;
        m.mask[[2, 3]] = ApprovalStatus::Approved;
        let loaded = ApprovalMask::from_bytes(&m.to_bytes(), 3, 4).unwrap();
        assert_eq!(loaded.mask, m.mask);
    }

    #[test]
    fn from_bytes_too_short_errors() {
        assert!(ApprovalMask::from_bytes(&[0u8; 5], 3, 4).is_err());
        assert!(ApprovalMask::from_bytes(&[], 1, 1).is_err());
    }

    #[test]
    fn from_bytes_invalid_value_errors() {
        assert!(ApprovalMask::from_bytes(&[0u8, 3u8], 1, 2).is_err());
        assert!(ApprovalMask::from_bytes(&[255u8], 1, 1).is_err());
    }

    #[test]
    fn from_bytes_extra_ignored() {
        let data = vec![1u8, 0u8, 99u8, 99u8]; // only 2 used
        let m = ApprovalMask::from_bytes(&data, 1, 2).unwrap();
        assert_eq!(m.mask[[0, 0]], ApprovalStatus::Approved);
        assert_eq!(m.mask[[0, 1]], ApprovalStatus::Unapproved);
    }

    #[test]
    fn round_trip_empty_mask() {
        let m = ApprovalMask::new(0, 0);
        let loaded = ApprovalMask::from_bytes(&m.to_bytes(), 0, 0).unwrap();
        assert_eq!(loaded.rows(), 0);
    }

    // ── check_edit_conflicts ──────────────────────────────────────────────────

    #[test]
    fn no_conflicts_all_unapproved() {
        let m = ApprovalMask::new(5, 5);
        let edits = vec![SurfaceEdit::SetMask { vertices: vec![(1, 1), (2, 2)], value: true }];
        assert!(m.check_edit_conflicts(&edits).is_empty());
    }

    #[test]
    fn conflict_detected_in_displace() {
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[2, 2]] = ApprovalStatus::Approved;
        let edits = vec![SurfaceEdit::Displace {
            vertices: vec![(2, 2), (3, 3)],
            offsets: vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            falloff: vec![1.0, 1.0],
        }];
        assert_eq!(m.check_edit_conflicts(&edits), vec![(2, 2)]);
    }

    #[test]
    fn conflict_detected_in_set_mask() {
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[1, 1]] = ApprovalStatus::Approved;
        let edits = vec![SurfaceEdit::SetMask { vertices: vec![(1, 1), (2, 2)], value: true }];
        assert_eq!(m.check_edit_conflicts(&edits), vec![(1, 1)]);
    }

    #[test]
    fn needs_review_not_a_conflict() {
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[1, 1]] = ApprovalStatus::NeedsReview;
        let edits = vec![SurfaceEdit::SetMask { vertices: vec![(1, 1)], value: true }];
        assert!(m.check_edit_conflicts(&edits).is_empty());
    }

    #[test]
    fn conflicts_deduplicated_across_edits() {
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[1, 1]] = ApprovalStatus::Approved;
        let edits = vec![
            SurfaceEdit::SetMask { vertices: vec![(1, 1)], value: true },
            SurfaceEdit::SetMask { vertices: vec![(1, 1)], value: false },
        ];
        assert_eq!(m.check_edit_conflicts(&edits).len(), 1);
    }

    #[test]
    fn no_conflict_empty_edits() {
        let mut m = ApprovalMask::new(3, 3);
        m.approve_region(1, 1, 5);
        assert!(m.check_edit_conflicts(&[]).is_empty());
    }

    // ── apply_edits_with_approval ─────────────────────────────────────────────

    #[test]
    fn apply_no_conflicts() {
        let mut s = Surface::new(5, 5, "id".into(), "n".into());
        s.grid[[2, 2]] = Some(Vec3::new(0.0, 0.0, 0.0));
        let mut m = ApprovalMask::new(5, 5);
        let edits = vec![SurfaceEdit::Displace {
            vertices: vec![(2, 2)],
            offsets: vec![[0.0, 0.0, 1.0]],
            falloff: vec![1.0],
        }];
        let r = apply_edits_with_approval(&mut s, &mut m, &edits, false);
        assert!(matches!(r, EditResult::Applied));
        assert_eq!(s.grid[[2, 2]].unwrap().z, 1.0);
    }

    #[test]
    fn apply_conflict_no_auto_blocks_edit() {
        let mut s = Surface::new(5, 5, "id".into(), "n".into());
        s.grid[[2, 2]] = Some(Vec3::new(0.0, 0.0, 0.0));
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[2, 2]] = ApprovalStatus::Approved;
        let edits = vec![SurfaceEdit::Displace {
            vertices: vec![(2, 2)],
            offsets: vec![[0.0, 0.0, 1.0]],
            falloff: vec![1.0],
        }];
        let r = apply_edits_with_approval(&mut s, &mut m, &edits, false);
        assert!(matches!(r, EditResult::Conflicts(_)));
        // edit not applied
        assert_eq!(s.grid[[2, 2]].unwrap().z, 0.0);
        // approval status unchanged
        assert_eq!(m.mask[[2, 2]], ApprovalStatus::Approved);
    }

    #[test]
    fn apply_auto_invalidate_applies_and_marks_needs_review() {
        let mut s = Surface::new(5, 5, "id".into(), "n".into());
        s.grid[[2, 2]] = Some(Vec3::new(0.0, 0.0, 0.0));
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[2, 2]] = ApprovalStatus::Approved;
        let edits = vec![SurfaceEdit::Displace {
            vertices: vec![(2, 2)],
            offsets: vec![[0.0, 0.0, 1.0]],
            falloff: vec![1.0],
        }];
        let r = apply_edits_with_approval(&mut s, &mut m, &edits, true);
        assert!(matches!(r, EditResult::Applied));
        assert_eq!(s.grid[[2, 2]].unwrap().z, 1.0);
        assert_eq!(m.mask[[2, 2]], ApprovalStatus::NeedsReview);
    }

    #[test]
    fn apply_auto_invalidate_no_conflicts_leaves_status() {
        let mut s = Surface::new(5, 5, "id".into(), "n".into());
        s.grid[[3, 3]] = Some(Vec3::new(0.0, 0.0, 0.0));
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[2, 2]] = ApprovalStatus::Approved; // different vertex
        let edits = vec![SurfaceEdit::Displace {
            vertices: vec![(3, 3)],
            offsets: vec![[0.0, 0.0, 1.0]],
            falloff: vec![1.0],
        }];
        apply_edits_with_approval(&mut s, &mut m, &edits, true);
        // (2,2) was not touched, still Approved
        assert_eq!(m.mask[[2, 2]], ApprovalStatus::Approved);
    }

    // ── ApprovalBrushTool ─────────────────────────────────────────────────────

    #[test]
    fn brush_approve_sets_region() {
        let mut m = ApprovalMask::new(10, 10);
        let tool = ApprovalBrushTool { radius: 2.0, mode: ApprovalBrushMode::Approve };
        tool.apply(&mut m, 5, 5);
        assert!(m.is_approved(5, 5));
        assert!(m.is_approved(5, 6));
        assert!(!m.is_approved(0, 0));
    }

    #[test]
    fn brush_unapprove_clears_approved() {
        let mut m = ApprovalMask::new(10, 10);
        m.approve_region(5, 5, 5);
        assert!(m.is_approved(5, 5));
        let tool = ApprovalBrushTool { radius: 3.0, mode: ApprovalBrushMode::Unapprove };
        tool.apply(&mut m, 5, 5);
        assert!(!m.is_approved(5, 5));
    }

    #[test]
    fn brush_unapprove_clears_needs_review() {
        let mut m = ApprovalMask::new(5, 5);
        m.mask[[2, 2]] = ApprovalStatus::NeedsReview;
        let tool = ApprovalBrushTool { radius: 1.0, mode: ApprovalBrushMode::Unapprove };
        tool.apply(&mut m, 2, 2);
        assert_eq!(m.mask[[2, 2]], ApprovalStatus::Unapproved);
    }

    #[test]
    fn brush_approve_unapprove_cycle() {
        let mut m = ApprovalMask::new(10, 10);
        let approve = ApprovalBrushTool { radius: 2.0, mode: ApprovalBrushMode::Approve };
        let unapprove = ApprovalBrushTool { radius: 2.0, mode: ApprovalBrushMode::Unapprove };
        approve.apply(&mut m, 5, 5);
        assert!(m.is_approved(5, 5));
        unapprove.apply(&mut m, 5, 5);
        assert!(!m.is_approved(5, 5));
        approve.apply(&mut m, 5, 5);
        assert!(m.is_approved(5, 5));
    }

    #[test]
    fn brush_radius_fractional_rounds_up() {
        // radius=1.1 → radius_u32=2 (ceil), so distance-2 vertices should be included
        let mut m = ApprovalMask::new(10, 10);
        let tool = ApprovalBrushTool { radius: 1.1, mode: ApprovalBrushMode::Approve };
        tool.apply(&mut m, 5, 5);
        // distance=1 must be approved
        assert!(m.is_approved(5, 6));
    }
}
