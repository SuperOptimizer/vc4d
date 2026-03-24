use nalgebra::Vector3;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// A 3D point alias.
pub type Vec3 = Vector3<f32>;

/// A world-space position for tool input.
#[derive(Clone, Copy, Debug)]
pub struct WorldPos(pub Vec3);

/// A quad surface mesh: a 2D grid where each cell holds an optional 3D position.
/// `None` entries represent holes/unmapped regions.
#[derive(Debug)]
pub struct Surface {
    pub grid: Array2<Option<Vec3>>,
    pub mask: Array2<bool>,
    pub id: String,
    pub name: String,
}

impl Surface {
    pub fn new(rows: usize, cols: usize, id: String, name: String) -> Self {
        Self {
            grid: Array2::from_elem((rows, cols), None),
            mask: Array2::from_elem((rows, cols), false),
            id,
            name,
        }
    }

    pub fn rows(&self) -> usize {
        self.grid.nrows()
    }

    pub fn cols(&self) -> usize {
        self.grid.ncols()
    }

    /// Apply a batch of edits to the surface.
    pub fn apply_edits(&mut self, edits: &[SurfaceEdit]) {
        for edit in edits {
            match edit {
                SurfaceEdit::Displace { vertices, offsets, falloff } => {
                    for (i, &(row, col)) in vertices.iter().enumerate() {
                        let r = row as usize;
                        let c = col as usize;
                        if r < self.rows() && c < self.cols() {
                            if let Some(pos) = &mut self.grid[[r, c]] {
                                let o = offsets[i];
                                let f = falloff[i];
                                *pos += Vec3::new(o[0] * f, o[1] * f, o[2] * f);
                            }
                        }
                    }
                }
                SurfaceEdit::SetMask { vertices, value } => {
                    for &(row, col) in vertices {
                        let r = row as usize;
                        let c = col as usize;
                        if r < self.rows() && c < self.cols() {
                            self.mask[[r, c]] = *value;
                        }
                    }
                }
            }
        }
    }
}

/// An atomic surface edit operation. Edits are values — they can be stored,
/// sent over the wire, and undone.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SurfaceEdit {
    Displace {
        vertices: Vec<(u32, u32)>,
        offsets: Vec<[f32; 3]>,
        falloff: Vec<f32>,
    },
    SetMask {
        vertices: Vec<(u32, u32)>,
        value: bool,
    },
}

/// Undo/redo stack for surface edits.
pub struct EditHistory {
    undo_stack: Vec<Vec<SurfaceEdit>>,
    redo_stack: Vec<Vec<SurfaceEdit>>,
}

impl EditHistory {
    pub fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    pub fn push(&mut self, edits: Vec<SurfaceEdit>) {
        self.undo_stack.push(edits);
        self.redo_stack.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) -> Option<Vec<SurfaceEdit>> {
        let edits = self.undo_stack.pop()?;
        self.redo_stack.push(edits.clone());
        Some(edits)
    }

    pub fn redo(&mut self) -> Option<Vec<SurfaceEdit>> {
        let edits = self.redo_stack.pop()?;
        self.undo_stack.push(edits.clone());
        Some(edits)
    }
}

/// Composable segmentation tool trait. Tools produce edits, they don't
/// mutate surfaces directly.
pub trait SegmentationTool {
    fn on_pointer_down(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit>;
    fn on_pointer_move(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit>;
    fn on_pointer_up(&mut self) -> Vec<SurfaceEdit>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_creation() {
        let s = Surface::new(100, 200, "test".into(), "Test Surface".into());
        assert_eq!(s.rows(), 100);
        assert_eq!(s.cols(), 200);
    }

    #[test]
    fn apply_set_mask() {
        let mut s = Surface::new(10, 10, "t".into(), "t".into());
        let edit = SurfaceEdit::SetMask {
            vertices: vec![(0, 0), (1, 1), (5, 5)],
            value: true,
        };
        s.apply_edits(&[edit]);
        assert!(s.mask[[0, 0]]);
        assert!(s.mask[[1, 1]]);
        assert!(s.mask[[5, 5]]);
        assert!(!s.mask[[2, 2]]);
    }

    #[test]
    fn edit_history_undo_redo() {
        let mut history = EditHistory::new();
        assert!(!history.can_undo());

        history.push(vec![SurfaceEdit::SetMask {
            vertices: vec![(0, 0)],
            value: true,
        }]);
        assert!(history.can_undo());
        assert!(!history.can_redo());

        let undone = history.undo();
        assert!(undone.is_some());
        assert!(!history.can_undo());
        assert!(history.can_redo());

        let redone = history.redo();
        assert!(redone.is_some());
        assert!(history.can_undo());
    }

    use proptest::prelude::*;

    proptest! {
        /// SetMask round-trip: applying a SetMask edit sets exactly the specified vertices.
        #[test]
        fn prop_set_mask_roundtrip(
            rows in 2usize..10,
            cols in 2usize..10,
            value in proptest::bool::ANY,
            n_verts in 1usize..8,
        ) {
            let mut s = Surface::new(rows, cols, "t".into(), "t".into());
            // Generate vertices within bounds using indices mod dims.
            let vertices: Vec<(u32, u32)> = (0..n_verts)
                .map(|i| ((i % rows) as u32, (i % cols) as u32))
                .collect();
            let edit = SurfaceEdit::SetMask { vertices: vertices.clone(), value };
            s.apply_edits(&[edit]);
            for (r, c) in &vertices {
                let actual = s.mask[[*r as usize, *c as usize]];
                prop_assert_eq!(actual, value,
                    "mask at ({},{}) should be {}", r, c, value);
            }
        }

        /// EditHistory: push N edits, undo N times → can_undo() is false and can_redo() is true.
        /// Then redo N times → can_redo() is false.
        #[test]
        fn prop_edit_history_push_undo_redo(n in 1usize..10) {
            let mut history = EditHistory::new();
            for i in 0..n {
                history.push(vec![SurfaceEdit::SetMask {
                    vertices: vec![(i as u32, 0)],
                    value: true,
                }]);
            }
            prop_assert!(history.can_undo());
            prop_assert!(!history.can_redo());

            for _ in 0..n {
                prop_assert!(history.undo().is_some());
            }
            prop_assert!(!history.can_undo());
            prop_assert!(history.can_redo());

            for _ in 0..n {
                prop_assert!(history.redo().is_some());
            }
            prop_assert!(history.can_undo());
            prop_assert!(!history.can_redo());
        }
    }
}
