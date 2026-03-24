/// Per-voxel 3D direction field for guiding surface growth.
///
/// Each voxel stores a unit vector. The primary use case is storing the
/// eigenvector corresponding to the smallest eigenvalue of the structure
/// tensor — i.e. the normal to the local sheet/layer.
use crate::error::{Result, Vc4dError};
use crate::filters::StructureTensorField;
use crate::surface::Vec3;

pub struct DirectionField {
    pub shape: [u32; 3],
    /// Unit vectors, one per voxel in z-major (C-order) layout.
    pub vectors: Vec<[f32; 3]>,
}

impl DirectionField {
    /// Compute direction field from structure tensor eigenvectors.
    ///
    /// Uses the eigenvector for the *smallest* eigenvalue — the direction
    /// perpendicular to the sheet (i.e. the layer normal).
    pub fn from_structure_tensor(st: &StructureTensorField) -> Self {
        // Eigenvalues are sorted descending (λ0 ≥ λ1 ≥ λ2), so eigenvectors[i][2]
        // is the vector for the smallest eigenvalue.
        let vectors: Vec<[f32; 3]> = st.eigenvectors.iter().map(|vecs| vecs[2]).collect();
        Self { shape: st.shape, vectors }
    }

    /// Sample the direction field at a fractional voxel position using
    /// trilinear interpolation. Returns a normalised unit vector.
    ///
    /// `pos` is `[z, y, x]` in voxel coordinates (may be fractional).
    /// Out-of-bounds coordinates are clamped to the valid range.
    pub fn sample(&self, pos: [f32; 3]) -> [f32; 3] {
        let [nz, ny, nx] = [
            self.shape[0] as usize,
            self.shape[1] as usize,
            self.shape[2] as usize,
        ];

        if nz == 0 || ny == 0 || nx == 0 {
            return [0.0, 0.0, 1.0];
        }

        // Clamp to valid range.
        let z = pos[0].clamp(0.0, (nz - 1) as f32);
        let y = pos[1].clamp(0.0, (ny - 1) as f32);
        let x = pos[2].clamp(0.0, (nx - 1) as f32);

        let z0 = z.floor() as usize;
        let y0 = y.floor() as usize;
        let x0 = x.floor() as usize;
        let z1 = (z0 + 1).min(nz - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let x1 = (x0 + 1).min(nx - 1);

        let tz = z - z0 as f32;
        let ty = y - y0 as f32;
        let tx = x - x0 as f32;

        let idx = |z: usize, y: usize, x: usize| z * ny * nx + y * nx + x;

        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
        };

        // Trilinear interpolation.
        let v000 = self.vectors[idx(z0, y0, x0)];
        let v001 = self.vectors[idx(z0, y0, x1)];
        let v010 = self.vectors[idx(z0, y1, x0)];
        let v011 = self.vectors[idx(z0, y1, x1)];
        let v100 = self.vectors[idx(z1, y0, x0)];
        let v101 = self.vectors[idx(z1, y0, x1)];
        let v110 = self.vectors[idx(z1, y1, x0)];
        let v111 = self.vectors[idx(z1, y1, x1)];

        let c00 = lerp3(v000, v001, tx);
        let c01 = lerp3(v010, v011, tx);
        let c10 = lerp3(v100, v101, tx);
        let c11 = lerp3(v110, v111, tx);

        let c0 = lerp3(c00, c01, ty);
        let c1 = lerp3(c10, c11, ty);
        let c = lerp3(c0, c1, tz);

        normalise(c)
    }

    /// Project a displacement onto the plane perpendicular to the local
    /// direction field vector at `pos`.
    ///
    /// Removes the component of `displacement` parallel to the field direction,
    /// keeping only the tangential part.
    pub fn constrain_displacement(&self, pos: [f32; 3], displacement: Vec3) -> Vec3 {
        let dir = self.sample(pos);
        let d = Vec3::new(dir[0], dir[1], dir[2]);
        let dot = displacement.dot(&d);
        displacement - dot * d
    }

    /// Serialize to binary.
    ///
    /// Format: `nz(u32le) | ny(u32le) | nx(u32le) | N×3×f32le`
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.vectors.len();
        let mut out = Vec::with_capacity(12 + n * 12);
        out.extend_from_slice(&self.shape[0].to_le_bytes());
        out.extend_from_slice(&self.shape[1].to_le_bytes());
        out.extend_from_slice(&self.shape[2].to_le_bytes());
        for &[x, y, z] in &self.vectors {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
            out.extend_from_slice(&z.to_le_bytes());
        }
        out
    }

    /// Deserialize from binary produced by [`to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 12 {
            return Err(Vc4dError::Serialization(
                "direction field data too short for header".into(),
            ));
        }
        let nz = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let ny = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let nx = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let n = nz as usize * ny as usize * nx as usize;
        let expected = 12 + n * 12;
        if data.len() < expected {
            return Err(Vc4dError::Serialization(format!(
                "direction field data too short: expected {expected} bytes, got {}",
                data.len()
            )));
        }
        let body = &data[12..];
        let vectors: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                let off = i * 12;
                let x = f32::from_le_bytes(body[off..off + 4].try_into().unwrap());
                let y = f32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap());
                let z = f32::from_le_bytes(body[off + 8..off + 12].try_into().unwrap());
                [x, y, z]
            })
            .collect();
        Ok(Self { shape: [nz, ny, nx], vectors })
    }
}

#[inline(always)]
fn normalise(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-30 { [0.0, 0.0, 1.0] } else { [v[0] / len, v[1] / len, v[2] / len] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filters::structure_tensor;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn vec3_approx_eq(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        approx_eq(a[0], b[0], eps) && approx_eq(a[1], b[1], eps) && approx_eq(a[2], b[2], eps)
    }

    fn uniform_field(nz: u32, ny: u32, nx: u32, dir: [f32; 3]) -> DirectionField {
        let n = nz as usize * ny as usize * nx as usize;
        DirectionField { shape: [nz, ny, nx], vectors: vec![dir; n] }
    }

    // ── from_structure_tensor ─────────────────────────────────────────────────

    #[test]
    fn from_st_shape_matches() {
        let data = vec![1.0f32; 4 * 5 * 6];
        let st = structure_tensor(&data, [4, 5, 6], 0.5, 1.0);
        let df = DirectionField::from_structure_tensor(&st);
        assert_eq!(df.shape, [4, 5, 6]);
        assert_eq!(df.vectors.len(), 4 * 5 * 6);
    }

    #[test]
    fn from_st_vectors_are_unit() {
        let data = vec![0.0f32; 6 * 6 * 6];
        let st = structure_tensor(&data, [6, 6, 6], 0.5, 1.0);
        let df = DirectionField::from_structure_tensor(&st);
        for &v in &df.vectors {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!(approx_eq(len, 1.0, 1e-5), "vector not unit: len={len}");
        }
    }

    #[test]
    fn from_st_uniform_data_gives_consistent_field() {
        // Uniform data → zero gradients → all eigenvectors fall back to a
        // consistent value (e.g. [0,0,1] from normalise() fallback).
        let data = vec![3.0f32; 5 * 5 * 5];
        let st = structure_tensor(&data, [5, 5, 5], 0.5, 1.0);
        let df = DirectionField::from_structure_tensor(&st);
        let first = df.vectors[0];
        for &v in &df.vectors {
            assert!(
                vec3_approx_eq(v, first, 1e-5),
                "expected uniform direction, got {v:?} vs {first:?}"
            );
        }
    }

    // ── sample ────────────────────────────────────────────────────────────────

    #[test]
    fn sample_at_grid_point_exact() {
        let df = uniform_field(4, 4, 4, [0.0, 0.0, 1.0]);
        let v = df.sample([2.0, 1.0, 3.0]);
        assert!(vec3_approx_eq(v, [0.0, 0.0, 1.0], 1e-5));
    }

    #[test]
    fn sample_interpolates_midpoint() {
        // Two adjacent voxels along x: one +x, one +y.
        // At x=0.5 the interpolated raw vector is [0.5, 0.5, 0],
        // which normalises to [1/√2, 1/√2, 0].
        let df = DirectionField {
            shape: [1, 1, 2],
            vectors: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        };
        let v = df.sample([0.0, 0.0, 0.5]);
        let expected = 1.0f32 / 2.0f32.sqrt();
        assert!(approx_eq(v[0], expected, 1e-4), "v[0]={}", v[0]);
        assert!(approx_eq(v[1], expected, 1e-4), "v[1]={}", v[1]);
        assert!(approx_eq(v[2], 0.0, 1e-4), "v[2]={}", v[2]);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!(approx_eq(len, 1.0, 1e-5));
    }

    #[test]
    fn sample_clamps_out_of_bounds() {
        let df = uniform_field(4, 4, 4, [1.0, 0.0, 0.0]);
        let v = df.sample([-5.0, 100.0, -3.0]);
        assert!(vec3_approx_eq(v, [1.0, 0.0, 0.0], 1e-5));
    }

    #[test]
    fn sample_empty_field_no_panic() {
        let df = DirectionField { shape: [0, 0, 0], vectors: vec![] };
        let v = df.sample([0.0, 0.0, 0.0]);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!(approx_eq(len, 1.0, 1e-5));
    }

    // ── constrain_displacement ────────────────────────────────────────────────

    #[test]
    fn constrain_removes_normal_component() {
        // Field direction = z-axis. Displacement = (1, 2, 3).
        // After constraint z component is removed → (1, 2, 0).
        let df = uniform_field(4, 4, 4, [0.0, 0.0, 1.0]);
        let disp = Vec3::new(1.0, 2.0, 3.0);
        let result = df.constrain_displacement([2.0, 2.0, 2.0], disp);
        assert!(approx_eq(result.x, 1.0, 1e-5), "x={}", result.x);
        assert!(approx_eq(result.y, 2.0, 1e-5), "y={}", result.y);
        assert!(approx_eq(result.z, 0.0, 1e-5), "z={}", result.z);
    }

    #[test]
    fn constrain_parallel_displacement_gives_zero() {
        let df = uniform_field(4, 4, 4, [1.0, 0.0, 0.0]);
        let disp = Vec3::new(5.0, 0.0, 0.0);
        let result = df.constrain_displacement([1.0, 1.0, 1.0], disp);
        assert!(approx_eq(result.norm(), 0.0, 1e-5));
    }

    #[test]
    fn constrain_perpendicular_displacement_unchanged() {
        let df = uniform_field(4, 4, 4, [0.0, 0.0, 1.0]);
        let disp = Vec3::new(3.0, 4.0, 0.0);
        let result = df.constrain_displacement([1.0, 1.0, 1.0], disp);
        assert!(approx_eq(result.x, 3.0, 1e-5));
        assert!(approx_eq(result.y, 4.0, 1e-5));
        assert!(approx_eq(result.z, 0.0, 1e-5));
    }

    // ── serialization ─────────────────────────────────────────────────────────

    #[test]
    fn bytes_round_trip() {
        let df = DirectionField {
            shape: [2, 3, 4],
            vectors: (0..24).map(|i| [i as f32, (i + 1) as f32, (i + 2) as f32]).collect(),
        };
        let bytes = df.to_bytes();
        assert_eq!(bytes.len(), 12 + 24 * 12);
        let loaded = DirectionField::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.shape, df.shape);
        for (a, b) in df.vectors.iter().zip(loaded.vectors.iter()) {
            assert_eq!(a[0].to_bits(), b[0].to_bits());
            assert_eq!(a[1].to_bits(), b[1].to_bits());
            assert_eq!(a[2].to_bits(), b[2].to_bits());
        }
    }

    #[test]
    fn bytes_too_short_header_errors() {
        assert!(DirectionField::from_bytes(&[]).is_err());
        assert!(DirectionField::from_bytes(&[0u8; 11]).is_err());
    }

    #[test]
    fn bytes_truncated_body_errors() {
        let mut data = vec![0u8; 12];
        data[0] = 2; // nz=2
        data[4] = 2; // ny=2
        data[8] = 2; // nx=2 → expects 8*12=96 bytes of body
        assert!(DirectionField::from_bytes(&data).is_err());
    }

    #[test]
    fn bytes_zero_shape_round_trip() {
        let df = DirectionField { shape: [0, 0, 0], vectors: vec![] };
        let bytes = df.to_bytes();
        assert_eq!(bytes.len(), 12);
        let loaded = DirectionField::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.shape, [0, 0, 0]);
        assert!(loaded.vectors.is_empty());
    }

    #[test]
    fn bytes_preserves_special_floats() {
        let df = DirectionField {
            shape: [1, 1, 1],
            vectors: vec![[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]],
        };
        let bytes = df.to_bytes();
        let loaded = DirectionField::from_bytes(&bytes).unwrap();
        assert!(loaded.vectors[0][0].is_nan());
        assert!(loaded.vectors[0][1].is_infinite() && loaded.vectors[0][1] > 0.0);
        assert!(loaded.vectors[0][2].is_infinite() && loaded.vectors[0][2] < 0.0);
    }
}
