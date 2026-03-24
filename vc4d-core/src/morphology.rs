/// 3D morphological operations: connected components, distance transform,
/// dilation, erosion, and small-component removal.
///
/// All volumes are flat z-major arrays: index = z*sy*sx + y*sx + x.
/// `shape` is always [sz, sy, sx].

// ---------------------------------------------------------------------------
// Union-Find (disjoint-set forest) — path compression + union by rank
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: Vec<u32>,
    rank:   Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            rank:   vec![0u8; n],
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        // Path compression (iterative halving)
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize]; // path halving
            x = self.parent[x as usize];
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb { return; }
        // Union by rank
        match self.rank[ra as usize].cmp(&self.rank[rb as usize]) {
            std::cmp::Ordering::Less    => self.parent[ra as usize] = rb,
            std::cmp::Ordering::Greater => self.parent[rb as usize] = ra,
            std::cmp::Ordering::Equal   => {
                self.parent[rb as usize] = ra;
                self.rank[ra as usize] += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Neighbour offsets
// ---------------------------------------------------------------------------

/// Returns signed (dz, dy, dx) offsets for 6-connectivity (faces only).
fn neighbours_6() -> [(i32, i32, i32); 6] {
    [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
}

/// Returns signed offsets for 18-connectivity (faces + edges).
fn neighbours_18() -> Vec<(i32, i32, i32)> {
    let mut v = Vec::with_capacity(18);
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dz == 0 && dy == 0 && dx == 0 { continue; }
                // 18-conn: at most one of |dz|,|dy|,|dx| may be 0 and one nonzero
                // i.e. exactly one or two axes differ from 0
                let nonzero = (dz != 0) as u8 + (dy != 0) as u8 + (dx != 0) as u8;
                if nonzero <= 2 {
                    v.push((dz, dy, dx));
                }
            }
        }
    }
    v
}

/// Returns signed offsets for 26-connectivity (faces + edges + corners).
fn neighbours_26() -> [(i32, i32, i32); 26] {
    let mut v = [(0i32, 0, 0); 26];
    let mut i = 0;
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dz == 0 && dy == 0 && dx == 0 { continue; }
                v[i] = (dz, dy, dx);
                i += 1;
            }
        }
    }
    v
}

// ---------------------------------------------------------------------------
// Connected Components
// ---------------------------------------------------------------------------

/// Label connected components in a 3D binary volume.
///
/// `mask` is a flat z-major bool array, `shape` is [sz, sy, sx].
/// `connectivity`: 6 (faces), 18 (faces+edges), or 26 (faces+edges+corners).
///
/// Returns `(labels, num_components)` where `labels[i]` is 0 for background
/// voxels and 1..=num_components for foreground voxels.
///
/// # Panics
/// Panics if `mask.len() != sz*sy*sx` or `connectivity` is not 6, 18, or 26.
pub fn connected_components_3d(
    mask: &[bool],
    shape: [u32; 3],
    connectivity: u8,
) -> (Vec<u32>, u32) {
    let [sz, sy, sx] = shape.map(|v| v as usize);
    let n = sz * sy * sx;
    assert_eq!(mask.len(), n, "mask length mismatch");
    assert!(matches!(connectivity, 6 | 18 | 26), "connectivity must be 6, 18, or 26");

    // We only consider "half-neighbours" (already-visited directions) to avoid
    // redundant union() calls. The full neighbour scan during the first pass
    // is always backward-looking.
    //
    // For simplicity, we use all neighbours and iterate only over foreground;
    // we skip forward-looking neighbours to avoid double-processing.
    // The two-pass approach:
    //   Pass 1: assign provisional labels; record equivalences via union-find.
    //   Pass 2: map provisional → canonical 1-based labels.

    let mut uf = UnionFind::new(n + 1); // index 0 = background sentinel
    let mut labels = vec![0u32; n];
    let mut next_label = 1u32;

    // Build neighbour list (backward half-neighbourhood for two-pass CCL)
    // We use the full neighbourhood but only look at already-assigned voxels
    // (those with linear index < current), achieved by restricting offsets with
    // negative flat-index contribution.
    let all_nbrs: Vec<(i32, i32, i32)> = match connectivity {
        6  => neighbours_6().to_vec(),
        18 => neighbours_18(),
        _  => neighbours_26().to_vec(),
    };

    // First pass
    for iz in 0..sz {
        for iy in 0..sy {
            for ix in 0..sx {
                let idx = iz * sy * sx + iy * sx + ix;
                if !mask[idx] { continue; }

                // Collect labels from already-visited foreground neighbours
                let mut nbr_labels: Vec<u32> = Vec::with_capacity(13);
                for &(dz, dy, dx) in &all_nbrs {
                    let nz = iz as i32 + dz;
                    let ny = iy as i32 + dy;
                    let nx = ix as i32 + dx;
                    if nz < 0 || ny < 0 || nx < 0 { continue; }
                    let (nz, ny, nx) = (nz as usize, ny as usize, nx as usize);
                    if nz >= sz || ny >= sy || nx >= sx { continue; }
                    let nidx = nz * sy * sx + ny * sx + nx;
                    // Only backward neighbours (already assigned)
                    if nidx < idx && labels[nidx] != 0 {
                        nbr_labels.push(labels[nidx]);
                    }
                }

                if nbr_labels.is_empty() {
                    // New component
                    labels[idx] = next_label;
                    next_label += 1;
                } else {
                    // Find minimum root among neighbour labels
                    let root = nbr_labels.iter()
                        .copied()
                        .map(|l| uf.find(l))
                        .min()
                        .unwrap();
                    labels[idx] = root;
                    // Union all neighbours together
                    for l in nbr_labels {
                        uf.union(root, l);
                    }
                }
            }
        }
    }

    if next_label == 1 {
        // No foreground voxels
        return (labels, 0);
    }

    // Second pass: resolve to canonical labels (1-based dense numbering)
    // Map each root → final label
    let mut root_to_final = vec![0u32; next_label as usize];
    let mut final_count = 0u32;
    for l in 1..next_label {
        let root = uf.find(l);
        if root_to_final[root as usize] == 0 {
            final_count += 1;
            root_to_final[root as usize] = final_count;
        }
    }

    for v in labels.iter_mut() {
        if *v != 0 {
            let root = uf.find(*v);
            *v = root_to_final[root as usize];
        }
    }

    (labels, final_count)
}

// ---------------------------------------------------------------------------
// Euclidean Distance Transform (Felzenszwalb-Huttenlocher separable)
// ---------------------------------------------------------------------------

/// Compute the 3D Euclidean distance transform.
///
/// For each foreground voxel (`mask[i] == true`), distance = 0.
/// For each background voxel, distance = Euclidean distance to the nearest
/// foreground voxel.
///
/// Uses the separable parabola-envelope algorithm (3 passes, O(n) per row).
pub fn distance_transform_3d(mask: &[bool], shape: [u32; 3]) -> Vec<f32> {
    let [sz, sy, sx] = shape.map(|v| v as usize);
    let n = sz * sy * sx;
    assert_eq!(mask.len(), n, "mask length mismatch");

    // Work in squared distances (f64 to avoid precision loss in intermediate sums).
    // Initialize: 0 for foreground, +∞ for background.
    const INF: f64 = f64::MAX / 4.0;
    let mut sq: Vec<f64> = mask.iter().map(|&fg| if fg { 0.0 } else { INF }).collect();

    // Pass 1: along X axis
    for iz in 0..sz {
        for iy in 0..sy {
            let base = iz * sy * sx + iy * sx;
            dt_1d(&mut sq[base..base + sx]);
        }
    }

    // Pass 2: along Y axis
    let mut col = vec![0.0f64; sy];
    for iz in 0..sz {
        for ix in 0..sx {
            for iy in 0..sy {
                col[iy] = sq[iz * sy * sx + iy * sx + ix];
            }
            dt_1d(&mut col);
            for iy in 0..sy {
                sq[iz * sy * sx + iy * sx + ix] = col[iy];
            }
        }
    }

    // Pass 3: along Z axis
    let mut col_z = vec![0.0f64; sz];
    for iy in 0..sy {
        for ix in 0..sx {
            for iz in 0..sz {
                col_z[iz] = sq[iz * sy * sx + iy * sx + ix];
            }
            dt_1d(&mut col_z);
            for iz in 0..sz {
                sq[iz * sy * sx + iy * sx + ix] = col_z[iz];
            }
        }
    }

    sq.iter().map(|&v| v.sqrt() as f32).collect()
}

/// 1D distance transform using the parabola-envelope (FH) algorithm.
/// Input/output: `f[i]` starts as squared initial distance, ends as
/// minimum over j of `f[j] + (i-j)^2`.
fn dt_1d(f: &mut [f64]) {
    let n = f.len();
    if n == 0 { return; }

    // v[k] = location of k-th parabola, z[k] = left boundary of k-th region
    let mut v = vec![0i64; n];
    let mut z = vec![0.0f64; n + 1];

    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let q_f = q as f64;
        // Intersection of parabola at q with the current rightmost parabola
        loop {
            let vk = v[k] as f64;
            let s = ((f[q] + q_f * q_f) - (f[vk as usize] + vk * vk))
                  / (2.0 * q_f - 2.0 * vk);
            if s <= z[k] {
                // Pop current rightmost parabola
                if k == 0 { break; }
                k -= 1;
            } else {
                k += 1;
                v[k] = q as i64;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    // Back-fill
    k = 0;
    let original: Vec<f64> = f.to_vec();
    for q in 0..n {
        let q_f = q as f64;
        while k + 1 < n && z[k + 1] < q_f {
            k += 1;
        }
        let vk = v[k] as f64;
        let diff = q_f - vk;
        f[q] = original[v[k] as usize] + diff * diff;
    }
}

// ---------------------------------------------------------------------------
// Dilation and Erosion via Distance Transform
// ---------------------------------------------------------------------------

/// Dilate a 3D binary volume by `radius` voxels (spherical structuring element).
///
/// A background voxel becomes foreground if its distance to the nearest
/// foreground voxel is ≤ `radius`.
pub fn dilate_3d(mask: &[bool], shape: [u32; 3], radius: u32) -> Vec<bool> {
    if radius == 0 { return mask.to_vec(); }
    let dist = distance_transform_3d(mask, shape);
    let r = radius as f32;
    dist.iter().map(|&d| d <= r).collect()
}

/// Erode a 3D binary volume by `radius` voxels (spherical structuring element).
///
/// A foreground voxel is kept only if all voxels within `radius` are also
/// foreground — equivalently, its distance to the nearest background voxel
/// is > `radius`. We compute the DT of the *inverted* mask.
pub fn erode_3d(mask: &[bool], shape: [u32; 3], radius: u32) -> Vec<bool> {
    if radius == 0 { return mask.to_vec(); }
    let inverted: Vec<bool> = mask.iter().map(|&v| !v).collect();
    let dist_to_bg = distance_transform_3d(&inverted, shape);
    let r = radius as f32;
    // A foreground voxel survives if its distance to background exceeds radius.
    // Background voxels stay background.
    mask.iter()
        .zip(dist_to_bg.iter())
        .map(|(&fg, &d)| fg && d > r)
        .collect()
}

// ---------------------------------------------------------------------------
// Remove small connected components
// ---------------------------------------------------------------------------

/// Remove connected components below `min_size` voxels from a label volume.
///
/// Modifies `labels` in-place: voxels belonging to small components are set
/// to 0 (background). Returns the number of components removed.
///
/// `labels` must have been produced by `connected_components_3d` (labels are
/// 1-based; 0 = background).
pub fn remove_small_components(
    labels: &mut Vec<u32>,
    _shape: [u32; 3],
    min_size: usize,
) -> u32 {
    if labels.is_empty() { return 0; }

    // Count each component's size
    let max_label = *labels.iter().max().unwrap_or(&0) as usize;
    if max_label == 0 { return 0; }

    let mut sizes = vec![0usize; max_label + 1];
    for &l in labels.iter() {
        if l != 0 {
            sizes[l as usize] += 1;
        }
    }

    // Mark small components
    let mut removed = 0u32;
    let mut remove_flag = vec![false; max_label + 1];
    for (l, &sz) in sizes.iter().enumerate().skip(1) {
        if sz > 0 && sz < min_size {
            remove_flag[l] = true;
            removed += 1;
        }
    }

    if removed > 0 {
        for v in labels.iter_mut() {
            if *v != 0 && remove_flag[*v as usize] {
                *v = 0;
            }
        }
    }

    removed
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // Helper: build a volume with specific foreground voxels set
    // -----------------------------------------------------------------------

    fn empty_vol(sz: usize, sy: usize, sx: usize) -> Vec<bool> {
        vec![false; sz * sy * sx]
    }

    fn set(vol: &mut Vec<bool>, sx: usize, sy: usize, z: usize, y: usize, x: usize) {
        vol[z * sy * sx + y * sx + x] = true;
    }

    fn fill_box(
        vol: &mut Vec<bool>,
        sx: usize, sy: usize,
        z0: usize, y0: usize, x0: usize,
        z1: usize, y1: usize, x1: usize,
    ) {
        for z in z0..z1 {
            for y in y0..y1 {
                for x in x0..x1 {
                    vol[z * sy * sx + y * sx + x] = true;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Connected Components
    // -----------------------------------------------------------------------

    #[test]
    fn single_blob_one_component() {
        let mut vol = empty_vol(8, 8, 8);
        fill_box(&mut vol, 8, 8, 2, 2, 2, 6, 6, 6);
        let (labels, count) = connected_components_3d(&vol, [8, 8, 8], 6);
        assert_eq!(count, 1);
        // All foreground voxels get label 1
        for (fg, &l) in vol.iter().zip(labels.iter()) {
            if *fg { assert_eq!(l, 1); } else { assert_eq!(l, 0); }
        }
    }

    #[test]
    fn two_separated_blobs_two_components() {
        let mut vol = empty_vol(10, 10, 10);
        // Blob A at (1,1,1)-(3,3,3)
        fill_box(&mut vol, 10, 10, 1, 1, 1, 3, 3, 3);
        // Blob B at (6,6,6)-(8,8,8)
        fill_box(&mut vol, 10, 10, 6, 6, 6, 8, 8, 8);
        let (_, count) = connected_components_3d(&vol, [10, 10, 10], 6);
        assert_eq!(count, 2);
    }

    #[test]
    fn corner_connected_26_is_one_component() {
        // Two voxels connected only at a corner
        let mut vol = empty_vol(5, 5, 5);
        set(&mut vol, 5, 5, 1, 1, 1);
        set(&mut vol, 5, 5, 2, 2, 2);
        let (_, count26) = connected_components_3d(&vol, [5, 5, 5], 26);
        let (_, count6)  = connected_components_3d(&vol, [5, 5, 5], 6);
        assert_eq!(count26, 1, "26-conn should merge corner-touching voxels");
        assert_eq!(count6,  2, "6-conn should not merge corner-touching voxels");
    }

    #[test]
    fn edge_connected_18_vs_6() {
        // Two voxels connected only at an edge (shared-edge but no shared face)
        let mut vol = empty_vol(5, 5, 5);
        set(&mut vol, 5, 5, 1, 1, 1);
        set(&mut vol, 5, 5, 1, 2, 2); // shares edge in Y-X plane
        let (_, count18) = connected_components_3d(&vol, [5, 5, 5], 18);
        let (_, count6)  = connected_components_3d(&vol, [5, 5, 5], 6);
        assert_eq!(count18, 1, "18-conn should merge edge-touching voxels");
        assert_eq!(count6,  2, "6-conn should not merge edge-touching voxels");
    }

    #[test]
    fn empty_volume_zero_components() {
        let vol = empty_vol(4, 4, 4);
        let (labels, count) = connected_components_3d(&vol, [4, 4, 4], 6);
        assert_eq!(count, 0);
        assert!(labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn fully_filled_volume_one_component() {
        let vol = vec![true; 4 * 4 * 4];
        let (_, count) = connected_components_3d(&vol, [4, 4, 4], 6);
        assert_eq!(count, 1);
    }

    // -----------------------------------------------------------------------
    // Distance Transform
    // -----------------------------------------------------------------------

    #[test]
    fn all_foreground_all_zeros() {
        let vol = vec![true; 8 * 8 * 8];
        let dist = distance_transform_3d(&vol, [8, 8, 8]);
        for &d in &dist {
            assert_eq!(d, 0.0, "all foreground should give zero distance");
        }
    }

    #[test]
    fn single_foreground_voxel_distances() {
        // Single foreground voxel at (4,4,4) in a 9³ volume
        let mut vol = vec![false; 9 * 9 * 9];
        vol[4 * 9 * 9 + 4 * 9 + 4] = true;
        let dist = distance_transform_3d(&vol, [9, 9, 9]);
        // Foreground voxel
        assert_eq!(dist[4 * 9 * 9 + 4 * 9 + 4], 0.0);
        // Face neighbor (distance 1)
        let d_face = dist[4 * 9 * 9 + 4 * 9 + 5];
        assert!((d_face - 1.0).abs() < 1e-4, "face neighbor dist={d_face}");
        // Edge neighbor (distance sqrt(2))
        let d_edge = dist[4 * 9 * 9 + 5 * 9 + 5];
        assert!((d_edge - 2.0f32.sqrt()).abs() < 1e-4, "edge neighbor dist={d_edge}");
        // Corner neighbor (distance sqrt(3))
        let d_corner = dist[5 * 9 * 9 + 5 * 9 + 5];
        assert!((d_corner - 3.0f32.sqrt()).abs() < 1e-4, "corner neighbor dist={d_corner}");
    }

    #[test]
    fn sphere_center_has_radius_distance() {
        // Solid sphere of radius ~3 centered in a 15³ volume.
        // The center should have distance ≥ 3.
        let (sz, sy, sx) = (15, 15, 15);
        let (cz, cy, cx) = (7usize, 7, 7);
        let radius = 3.0f64;
        let mut vol = vec![false; sz * sy * sx];
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let d = (((z as i32 - cz as i32).pow(2)
                             + (y as i32 - cy as i32).pow(2)
                             + (x as i32 - cx as i32).pow(2)) as f64)
                        .sqrt();
                    if d <= radius {
                        vol[z * sy * sx + y * sx + x] = true;
                    }
                }
            }
        }
        let dist = distance_transform_3d(&vol, [sz as u32, sy as u32, sx as u32]);
        // Center voxel is foreground → distance 0
        assert_eq!(dist[cz * sy * sx + cy * sx + cx], 0.0);

        // Voxel just outside the sphere at (cz, cy, cx+4) should have distance ~1
        let outside_idx = cz * sy * sx + cy * sx + (cx + 4);
        assert!(
            !vol[outside_idx],
            "test setup: voxel at cx+4 should be background"
        );
        let d_outside = dist[outside_idx];
        assert!(
            d_outside >= 0.9 && d_outside <= 1.5,
            "voxel just outside sphere: dist={d_outside}"
        );
    }

    // -----------------------------------------------------------------------
    // Dilation and Erosion
    // -----------------------------------------------------------------------

    #[test]
    fn dilate_expands_volume() {
        let mut vol = empty_vol(10, 10, 10);
        // Single voxel at center
        set(&mut vol, 10, 10, 5, 5, 5);
        let dilated = dilate_3d(&vol, [10, 10, 10], 2);
        // Original voxel still foreground
        assert!(dilated[5 * 10 * 10 + 5 * 10 + 5]);
        // Voxels within radius 2 become foreground
        assert!(dilated[5 * 10 * 10 + 5 * 10 + 7]); // x+2
        assert!(dilated[5 * 10 * 10 + 7 * 10 + 5]); // y+2
        // Voxels beyond radius 2 remain background
        assert!(!dilated[5 * 10 * 10 + 5 * 10 + 8]); // x+3
        // More foreground than before
        let fg_before: usize = vol.iter().filter(|&&v| v).count();
        let fg_after: usize = dilated.iter().filter(|&&v| v).count();
        assert!(fg_after > fg_before);
    }

    #[test]
    fn erode_shrinks_volume() {
        let mut vol = empty_vol(12, 12, 12);
        fill_box(&mut vol, 12, 12, 1, 1, 1, 11, 11, 11);
        let eroded = erode_3d(&vol, [12, 12, 12], 2);
        // Interior should remain
        assert!(eroded[6 * 12 * 12 + 6 * 12 + 6]);
        // Boundary should be removed
        assert!(!eroded[1 * 12 * 12 + 6 * 12 + 6]);
        // Less foreground than before
        let fg_before: usize = vol.iter().filter(|&&v| v).count();
        let fg_after: usize = eroded.iter().filter(|&&v| v).count();
        assert!(fg_after < fg_before);
    }

    #[test]
    fn dilate_radius_zero_unchanged() {
        let mut vol = empty_vol(6, 6, 6);
        fill_box(&mut vol, 6, 6, 1, 1, 1, 4, 4, 4);
        let dilated = dilate_3d(&vol, [6, 6, 6], 0);
        assert_eq!(dilated, vol);
    }

    #[test]
    fn erode_radius_zero_unchanged() {
        let mut vol = empty_vol(6, 6, 6);
        fill_box(&mut vol, 6, 6, 1, 1, 1, 4, 4, 4);
        let eroded = erode_3d(&vol, [6, 6, 6], 0);
        assert_eq!(eroded, vol);
    }

    #[test]
    fn close_dilate_then_erode_preserves_interior() {
        // Closing (dilate then erode) on a solid cube should roughly preserve it.
        let mut vol = empty_vol(14, 14, 14);
        fill_box(&mut vol, 14, 14, 3, 3, 3, 11, 11, 11);
        let closed = erode_3d(&dilate_3d(&vol, [14, 14, 14], 1), [14, 14, 14], 1);
        // Interior voxels should remain foreground
        assert!(closed[7 * 14 * 14 + 7 * 14 + 7], "interior should survive close");
        // Volume shouldn't grow (closing may slightly shrink at corners)
        let fg_orig: usize = vol.iter().filter(|&&v| v).count();
        let fg_closed: usize = closed.iter().filter(|&&v| v).count();
        assert!(
            fg_closed >= fg_orig * 80 / 100,
            "closing should preserve >80% of volume: before={fg_orig} after={fg_closed}"
        );
    }

    // -----------------------------------------------------------------------
    // Remove Small Components
    // -----------------------------------------------------------------------

    #[test]
    fn remove_single_voxel_noise() {
        let mut vol = empty_vol(10, 10, 10);
        // Large blob
        fill_box(&mut vol, 10, 10, 1, 1, 1, 7, 7, 7);
        // Noise: single voxel far away
        set(&mut vol, 10, 10, 9, 9, 9);
        let (mut labels, count) = connected_components_3d(&vol, [10, 10, 10], 6);
        assert_eq!(count, 2);
        let removed = remove_small_components(&mut labels, [10, 10, 10], 10);
        assert_eq!(removed, 1, "should remove the 1-voxel noise component");
        // Noise voxel should now be background
        assert_eq!(labels[9 * 10 * 10 + 9 * 10 + 9], 0);
        // Large blob should still be labeled
        assert_ne!(labels[3 * 10 * 10 + 3 * 10 + 3], 0);
    }

    #[test]
    fn remove_small_components_none_small() {
        let mut vol = empty_vol(8, 8, 8);
        fill_box(&mut vol, 8, 8, 0, 0, 0, 4, 4, 4);
        fill_box(&mut vol, 8, 8, 4, 4, 4, 8, 8, 8);
        let (mut labels, _) = connected_components_3d(&vol, [8, 8, 8], 6);
        let removed = remove_small_components(&mut labels, [8, 8, 8], 2);
        assert_eq!(removed, 0, "nothing should be removed when all components are large");
    }

    #[test]
    fn remove_small_components_all_small() {
        // Volume with only single-voxel components
        let mut vol = empty_vol(5, 5, 5);
        set(&mut vol, 5, 5, 0, 0, 0);
        set(&mut vol, 5, 5, 4, 4, 4);
        let (mut labels, count) = connected_components_3d(&vol, [5, 5, 5], 6);
        assert_eq!(count, 2);
        let removed = remove_small_components(&mut labels, [5, 5, 5], 2);
        assert_eq!(removed, 2);
        assert!(labels.iter().all(|&l| l == 0));
    }
}
