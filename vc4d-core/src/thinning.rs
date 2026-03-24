/// 3D topological thinning — reduces a binary volume to its medial axis skeleton.
///
/// Uses a simplified Palágyi-Kuba 6-subiteration algorithm for 26-connected objects.
/// Each full iteration consists of 6 sub-iterations (one per face direction).
/// In each sub-iteration, border voxels that are simple points (not endpoints)
/// are removed simultaneously. Stops when stable.
///
/// Returns the skeleton as a boolean mask (same shape as input).
pub fn thin_3d(mask: &[bool], shape: [u32; 3]) -> Vec<bool> {
    let [sz, sy, sx] = shape;
    let total = (sz * sy * sx) as usize;
    if total == 0 {
        return Vec::new();
    }

    let mut current = mask.to_vec();

    // 6 face directions as (dz, dy, dx) — the "border voxel must have a background
    // neighbor in this direction"
    let directions: [(i32, i32, i32); 6] = [
        (0, 0, 1),   // +x
        (0, 0, -1),  // -x
        (0, 1, 0),   // +y
        (0, -1, 0),  // -y
        (1, 0, 0),   // +z
        (-1, 0, 0),  // -z
    ];

    loop {
        let mut any_deleted = false;

        for &(dz, dy, dx) in &directions {
            let mut to_delete: Vec<usize> = Vec::new();

            for z in 0..sz {
                for y in 0..sy {
                    for x in 0..sx {
                        let idx = flat(x, y, z, sx, sy);
                        if !current[idx] {
                            continue;
                        }

                        // Must be a border voxel in this direction
                        let nz = z as i32 + dz;
                        let ny = y as i32 + dy;
                        let nx = x as i32 + dx;
                        if !in_bounds(nx, ny, nz, sx, sy, sz) {
                            // Face of volume = border
                        } else if current[flat(nx as u32, ny as u32, nz as u32, sx, sy)] {
                            // Neighbor in this direction is foreground → not a border voxel for this direction
                            continue;
                        }

                        if !is_endpoint(&current, shape, z, y, x)
                            && is_simple_point(&current, shape, z, y, x)
                        {
                            to_delete.push(idx);
                        }
                    }
                }
            }

            if !to_delete.is_empty() {
                any_deleted = true;
                for idx in to_delete {
                    current[idx] = false;
                }
            }
        }

        if !any_deleted {
            break;
        }
    }

    current
}

/// Check if a voxel is an endpoint: at most 1 foreground 26-neighbor.
/// Endpoints are preserved to maintain branch tips.
fn is_endpoint(mask: &[bool], shape: [u32; 3], z: u32, y: u32, x: u32) -> bool {
    let [sz, sy, sx] = shape;
    let mut count = 0u32;
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dz == 0 && dy == 0 && dx == 0 {
                    continue;
                }
                let nz = z as i32 + dz;
                let ny = y as i32 + dy;
                let nx = x as i32 + dx;
                if in_bounds(nx, ny, nz, sx, sy, sz)
                    && mask[flat(nx as u32, ny as u32, nz as u32, sx, sy)]
                {
                    count += 1;
                    if count > 1 {
                        return false;
                    }
                }
            }
        }
    }
    true // 0 or 1 foreground neighbors
}

/// Check if a voxel is a simple point: removing it doesn't change topology.
///
/// A voxel is simple if its 26-neighborhood (with the voxel removed) has exactly
/// one 26-connected foreground component AND one 6-connected background component
/// (using the Jordan-curve duality for 3D: 26-fg / 6-bg).
///
/// We test the foreground connectivity in the 3×3×3 neighbourhood (26 neighbors)
/// and the background 6-connectivity (face-adjacent in the neighbourhood).
fn is_simple_point(mask: &[bool], shape: [u32; 3], z: u32, y: u32, x: u32) -> bool {
    let [sz, sy, sx] = shape;

    // Extract 3×3×3 neighbourhood (index: [dz+1][dy+1][dx+1], center = [1][1][1])
    let mut nb = [false; 27];
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let nz = z as i32 + dz;
                let ny = y as i32 + dy;
                let nx = x as i32 + dx;
                let ni = ((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1)) as usize;
                if in_bounds(nx, ny, nz, sx, sy, sz) {
                    nb[ni] = mask[flat(nx as u32, ny as u32, nz as u32, sx, sy)];
                }
                // Out-of-bounds = background (false)
            }
        }
    }
    // Remove center
    nb[13] = false;

    // Count 26-connected foreground components in neighbourhood (excluding center)
    let fg_components = count_components_26(&nb);
    if fg_components != 1 {
        return false;
    }

    // Count 6-connected background components in neighbourhood (excluding center)
    let bg_components = count_bg_components_6(&nb);
    bg_components == 1
}

/// Count 26-connected foreground components in a 3×3×3 neighbourhood array.
/// Index layout: i = (dz+1)*9 + (dy+1)*3 + (dx+1), center = 13 (excluded).
fn count_components_26(nb: &[bool; 27]) -> usize {
    let mut visited = [false; 27];
    let mut count = 0;
    for start in 0..27 {
        if start == 13 || !nb[start] || visited[start] {
            continue;
        }
        // BFS
        count += 1;
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(cur) = stack.pop() {
            let (cz, cy, cx) = (cur / 9, (cur % 9) / 3, cur % 3);
            for dz in -1i32..=1 {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dz == 0 && dy == 0 && dx == 0 {
                            continue;
                        }
                        let nz = cz as i32 + dz;
                        let ny = cy as i32 + dy;
                        let nx = cx as i32 + dx;
                        if nz < 0 || nz > 2 || ny < 0 || ny > 2 || nx < 0 || nx > 2 {
                            continue;
                        }
                        let ni = (nz * 9 + ny * 3 + nx) as usize;
                        if ni != 13 && nb[ni] && !visited[ni] {
                            visited[ni] = true;
                            stack.push(ni);
                        }
                    }
                }
            }
        }
    }
    count
}

/// Count 6-connected background components in the 3×3×3 neighbourhood.
/// Background = !nb[i] and i != 13 (center excluded from bg count).
/// Only face-adjacent (6-connectivity) links between background voxels.
///
/// Border voxels of the 3×3×3 cube (coord = 0 or 2) are treated as connected
/// to the implicit exterior background region.
fn count_bg_components_6(nb: &[bool; 27]) -> usize {
    // bg[i] = true if voxel i is background (not foreground, not center)
    let mut bg = [false; 27];
    for i in 0..27usize {
        if i != 13 {
            bg[i] = !nb[i];
        }
    }

    // visited[0..27] = cube voxels, visited[27] = exterior region
    let mut visited = [false; 28];
    let mut count = 0usize;

    let face6: [(i32, i32, i32); 6] =
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];

    // BFS helper that uses index 27 as "exterior"
    let bfs = |start: usize, visited: &mut [bool; 28], bg: &[bool; 27]| {
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(cur) = stack.pop() {
            if cur == 27 {
                // Flood all unvisited border bg voxels as part of exterior
                for bi in 0..27usize {
                    if bi == 13 || !bg[bi] || visited[bi] {
                        continue;
                    }
                    let (bz, by, bx) = (bi / 9, (bi % 9) / 3, bi % 3);
                    if bz == 0 || bz == 2 || by == 0 || by == 2 || bx == 0 || bx == 2 {
                        visited[bi] = true;
                        stack.push(bi);
                    }
                }
            } else {
                let (cz, cy, cx) = (cur / 9, (cur % 9) / 3, cur % 3);
                for (dz, dy, dx) in face6 {
                    let nz = cz as i32 + dz;
                    let ny = cy as i32 + dy;
                    let nx = cx as i32 + dx;
                    if nz < 0 || nz > 2 || ny < 0 || ny > 2 || nx < 0 || nx > 2 {
                        // Steps outside cube → connect to exterior
                        if !visited[27] {
                            visited[27] = true;
                            stack.push(27);
                        }
                        continue;
                    }
                    let ni = (nz * 9 + ny * 3 + nx) as usize;
                    if ni != 13 && bg[ni] && !visited[ni] {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
    };

    // First: check if exterior region exists and seed it
    let mut has_border_bg = false;
    for i in 0..27usize {
        if i == 13 || !bg[i] {
            continue;
        }
        let (iz, iy, ix) = (i / 9, (i % 9) / 3, i % 3);
        if iz == 0 || iz == 2 || iy == 0 || iy == 2 || ix == 0 || ix == 2 {
            has_border_bg = true;
            break;
        }
    }
    if has_border_bg {
        count += 1;
        visited[27] = true;
        bfs(27, &mut visited, &bg);
    }

    // BFS for any remaining unvisited bg voxels (interior enclosed regions)
    for start in 0..27usize {
        if start != 13 && bg[start] && !visited[start] {
            count += 1;
            bfs(start, &mut visited, &bg);
        }
    }

    count
}

#[inline(always)]
fn flat(x: u32, y: u32, z: u32, sx: u32, sy: u32) -> usize {
    (z * sy * sx + y * sx + x) as usize
}

#[inline(always)]
fn in_bounds(x: i32, y: i32, z: i32, sx: u32, sy: u32, sz: u32) -> bool {
    x >= 0 && y >= 0 && z >= 0 && x < sx as i32 && y < sy as i32 && z < sz as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_mask(shape: [u32; 3], f: impl Fn(u32, u32, u32) -> bool) -> Vec<bool> {
        let [sz, sy, sx] = shape;
        let mut v = vec![false; (sz * sy * sx) as usize];
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    v[flat(x, y, z, sx, sy)] = f(z, y, x);
                }
            }
        }
        v
    }

    fn count_true(v: &[bool]) -> usize {
        v.iter().filter(|&&b| b).count()
    }

    #[test]
    fn empty_input_returns_empty() {
        let result = thin_3d(&[], [0, 0, 0]);
        assert!(result.is_empty());
    }

    #[test]
    fn single_voxel_preserved() {
        let mask = vec![true];
        let result = thin_3d(&mask, [1, 1, 1]);
        assert_eq!(result, vec![true]);
    }

    #[test]
    fn thin_tube_unchanged() {
        // 1-voxel-thick line along x: already a skeleton
        let shape = [1u32, 1, 10];
        let mask = make_mask(shape, |_z, _y, _x| true);
        let result = thin_3d(&mask, shape);
        // All voxels are endpoints (≤1 neighbor at tips, chain in middle)
        // Line voxels have exactly 2 neighbors (except endpoints with 1) — they are NOT endpoints
        // But they are also not simple (removing a middle voxel splits the line)
        // So a 1×1×N line should be fully preserved.
        assert_eq!(count_true(&result), 10, "thin tube should be unchanged");
    }

    #[test]
    fn solid_cube_thinned_to_fewer_voxels() {
        // 7×7×7 solid cube should thin to far fewer voxels
        let shape = [7u32, 7, 7];
        let mask = make_mask(shape, |_, _, _| true);
        let result = thin_3d(&mask, shape);
        let remaining = count_true(&result);
        assert!(remaining < 7 * 7 * 7, "cube should be thinned, got {}", remaining);
        assert!(remaining > 0, "result should not be empty");
    }

    #[test]
    fn solid_slab_thinned() {
        // 1×7×7 slab: single z-layer. The simplified thinning removes interior 2D voxels
        // (which are simple points in 3D). Verify it thinned at all.
        let shape = [1u32, 7, 7];
        let mask = make_mask(shape, |_, _, _| true);
        let result = thin_3d(&mask, shape);
        let remaining = count_true(&result);
        assert!(remaining < 7 * 7, "slab should thin: {}", remaining);
        // thinning must not add voxels
        for (o, r) in mask.iter().zip(result.iter()) {
            assert!(!(*r && !*o), "thinning added a voxel");
        }
    }

    #[test]
    fn foreground_never_gains_voxels() {
        // Thinning can only remove voxels, never add them
        let shape = [5u32, 5, 5];
        let mask = make_mask(shape, |z, y, x| z < 4 && y < 4 && x < 4);
        let result = thin_3d(&mask, shape);
        for (i, (&orig, &res)) in mask.iter().zip(result.iter()).enumerate() {
            if !orig {
                assert!(!res, "voxel {} was background but became foreground", i);
            }
        }
    }

    #[test]
    fn is_endpoint_single_neighbor() {
        // Line of 3 voxels: center has 2 neighbors → not endpoint
        let shape = [1u32, 1, 3];
        let mask = make_mask(shape, |_, _, _| true);
        assert!(!is_endpoint(&mask, shape, 0, 0, 1), "middle of line is not endpoint");
        assert!(is_endpoint(&mask, shape, 0, 0, 0), "left end is endpoint");
        assert!(is_endpoint(&mask, shape, 0, 0, 2), "right end is endpoint");
    }

    #[test]
    fn is_endpoint_isolated_voxel() {
        let shape = [1u32, 1, 1];
        let mask = vec![true];
        assert!(is_endpoint(&mask, shape, 0, 0, 0), "isolated voxel is endpoint (0 neighbors)");
    }

    #[test]
    fn t_junction_endpoints_preserved() {
        // T-junction: horizontal arm y=3 x=0..6, vertical arm x=3 y=0..3, all z=0.
        // After thinning, all 3 tips (endpoints) must remain.
        // The junction center may or may not be preserved by the simplified local test,
        // but the skeleton must not disconnect any arm from the others.
        let shape = [1u32, 7, 7];
        let mut mask = make_mask(shape, |_, _, _| false);
        for x in 0..7u32 {
            mask[flat(x, 3, 0, 7, 7)] = true;
        }
        for y in 0..4u32 {
            mask[flat(3, y, 0, 7, 7)] = true;
        }
        let result = thin_3d(&mask, shape);
        // All 3 arm tips (endpoints) must survive
        assert!(result[flat(0, 3, 0, 7, 7)], "left tip preserved");
        assert!(result[flat(6, 3, 0, 7, 7)], "right tip preserved");
        assert!(result[flat(3, 0, 0, 7, 7)], "top tip preserved");
        // Result must be non-empty
        assert!(count_true(&result) > 0, "t-junction result not empty");
    }
}
