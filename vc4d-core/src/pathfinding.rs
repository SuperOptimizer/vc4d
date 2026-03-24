/// 3D Dijkstra pathfinding for skeleton extraction and path-guided surface growth.

use std::collections::BinaryHeap;

// ---------------------------------------------------------------------------
// Neighbor generation
// ---------------------------------------------------------------------------

/// Generate neighbor offsets for the given connectivity (6, 18, or 26).
/// Panics in debug if connectivity is not one of those three values.
fn neighbor_offsets(connectivity: u8) -> &'static [[i32; 3]] {
    // 6-connected: face neighbors
    const FACE: [[i32; 3]; 6] = [
        [-1, 0, 0], [1, 0, 0],
        [0, -1, 0], [0, 1, 0],
        [0, 0, -1], [0, 0, 1],
    ];
    // 18-connected: face + edge neighbors
    const EDGE: [[i32; 3]; 12] = [
        [-1,-1, 0], [-1, 1, 0], [1,-1, 0], [1, 1, 0],
        [-1, 0,-1], [-1, 0, 1], [1, 0,-1], [1, 0, 1],
        [0,-1,-1], [0,-1, 1], [0, 1,-1], [0, 1, 1],
    ];
    // 26-connected: face + edge + corner neighbors
    const CORNER: [[i32; 3]; 8] = [
        [-1,-1,-1], [-1,-1, 1], [-1, 1,-1], [-1, 1, 1],
        [ 1,-1,-1], [ 1,-1, 1], [ 1, 1,-1], [ 1, 1, 1],
    ];

    // Static combined slices
    static OFFSETS_6:  [[i32;3]; 6]  = [
        [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
    ];
    static OFFSETS_18: [[i32;3]; 18] = [
        // face
        [-1, 0, 0], [1, 0, 0], [0,-1, 0], [0, 1, 0], [0, 0,-1], [0, 0, 1],
        // edge
        [-1,-1, 0], [-1, 1, 0], [1,-1, 0], [1, 1, 0],
        [-1, 0,-1], [-1, 0, 1], [1, 0,-1], [1, 0, 1],
        [ 0,-1,-1], [ 0,-1, 1], [0, 1,-1], [0, 1, 1],
    ];
    static OFFSETS_26: [[i32;3]; 26] = [
        // face
        [-1, 0, 0], [1, 0, 0], [0,-1, 0], [0, 1, 0], [0, 0,-1], [0, 0, 1],
        // edge
        [-1,-1, 0], [-1, 1, 0], [1,-1, 0], [1, 1, 0],
        [-1, 0,-1], [-1, 0, 1], [1, 0,-1], [1, 0, 1],
        [ 0,-1,-1], [ 0,-1, 1], [0, 1,-1], [0, 1, 1],
        // corner
        [-1,-1,-1], [-1,-1, 1], [-1, 1,-1], [-1, 1, 1],
        [ 1,-1,-1], [ 1,-1, 1], [ 1, 1,-1], [ 1, 1, 1],
    ];

    let _ = (FACE, EDGE, CORNER); // suppress unused warnings on the consts
    match connectivity {
        6  => &OFFSETS_6,
        18 => &OFFSETS_18,
        _  => &OFFSETS_26,  // default to 26 for any other value
    }
}

#[inline(always)]
fn idx(z: u32, y: u32, x: u32, sy: u32, sx: u32) -> usize {
    z as usize * sy as usize * sx as usize + y as usize * sx as usize + x as usize
}

// ---------------------------------------------------------------------------
// Dijkstra — point-to-point
// ---------------------------------------------------------------------------

/// Find shortest path through a 3D volume using Dijkstra's algorithm.
///
/// `cost_fn` maps a voxel's f32 value to the traversal cost for entering
/// that voxel. Costs must be non-negative. Connectivity is 6, 18, or 26
/// (any other value is treated as 26).
///
/// Returns `(path, total_cost)` where `path` is a list of `[z, y, x]`
/// coordinates from `start` to `end` (inclusive), or `None` if no path exists.
pub fn dijkstra_3d(
    data: &[f32],
    shape: [u32; 3],
    start: [u32; 3],
    end: [u32; 3],
    connectivity: u8,
    cost_fn: impl Fn(f32) -> f32,
) -> Option<(Vec<[u32; 3]>, f64)> {
    let [sz, sy, sx] = shape;
    let n = sz as usize * sy as usize * sx as usize;
    if data.len() != n { return None; }

    // Handle degenerate case
    if start == end {
        let cost = cost_fn(data[idx(start[0], start[1], start[2], sy, sx)]) as f64;
        return Some((vec![start], cost));
    }

    let offsets = neighbor_offsets(connectivity);
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![u32::MAX; n];  // flat index of predecessor

    let start_idx = idx(start[0], start[1], start[2], sy, sx);
    dist[start_idx] = cost_fn(data[start_idx]) as f64;

    // Min-heap: (Reverse(cost * 1e9 as u64), flat_index)
    // We use ordered_float trick: store cost as bits of f64 (always finite here)
    // Simpler: use a newtype. Even simpler: wrap in a struct with Ord.
    #[derive(PartialEq)]
    struct State { cost: f64, idx: usize }
    impl Eq for State {}
    impl PartialOrd for State {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
    }
    impl Ord for State {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // min-heap: reverse order
            other.cost.partial_cmp(&self.cost).unwrap_or(std::cmp::Ordering::Equal)
                .then(self.idx.cmp(&other.idx))
        }
    }

    let mut heap = BinaryHeap::new();
    heap.push(State { cost: dist[start_idx], idx: start_idx });

    let end_idx = idx(end[0], end[1], end[2], sy, sx);

    while let Some(State { cost, idx: cur_idx }) = heap.pop() {
        if cost > dist[cur_idx] { continue; } // stale entry
        if cur_idx == end_idx { break; }

        let cz = (cur_idx / (sy as usize * sx as usize)) as i32;
        let cy = ((cur_idx / sx as usize) % sy as usize) as i32;
        let cx = (cur_idx % sx as usize) as i32;

        for &[dz, dy, dx] in offsets {
            let nz = cz + dz;
            let ny = cy + dy;
            let nx = cx + dx;
            if nz < 0 || ny < 0 || nx < 0 { continue; }
            let (nz, ny, nx) = (nz as u32, ny as u32, nx as u32);
            if nz >= sz || ny >= sy || nx >= sx { continue; }

            let n_idx = idx(nz, ny, nx, sy, sx);
            // Step cost: cost of entering the neighbor, scaled by Euclidean distance
            let step_dist = ((dz * dz + dy * dy + dx * dx) as f64).sqrt();
            let edge_cost = cost_fn(data[n_idx]) as f64 * step_dist;
            if edge_cost < 0.0 { continue; } // skip negative costs

            let new_cost = dist[cur_idx] + edge_cost;
            if new_cost < dist[n_idx] {
                dist[n_idx] = new_cost;
                prev[n_idx] = cur_idx as u32;
                heap.push(State { cost: new_cost, idx: n_idx });
            }
        }
    }

    if dist[end_idx].is_infinite() { return None; }

    // Reconstruct path by following prev pointers
    let mut path = Vec::new();
    let mut cur = end_idx;
    loop {
        let cz = (cur / (sy as usize * sx as usize)) as u32;
        let cy = ((cur / sx as usize) % sy as usize) as u32;
        let cx = (cur % sx as usize) as u32;
        path.push([cz, cy, cx]);
        if cur == start_idx { break; }
        let p = prev[cur] as usize;
        if p == u32::MAX as usize { return None; } // disconnected
        cur = p;
    }
    path.reverse();
    Some((path, dist[end_idx]))
}

// ---------------------------------------------------------------------------
// Dijkstra — distance map (single-source, all destinations)
// ---------------------------------------------------------------------------

/// Find shortest distances from a single source to all reachable voxels.
///
/// Returns a distance map with one f64 per voxel. Unreachable voxels have
/// `f64::INFINITY`. The source voxel has distance `cost_fn(source_value)`.
pub fn dijkstra_distance_map(
    data: &[f32],
    shape: [u32; 3],
    source: [u32; 3],
    connectivity: u8,
    cost_fn: impl Fn(f32) -> f32,
) -> Vec<f64> {
    let [sz, sy, sx] = shape;
    let n = sz as usize * sy as usize * sx as usize;
    if data.len() != n {
        return vec![f64::INFINITY; n];
    }

    let offsets = neighbor_offsets(connectivity);
    let mut dist = vec![f64::INFINITY; n];

    #[derive(PartialEq)]
    struct State { cost: f64, idx: usize }
    impl Eq for State {}
    impl PartialOrd for State {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
    }
    impl Ord for State {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.cost.partial_cmp(&self.cost).unwrap_or(std::cmp::Ordering::Equal)
                .then(self.idx.cmp(&other.idx))
        }
    }

    let src_idx = idx(source[0], source[1], source[2], sy, sx);
    dist[src_idx] = cost_fn(data[src_idx]) as f64;

    let mut heap = BinaryHeap::new();
    heap.push(State { cost: dist[src_idx], idx: src_idx });

    while let Some(State { cost, idx: cur_idx }) = heap.pop() {
        if cost > dist[cur_idx] { continue; }

        let cz = (cur_idx / (sy as usize * sx as usize)) as i32;
        let cy = ((cur_idx / sx as usize) % sy as usize) as i32;
        let cx = (cur_idx % sx as usize) as i32;

        for &[dz, dy, dx] in offsets {
            let nz = cz + dz;
            let ny = cy + dy;
            let nx = cx + dx;
            if nz < 0 || ny < 0 || nx < 0 { continue; }
            let (nz, ny, nx) = (nz as u32, ny as u32, nx as u32);
            if nz >= sz || ny >= sy || nx >= sx { continue; }

            let n_idx = idx(nz, ny, nx, sy, sx);
            let step_dist = ((dz * dz + dy * dy + dx * dx) as f64).sqrt();
            let edge_cost = cost_fn(data[n_idx]) as f64 * step_dist;
            if edge_cost < 0.0 { continue; }

            let new_cost = dist[cur_idx] + edge_cost;
            if new_cost < dist[n_idx] {
                dist[n_idx] = new_cost;
                heap.push(State { cost: new_cost, idx: n_idx });
            }
        }
    }

    dist
}

// ---------------------------------------------------------------------------
// Skeleton path (medial-axis-guided Dijkstra)
// ---------------------------------------------------------------------------

/// Approximate distance transform: BFS distance from the nearest boundary
/// (background voxel OR volume edge) for each foreground voxel.
fn distance_from_boundary(mask: &[bool], shape: [u32; 3]) -> Vec<f32> {
    let [sz, sy, sx] = shape;
    let n = sz as usize * sy as usize * sx as usize;
    let mut dt = vec![f32::INFINITY; n];

    // Seed: background voxels AND foreground voxels on the volume border start at distance 0/1.
    // This ensures even all-foreground volumes have meaningful distance values.
    let mut queue = std::collections::VecDeque::new();
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                let i = idx(z, y, x, sy, sx);
                if !mask[i] {
                    // Background voxel: distance 0
                    dt[i] = 0.0;
                    queue.push_back(i);
                } else {
                    // Foreground voxel on the volume boundary: seed with distance 1
                    let on_border = z == 0 || z == sz - 1 || y == 0 || y == sy - 1 || x == 0 || x == sx - 1;
                    if on_border {
                        dt[i] = 1.0;
                        queue.push_back(i);
                    }
                }
            }
        }
    }

    let offsets_6: [[i32; 3]; 6] = [
        [-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]
    ];

    while let Some(cur) = queue.pop_front() {
        let cz = (cur / (sy as usize * sx as usize)) as i32;
        let cy = ((cur / sx as usize) % sy as usize) as i32;
        let cx = (cur % sx as usize) as i32;

        for [dz, dy, dx] in offsets_6 {
            let nz = cz + dz;
            let ny = cy + dy;
            let nx = cx + dx;
            if nz < 0 || ny < 0 || nx < 0 { continue; }
            let (nz, ny, nx) = (nz as u32, ny as u32, nx as u32);
            if nz >= sz || ny >= sy || nx >= sx { continue; }
            let n_idx = idx(nz, ny, nx, sy, sx);
            if dt[n_idx].is_infinite() {
                dt[n_idx] = dt[cur] + 1.0;
                queue.push_back(n_idx);
            }
        }
    }

    dt
}

/// Extract the skeleton path between two points in a binary mask.
///
/// Cost is inversely proportional to distance from the boundary: voxels near
/// the medial axis (center of the object) have the lowest cost. The resulting
/// path tends to follow the centerline/skeleton of the object.
///
/// Returns `None` if either endpoint is outside the mask or no path exists.
pub fn skeleton_path(
    mask: &[bool],
    shape: [u32; 3],
    start: [u32; 3],
    end: [u32; 3],
) -> Option<Vec<[u32; 3]>> {
    let [sz, sy, sx] = shape;
    let n = sz as usize * sy as usize * sx as usize;
    if mask.len() != n { return None; }

    // Verify endpoints are inside the mask
    let si = idx(start[0], start[1], start[2], sy, sx);
    let ei = idx(end[0], end[1], end[2], sy, sx);
    if !mask[si] || !mask[ei] { return None; }

    let dt = distance_from_boundary(mask, shape);

    // Cost: 1 / (dt + 1) — voxels farther from boundary cost less
    // Background voxels (dt == 0) cost ∞ → block traversal
    let cost_fn = |flat_idx: usize| -> f64 {
        if !mask[flat_idx] { return f64::INFINITY; }
        let d = dt[flat_idx];
        if d <= 0.0 { 1.0_f64 } else { 1.0 / (d as f64 + 1.0) }
    };

    // Dijkstra with custom cost via flat indices (reuse logic inline)
    let offsets = neighbor_offsets(26);
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![u32::MAX; n];

    dist[si] = cost_fn(si);

    #[derive(PartialEq)]
    struct State { cost: f64, idx: usize }
    impl Eq for State {}
    impl PartialOrd for State {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
    }
    impl Ord for State {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.cost.partial_cmp(&self.cost).unwrap_or(std::cmp::Ordering::Equal)
                .then(self.idx.cmp(&other.idx))
        }
    }

    let mut heap = BinaryHeap::new();
    heap.push(State { cost: dist[si], idx: si });

    while let Some(State { cost, idx: cur_idx }) = heap.pop() {
        if cost > dist[cur_idx] { continue; }
        if cur_idx == ei { break; }

        let cz = (cur_idx / (sy as usize * sx as usize)) as i32;
        let cy = ((cur_idx / sx as usize) % sy as usize) as i32;
        let cx = (cur_idx % sx as usize) as i32;

        for &[dz, dy, dx] in offsets {
            let nz = cz + dz;
            let ny = cy + dy;
            let nx = cx + dx;
            if nz < 0 || ny < 0 || nx < 0 { continue; }
            let (nz, ny, nx) = (nz as u32, ny as u32, nx as u32);
            if nz >= sz || ny >= sy || nx >= sx { continue; }

            let n_idx = idx(nz, ny, nx, sy, sx);
            let step_dist = ((dz * dz + dy * dy + dx * dx) as f64).sqrt();
            let edge_cost = cost_fn(n_idx) * step_dist;
            if edge_cost.is_infinite() { continue; }

            let new_cost = dist[cur_idx] + edge_cost;
            if new_cost < dist[n_idx] {
                dist[n_idx] = new_cost;
                prev[n_idx] = cur_idx as u32;
                heap.push(State { cost: new_cost, idx: n_idx });
            }
        }
    }

    if dist[ei].is_infinite() { return None; }

    let mut path = Vec::new();
    let mut cur = ei;
    loop {
        let cz = (cur / (sy as usize * sx as usize)) as u32;
        let cy = ((cur / sx as usize) % sy as usize) as u32;
        let cx = (cur % sx as usize) as u32;
        path.push([cz, cy, cx]);
        if cur == si { break; }
        let p = prev[cur] as usize;
        if p == u32::MAX as usize { return None; }
        cur = p;
    }
    path.reverse();
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform_volume(sz: u32, sy: u32, sx: u32, val: f32) -> Vec<f32> {
        vec![val; sz as usize * sy as usize * sx as usize]
    }

    /// Build a volume where a cuboid region [z0..z1, y0..y1, x0..x1] has `high` cost
    /// and everything else has `low` cost.
    fn obstacle_volume(
        sz: u32, sy: u32, sx: u32,
        z0: u32, z1: u32, y0: u32, y1: u32, x0: u32, x1: u32,
        low: f32, high: f32,
    ) -> Vec<f32> {
        let mut v = vec![low; sz as usize * sy as usize * sx as usize];
        for z in z0..z1 {
            for y in y0..y1 {
                for x in x0..x1 {
                    v[idx(z, y, x, sy, sx)] = high;
                }
            }
        }
        v
    }

    #[test]
    fn straight_line_path() {
        // 1×1×10 volume, all cost 1.0. Path from x=0 to x=9.
        let vol = uniform_volume(1, 1, 10, 1.0);
        let (path, _cost) = dijkstra_3d(&vol, [1, 1, 10], [0,0,0], [0,0,9], 6, |v| v).unwrap();
        assert_eq!(path.first(), Some(&[0u32, 0, 0]));
        assert_eq!(path.last(), Some(&[0u32, 0, 9]));
        assert_eq!(path.len(), 10);
    }

    #[test]
    fn start_equals_end() {
        let vol = uniform_volume(5, 5, 5, 1.0);
        let (path, cost) = dijkstra_3d(&vol, [5,5,5], [2,2,2], [2,2,2], 6, |v| v).unwrap();
        assert_eq!(path, vec![[2u32, 2, 2]]);
        assert!(cost > 0.0);
    }

    #[test]
    fn path_around_obstacle() {
        // 1×10×10 volume with a full-height wall at x=5 (infinite cost via cost_fn).
        // The path from (0,0,0) to (0,0,9) cannot cross x=5 directly.
        // With 6-connectivity in a 1-z-layer volume, movement is only in y/x.
        // Since the wall spans all y, the path must go around by routing through
        // rows y>0 to "get behind" the wall — but in 2D this isn't possible without
        // crossing x=5. Instead we use a partial wall (y=1..9) leaving a gap at y=0 and y=9.
        let vol = obstacle_volume(1, 10, 10, 0, 1, 1, 9, 5, 6, 1.0, f32::INFINITY);
        // cost_fn: infinite cost voxels block the path
        let cost_fn = |v: f32| if v.is_infinite() || v > 100.0 { 1e18 } else { v };
        let (path, _cost) = dijkstra_3d(&vol, [1, 10, 10], [0,0,0], [0,0,9], 6, cost_fn).unwrap();
        assert_eq!(path.first(), Some(&[0u32, 0, 0]));
        assert_eq!(path.last(), Some(&[0u32, 0, 9]));
        // Path must NOT go through y=1..8, x=5 (the obstacle region)
        for &[_z, y, x] in &path {
            let blocked = x == 5 && y >= 1 && y <= 8;
            assert!(!blocked, "path went through obstacle at y={y}, x={x}");
        }
    }

    #[test]
    fn unreachable_returns_none() {
        // Surround end with infinite-cost barrier (cost_fn returns infinity for 0.0 values)
        let mut vol = uniform_volume(3, 3, 3, 1.0);
        // Make all neighbors of [1,1,2] have value 0 (cost = infinity)
        for &(z,y,x) in &[(1u32,1u32,1u32),(1,0,2),(1,2,2),(0,1,2),(2,1,2)] {
            vol[idx(z, y, x, 3, 3)] = 0.0;
        }
        let cost_fn = |v: f32| if v == 0.0 { f32::INFINITY } else { v };
        let result = dijkstra_3d(&vol, [3,3,3], [0,0,0], [1,1,2], 6, cost_fn);
        assert!(result.is_none());
    }

    #[test]
    fn distance_map_source_has_min_distance() {
        let vol = uniform_volume(5, 5, 5, 1.0);
        let dm = dijkstra_distance_map(&vol, [5,5,5], [2,2,2], 6, |v| v);
        let src_idx = idx(2, 2, 2, 5, 5);
        // Source has the minimum distance
        let min_dist = dm.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((dm[src_idx] - min_dist).abs() < 1e-9);
        // All reachable voxels should have finite distance
        assert!(dm.iter().all(|&d| d.is_finite()));
    }

    #[test]
    fn distance_map_increases_from_source() {
        // In a uniform cost volume, distance must be non-decreasing as we move away from source.
        let vol = uniform_volume(1, 1, 10, 1.0);
        let dm = dijkstra_distance_map(&vol, [1, 1, 10], [0, 0, 0], 6, |v| v);
        for i in 1..10usize {
            assert!(dm[i] >= dm[i - 1], "distance should increase away from source");
        }
    }

    #[test]
    fn connectivity_26_finds_diagonal_path() {
        // 10×10×10 volume where only the main diagonal is traversable (cost 1),
        // rest is very high cost. 6-connectivity can't use diagonals; 26-connectivity can.
        let sz = 10u32; let sy = 10u32; let sx = 10u32;
        let mut vol = vec![100.0f32; sz as usize * sy as usize * sx as usize];
        // Mark main diagonal voxels (z==y==x) as low-cost
        for i in 0..10usize {
            vol[idx(i as u32, i as u32, i as u32, sy, sx)] = 1.0;
        }

        // 26-connectivity: can move diagonally → should find a short path
        let result_26 = dijkstra_3d(&vol, [sz,sy,sx], [0,0,0], [9,9,9], 26, |v| v);
        assert!(result_26.is_some());
        let (_path26, cost26) = result_26.unwrap();

        // 6-connectivity: can't move diagonally, must go through high-cost voxels
        let result_6 = dijkstra_3d(&vol, [sz,sy,sx], [0,0,0], [9,9,9], 6, |v| v);
        assert!(result_6.is_some());
        let (_path6, cost6) = result_6.unwrap();

        assert!(cost26 < cost6, "26-connectivity path cost {cost26} should be less than 6-connectivity {cost6}");
    }

    #[test]
    fn skeleton_path_follows_center_of_tube() {
        // Build a wide tube along x-axis: 7×7×20 volume, all True.
        // Center is (z=3, y=3). BFS dt: center voxels have dt=4 (farthest from boundary).
        // The skeleton path should prefer center voxels over boundary voxels.
        // We verify the average distance from center is much less than half the tube radius.
        let sz = 7u32; let sy = 7u32; let sx = 20u32;
        let mask = vec![true; sz as usize * sy as usize * sx as usize];

        let path = skeleton_path(&mask, [sz, sy, sx], [3, 3, 0], [3, 3, 19]).unwrap();
        assert!(!path.is_empty());
        assert_eq!(*path.first().unwrap(), [3u32, 3, 0]);
        assert_eq!(*path.last().unwrap(), [3u32, 3, 19]);

        // Average manhattan distance from center (3,3) should be well below the tube radius (3)
        let avg_dist: f64 = path.iter()
            .map(|&[z, y, _x]| ((z as i32 - 3).abs() + (y as i32 - 3).abs()) as f64)
            .sum::<f64>() / path.len() as f64;
        assert!(avg_dist < 2.0,
            "skeleton path avg distance from center = {avg_dist:.2}, expected < 2.0");
    }

    #[test]
    fn skeleton_path_start_outside_mask_returns_none() {
        let sz = 5u32; let sy = 5u32; let sx = 5u32;
        let mut mask = vec![true; sz as usize * sy as usize * sx as usize];
        // Mark start as background
        mask[idx(0, 0, 0, sy, sx)] = false;
        let result = skeleton_path(&mask, [sz, sy, sx], [0, 0, 0], [4, 4, 4]);
        assert!(result.is_none());
    }

    #[test]
    fn skeleton_path_blocked_returns_none() {
        // Tube split by wall of background voxels
        let sz = 1u32; let sy = 1u32; let sx = 10u32;
        let mut mask = vec![true; sx as usize];
        // Block all voxels at x=5
        mask[5] = false;
        let result = skeleton_path(&mask, [sz, sy, sx], [0, 0, 0], [0, 0, 9]);
        assert!(result.is_none());
    }

    #[test]
    fn path_endpoints_included() {
        let vol = uniform_volume(4, 4, 4, 1.0);
        let start = [0u32, 0, 0];
        let end = [3u32, 3, 3];
        let (path, _) = dijkstra_3d(&vol, [4,4,4], start, end, 26, |v| v).unwrap();
        assert_eq!(*path.first().unwrap(), start);
        assert_eq!(*path.last().unwrap(), end);
    }

    #[test]
    fn distance_map_wrong_data_len_returns_infinity() {
        let dm = dijkstra_distance_map(&[1.0f32; 5], [5, 5, 5], [0, 0, 0], 6, |v| v);
        assert!(dm.iter().all(|&d| d.is_infinite()));
    }
}
