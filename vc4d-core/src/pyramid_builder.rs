use serde::{Deserialize, Serialize};

/// Configuration for building a zarr pyramid.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PyramidConfig {
    /// Total number of pyramid levels to create (level 0 = full resolution).
    /// `num_levels = 3` writes levels 0, 1, 2.
    pub num_levels: u8,
    /// Chunk shape [z, y, x] for all output levels.
    pub chunk_shape: [u32; 3],
    pub downsample_method: DownsampleMethod,
}

impl Default for PyramidConfig {
    fn default() -> Self {
        Self {
            num_levels: 3,
            chunk_shape: [64, 64, 64],
            downsample_method: DownsampleMethod::Mean,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DownsampleMethod {
    /// Average of the 2x2x2 block.
    Mean,
    /// Maximum of the 2x2x2 block.
    Max,
    /// Pick the corner voxel (nearest-neighbour).
    Nearest,
}

/// Summary of what was built.
#[derive(Clone, Debug)]
pub struct PyramidReport {
    pub levels_created: u8,
    /// Shape [z, y, x] for each level, starting at level 0.
    pub level_shapes: Vec<[u64; 3]>,
    pub chunks_written: u64,
    pub bytes_written: u64,
}

/// Downsample a 3D block by 2x in every dimension.
///
/// `data` holds `shape[0] * shape[1] * shape[2]` elements, each `element_size`
/// bytes wide, in ZYX row-major order.
///
/// Returns a new buffer with shape `[ceil(shape[i] / 2)]` per axis.
/// Boundary voxels with no full 2x2x2 neighbourhood are computed from available
/// voxels only (out-of-bounds reads return 0).
pub fn downsample_block(
    data: &[u8],
    shape: [u32; 3],
    element_size: usize,
    method: DownsampleMethod,
) -> Vec<u8> {
    let [sz, sy, sx] = shape;
    let es = element_size;

    let out_z = sz.div_ceil(2) as usize;
    let out_y = sy.div_ceil(2) as usize;
    let out_x = sx.div_ceil(2) as usize;

    let mut out = vec![0u8; out_z * out_y * out_x * es];

    let read_voxel = |buf: &[u8], z: u32, y: u32, x: u32| -> u64 {
        if z >= sz || y >= sy || x >= sx {
            return 0;
        }
        let idx =
            (z as usize * sy as usize * sx as usize + y as usize * sx as usize + x as usize) * es;
        let mut val = 0u64;
        for b in 0..es {
            val |= (buf[idx + b] as u64) << (b * 8);
        }
        val
    };

    for oz in 0..out_z {
        for oy in 0..out_y {
            for ox in 0..out_x {
                let iz = (oz as u32) * 2;
                let iy = (oy as u32) * 2;
                let ix = (ox as u32) * 2;

                let value: u64 = match method {
                    DownsampleMethod::Nearest => read_voxel(data, iz, iy, ix),
                    DownsampleMethod::Max => {
                        let mut max = 0u64;
                        for dz in 0u32..2 {
                            for dy in 0u32..2 {
                                for dx in 0u32..2 {
                                    let v = read_voxel(data, iz + dz, iy + dy, ix + dx);
                                    if v > max {
                                        max = v;
                                    }
                                }
                            }
                        }
                        max
                    }
                    DownsampleMethod::Mean => {
                        let mut sum = 0u64;
                        let mut count = 0u64;
                        for dz in 0u32..2 {
                            for dy in 0u32..2 {
                                for dx in 0u32..2 {
                                    let nz = iz + dz;
                                    let ny = iy + dy;
                                    let nx = ix + dx;
                                    if nz < sz && ny < sy && nx < sx {
                                        sum += read_voxel(data, nz, ny, nx);
                                        count += 1;
                                    }
                                }
                            }
                        }
                        if count > 0 { (sum + count / 2) / count } else { 0 }
                    }
                };

                let out_idx = (oz * out_y * out_x + oy * out_x + ox) * es;
                for b in 0..es {
                    out[out_idx + b] = ((value >> (b * 8)) & 0xff) as u8;
                }
            }
        }
    }

    out
}

/// Build a multi-resolution pyramid from a single-level zarr volume.
///
/// Reads level 0 from `input_path` (OME-zarr at "/0" or plain zarr at "/")
/// and writes `config.num_levels` levels to `output_path` in OME-zarr layout
/// (arrays at "/0", "/1", ...).  Level 0 is copied verbatim from input;
/// subsequent levels are downsampled by 2x in each axis.
///
/// Native only (requires filesystem access).
#[cfg(not(target_arch = "wasm32"))]
pub fn build_pyramid(
    input_path: &std::path::Path,
    output_path: &std::path::Path,
    config: &PyramidConfig,
) -> crate::error::Result<PyramidReport> {
    use crate::error::Vc4dError;
    use std::sync::Arc;
    use zarrs::array::{ArrayBuilder, ArrayBytes, FillValue};

    if config.num_levels == 0 {
        return Ok(PyramidReport {
            levels_created: 0,
            level_shapes: vec![],
            chunks_written: 0,
            bytes_written: 0,
        });
    }

    std::fs::create_dir_all(output_path).map_err(Vc4dError::Io)?;

    let in_store = Arc::new(
        zarrs_filesystem::FilesystemStore::new(input_path)
            .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?,
    );

    // Find level-0 array in input
    let level0_path = ["/0", "0", "/"]
        .iter()
        .find(|p| zarrs::array::Array::open(in_store.clone(), p).is_ok())
        .map(|s| s.to_string())
        .ok_or_else(|| {
            Vc4dError::ZarrOpen("could not find zarr array at '/', '/0', or '0'".into())
        })?;

    let in_array = zarrs::array::Array::open(in_store, &level0_path)
        .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;

    let in_shape = in_array.shape();
    if in_shape.len() != 3 {
        return Err(Vc4dError::ZarrMetadata(format!(
            "expected 3D array, got {}D",
            in_shape.len()
        )));
    }
    let base_shape = [in_shape[0], in_shape[1], in_shape[2]];

    let dtype = in_array.data_type().clone();
    let element_size: usize = dtype.fixed_size().unwrap_or(1);

    let out_store = Arc::new(
        zarrs_filesystem::FilesystemStore::new(output_path)
            .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?,
    );

    // Build the shape sequence
    let mut shapes: Vec<[u64; 3]> = vec![base_shape];
    for _ in 1..config.num_levels {
        let prev = *shapes.last().unwrap();
        shapes.push([prev[0].div_ceil(2), prev[1].div_ceil(2), prev[2].div_ceil(2)]);
    }

    let fill = FillValue::from(0u8);
    let [cs_z, cs_y, cs_x] = config.chunk_shape;

    // Create all output arrays up front
    let mut out_arrays: Vec<zarrs::array::Array<zarrs_filesystem::FilesystemStore>> =
        Vec::with_capacity(shapes.len());
    for (lvl, &shape) in shapes.iter().enumerate() {
        let ck_z = (cs_z as u64).min(shape[0]).max(1);
        let ck_y = (cs_y as u64).min(shape[1]).max(1);
        let ck_x = (cs_x as u64).min(shape[2]).max(1);
        let arr = ArrayBuilder::new(
            vec![shape[0], shape[1], shape[2]],
            vec![ck_z, ck_y, ck_x],
            dtype.clone(),
            fill.clone(),
        )
        .build(out_store.clone(), &format!("/{lvl}"))
        .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;
        arr.store_metadata()
            .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;
        out_arrays.push(arr);
    }

    let mut chunks_written: u64 = 0;
    let mut bytes_written: u64 = 0;

    // Level 0: copy input verbatim
    {
        let shape = base_shape;
        let ck_z = (cs_z as u64).min(shape[0]).max(1);
        let ck_y = (cs_y as u64).min(shape[1]).max(1);
        let ck_x = (cs_x as u64).min(shape[2]).max(1);
        let nz = shape[0].div_ceil(ck_z);
        let ny = shape[1].div_ceil(ck_y);
        let nx = shape[2].div_ceil(ck_x);

        for cz in 0..nz {
            for cy in 0..ny {
                for cx in 0..nx {
                    let indices = [cz, cy, cx];
                    let raw_bytes: ArrayBytes<'static> = in_array
                        .retrieve_chunk(&indices)
                        .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;
                    let raw: Vec<u8> = raw_bytes
                        .into_fixed()
                        .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?
                        .into_owned();
                    bytes_written += raw.len() as u64;
                    out_arrays[0]
                        .store_chunk_elements::<u8>(&indices, &raw)
                        .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;
                    chunks_written += 1;
                }
            }
        }
    }

    // Levels 1..N: downsample from previous level
    for lvl in 1..shapes.len() {
        let prev_shape = shapes[lvl - 1];
        let cur_shape = shapes[lvl];

        let prev_ck_z = (cs_z as u64).min(prev_shape[0]).max(1);
        let prev_ck_y = (cs_y as u64).min(prev_shape[1]).max(1);
        let prev_ck_x = (cs_x as u64).min(prev_shape[2]).max(1);

        let ck_z = (cs_z as u64).min(cur_shape[0]).max(1);
        let ck_y = (cs_y as u64).min(cur_shape[1]).max(1);
        let ck_x = (cs_x as u64).min(cur_shape[2]).max(1);
        let nz = cur_shape[0].div_ceil(ck_z);
        let ny = cur_shape[1].div_ceil(ck_y);
        let nx = cur_shape[2].div_ceil(ck_x);

        // Re-open the previous level output for reading
        let prev_arr = zarrs::array::Array::open(out_store.clone(), &format!("/{}", lvl - 1))
            .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;

        for cz in 0..nz {
            for cy in 0..ny {
                for cx in 0..nx {
                    let out_z0 = cz * ck_z;
                    let out_y0 = cy * ck_y;
                    let out_x0 = cx * ck_x;
                    let out_z1 = (out_z0 + ck_z).min(cur_shape[0]);
                    let out_y1 = (out_y0 + ck_y).min(cur_shape[1]);
                    let out_x1 = (out_x0 + ck_x).min(cur_shape[2]);

                    // Corresponding region in previous (2x) level
                    let in_z0 = out_z0 * 2;
                    let in_y0 = out_y0 * 2;
                    let in_x0 = out_x0 * 2;
                    let in_z1 = (out_z1 * 2).min(prev_shape[0]);
                    let in_y1 = (out_y1 * 2).min(prev_shape[1]);
                    let in_x1 = (out_x1 * 2).min(prev_shape[2]);

                    let reg_z = (in_z1 - in_z0) as usize;
                    let reg_y = (in_y1 - in_y0) as usize;
                    let reg_x = (in_x1 - in_x0) as usize;

                    // Assemble a dense region buffer from previous-level chunks
                    let mut region_buf = vec![0u8; reg_z * reg_y * reg_x * element_size];

                    let pcz0 = in_z0 / prev_ck_z;
                    let pcy0 = in_y0 / prev_ck_y;
                    let pcx0 = in_x0 / prev_ck_x;
                    let pcz1 = in_z1.saturating_sub(1) / prev_ck_z + 1;
                    let pcy1 = in_y1.saturating_sub(1) / prev_ck_y + 1;
                    let pcx1 = in_x1.saturating_sub(1) / prev_ck_x + 1;

                    for pcz in pcz0..pcz1 {
                        for pcy in pcy0..pcy1 {
                            for pcx in pcx0..pcx1 {
                                let pidx = [pcz, pcy, pcx];
                                let chunk_bytes: ArrayBytes<'static> = prev_arr
                                    .retrieve_chunk(&pidx)
                                    .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;
                                let chunk_raw: Vec<u8> = chunk_bytes
                                    .into_fixed()
                                    .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?
                                    .into_owned();

                                let c_shape = prev_arr
                                    .chunk_shape(&pidx)
                                    .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;
                                let csz = c_shape[0].get();
                                let csy = c_shape[1].get();
                                let csx = c_shape[2].get();

                                let vol_z0 = pcz * prev_ck_z;
                                let vol_y0 = pcy * prev_ck_y;
                                let vol_x0 = pcx * prev_ck_x;

                                for vz in 0..csz {
                                    let gz = vol_z0 + vz;
                                    if gz < in_z0 || gz >= in_z1 {
                                        continue;
                                    }
                                    for vy in 0..csy {
                                        let gy = vol_y0 + vy;
                                        if gy < in_y0 || gy >= in_y1 {
                                            continue;
                                        }
                                        for vx in 0..csx {
                                            let gx = vol_x0 + vx;
                                            if gx < in_x0 || gx >= in_x1 {
                                                continue;
                                            }
                                            let src = (vz as usize * csy as usize * csx as usize
                                                + vy as usize * csx as usize
                                                + vx as usize)
                                                * element_size;
                                            let dst = ((gz - in_z0) as usize * reg_y * reg_x
                                                + (gy - in_y0) as usize * reg_x
                                                + (gx - in_x0) as usize)
                                                * element_size;
                                            if src + element_size <= chunk_raw.len()
                                                && dst + element_size <= region_buf.len()
                                            {
                                                region_buf[dst..dst + element_size].copy_from_slice(
                                                    &chunk_raw[src..src + element_size],
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Downsample the assembled region
                    let downsampled = downsample_block(
                        &region_buf,
                        [reg_z as u32, reg_y as u32, reg_x as u32],
                        element_size,
                        config.downsample_method,
                    );

                    let out_z = (out_z1 - out_z0) as usize;
                    let out_y = (out_y1 - out_y0) as usize;
                    let out_x = (out_x1 - out_x0) as usize;
                    let expected = out_z * out_y * out_x * element_size;
                    let write_bytes: Vec<u8> =
                        downsampled[..expected.min(downsampled.len())].to_vec();

                    bytes_written += write_bytes.len() as u64;
                    out_arrays[lvl]
                        .store_chunk_elements::<u8>(&[cz, cy, cx], &write_bytes)
                        .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;
                    chunks_written += 1;
                }
            }
        }
    }

    Ok(PyramidReport {
        levels_created: config.num_levels,
        level_shapes: shapes,
        chunks_written,
        bytes_written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_block(sz: u32, sy: u32, sx: u32, val: u8) -> Vec<u8> {
        vec![val; (sz * sy * sx) as usize]
    }

    // ---- downsample_block tests ----

    #[test]
    fn downsample_4x4x4_mean() {
        // Uniform block: mean equals the value
        let data = make_block(4, 4, 4, 4);
        let out = downsample_block(&data, [4, 4, 4], 1, DownsampleMethod::Mean);
        assert_eq!(out.len(), 8, "4^3 to 2^3 = 8 voxels");
        assert!(out.iter().all(|&v| v == 4), "mean of uniform block equals the value");
    }

    #[test]
    fn downsample_4x4x4_max() {
        let data = make_block(4, 4, 4, 7);
        let out = downsample_block(&data, [4, 4, 4], 1, DownsampleMethod::Max);
        assert_eq!(out.len(), 8);
        assert!(out.iter().all(|&v| v == 7));
    }

    #[test]
    fn downsample_max_picks_maximum() {
        let mut data = vec![0u8; 64];
        data[0] = 255; // hot voxel at (0,0,0)
        let out = downsample_block(&data, [4, 4, 4], 1, DownsampleMethod::Max);
        assert_eq!(out.len(), 8);
        // Output voxel (0,0,0) covers input block [0..2, 0..2, 0..2] which contains 255
        assert_eq!(out[0], 255);
        for &v in &out[1..] {
            assert_eq!(v, 0);
        }
    }

    #[test]
    fn downsample_nearest() {
        let mut data = vec![0u8; 64];
        data[0] = 42;
        let out = downsample_block(&data, [4, 4, 4], 1, DownsampleMethod::Nearest);
        assert_eq!(out.len(), 8);
        assert_eq!(out[0], 42);
    }

    #[test]
    fn downsample_odd_shape_mean() {
        // 3x3x3 -> 2x2x2; uniform-5 block, mean stays 5
        let data = make_block(3, 3, 3, 5);
        let out = downsample_block(&data, [3, 3, 3], 1, DownsampleMethod::Mean);
        assert_eq!(out.len(), 8);
        assert_eq!(out[0], 5);
    }

    #[test]
    fn downsample_uint16_mean() {
        // 2x2x2 block of u16 value 256 -> mean should be 256
        let val: u16 = 256;
        let n = 8usize;
        let mut data = vec![0u8; n * 2];
        for i in 0..n {
            data[i * 2] = (val & 0xff) as u8;
            data[i * 2 + 1] = ((val >> 8) & 0xff) as u8;
        }
        let out = downsample_block(&data, [2, 2, 2], 2, DownsampleMethod::Mean);
        assert_eq!(out.len(), 2);
        let result = (out[0] as u16) | ((out[1] as u16) << 8);
        assert_eq!(result, 256);
    }

    // ---- PyramidConfig serialization ----

    #[test]
    fn pyramid_config_json_roundtrip() {
        let cfg = PyramidConfig {
            num_levels: 3,
            chunk_shape: [32, 32, 32],
            downsample_method: DownsampleMethod::Mean,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: PyramidConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.num_levels, cfg.num_levels);
        assert_eq!(decoded.chunk_shape, cfg.chunk_shape);
        assert_eq!(decoded.downsample_method, DownsampleMethod::Mean);
    }

    #[test]
    fn pyramid_config_json_roundtrip_max_method() {
        let cfg = PyramidConfig {
            num_levels: 2,
            chunk_shape: [16, 16, 16],
            downsample_method: DownsampleMethod::Max,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: PyramidConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.num_levels, 2);
        assert_eq!(decoded.downsample_method, DownsampleMethod::Max);
    }

    // ---- build_pyramid integration tests (native only) ----

    #[cfg(not(target_arch = "wasm32"))]
    mod integration {
        use super::super::*;
        use std::sync::Arc;
        use zarrs::array::{ArrayBuilder, FillValue};

        fn make_test_zarr_8(dir: &tempfile::TempDir) {
            let store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
                zarrs_filesystem::FilesystemStore::new(dir.path()).unwrap(),
            );
            let array = ArrayBuilder::new(
                vec![8u64, 8, 8],
                vec![4u64, 4, 4],
                zarrs::array::data_type::uint8(),
                FillValue::from(0u8),
            )
            .build(store.clone(), "/0")
            .unwrap();
            array.store_metadata().unwrap();

            for cz in 0u64..2 {
                for cy in 0u64..2 {
                    for cx in 0u64..2 {
                        let base = ((cz * 4 + cy * 2 + cx) * 16) as u8;
                        let data: Vec<u8> =
                            (0u8..64).map(|i| i.wrapping_add(base)).collect();
                        array.store_chunk_elements::<u8>(&[cz, cy, cx], &data).unwrap();
                    }
                }
            }
        }

        #[test]
        fn build_pyramid_creates_correct_levels() {
            let input_dir = tempfile::tempdir().unwrap();
            let output_dir = tempfile::tempdir().unwrap();
            make_test_zarr_8(&input_dir);

            let config = PyramidConfig {
                num_levels: 2,
                chunk_shape: [4, 4, 4],
                downsample_method: DownsampleMethod::Mean,
            };

            let report = build_pyramid(input_dir.path(), output_dir.path(), &config).unwrap();

            // num_levels=2 means levels 0 and 1
            assert_eq!(report.levels_created, 2);
            assert_eq!(report.level_shapes.len(), 2);
            assert_eq!(report.level_shapes[0], [8, 8, 8]);
            assert_eq!(report.level_shapes[1], [4, 4, 4]);
            assert!(report.chunks_written > 0);
            assert!(report.bytes_written > 0);
        }

        #[test]
        fn build_pyramid_3_levels_shapes() {
            let input_dir = tempfile::tempdir().unwrap();
            let output_dir = tempfile::tempdir().unwrap();
            make_test_zarr_8(&input_dir);

            let config = PyramidConfig {
                num_levels: 3,
                chunk_shape: [4, 4, 4],
                downsample_method: DownsampleMethod::Mean,
            };

            let report = build_pyramid(input_dir.path(), output_dir.path(), &config).unwrap();
            assert_eq!(report.level_shapes[0], [8, 8, 8]);
            assert_eq!(report.level_shapes[1], [4, 4, 4]);
            assert_eq!(report.level_shapes[2], [2, 2, 2]);
        }

        #[test]
        fn build_pyramid_output_arrays_readable() {
            let input_dir = tempfile::tempdir().unwrap();
            let output_dir = tempfile::tempdir().unwrap();
            make_test_zarr_8(&input_dir);

            let config = PyramidConfig {
                num_levels: 3,
                chunk_shape: [4, 4, 4],
                downsample_method: DownsampleMethod::Mean,
            };

            build_pyramid(input_dir.path(), output_dir.path(), &config).unwrap();

            let out_store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
                zarrs_filesystem::FilesystemStore::new(output_dir.path()).unwrap(),
            );
            let arr0 = zarrs::array::Array::open(out_store.clone(), "/0").unwrap();
            assert_eq!(arr0.shape(), &[8u64, 8, 8]);
            let arr1 = zarrs::array::Array::open(out_store.clone(), "/1").unwrap();
            assert_eq!(arr1.shape(), &[4u64, 4, 4]);
            let arr2 = zarrs::array::Array::open(out_store.clone(), "/2").unwrap();
            assert_eq!(arr2.shape(), &[2u64, 2, 2]);
        }

        #[test]
        fn build_pyramid_max_method_works() {
            let input_dir = tempfile::tempdir().unwrap();
            let output_dir = tempfile::tempdir().unwrap();
            make_test_zarr_8(&input_dir);

            let config = PyramidConfig {
                num_levels: 2,
                chunk_shape: [4, 4, 4],
                downsample_method: DownsampleMethod::Max,
            };

            let report = build_pyramid(input_dir.path(), output_dir.path(), &config).unwrap();
            assert_eq!(report.levels_created, 2);
            assert_eq!(report.level_shapes[1], [4, 4, 4]);
        }
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_downsample_output_size(sz in 1u32..16, sy in 1u32..16, sx in 1u32..16) {
            let elems = (sz * sy * sx) as usize;
            let data: Vec<u8> = (0..elems).map(|i| (i % 256) as u8).collect();
            let out = downsample_block(&data, [sz, sy, sx], 1, DownsampleMethod::Mean);
            let expected = sz.div_ceil(2) as usize
                * sy.div_ceil(2) as usize
                * sx.div_ceil(2) as usize;
            prop_assert_eq!(out.len(), expected);
        }

        #[test]
        fn prop_config_serde_roundtrip(
            num_levels in 0u8..8,
            cz in 1u32..64,
            cy in 1u32..64,
            cx in 1u32..64,
        ) {
            let config = PyramidConfig {
                num_levels,
                chunk_shape: [cz, cy, cx],
                downsample_method: DownsampleMethod::Mean,
            };
            let json = serde_json::to_string(&config).unwrap();
            let decoded: PyramidConfig = serde_json::from_str(&json).unwrap();
            prop_assert_eq!(decoded.num_levels, config.num_levels);
            prop_assert_eq!(decoded.chunk_shape, config.chunk_shape);
        }
    }
}
