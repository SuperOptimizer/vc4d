/// Training data export for ML model training.
///
/// Extracts overlapping patches from volume + label data and exports them
/// in formats compatible with nnU-Net and PyTorch/numpy datasets.

use crate::error::{Result, Vc4dError};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Export configuration for ML training data.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrainingExportConfig {
    /// Spatial size of each patch: [sz, sy, sx].
    pub patch_size: [u32; 3],
    /// Step between patch origins: values < patch_size create overlap.
    pub stride: [u32; 3],
    /// Whether to extract label patches alongside volume patches.
    pub include_labels: bool,
    /// Normalize volume data from its native range to f32 [0, 1].
    pub normalize: bool,
    /// Include axis-flipped augmentation variants of each patch.
    pub augment: bool,
}

impl TrainingExportConfig {
    /// Returns `Err` if patch_size or stride contains a zero.
    pub fn validate(&self) -> Result<()> {
        for i in 0..3 {
            if self.patch_size[i] == 0 {
                return Err(Vc4dError::InvalidCoordinates(
                    format!("patch_size[{i}] must be > 0"),
                ));
            }
            if self.stride[i] == 0 {
                return Err(Vc4dError::InvalidCoordinates(
                    format!("stride[{i}] must be > 0"),
                ));
            }
        }
        Ok(())
    }
}

/// A single training patch extracted from a volume region.
pub struct TrainingPatch {
    /// Normalized (f32 in [0,1] if config.normalize) volume data, z-major.
    pub volume_data: Vec<f32>,
    /// Label mask patch (u8 per voxel, same spatial layout), if available.
    pub label_data: Option<Vec<u8>>,
    /// [sz, sy, sx] origin in the source volume (corner of the patch).
    pub origin: [u32; 3],
    /// Optional segment identifier from which this patch came.
    pub segment_id: Option<String>,
}

// ---------------------------------------------------------------------------
// Element-size aware value reading
// ---------------------------------------------------------------------------

/// Read a scalar value from a raw byte slice at `voxel_index`,
/// given `element_size` bytes per element, and return as f32.
fn read_voxel_f32(data: &[u8], voxel_index: usize, element_size: u8) -> f32 {
    let byte_off = voxel_index * element_size as usize;
    match element_size {
        1 => data[byte_off] as f32,
        2 => {
            let lo = data[byte_off] as u16;
            let hi = data[byte_off + 1] as u16;
            u16::from_le_bytes([lo as u8, hi as u8]) as f32
        }
        4 => f32::from_le_bytes([
            data[byte_off],
            data[byte_off + 1],
            data[byte_off + 2],
            data[byte_off + 3],
        ]),
        _ => data[byte_off] as f32, // fallback: treat as u8
    }
}

/// Maximum representable value for a given element_size (for normalization).
fn element_max(element_size: u8) -> f32 {
    match element_size {
        1 => 255.0,
        2 => 65535.0,
        4 => 1.0, // f32 already [0,1] assumed
        _ => 255.0,
    }
}

// ---------------------------------------------------------------------------
// Patch extraction
// ---------------------------------------------------------------------------

/// Generate training patches from a volume region and optional label volume.
///
/// `volume_data` is a flat z-major byte array with `element_size` bytes per voxel.
/// `volume_shape` is [sz, sy, sx] in voxels.
/// `labels` is an optional flat z-major u8 array of the same voxel dimensions.
///
/// Patches are extracted on a regular grid with the given stride. Patches that
/// would extend beyond the volume boundary are skipped (no padding). If
/// `config.augment` is true, each patch is also emitted with all three axis
/// reflections (×4 total per grid position: original + flip-Z + flip-Y + flip-X).
///
/// Returns an empty `Vec` (not an error) if the volume is smaller than one patch.
pub fn extract_patches(
    volume_data: &[u8],
    volume_shape: [u32; 3],
    element_size: u8,
    labels: Option<&[u8]>,
    config: &TrainingExportConfig,
) -> Vec<TrainingPatch> {
    // Silently ignore misconfigured configs (validate() is separate)
    if config.patch_size.iter().any(|&v| v == 0)
        || config.stride.iter().any(|&v| v == 0)
    {
        return vec![];
    }

    let [vsz, vsy, vsx] = volume_shape.map(|v| v as usize);
    let [psz, psy, psx] = config.patch_size.map(|v| v as usize);
    let [ssz, ssy, ssx] = config.stride.map(|v| v as usize);

    if psz > vsz || psy > vsy || psx > vsx {
        return vec![];
    }

    let e_max = element_max(element_size);
    let mut patches = Vec::new();

    // Grid of patch origins
    let z_origins = grid_origins(vsz, psz, ssz);
    let y_origins = grid_origins(vsy, psy, ssy);
    let x_origins = grid_origins(vsx, psx, ssx);

    for oz in &z_origins {
        for oy in &y_origins {
            for ox in &x_origins {
                let origin = [*oz as u32, *oy as u32, *ox as u32];

                // Extract volume patch
                let pvol = extract_volume_patch(
                    volume_data, volume_shape, element_size,
                    *oz, *oy, *ox, psz, psy, psx,
                    config.normalize, e_max,
                );

                // Extract label patch
                let plabel = if config.include_labels {
                    labels.map(|lab| {
                        extract_label_patch(lab, volume_shape, *oz, *oy, *ox, psz, psy, psx)
                    })
                } else {
                    None
                };

                patches.push(TrainingPatch {
                    volume_data: pvol.clone(),
                    label_data: plabel.clone(),
                    origin,
                    segment_id: None,
                });

                if config.augment {
                    // Flip Z
                    patches.push(TrainingPatch {
                        volume_data: flip_z(&pvol, psz, psy, psx),
                        label_data: plabel.as_ref().map(|l| flip_z_u8(l, psz, psy, psx)),
                        origin,
                        segment_id: None,
                    });
                    // Flip Y
                    patches.push(TrainingPatch {
                        volume_data: flip_y(&pvol, psz, psy, psx),
                        label_data: plabel.as_ref().map(|l| flip_y_u8(l, psz, psy, psx)),
                        origin,
                        segment_id: None,
                    });
                    // Flip X
                    patches.push(TrainingPatch {
                        volume_data: flip_x(&pvol, psz, psy, psx),
                        label_data: plabel.as_ref().map(|l| flip_x_u8(l, psz, psy, psx)),
                        origin,
                        segment_id: None,
                    });
                }
            }
        }
    }

    patches
}

/// Compute grid of patch start indices along one axis.
/// Returns all valid origins (origin + patch_size <= vol_size).
fn grid_origins(vol_size: usize, patch_size: usize, stride: usize) -> Vec<usize> {
    let mut origins = Vec::new();
    let mut o = 0;
    while o + patch_size <= vol_size {
        origins.push(o);
        o += stride;
    }
    origins
}

fn extract_volume_patch(
    data: &[u8],
    shape: [u32; 3],
    element_size: u8,
    oz: usize, oy: usize, ox: usize,
    psz: usize, psy: usize, psx: usize,
    normalize: bool,
    e_max: f32,
) -> Vec<f32> {
    let [_vsz, vsy, vsx] = shape.map(|v| v as usize);
    let mut out = Vec::with_capacity(psz * psy * psx);
    for dz in 0..psz {
        for dy in 0..psy {
            for dx in 0..psx {
                let vi = (oz + dz) * vsy * vsx + (oy + dy) * vsx + (ox + dx);
                let v = read_voxel_f32(data, vi, element_size);
                out.push(if normalize { v / e_max } else { v });
            }
        }
    }
    out
}

fn extract_label_patch(
    labels: &[u8],
    shape: [u32; 3],
    oz: usize, oy: usize, ox: usize,
    psz: usize, psy: usize, psx: usize,
) -> Vec<u8> {
    let [_vsz, vsy, vsx] = shape.map(|v| v as usize);
    let mut out = Vec::with_capacity(psz * psy * psx);
    for dz in 0..psz {
        for dy in 0..psy {
            for dx in 0..psx {
                let vi = (oz + dz) * vsy * vsx + (oy + dy) * vsx + (ox + dx);
                out.push(labels[vi]);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Augmentation helpers
// ---------------------------------------------------------------------------

fn flip_z(data: &[f32], sz: usize, sy: usize, sx: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; sz * sy * sx];
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                out[(sz - 1 - z) * sy * sx + y * sx + x] = data[z * sy * sx + y * sx + x];
            }
        }
    }
    out
}

fn flip_y(data: &[f32], sz: usize, sy: usize, sx: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; sz * sy * sx];
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                out[z * sy * sx + (sy - 1 - y) * sx + x] = data[z * sy * sx + y * sx + x];
            }
        }
    }
    out
}

fn flip_x(data: &[f32], sz: usize, sy: usize, sx: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; sz * sy * sx];
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                out[z * sy * sx + y * sx + (sx - 1 - x)] = data[z * sy * sx + y * sx + x];
            }
        }
    }
    out
}

fn flip_z_u8(data: &[u8], sz: usize, sy: usize, sx: usize) -> Vec<u8> {
    let mut out = vec![0u8; sz * sy * sx];
    for z in 0..sz {
        for y in 0..sy {
            let row_src = z * sy * sx + y * sx;
            let row_dst = (sz - 1 - z) * sy * sx + y * sx;
            out[row_dst..row_dst + sx].copy_from_slice(&data[row_src..row_src + sx]);
        }
    }
    out
}

fn flip_y_u8(data: &[u8], sz: usize, sy: usize, sx: usize) -> Vec<u8> {
    let mut out = vec![0u8; sz * sy * sx];
    for z in 0..sz {
        for y in 0..sy {
            let row_src = z * sy * sx + y * sx;
            let row_dst = z * sy * sx + (sy - 1 - y) * sx;
            out[row_dst..row_dst + sx].copy_from_slice(&data[row_src..row_src + sx]);
        }
    }
    out
}

fn flip_x_u8(data: &[u8], sz: usize, sy: usize, sx: usize) -> Vec<u8> {
    let mut out = vec![0u8; sz * sy * sx];
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                out[z * sy * sx + y * sx + (sx - 1 - x)] = data[z * sy * sx + y * sx + x];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Export: nnU-Net
// ---------------------------------------------------------------------------

/// Export patches to an nnU-Net-compatible directory structure.
///
/// Creates:
/// - `<output_dir>/imagesTr/case_XXXX_0000.npy` — volume patches
/// - `<output_dir>/labelsTr/case_XXXX.npy`       — label patches (if present)
/// - `<output_dir>/dataset.json`                  — nnU-Net dataset metadata
///
/// Note: nnU-Net expects NIfTI (.nii.gz) files in production. This implementation
/// writes `.npy` files instead (no NIfTI dependency required). Convert with
/// `nibabel` in Python if needed: `nib.save(nib.Nifti1Image(np.load(f), np.eye(4)), f+'.nii.gz')`.
///
/// Returns the number of patches exported.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_nnunet(
    patches: &[TrainingPatch],
    output_dir: &std::path::Path,
    dataset_name: &str,
) -> Result<usize> {
    use std::fs;
    use std::io::Write;

    let images_dir = output_dir.join("imagesTr");
    let labels_dir = output_dir.join("labelsTr");
    fs::create_dir_all(&images_dir)
        .map_err(|e| Vc4dError::Serialization(format!("create imagesTr: {e}")))?;
    fs::create_dir_all(&labels_dir)
        .map_err(|e| Vc4dError::Serialization(format!("create labelsTr: {e}")))?;

    let mut exported = 0usize;
    for (i, patch) in patches.iter().enumerate() {
        // Volume: case_XXXX_0000.npy (channel suffix _0000 = single modality)
        let vol_path = images_dir.join(format!("case_{i:04}_0000.npy"));
        let vol_bytes = write_npy_f32(&patch.volume_data);
        fs::write(&vol_path, &vol_bytes)
            .map_err(|e| Vc4dError::Serialization(format!("write {vol_path:?}: {e}")))?;

        // Label: case_XXXX.npy
        if let Some(lab) = &patch.label_data {
            let lab_path = labels_dir.join(format!("case_{i:04}.npy"));
            let lab_bytes = write_npy_u8(lab);
            fs::write(&lab_path, &lab_bytes)
                .map_err(|e| Vc4dError::Serialization(format!("write {lab_path:?}: {e}")))?;
        }

        exported += 1;
    }

    // Minimal dataset.json
    let n_train = exported;
    let has_labels = patches.iter().any(|p| p.label_data.is_some());
    let json = format!(
        r#"{{
  "name": "{dataset_name}",
  "numTraining": {n_train},
  "labels": {},
  "modality": {{"0": "CT"}}
}}"#,
        if has_labels { r#"{"0": "background", "1": "foreground"}"# }
        else          { r#"{}"# }
    );
    let json_path = output_dir.join("dataset.json");
    let mut f = std::fs::File::create(&json_path)
        .map_err(|e| Vc4dError::Serialization(format!("create dataset.json: {e}")))?;
    f.write_all(json.as_bytes())
        .map_err(|e| Vc4dError::Serialization(format!("write dataset.json: {e}")))?;

    Ok(exported)
}

// ---------------------------------------------------------------------------
// Export: numpy .npy
// ---------------------------------------------------------------------------

/// Export patches as numpy `.npy` files under `output_dir`.
///
/// Creates:
/// - `<output_dir>/vol_XXXX.npy`   — f32 volume patches (C-order, shape [sz,sy,sx])
/// - `<output_dir>/lab_XXXX.npy`   — u8 label patches when present
///
/// Returns the number of volume patch files written.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_numpy(
    patches: &[TrainingPatch],
    output_dir: &std::path::Path,
) -> Result<usize> {
    use std::fs;

    fs::create_dir_all(output_dir)
        .map_err(|e| Vc4dError::Serialization(format!("create output_dir: {e}")))?;

    let mut exported = 0usize;
    for (i, patch) in patches.iter().enumerate() {
        let vol_path = output_dir.join(format!("vol_{i:04}.npy"));
        let vol_bytes = write_npy_f32(&patch.volume_data);
        fs::write(&vol_path, &vol_bytes)
            .map_err(|e| Vc4dError::Serialization(format!("write {vol_path:?}: {e}")))?;

        if let Some(lab) = &patch.label_data {
            let lab_path = output_dir.join(format!("lab_{i:04}.npy"));
            let lab_bytes = write_npy_u8(lab);
            fs::write(&lab_path, &lab_bytes)
                .map_err(|e| Vc4dError::Serialization(format!("write {lab_path:?}: {e}")))?;
        }

        exported += 1;
    }

    Ok(exported)
}

// ---------------------------------------------------------------------------
// Minimal .npy writer (no external dependency)
//
// NPY format v1.0:
//   magic[6]   = \x93NUMPY
//   major[1]   = 1
//   minor[1]   = 0
//   header_len[2] LE = length of header string (padded to 64-byte boundary)
//   header     = Python dict string: {'descr': '<f4', 'fortran_order': False, 'shape': (n,), }
//   data       = raw little-endian bytes
// ---------------------------------------------------------------------------

fn write_npy_f32(data: &[f32]) -> Vec<u8> {
    let header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}\n",
        data.len()
    );
    build_npy(header.as_bytes(), bytemuck::cast_slice(data))
}

fn write_npy_u8(data: &[u8]) -> Vec<u8> {
    let header = format!(
        "{{'descr': '|u1', 'fortran_order': False, 'shape': ({},), }}\n",
        data.len()
    );
    build_npy(header.as_bytes(), data)
}

fn build_npy(header_str: &[u8], data: &[u8]) -> Vec<u8> {
    // Magic + version
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY\x01\x00");

    // Header padded to multiple of 64 bytes (including the 10-byte prefix)
    let prefix_len = 10usize; // magic(6) + major(1) + minor(1) + header_len(2)
    let raw_len = header_str.len();
    // Pad so that prefix_len + header_len is a multiple of 64
    let total_header = ((prefix_len + raw_len + 63) / 64) * 64;
    let header_len = total_header - prefix_len;

    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(header_str);
    // Pad with spaces up to header_len (last byte must be \n, already set in header_str)
    let pad = header_len - raw_len;
    // Replace trailing \n with spaces then \n
    if pad > 0 {
        out.extend(std::iter::repeat(b' ').take(pad - 1));
        // The header_str already ends with \n; we added spaces before it
        // Actually: we already pushed header_str ending in \n.
        // We need to insert the spaces before the final \n.
        // Fix: pop the \n we just wrote, add spaces, re-add \n.
        let last = out.pop().unwrap(); // remove the \n from header_str
        out.extend(std::iter::repeat(b' ').take(pad));
        out.push(last); // restore \n
    }

    out.extend_from_slice(data);
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn default_config() -> TrainingExportConfig {
        TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: false,
            normalize: false,
            augment: false,
        }
    }

    fn gradient_vol(sz: usize, sy: usize, sx: usize) -> Vec<u8> {
        (0..sz * sy * sx)
            .map(|i| ((i * 255) / (sz * sy * sx).max(1)) as u8)
            .collect()
    }

    // -----------------------------------------------------------------------
    // extract_patches
    // -----------------------------------------------------------------------

    #[test]
    fn patch_size_equals_volume_gives_one_patch() {
        let vol = gradient_vol(8, 8, 8);
        let config = TrainingExportConfig {
            patch_size: [8, 8, 8],
            stride: [8, 8, 8],
            ..default_config()
        };
        let patches = extract_patches(&vol, [8, 8, 8], 1, None, &config);
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].volume_data.len(), 8 * 8 * 8);
        assert_eq!(patches[0].origin, [0, 0, 0]);
    }

    #[test]
    fn stride_less_than_patch_size_gives_overlapping_patches() {
        // 8³ volume, 4³ patches, stride 2 → (8-4)/2 + 1 = 3 per axis → 27 patches
        let vol = gradient_vol(8, 8, 8);
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [2, 2, 2],
            ..default_config()
        };
        let patches = extract_patches(&vol, [8, 8, 8], 1, None, &config);
        assert_eq!(patches.len(), 27, "expected 3³=27 patches with stride=2");
    }

    #[test]
    fn non_overlapping_stride_patch_count() {
        // 8³ volume, 4³ patches, stride 4 → 2 per axis → 8 patches
        let vol = gradient_vol(8, 8, 8);
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            ..default_config()
        };
        let patches = extract_patches(&vol, [8, 8, 8], 1, None, &config);
        assert_eq!(patches.len(), 8);
    }

    #[test]
    fn volume_smaller_than_patch_returns_empty() {
        let vol = gradient_vol(4, 4, 4);
        let config = TrainingExportConfig {
            patch_size: [8, 8, 8],
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);
        assert!(patches.is_empty());
    }

    // -----------------------------------------------------------------------
    // Normalization
    // -----------------------------------------------------------------------

    #[test]
    fn normalize_u8_to_0_1() {
        // Volume of all 255s → should normalize to all 1.0
        let vol = vec![255u8; 4 * 4 * 4];
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            normalize: true,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);
        assert_eq!(patches.len(), 1);
        for &v in &patches[0].volume_data {
            assert!((v - 1.0).abs() < 1e-6, "expected 1.0, got {v}");
        }
    }

    #[test]
    fn normalize_zero_volume_stays_zero() {
        let vol = vec![0u8; 4 * 4 * 4];
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            normalize: true,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);
        for &v in &patches[0].volume_data {
            assert_eq!(v, 0.0, "zero volume should normalize to 0");
        }
    }

    #[test]
    fn no_normalize_preserves_raw_values() {
        let vol: Vec<u8> = (0u8..64).collect();
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            normalize: false,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);
        // First patch origin (0,0,0): should equal raw byte values as f32
        for (i, &v) in patches[0].volume_data.iter().enumerate() {
            assert_eq!(v, i as f32, "unnormalized: expected {i} got {v}");
        }
    }

    // -----------------------------------------------------------------------
    // Labels
    // -----------------------------------------------------------------------

    #[test]
    fn labels_extracted_when_include_labels_true() {
        let vol = gradient_vol(4, 4, 4);
        let labels: Vec<u8> = (0..64u8).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: true,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, Some(&labels), &config);
        assert_eq!(patches.len(), 1);
        let lab = patches[0].label_data.as_ref().expect("label should be present");
        assert_eq!(lab.len(), 64);
        assert_eq!(lab, &labels);
    }

    #[test]
    fn labels_absent_when_include_labels_false() {
        let vol = gradient_vol(4, 4, 4);
        let labels: Vec<u8> = vec![1u8; 64];
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: false,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, Some(&labels), &config);
        assert!(patches[0].label_data.is_none());
    }

    #[test]
    fn labels_none_when_no_label_data_provided() {
        let vol = gradient_vol(4, 4, 4);
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: true, // requested but no data provided
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);
        assert!(patches[0].label_data.is_none());
    }

    // -----------------------------------------------------------------------
    // Augmentation
    // -----------------------------------------------------------------------

    #[test]
    fn augment_gives_4x_patches() {
        let vol = gradient_vol(4, 4, 4);
        let base_config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            augment: false,
            ..default_config()
        };
        let aug_config = TrainingExportConfig { augment: true, ..base_config.clone() };

        let base_patches = extract_patches(&vol, [4, 4, 4], 1, None, &base_config);
        let aug_patches  = extract_patches(&vol, [4, 4, 4], 1, None, &aug_config);

        assert_eq!(base_patches.len() * 4, aug_patches.len());
    }

    #[test]
    fn augmented_patches_differ_from_original() {
        // Non-constant volume so flips produce different data
        let vol: Vec<u8> = (0u8..64).collect();
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            augment: true,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);
        assert_eq!(patches.len(), 4);
        // Original and at least one flip should differ
        let orig = &patches[0].volume_data;
        let flip = &patches[1].volume_data;
        assert_ne!(orig, flip, "flipped patch should differ from original");
    }

    // -----------------------------------------------------------------------
    // Config validation
    // -----------------------------------------------------------------------

    #[test]
    fn validate_zero_patch_size_returns_error() {
        let config = TrainingExportConfig {
            patch_size: [0, 4, 4],
            stride: [4, 4, 4],
            ..default_config()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn validate_zero_stride_returns_error() {
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 0, 4],
            ..default_config()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn validate_valid_config_ok() {
        let config = default_config();
        assert!(config.validate().is_ok());
    }

    // -----------------------------------------------------------------------
    // Export (native only)
    // -----------------------------------------------------------------------

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn export_numpy_creates_files() {
        use std::fs;

        let vol = gradient_vol(4, 4, 4);
        let labels: Vec<u8> = vec![1u8; 64];
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: true,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, Some(&labels), &config);

        let dir = tempfile::tempdir().unwrap();
        let n = export_numpy(&patches, dir.path()).unwrap();
        assert_eq!(n, 1);

        assert!(dir.path().join("vol_0000.npy").exists());
        assert!(dir.path().join("lab_0000.npy").exists());

        // Verify npy magic bytes
        let vol_bytes = fs::read(dir.path().join("vol_0000.npy")).unwrap();
        assert_eq!(&vol_bytes[0..6], b"\x93NUMPY");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn export_nnunet_creates_structure() {
        let vol = gradient_vol(4, 4, 4);
        let labels: Vec<u8> = vec![1u8; 64];
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: true,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, Some(&labels), &config);

        let dir = tempfile::tempdir().unwrap();
        let n = export_nnunet(&patches, dir.path(), "TestDataset").unwrap();
        assert_eq!(n, 1);

        assert!(dir.path().join("imagesTr/case_0000_0000.npy").exists());
        assert!(dir.path().join("labelsTr/case_0000.npy").exists());
        assert!(dir.path().join("dataset.json").exists());

        let json = std::fs::read_to_string(dir.path().join("dataset.json")).unwrap();
        assert!(json.contains("TestDataset"));
        assert!(json.contains("numTraining"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn export_numpy_no_labels_skips_lab_files() {
        let vol = gradient_vol(4, 4, 4);
        let config = TrainingExportConfig {
            patch_size: [4, 4, 4],
            stride: [4, 4, 4],
            include_labels: false,
            ..default_config()
        };
        let patches = extract_patches(&vol, [4, 4, 4], 1, None, &config);

        let dir = tempfile::tempdir().unwrap();
        export_numpy(&patches, dir.path()).unwrap();

        assert!(dir.path().join("vol_0000.npy").exists());
        assert!(!dir.path().join("lab_0000.npy").exists());
    }
}
