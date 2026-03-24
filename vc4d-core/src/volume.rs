use serde::{Deserialize, Serialize};

/// Metadata describing a volume dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeInfo {
    pub id: String,
    pub name: String,
    /// Full-resolution shape [z, y, x].
    pub shape: [u64; 3],
    /// Chunk shape [z, y, x].
    pub chunk_shape: [u32; 3],
    /// Number of pyramid levels (1 = no downsampling).
    pub num_levels: u8,
    /// Physical voxel size in micrometers.
    pub voxel_size: f64,
    /// Data type: "uint8", "uint16", "float32".
    pub dtype: String,
}

/// A handle to a volume dataset, providing metadata and chunk access.
pub struct Volume {
    pub info: VolumeInfo,
    // TODO: chunk store backend
}

impl Volume {
    /// Compute the shape at a given pyramid level.
    pub fn shape_at_level(&self, level: u8) -> [u64; 3] {
        let scale = 1u64 << level;
        [
            self.info.shape[0].div_ceil(scale),
            self.info.shape[1].div_ceil(scale),
            self.info.shape[2].div_ceil(scale),
        ]
    }

    /// Number of chunks along each axis at a given level.
    pub fn chunks_per_axis(&self, level: u8) -> [u32; 3] {
        let shape = self.shape_at_level(level);
        let cs = self.info.chunk_shape;
        [
            (shape[0] as u32).div_ceil(cs[0]),
            (shape[1] as u32).div_ceil(cs[1]),
            (shape[2] as u32).div_ceil(cs[2]),
        ]
    }
}

/// Open a local zarr store and return a `Volume` populated from its metadata.
///
/// Expects a zarr array at the root "/" or OME-zarr at "/0".
/// Detects pyramid levels by looking for adjacent "/0", "/1", ... paths.
///
/// Only available on non-WASM targets since it requires filesystem access.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_volume(path: &std::path::Path) -> crate::error::Result<Volume> {
    use crate::error::Vc4dError;
    use std::sync::Arc;

    let store = Arc::new(
        zarrs_filesystem::FilesystemStore::new(path)
            .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?,
    );

    let (array_path, num_levels) = find_array_and_levels(&store)?;

    let array = zarrs::array::Array::open(store, &array_path)
        .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;

    let shape = array.shape();
    if shape.len() != 3 {
        return Err(Vc4dError::ZarrMetadata(format!(
            "expected 3D array, got {}D",
            shape.len()
        )));
    }
    let vol_shape = [shape[0], shape[1], shape[2]];

    let chunk_shape = array
        .chunk_shape(&[0, 0, 0])
        .map_err(|e| Vc4dError::ZarrMetadata(e.to_string()))?;
    if chunk_shape.len() != 3 {
        return Err(Vc4dError::ZarrMetadata("chunk shape must be 3D".into()));
    }
    let chunk_shape = [
        chunk_shape[0].get() as u32,
        chunk_shape[1].get() as u32,
        chunk_shape[2].get() as u32,
    ];

    let dtype = array.data_type().to_string();

    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();

    Ok(Volume {
        info: VolumeInfo {
            id: name.clone(),
            name,
            shape: vol_shape,
            chunk_shape,
            num_levels,
            voxel_size: 1.0, // not stored in plain zarr; caller can override
            dtype,
        },
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn find_array_and_levels(
    store: &std::sync::Arc<zarrs_filesystem::FilesystemStore>,
) -> crate::error::Result<(String, u8)> {
    use crate::error::Vc4dError;

    // Try OME-zarr multiscale layout: arrays at "/0", "/1", ...
    // Also try without leading slash (some stores need it, some don't)
    let base_path = ["/0", "0", "/"].iter()
        .find(|p| zarrs::array::Array::open(store.clone(), p).is_ok())
        .map(|s| s.to_string());

    match base_path {
        Some(bp) if bp == "/" => return Ok(("/".to_string(), 1)),
        Some(bp) => {
            // Found OME-zarr at /0 or 0 — count levels
            let prefix = if bp.starts_with('/') { "/" } else { "" };
            let mut levels: u8 = 1;
            loop {
                let next = format!("{prefix}{levels}");
                if zarrs::array::Array::open(store.clone(), &next).is_ok() {
                    levels = levels.saturating_add(1);
                } else {
                    break;
                }
            }
            return Ok((bp, levels));
        }
        None => {}
    }

    Err(Vc4dError::ZarrOpen(
        "could not find zarr array at '/', '/0', or '0'".into(),
    ))
}

/// Open a remote HTTP zarr store and return a `Volume` populated from its metadata.
///
/// `url` should point to the zarr root, e.g.
/// `https://dl.ash2txt.org/.../53keV_7.91um_Scroll5.zarr/`
///
/// Only available on non-WASM targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_volume_http(url: &str) -> crate::error::Result<Volume> {
    use crate::error::Vc4dError;
    use std::sync::Arc;

    // Ensure URL has trailing slash for zarrs_http
    let url = if url.ends_with('/') { url.to_string() } else { format!("{url}/") };
    let store = Arc::new(
        zarrs_http::HTTPStore::new(&url)
            .map_err(|e| Vc4dError::ZarrOpen(format!("HTTP store: {e}")))?,
    );

    // Try OME-zarr: "/0", "/1", ...
    let (array_path, num_levels) = {
        if zarrs::array::Array::open(store.clone(), "/0").is_ok() {
            let mut levels: u8 = 1;
            loop {
                let next = format!("/{}", levels);
                if zarrs::array::Array::open(store.clone(), &next).is_ok() {
                    levels = levels.saturating_add(1);
                } else {
                    break;
                }
            }
            ("/0".to_string(), levels)
        } else if zarrs::array::Array::open(store.clone(), "/").is_ok() {
            ("/".to_string(), 1)
        } else {
            return Err(Vc4dError::ZarrOpen(
                "could not find zarr array at '/' or '/0' on HTTP store".into(),
            ));
        }
    };

    let array = zarrs::array::Array::open(store, &array_path)
        .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;

    let shape = array.shape();
    if shape.len() != 3 {
        return Err(Vc4dError::ZarrMetadata(format!(
            "expected 3D array, got {}D",
            shape.len()
        )));
    }

    let chunk_shape_raw = array
        .chunk_shape(&[0, 0, 0])
        .map_err(|e| Vc4dError::ZarrMetadata(e.to_string()))?;

    let name = url.rsplit('/').find(|s| !s.is_empty()).unwrap_or("remote").to_string();

    Ok(Volume {
        info: VolumeInfo {
            id: name.clone(),
            name,
            shape: [shape[0], shape[1], shape[2]],
            chunk_shape: [
                chunk_shape_raw[0].get() as u32,
                chunk_shape_raw[1].get() as u32,
                chunk_shape_raw[2].get() as u32,
            ],
            num_levels,
            voxel_size: 1.0,
            dtype: array.data_type().to_string(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_volume() -> Volume {
        Volume {
            info: VolumeInfo {
                id: "test".into(),
                name: "Test Volume".into(),
                shape: [1024, 2048, 2048],
                chunk_shape: [64, 64, 64],
                num_levels: 4,
                voxel_size: 7.91,
                dtype: "uint16".into(),
            },
        }
    }

    #[test]
    fn shape_at_level_0() {
        let v = test_volume();
        assert_eq!(v.shape_at_level(0), [1024, 2048, 2048]);
    }

    #[test]
    fn shape_at_level_2() {
        let v = test_volume();
        assert_eq!(v.shape_at_level(2), [256, 512, 512]);
    }

    #[test]
    fn chunks_per_axis() {
        let v = test_volume();
        assert_eq!(v.chunks_per_axis(0), [16, 32, 32]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn open_volume_reads_metadata() {
        use std::sync::Arc;
        use zarrs::array::{ArrayBuilder, FillValue};

        let dir = tempfile::tempdir().unwrap();
        let store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
            zarrs_filesystem::FilesystemStore::new(dir.path()).unwrap(),
        );

        let array = ArrayBuilder::new(
            vec![8u64, 16, 16],
            vec![4u64, 4, 4],
            zarrs::array::data_type::uint16(),
            FillValue::from(0u16),
        )
        .build(store.clone(), "/")
        .unwrap();
        array.store_metadata().unwrap();

        let vol = open_volume(dir.path()).unwrap();
        assert_eq!(vol.info.shape, [8, 16, 16]);
        assert_eq!(vol.info.chunk_shape, [4, 4, 4]);
        assert_eq!(vol.info.num_levels, 1);
    }
}
