use std::collections::HashMap;

use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

// ── VolumeInfo Python class ───────────────────────────────────────────────────

/// Metadata describing a volume dataset.
#[pyclass]
#[derive(Clone)]
struct VolumeInfo {
    #[pyo3(get)]
    id: String,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    shape: (u64, u64, u64),
    #[pyo3(get)]
    chunk_shape: (u32, u32, u32),
    #[pyo3(get)]
    num_levels: u8,
    #[pyo3(get)]
    voxel_size: f64,
    #[pyo3(get)]
    dtype: String,
}

#[pymethods]
impl VolumeInfo {
    fn __repr__(&self) -> String {
        format!(
            "VolumeInfo(id={:?}, shape={:?}, dtype={:?})",
            self.id, self.shape, self.dtype
        )
    }
}

// ── Volume functions ──────────────────────────────────────────────────────────

/// Open a zarr volume and return its metadata.
#[pyfunction]
fn open_volume(path: &str) -> PyResult<VolumeInfo> {
    let vol = vc4d_core::volume::open_volume(std::path::Path::new(path))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let s = vol.info.shape;
    let cs = vol.info.chunk_shape;
    Ok(VolumeInfo {
        id: vol.info.id,
        name: vol.info.name,
        shape: (s[0], s[1], s[2]),
        chunk_shape: (cs[0], cs[1], cs[2]),
        num_levels: vol.info.num_levels,
        voxel_size: vol.info.voxel_size,
        dtype: vol.info.dtype,
    })
}

/// Read a raw chunk from a zarr volume. Returns a uint8 numpy array of shape (z, y, x).
///
/// Returns the raw bytes of the chunk — interpret according to the volume dtype.
/// For multi-byte types (e.g. uint16), each voxel occupies `element_size` bytes.
#[pyfunction]
fn read_chunk<'py>(
    py: Python<'py>,
    path: &str,
    level: u8,
    z: u32,
    y: u32,
    x: u32,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    use vc4d_core::chunk::{ChunkKey, ChunkStore, ZarrsChunkStore};

    let store = ZarrsChunkStore::open(std::path::Path::new(path))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let key = ChunkKey { level, z, y, x };
    let chunk = store
        .get(key)
        .ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "chunk not found: level={level} z={z} y={y} x={x}"
            ))
        })?;

    let [nz, ny, nx] = chunk.shape.map(|v| v as usize);
    let shape = [nz * chunk.element_size as usize, ny, nx];
    let arr = PyArray3::<u8>::from_vec3(py, &vec_to_3d(chunk.bytes.to_vec(), shape))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr)
}

fn vec_to_3d(data: Vec<u8>, shape: [usize; 3]) -> Vec<Vec<Vec<u8>>> {
    let [nz, ny, nx] = shape;
    let data = if data.len() < nz * ny * nx {
        let mut padded = data;
        padded.resize(nz * ny * nx, 0);
        padded
    } else {
        data
    };
    (0..nz)
        .map(|iz| {
            (0..ny)
                .map(|iy| data[iz * ny * nx + iy * nx..iz * ny * nx + iy * nx + nx].to_vec())
                .collect()
        })
        .collect()
}

// ── C4D codec ─────────────────────────────────────────────────────────────────

/// Compress a 32³ block with the C4D codec. Returns compressed bytes.
///
/// `data` must be a C-contiguous uint8 numpy array of shape (32, 32, 32).
/// `quality` is in range 1–101 (101 = near-lossless).
#[pyfunction]
fn c4d_compress(py: Python, data: PyReadonlyArray3<u8>, quality: i32) -> PyResult<Py<PyBytes>> {
    let slice = data
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let compressed = vc4d_c3d::compress(slice, quality)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &compressed).into())
}

/// Decompress a C4D block. Returns a (32, 32, 32) uint8 numpy array.
#[pyfunction]
fn c4d_decompress<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let decompressed: Vec<u8> = vc4d_c3d::decompress(data)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let shape = [32usize, 32, 32];
    let arr = PyArray3::<u8>::from_vec3(py, &vec_to_3d(decompressed, shape))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr)
}

// ── Surface I/O ───────────────────────────────────────────────────────────────

/// Load a surface from a tifxyz directory.
///
/// Returns `(rows, cols, grid)` where `grid` is a (rows*cols, 3) float32
/// numpy array. Invalid points are encoded as (-1.0, -1.0, -1.0).
#[pyfunction]
fn load_surface<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<(usize, usize, Bound<'py, PyArray2<f32>>)> {
    let surface = vc4d_core::surface_io::tifxyz::load(std::path::Path::new(path))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let rows = surface.rows();
    let cols = surface.cols();
    let n = rows * cols;

    let mut flat = Vec::with_capacity(n * 3);
    for opt in surface.grid.iter() {
        match opt {
            Some(v) => {
                flat.push(v.x);
                flat.push(v.y);
                flat.push(v.z);
            }
            None => {
                flat.push(-1.0f32);
                flat.push(-1.0f32);
                flat.push(-1.0f32);
            }
        }
    }

    let arr = PyArray2::<f32>::from_vec2(
        py,
        &flat
            .chunks_exact(3)
            .map(|c| vec![c[0], c[1], c[2]])
            .collect::<Vec<_>>(),
    )
    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok((rows, cols, arr))
}

// ── Structure tensor ──────────────────────────────────────────────────────────

/// Compute the structure tensor field for a volume chunk.
///
/// `data` is a C-contiguous float32 numpy array of shape (z, y, x).
/// Returns `(eigenvalues, eigenvectors)` where:
///   - `eigenvalues` is (N, 3) float32 — sorted descending per voxel
///   - `eigenvectors` is (N, 9) float32 — flattened 3×3 matrix per voxel
#[pyfunction]
fn structure_tensor<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<f32>,
    noise_sigma: f32,
    feature_sigma: f32,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let shape_nd = data.shape();
    let shape = [shape_nd[0] as u32, shape_nd[1] as u32, shape_nd[2] as u32];
    let slice = data
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let field = vc4d_core::filters::structure_tensor(slice, shape, noise_sigma, feature_sigma);

    let evals_flat: Vec<Vec<f32>> = field.eigenvalues.iter().map(|ev| ev.to_vec()).collect();
    let evecs_flat: Vec<Vec<f32>> = field
        .eigenvectors
        .iter()
        .map(|m| m.iter().flat_map(|row| row.iter().copied()).collect())
        .collect();

    let evals = PyArray2::<f32>::from_vec2(py, &evals_flat)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let evecs = PyArray2::<f32>::from_vec2(py, &evecs_flat)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok((evals, evecs))
}

// ── Connected components ───────────────────────────────────────────────────────

/// Label connected components in a 3D binary volume.
///
/// `mask` is a C-contiguous bool numpy array of shape (z, y, x).
/// `connectivity`: 6 (faces), 18 (faces+edges), or 26 (faces+edges+corners).
///
/// Returns `(labels, num_components)` where `labels` is a (z, y, x) uint32 array.
/// Background voxels are 0; foreground voxels are labeled 1..=num_components.
#[pyfunction]
fn connected_components<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray3<bool>,
    connectivity: u8,
) -> PyResult<(Bound<'py, PyArray3<u32>>, u32)> {
    let shape_nd = mask.shape();
    let shape = [shape_nd[0] as u32, shape_nd[1] as u32, shape_nd[2] as u32];
    let slice = mask
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let (labels, num_components) =
        vc4d_core::morphology::connected_components_3d(slice, shape, connectivity);

    let [nz, ny, nx] = [shape_nd[0], shape_nd[1], shape_nd[2]];
    let labels_3d: Vec<Vec<Vec<u32>>> = (0..nz)
        .map(|iz| {
            (0..ny)
                .map(|iy| labels[iz * ny * nx + iy * nx..iz * ny * nx + iy * nx + nx].to_vec())
                .collect()
        })
        .collect();

    let arr = PyArray3::<u32>::from_vec3(py, &labels_3d)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok((arr, num_components))
}

// ── Distance transform ────────────────────────────────────────────────────────

/// Compute the 3D Euclidean distance transform.
///
/// For each foreground voxel (`mask == True`), result is 0.
/// For background voxels, result is distance to the nearest foreground voxel.
///
/// `mask` is a C-contiguous bool numpy array of shape (z, y, x).
/// Returns a float32 numpy array of the same shape.
#[pyfunction]
fn distance_transform<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray3<bool>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let shape_nd = mask.shape();
    let shape = [shape_nd[0] as u32, shape_nd[1] as u32, shape_nd[2] as u32];
    let slice = mask
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let dist = vc4d_core::morphology::distance_transform_3d(slice, shape);

    let [nz, ny, nx] = [shape_nd[0], shape_nd[1], shape_nd[2]];
    let dist_3d: Vec<Vec<Vec<f32>>> = (0..nz)
        .map(|iz| {
            (0..ny)
                .map(|iy| dist[iz * ny * nx + iy * nx..iz * ny * nx + iy * nx + nx].to_vec())
                .collect()
        })
        .collect();

    let arr = PyArray3::<f32>::from_vec3(py, &dist_3d)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok(arr)
}

// ── Volume sampling ────────────────────────────────────────────────────────────

/// Sample a volume chunk at arbitrary coordinates.
///
/// `data` is a C-contiguous uint16 numpy array of shape (z, y, x).
/// `coords` is a (N, 3) float32 numpy array of [z, y, x] fractional coordinates.
/// `method` is one of "nearest", "trilinear", or "tricubic".
///
/// Returns a (N,) float32 numpy array of sampled values.
#[pyfunction]
fn sample_volume<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<u16>,
    coords: PyReadonlyArray2<f32>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    use vc4d_core::interp::{sample, SampleMethod};

    let interp_method = match method {
        "nearest" => SampleMethod::Nearest,
        "trilinear" => SampleMethod::Trilinear,
        "tricubic" => SampleMethod::Tricubic,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown interpolation method {other:?}; expected \"nearest\", \"trilinear\", or \"tricubic\""
            )))
        }
    };

    let shape_nd = data.shape();
    let shape = [shape_nd[0] as u32, shape_nd[1] as u32, shape_nd[2] as u32];
    let data_slice = data
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let coords_shape = coords.shape();
    let n_coords = coords_shape[0];
    if coords_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "coords must be shape (N, 3)",
        ));
    }
    let coords_slice = coords
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let results: Vec<f32> = (0..n_coords)
        .map(|i| {
            let pos = [
                coords_slice[i * 3],
                coords_slice[i * 3 + 1],
                coords_slice[i * 3 + 2],
            ];
            sample(data_slice, shape, pos, interp_method)
        })
        .collect();

    Ok(PyArray1::<f32>::from_vec(py, results))
}

// ── Label volume ──────────────────────────────────────────────────────────────

/// A 3D label volume for painting ink/no-ink annotations.
///
/// Stored sparsely — only painted voxels consume memory.
/// Label values: 0 = background, 1 = ink, 2 = no-ink, 255 = ignore.
#[pyclass]
struct LabelVolumeHandle {
    inner: vc4d_core::label_painter::LabelVolume,
    /// Volume shape [z, y, x] cached here (LabelVolume doesn't expose it).
    vol_shape: [u32; 3],
}

#[pymethods]
impl LabelVolumeHandle {
    /// Paint a spherical brush at `center` (z, y, x) with `radius` and `label`.
    fn paint(&mut self, center: (u32, u32, u32), radius: u32, label: u8) {
        use vc4d_core::label_painter::Label;
        let lbl = match label {
            0 => Label::Background,
            1 => Label::Ink,
            2 => Label::NoInk,
            255 => Label::Ignore,
            _ => Label::Ignore,
        };
        self.inner.paint([center.0, center.1, center.2], radius, lbl);
    }

    /// Get the label at `pos` (z, y, x). Returns `None` if unpainted.
    fn get(&self, pos: (u32, u32, u32)) -> Option<u8> {
        self.inner.get([pos.0, pos.1, pos.2]).map(|l| l as u8)
    }

    /// Return a (height, width) uint8 numpy array of label values for slice `z`.
    /// Unpainted voxels are 0.
    fn slice_mask<'py>(&self, py: Python<'py>, z: u32) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let mask = self.inner.slice_mask(z);
        let ny = self.vol_shape[1] as usize;
        let nx = self.vol_shape[2] as usize;
        let rows: Vec<Vec<u8>> = (0..ny)
            .map(|iy| mask[iy * nx..(iy + 1) * nx].to_vec())
            .collect();
        PyArray2::<u8>::from_vec2(py, &rows)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Count painted voxels per label. Returns a dict mapping label byte value → count.
    fn stats(&self) -> HashMap<u8, usize> {
        self.inner
            .stats()
            .into_iter()
            .map(|(k, v)| (k as u8, v))
            .collect()
    }

    /// Export label values in a dense bounding box as a (z, y, x) uint8 numpy array.
    ///
    /// `bbox_min` and `bbox_max` are (z, y, x) — min inclusive, max exclusive.
    /// Unpainted voxels are 0.
    fn export_dense<'py>(
        &self,
        py: Python<'py>,
        bbox_min: (u32, u32, u32),
        bbox_max: (u32, u32, u32),
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let min = [bbox_min.0, bbox_min.1, bbox_min.2];
        let max = [bbox_max.0, bbox_max.1, bbox_max.2];
        let dense = self.inner.export_dense(min, max);
        let nz = (bbox_max.0.saturating_sub(bbox_min.0)) as usize;
        let ny = (bbox_max.1.saturating_sub(bbox_min.1)) as usize;
        let nx = (bbox_max.2.saturating_sub(bbox_min.2)) as usize;
        let arr = PyArray3::<u8>::from_vec3(py, &vec_to_3d(dense, [nz, ny, nx]))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(arr)
    }

    /// Serialize to compact binary (sparse format). Returns bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Py<PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes()).into()
    }

    /// Deserialize from bytes produced by `to_bytes()`.
    ///
    /// The volume shape is embedded in the binary header and recovered automatically.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<LabelVolumeHandle> {
        // Shape is encoded at bytes 4-16 in the LBL\x01 format: z(4) y(4) x(4).
        if data.len() < 16 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "label volume data too short",
            ));
        }
        let vol_shape = [
            u32::from_le_bytes(data[4..8].try_into().unwrap()),
            u32::from_le_bytes(data[8..12].try_into().unwrap()),
            u32::from_le_bytes(data[12..16].try_into().unwrap()),
        ];
        let inner = vc4d_core::label_painter::LabelVolume::from_bytes(data)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(LabelVolumeHandle { inner, vol_shape })
    }

    /// Number of painted voxels.
    fn painted_count(&self) -> usize {
        self.inner.painted_count()
    }

    /// Clear all labels.
    fn clear(&mut self) {
        self.inner.clear();
    }

    /// Volume shape as (z, y, x).
    #[getter]
    fn shape(&self) -> (u32, u32, u32) {
        (self.vol_shape[0], self.vol_shape[1], self.vol_shape[2])
    }

    fn __repr__(&self) -> String {
        format!(
            "LabelVolumeHandle(shape={:?}, painted={})",
            self.vol_shape,
            self.inner.painted_count()
        )
    }
}

/// Create a new label volume with the given shape (z, y, x).
#[pyfunction]
fn create_label_volume(shape: (u32, u32, u32)) -> LabelVolumeHandle {
    LabelVolumeHandle {
        inner: vc4d_core::label_painter::LabelVolume::new([shape.0, shape.1, shape.2]),
        vol_shape: [shape.0, shape.1, shape.2],
    }
}

// ── Training patch extraction ─────────────────────────────────────────────────

/// A single training patch extracted from a volume.
#[pyclass]
struct TrainingPatchPy {
    /// Top-left (z, y, x) origin of the patch in the source volume.
    #[pyo3(get)]
    origin: (u32, u32, u32),
    /// Patch voxel data, shape (pz, py, px), uint8.
    data: Vec<u8>,
    /// Optional per-voxel label data (same shape), or None.
    labels: Option<Vec<u8>>,
    /// Patch shape (pz, py, px).
    patch_shape: (usize, usize, usize),
}

#[pymethods]
impl TrainingPatchPy {
    /// Patch voxel data as a (pz, py, px) uint8 numpy array.
    fn get_data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let (pz, py_, px) = self.patch_shape;
        PyArray3::<u8>::from_vec3(py, &vec_to_3d(self.data.clone(), [pz, py_, px]))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Per-voxel label data as a (pz, py, px) uint8 numpy array, or None if no labels.
    fn get_labels<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<u8>>>> {
        match &self.labels {
            None => Ok(None),
            Some(lbl) => {
                let (pz, py_, px) = self.patch_shape;
                let arr =
                    PyArray3::<u8>::from_vec3(py, &vec_to_3d(lbl.clone(), [pz, py_, px]))
                        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
                Ok(Some(arr))
            }
        }
    }

    /// Patch shape as (pz, py, px).
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        self.patch_shape
    }

    fn __repr__(&self) -> String {
        format!(
            "TrainingPatchPy(origin={:?}, shape={:?})",
            self.origin, self.patch_shape
        )
    }
}

/// Extract training patches from a volume with an optional label array.
///
/// `volume` is a C-contiguous uint8 numpy array of shape (Z, Y, X).
/// `labels` is an optional C-contiguous uint8 numpy array of the same shape.
/// `patch_size` is (pz, py, px) — the size of each patch.
/// `stride` is (sz, sy, sx) — step between patch origins.
///
/// Returns a list of `TrainingPatchPy`. Patches that extend beyond the volume
/// boundary are skipped.
#[pyfunction]
#[pyo3(signature = (volume, labels, patch_size, stride))]
fn extract_training_patches(
    volume: PyReadonlyArray3<u8>,
    labels: Option<PyReadonlyArray3<u8>>,
    patch_size: (u32, u32, u32),
    stride: (u32, u32, u32),
) -> PyResult<Vec<TrainingPatchPy>> {
    let vol_shape = volume.shape();
    let [vz, vy, vx] = [vol_shape[0], vol_shape[1], vol_shape[2]];
    let vol_slice = volume
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    // Validate + borrow label slice before entering the loop.
    if let Some(ref l) = labels {
        let ls = l.shape();
        if ls[0] != vz || ls[1] != vy || ls[2] != vx {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "labels must have the same shape as volume",
            ));
        }
    }

    let (pz, py, px) = (
        patch_size.0 as usize,
        patch_size.1 as usize,
        patch_size.2 as usize,
    );
    let (sz, sy, sx) = (stride.0 as usize, stride.1 as usize, stride.2 as usize);

    if pz == 0 || py == 0 || px == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "patch_size dimensions must all be > 0",
        ));
    }
    if sz == 0 || sy == 0 || sx == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "stride dimensions must all be > 0",
        ));
    }

    let patch_voxels = pz * py * px;
    let mut patches = Vec::new();

    // We need to hold a reference to the label slice across iterations.
    // Since PyReadonlyArray borrows from Python, we collect it into a Vec
    // to avoid lifetime issues inside the closure.
    let lbl_owned: Option<Vec<u8>> = match &labels {
        None => None,
        Some(l) => {
            let s = l
                .as_slice()
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            Some(s.to_vec())
        }
    };

    let mut oz = 0usize;
    while oz + pz <= vz {
        let mut oy = 0usize;
        while oy + py <= vy {
            let mut ox = 0usize;
            while ox + px <= vx {
                let mut data = Vec::with_capacity(patch_voxels);
                let mut lbl_data = lbl_owned.as_ref().map(|_| Vec::with_capacity(patch_voxels));

                for dz in 0..pz {
                    for dy in 0..py {
                        let row_start = (oz + dz) * vy * vx + (oy + dy) * vx + ox;
                        data.extend_from_slice(&vol_slice[row_start..row_start + px]);
                        if let Some(ref mut ld) = lbl_data {
                            let ls = lbl_owned.as_ref().unwrap();
                            ld.extend_from_slice(&ls[row_start..row_start + px]);
                        }
                    }
                }

                patches.push(TrainingPatchPy {
                    origin: (oz as u32, oy as u32, ox as u32),
                    data,
                    labels: lbl_data,
                    patch_shape: (pz, py, px),
                });

                ox += sx;
            }
            oy += sy;
        }
        oz += sz;
    }

    Ok(patches)
}

// ── Module ────────────────────────────────────────────────────────────────────

#[pymodule]
fn vc4d(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VolumeInfo>()?;
    m.add_class::<LabelVolumeHandle>()?;
    m.add_class::<TrainingPatchPy>()?;
    m.add_function(wrap_pyfunction!(open_volume, m)?)?;
    m.add_function(wrap_pyfunction!(read_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(c4d_compress, m)?)?;
    m.add_function(wrap_pyfunction!(c4d_decompress, m)?)?;
    m.add_function(wrap_pyfunction!(load_surface, m)?)?;
    m.add_function(wrap_pyfunction!(structure_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(distance_transform, m)?)?;
    m.add_function(wrap_pyfunction!(sample_volume, m)?)?;
    m.add_function(wrap_pyfunction!(create_label_volume, m)?)?;
    m.add_function(wrap_pyfunction!(extract_training_patches, m)?)?;
    Ok(())
}
