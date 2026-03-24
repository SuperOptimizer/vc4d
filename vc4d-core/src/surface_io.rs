use crate::error::{Result, Vc4dError};
use crate::surface::{Surface, Vec3};
use ndarray::Array2;

// ── binary grid format (platform-agnostic, works on WASM) ────────────────────

/// Serialize a surface grid to a compact binary format.
///
/// Format: `rows(u32le) | cols(u32le) | data(rows*cols * 13 bytes)`
///
/// Per vertex: `valid(u8) | x(f32le) | y(f32le) | z(f32le)` = 13 bytes.
pub fn to_binary(surface: &Surface) -> Vec<u8> {
    let rows = surface.rows() as u32;
    let cols = surface.cols() as u32;
    let mut out = Vec::with_capacity(8 + (rows * cols) as usize * 13);
    out.extend_from_slice(&rows.to_le_bytes());
    out.extend_from_slice(&cols.to_le_bytes());
    for opt in surface.grid.iter() {
        match opt {
            Some(v) => {
                out.push(1u8);
                out.extend_from_slice(&v.x.to_le_bytes());
                out.extend_from_slice(&v.y.to_le_bytes());
                out.extend_from_slice(&v.z.to_le_bytes());
            }
            None => {
                out.extend_from_slice(&[0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
    }
    out
}

/// Deserialize a surface grid from binary format produced by [`to_binary`].
pub fn from_binary(data: &[u8], id: String, name: String) -> Result<Surface> {
    if data.len() < 8 {
        return Err(Vc4dError::Serialization(
            "binary surface data too short for header".into(),
        ));
    }
    let rows = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let expected = 8 + rows * cols * 13;
    if data.len() < expected {
        return Err(Vc4dError::Serialization(format!(
            "binary surface data too short: expected {expected} bytes, got {}",
            data.len()
        )));
    }
    let mut surface = Surface::new(rows, cols, id, name);
    let body = &data[8..];
    for (i, opt) in surface.grid.iter_mut().enumerate() {
        let off = i * 13;
        let valid = body[off];
        if valid != 0 {
            let x = f32::from_le_bytes(body[off + 1..off + 5].try_into().unwrap());
            let y = f32::from_le_bytes(body[off + 5..off + 9].try_into().unwrap());
            let z = f32::from_le_bytes(body[off + 9..off + 13].try_into().unwrap());
            *opt = Some(Vec3::new(x, y, z));
        }
    }
    Ok(surface)
}

// ── approval mask I/O (platform-agnostic) ────────────────────────────────────

/// Serialize approval mask as flat bytes (one byte per cell, 0 or 1).
pub fn mask_to_bytes(mask: &Array2<bool>) -> Vec<u8> {
    mask.iter().map(|&b| b as u8).collect()
}

/// Deserialize approval mask from flat bytes.
pub fn mask_from_bytes(data: &[u8], rows: usize, cols: usize) -> Result<Array2<bool>> {
    if data.len() < rows * cols {
        return Err(Vc4dError::Serialization(format!(
            "mask data too short: expected {} bytes, got {}",
            rows * cols,
            data.len()
        )));
    }
    let vec: Vec<bool> = data[..rows * cols].iter().map(|&b| b != 0).collect();
    Array2::from_shape_vec((rows, cols), vec)
        .map_err(|e| Vc4dError::Serialization(e.to_string()))
}

// ── tifxyz format (native only) ──────────────────────────────────────────────

#[cfg(not(target_arch = "wasm32"))]
pub mod tifxyz {
    use super::*;
    use std::fs;
    use std::io::{BufWriter, Cursor};
    use std::path::Path;
    use tiff::decoder::{Decoder, DecodingResult};
    use tiff::encoder::{
        TiffEncoder,
        colortype::Gray32Float,
    };

    /// Load a surface from a tifxyz directory (`x.tif`, `y.tif`, `z.tif`).
    ///
    /// Points where all three coordinates are `-1.0` are stored as `None`.
    pub fn load(dir: &Path) -> Result<Surface> {
        let (id, name, rows, cols) = load_meta(dir)?;

        let xs = read_tif_f32(&dir.join("x.tif"), rows, cols)?;
        let ys = read_tif_f32(&dir.join("y.tif"), rows, cols)?;
        let zs = read_tif_f32(&dir.join("z.tif"), rows, cols)?;

        let mut surface = Surface::new(rows, cols, id, name);
        for r in 0..rows {
            for c in 0..cols {
                let x = xs[r * cols + c];
                let y = ys[r * cols + c];
                let z = zs[r * cols + c];
                if x == -1.0 && y == -1.0 && z == -1.0 {
                    // invalid point — leave as None
                } else {
                    surface.grid[[r, c]] = Some(Vec3::new(x, y, z));
                }
            }
        }
        Ok(surface)
    }

    /// Save a surface to tifxyz format (`x.tif`, `y.tif`, `z.tif`, `meta.json`).
    ///
    /// `None` vertices are stored as `(-1, -1, -1)` by convention.
    pub fn save(surface: &Surface, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir).map_err(|e| {
            Vc4dError::Serialization(format!("failed to create directory: {e}"))
        })?;

        let rows = surface.rows();
        let cols = surface.cols();
        let n = rows * cols;

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);

        for opt in surface.grid.iter() {
            match opt {
                Some(v) => {
                    xs.push(v.x);
                    ys.push(v.y);
                    zs.push(v.z);
                }
                None => {
                    xs.push(-1.0f32);
                    ys.push(-1.0f32);
                    zs.push(-1.0f32);
                }
            }
        }

        write_tif_f32(&dir.join("x.tif"), &xs, cols as u32, rows as u32)?;
        write_tif_f32(&dir.join("y.tif"), &ys, cols as u32, rows as u32)?;
        write_tif_f32(&dir.join("z.tif"), &zs, cols as u32, rows as u32)?;
        save_meta(dir, &surface.id, &surface.name, rows, cols)?;
        Ok(())
    }

    /// Save approval mask as a flat binary file (`rows*cols` bytes, 0 or 1).
    pub fn save_mask(mask: &Array2<bool>, path: &Path) -> Result<()> {
        let bytes = super::mask_to_bytes(mask);
        fs::write(path, bytes)
            .map_err(|e| Vc4dError::Serialization(format!("failed to write mask: {e}")))
    }

    /// Load approval mask from a flat binary file.
    pub fn load_mask(path: &Path, rows: usize, cols: usize) -> Result<Array2<bool>> {
        let data = fs::read(path)
            .map_err(|e| Vc4dError::Serialization(format!("failed to read mask: {e}")))?;
        super::mask_from_bytes(&data, rows, cols)
    }

    // ── helpers ──────────────────────────────────────────────────────────────

    fn read_tif_f32(path: &Path, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let data = fs::read(path).map_err(|e| {
            Vc4dError::Serialization(format!("failed to read {}: {e}", path.display()))
        })?;
        let cursor = Cursor::new(data);
        let mut dec = Decoder::new(cursor).map_err(|e| {
            Vc4dError::Serialization(format!("tiff decode error in {}: {e}", path.display()))
        })?;
        let (w, h) = dec.dimensions().map_err(|e| {
            Vc4dError::Serialization(format!("tiff dimensions error: {e}"))
        })?;
        if w as usize != cols || h as usize != rows {
            return Err(Vc4dError::Serialization(format!(
                "tif dimensions mismatch: expected {rows}x{cols}, got {h}x{w} in {}",
                path.display()
            )));
        }
        let result = dec.read_image().map_err(|e| {
            Vc4dError::Serialization(format!("tiff read error in {}: {e}", path.display()))
        })?;
        match result {
            DecodingResult::F32(v) => Ok(v),
            mut other => Err(Vc4dError::Serialization(format!(
                "expected f32 tiff, got {} bytes in {}",
                other.as_buffer(0).as_bytes().len(),
                path.display()
            ))),
        }
    }

    fn write_tif_f32(path: &Path, data: &[f32], width: u32, height: u32) -> Result<()> {
        let file = fs::File::create(path).map_err(|e| {
            Vc4dError::Serialization(format!("failed to create {}: {e}", path.display()))
        })?;
        let writer = BufWriter::new(file);
        let mut encoder = TiffEncoder::new(writer).map_err(|e| {
            Vc4dError::Serialization(format!("tiff encoder init error: {e}"))
        })?;
        encoder
            .write_image::<Gray32Float>(width, height, data)
            .map_err(|e| Vc4dError::Serialization(format!("tiff write error: {e}")))?;
        Ok(())
    }

    fn save_meta(dir: &Path, id: &str, name: &str, rows: usize, cols: usize) -> Result<()> {
        let escaped_id = id.replace('\\', "\\\\").replace('"', "\\\"");
        let escaped_name = name.replace('\\', "\\\\").replace('"', "\\\"");
        let json = format!(
            r#"{{"id":"{escaped_id}","name":"{escaped_name}","rows":{rows},"cols":{cols}}}"#
        );
        fs::write(dir.join("meta.json"), json)
            .map_err(|e| Vc4dError::Serialization(format!("failed to write meta.json: {e}")))
    }

    fn load_meta(dir: &Path) -> Result<(String, String, usize, usize)> {
        let data = fs::read_to_string(dir.join("meta.json")).map_err(|e| {
            Vc4dError::Serialization(format!("failed to read meta.json: {e}"))
        })?;
        let id = parse_json_str(&data, "id")?;
        let name = parse_json_str(&data, "name")?;
        let rows = parse_json_usize(&data, "rows")?;
        let cols = parse_json_usize(&data, "cols")?;
        Ok((id, name, rows, cols))
    }

    /// Extract a JSON string field value from a simple flat JSON object.
    fn parse_json_str(json: &str, key: &str) -> Result<String> {
        let needle = format!("\"{key}\"");
        let key_pos = json.find(&needle).ok_or_else(|| {
            Vc4dError::Serialization(format!("meta.json missing field: {key}"))
        })?;
        let after_key = &json[key_pos + needle.len()..];
        let colon = after_key.find(':').ok_or_else(|| {
            Vc4dError::Serialization(format!("meta.json malformed at field: {key}"))
        })?;
        let after_colon = after_key[colon + 1..].trim_start();
        if !after_colon.starts_with('"') {
            return Err(Vc4dError::Serialization(format!(
                "meta.json field {key} is not a string"
            )));
        }
        let inner = &after_colon[1..];
        let mut result = String::new();
        let mut chars = inner.chars();
        loop {
            match chars.next() {
                Some('"') => break,
                Some('\\') => match chars.next() {
                    Some('"') => result.push('"'),
                    Some('\\') => result.push('\\'),
                    Some('n') => result.push('\n'),
                    Some('t') => result.push('\t'),
                    Some(c) => result.push(c),
                    None => {
                        return Err(Vc4dError::Serialization(
                            "meta.json unexpected end of string".into(),
                        ))
                    }
                },
                Some(c) => result.push(c),
                None => {
                    return Err(Vc4dError::Serialization(
                        "meta.json unterminated string".into(),
                    ))
                }
            }
        }
        Ok(result)
    }

    /// Extract a JSON integer field value from a simple flat JSON object.
    fn parse_json_usize(json: &str, key: &str) -> Result<usize> {
        let needle = format!("\"{key}\"");
        let key_pos = json.find(&needle).ok_or_else(|| {
            Vc4dError::Serialization(format!("meta.json missing field: {key}"))
        })?;
        let after_key = &json[key_pos + needle.len()..];
        let colon = after_key.find(':').ok_or_else(|| {
            Vc4dError::Serialization(format!("meta.json malformed at field: {key}"))
        })?;
        let after_colon = after_key[colon + 1..].trim_start();
        let end = after_colon
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after_colon.len());
        after_colon[..end].parse::<usize>().map_err(|_| {
            Vc4dError::Serialization(format!(
                "meta.json field {key} is not a valid integer"
            ))
        })
    }
}

// ── .vcgrid binary format ─────────────────────────────────────────────────────
//
// Header (32 bytes):
//   magic[4]      = b"VCGD"
//   version[1]    = 0x01
//   dtype[1]      = 0x01  (f32 XYZ)
//   flags[2]      = u16 LE (reserved, write 0)
//   rows[4]       = u32 LE
//   cols[4]       = u32 LE
//   voxel_size[8] = f64 LE (µm per voxel; Surface doesn't carry this, written as 0.0)
//   reserved[8]   = zeros
//
// Data: rows * cols * 12 bytes, row-major.
//   Per vertex: x(f32le) y(f32le) z(f32le) — NaN x signals a missing (None) point.

const VCGD_MAGIC: &[u8; 4] = b"VCGD";
const VCGD_VERSION: u8 = 0x01;
const VCGD_DTYPE_F32: u8 = 0x01;
const VCGD_HEADER_SIZE: usize = 32;

/// Errors returned by vcgrid I/O.
#[derive(Debug, thiserror::Error)]
pub enum SurfaceIoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic — not a .vcgrid file")]
    BadMagic,
    #[error("unsupported version: {0}")]
    BadVersion(u8),
    #[error("unsupported dtype: {0}")]
    BadDtype(u8),
    #[error("empty surface (rows=0 or cols=0)")]
    EmptySurface,
}

/// Write a surface to the `.vcgrid` binary format.
///
/// `None` grid vertices are encoded as `(NaN, NaN, NaN)`.
pub fn write_vcgrid(surface: &Surface, w: &mut impl std::io::Write) -> std::result::Result<(), SurfaceIoError> {
    let rows = surface.rows();
    let cols = surface.cols();
    if rows == 0 || cols == 0 {
        return Err(SurfaceIoError::EmptySurface);
    }

    // Header
    w.write_all(VCGD_MAGIC)?;
    w.write_all(&[VCGD_VERSION, VCGD_DTYPE_F32])?;
    w.write_all(&0u16.to_le_bytes())?;           // flags
    w.write_all(&(rows as u32).to_le_bytes())?;
    w.write_all(&(cols as u32).to_le_bytes())?;
    w.write_all(&0.0f64.to_le_bytes())?;          // voxel_size (Surface has none)
    w.write_all(&[0u8; 8])?;                       // reserved

    // Data: row-major XYZ f32 triplets
    for opt in surface.grid.iter() {
        match opt {
            Some(v) => {
                w.write_all(&v.x.to_le_bytes())?;
                w.write_all(&v.y.to_le_bytes())?;
                w.write_all(&v.z.to_le_bytes())?;
            }
            None => {
                w.write_all(&f32::NAN.to_le_bytes())?;
                w.write_all(&f32::NAN.to_le_bytes())?;
                w.write_all(&f32::NAN.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// Read a surface from the `.vcgrid` binary format.
///
/// The `id` and `name` fields are not stored in the file; pass them in.
pub fn read_vcgrid(r: &mut impl std::io::Read, id: String, name: String) -> std::result::Result<Surface, SurfaceIoError> {
    let mut hdr = [0u8; VCGD_HEADER_SIZE];
    r.read_exact(&mut hdr)?;

    if &hdr[0..4] != VCGD_MAGIC {
        return Err(SurfaceIoError::BadMagic);
    }
    let version = hdr[4];
    if version != VCGD_VERSION {
        return Err(SurfaceIoError::BadVersion(version));
    }
    let dtype = hdr[5];
    if dtype != VCGD_DTYPE_F32 {
        return Err(SurfaceIoError::BadDtype(dtype));
    }
    // flags (hdr[6..8]) ignored on read
    let rows = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    // voxel_size (hdr[16..24]) and reserved (hdr[24..32]) ignored

    if rows == 0 || cols == 0 {
        return Err(SurfaceIoError::EmptySurface);
    }

    let mut surface = Surface::new(rows, cols, id, name);
    let mut buf = [0u8; 12];
    for opt in surface.grid.iter_mut() {
        r.read_exact(&mut buf)?;
        let x = f32::from_le_bytes(buf[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(buf[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(buf[8..12].try_into().unwrap());
        if !x.is_nan() {
            *opt = Some(crate::surface::Vec3::new(x, y, z));
        }
        // NaN x → None (leave as default None)
    }
    Ok(surface)
}

// ── Wavefront OBJ format ─────────────────────────────────────────────────────

/// Export a surface as a Wavefront OBJ mesh string.
///
/// Each valid quad `(r,c) → (r,c+1) → (r+1,c+1) → (r+1,c)` is split into two
/// triangles. Quads with any missing (None) vertex are skipped. Vertex indices
/// in the face records are 1-based as OBJ requires.
pub fn to_obj(surface: &Surface) -> String {
    let rows = surface.rows();
    let cols = surface.cols();

    if rows == 0 || cols == 0 {
        return "# vc4d surface export\n# empty\n".to_string();
    }

    // Build a flat index map: (r*cols + c) → 1-based OBJ vertex index.
    let mut vertex_index: Vec<u32> = vec![0; rows * cols];
    let mut vertices: Vec<(f32, f32, f32)> = Vec::new();

    for r in 0..rows {
        for c in 0..cols {
            if let Some(v) = &surface.grid[[r, c]] {
                let idx = (vertices.len() + 1) as u32; // 1-based
                vertex_index[r * cols + c] = idx;
                vertices.push((v.x, v.y, v.z));
            }
        }
    }

    let mut out = String::new();
    out.push_str("# vc4d surface export\n");

    for (x, y, z) in &vertices {
        out.push_str(&format!("v {x} {y} {z}\n"));
    }

    // Triangulate quads.
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let i00 = vertex_index[r * cols + c];
            let i01 = vertex_index[r * cols + (c + 1)];
            let i11 = vertex_index[(r + 1) * cols + (c + 1)];
            let i10 = vertex_index[(r + 1) * cols + c];
            if i00 == 0 || i01 == 0 || i11 == 0 || i10 == 0 {
                continue; // skip quads with any missing vertex
            }
            // Triangle 1: top-left, top-right, bottom-right
            out.push_str(&format!("f {i00} {i01} {i11}\n"));
            // Triangle 2: top-left, bottom-right, bottom-left
            out.push_str(&format!("f {i00} {i11} {i10}\n"));
        }
    }

    out
}

/// Save a surface as a Wavefront OBJ file.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_obj(surface: &Surface, path: &std::path::Path) -> Result<()> {
    let text = to_obj(surface);
    std::fs::write(path, text)
        .map_err(|e| Vc4dError::Serialization(format!("failed to write OBJ: {e}")))
}

/// Parse a Wavefront OBJ mesh into a Surface.
///
/// Reconstructs the quad grid by snapping triangle vertices back to a regular
/// grid. For OBJ files exported from vc4d, this is an exact round-trip.
/// For arbitrary meshes the result is approximate.
pub fn from_obj(obj_text: &str, id: String, name: String) -> Result<Surface> {
    // Parse vertices and faces.
    let mut vertices: Vec<(f32, f32, f32)> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new(); // 0-based vertex indices

    for line in obj_text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if nums.len() >= 3 {
                vertices.push((nums[0], nums[1], nums[2]));
            }
        } else if let Some(rest) = line.strip_prefix("f ") {
            // OBJ face entries can be "i", "i/t", "i/t/n", "i//n" — take first int.
            let indices: Vec<usize> = rest
                .split_whitespace()
                .filter_map(|token| {
                    let s = token.split('/').next().unwrap_or("");
                    s.parse::<i64>().ok().map(|i| {
                        if i > 0 { (i - 1) as usize } else { (vertices.len() as i64 + i) as usize }
                    })
                })
                .collect();
            // Only handle triangles (3 indices).
            if indices.len() == 3 {
                faces.push([indices[0], indices[1], indices[2]]);
            }
        }
    }

    if vertices.is_empty() {
        return Ok(Surface::new(0, 0, id, name));
    }

    // Compute bounding box.
    let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(x, y, _z) in &vertices {
        if x < xmin { xmin = x; }
        if x > xmax { xmax = x; }
        if y < ymin { ymin = y; }
        if y > ymax { ymax = y; }
    }

    // Estimate grid spacing: collect all pairwise distances among a sample of
    // nearby pairs using face connectivity, then take the median.
    let mut dists: Vec<f32> = Vec::new();
    for &[a, b, c] in &faces {
        for &(p, q) in &[(a, b), (b, c), (a, c)] {
            if p < vertices.len() && q < vertices.len() {
                let dx = vertices[p].0 - vertices[q].0;
                let dy = vertices[p].1 - vertices[q].1;
                dists.push((dx * dx + dy * dy).sqrt());
            }
        }
    }

    // Use minimum non-zero distance as grid spacing.
    dists.retain(|&d| d > 1e-6);
    if dists.is_empty() {
        // All vertices at the same XY position — can't reconstruct a grid.
        let mut s = Surface::new(1, 1, id, name);
        if let Some(&(x, y, z)) = vertices.first() {
            s.grid[[0, 0]] = Some(Vec3::new(x, y, z));
        }
        return Ok(s);
    }
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let spacing = dists[dists.len() / 4]; // Use 25th percentile for robustness.

    if spacing < 1e-6 {
        return Err(Vc4dError::Serialization("OBJ grid spacing too small to reconstruct".into()));
    }

    // Compute grid dimensions.
    let cols = ((xmax - xmin) / spacing).round() as usize + 1;
    let rows = ((ymax - ymin) / spacing).round() as usize + 1;

    if rows == 0 || cols == 0 || rows > 65536 || cols > 65536 {
        return Err(Vc4dError::Serialization(format!(
            "OBJ import: unreasonable grid size {rows}x{cols}"
        )));
    }

    let mut surface = Surface::new(rows, cols, id, name);

    // Snap each vertex to the nearest grid position.
    for &(x, y, z) in &vertices {
        let c = ((x - xmin) / spacing).round() as usize;
        let r = ((y - ymin) / spacing).round() as usize;
        if r < rows && c < cols {
            surface.grid[[r, c]] = Some(Vec3::new(x, y, z));
        }
    }

    Ok(surface)
}

/// Load a surface from a Wavefront OBJ file.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_obj(path: &std::path::Path) -> Result<Surface> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Vc4dError::Serialization(format!("failed to read OBJ: {e}")))?;
    let id = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    from_obj(&text, id.clone(), id)
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::{Surface, Vec3};
    use proptest::prelude::*;

    // ── helpers ───────────────────────────────────────────────────────────────

    fn assert_grids_eq(a: &Surface, b: &Surface) {
        assert_eq!(a.rows(), b.rows());
        assert_eq!(a.cols(), b.cols());
        for r in 0..a.rows() {
            for c in 0..a.cols() {
                match (&a.grid[[r, c]], &b.grid[[r, c]]) {
                    (Some(p), Some(q)) => {
                        assert_eq!(p.x.to_bits(), q.x.to_bits(), "x mismatch at ({r},{c})");
                        assert_eq!(p.y.to_bits(), q.y.to_bits(), "y mismatch at ({r},{c})");
                        assert_eq!(p.z.to_bits(), q.z.to_bits(), "z mismatch at ({r},{c})");
                    }
                    (None, None) => {}
                    _ => panic!("None/Some mismatch at ({r},{c})"),
                }
            }
        }
    }

    // ── binary format unit tests ──────────────────────────────────────────────

    #[test]
    fn binary_round_trip_mixed() {
        let mut s = Surface::new(3, 4, "test-id".into(), "Test Surface".into());
        s.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
        s.grid[[1, 2]] = Some(Vec3::new(10.0, 20.0, 30.0));
        s.grid[[2, 3]] = Some(Vec3::new(100.0, 200.0, 300.0));

        let bytes = to_binary(&s);
        // header (8) + 12 vertices * 13 bytes each
        assert_eq!(bytes.len(), 8 + 12 * 13);

        let loaded = from_binary(&bytes, "test-id".into(), "Test Surface".into()).unwrap();
        assert_grids_eq(&s, &loaded);
    }

    #[test]
    fn binary_all_none() {
        let s = Surface::new(2, 2, "id".into(), "name".into());
        let bytes = to_binary(&s);
        let loaded = from_binary(&bytes, "id".into(), "name".into()).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!(loaded.grid[[r, c]].is_none(), "expected None at ({r},{c})");
            }
        }
    }

    #[test]
    fn binary_1x1_valid() {
        let mut s = Surface::new(1, 1, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(7.0, 8.0, 9.0));
        let bytes = to_binary(&s);
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        assert_grids_eq(&s, &loaded);
    }

    #[test]
    fn binary_1x1_none() {
        let s = Surface::new(1, 1, "id".into(), "n".into());
        let bytes = to_binary(&s);
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        assert!(loaded.grid[[0, 0]].is_none());
    }

    #[test]
    fn binary_nan_coordinates_preserved() {
        let mut s = Surface::new(1, 1, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(f32::NAN, 0.0, 0.0));
        let bytes = to_binary(&s);
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        // NaN round-trips bit-exactly
        let v = loaded.grid[[0, 0]].unwrap();
        assert!(v.x.is_nan());
    }

    #[test]
    fn binary_infinity_preserved() {
        let mut s = Surface::new(1, 2, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(f32::INFINITY, f32::NEG_INFINITY, 0.0));
        s.grid[[0, 1]] = Some(Vec3::new(f32::MAX, f32::MIN, f32::MIN_POSITIVE));
        let bytes = to_binary(&s);
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        assert_grids_eq(&s, &loaded);
    }

    #[test]
    fn binary_negative_coords() {
        let mut s = Surface::new(1, 1, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(-1.0, -2.5, -100.0));
        let bytes = to_binary(&s);
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        assert_grids_eq(&s, &loaded);
    }

    #[test]
    fn binary_zero_surface() {
        // 0 rows × 0 cols is a valid degenerate surface
        let s = Surface::new(0, 0, "id".into(), "n".into());
        let bytes = to_binary(&s);
        assert_eq!(bytes.len(), 8);
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        assert_eq!(loaded.rows(), 0);
        assert_eq!(loaded.cols(), 0);
    }

    #[test]
    fn binary_header_too_short() {
        assert!(from_binary(&[], "id".into(), "n".into()).is_err());
        assert!(from_binary(&[0u8; 4], "id".into(), "n".into()).is_err());
        assert!(from_binary(&[0u8; 7], "id".into(), "n".into()).is_err());
    }

    #[test]
    fn binary_body_truncated() {
        // header says 1×1 but body is missing
        let mut data = vec![0u8; 8];
        data[0] = 1; // rows = 1
        data[4] = 1; // cols = 1
        // body should be 13 bytes but we provide 0
        assert!(from_binary(&data, "id".into(), "n".into()).is_err());
    }

    #[test]
    fn binary_valid_byte_nonzero_means_some() {
        // Any non-zero valid byte should produce Some
        let mut s = Surface::new(1, 1, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
        let mut bytes = to_binary(&s);
        // Set valid byte to 255 instead of 1 — should still round-trip (we only set, not read back)
        // Actually test that our encoder writes 1 and decoder reads nonzero-as-Some
        bytes[8] = 255;
        let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();
        assert!(loaded.grid[[0, 0]].is_some());
    }

    // ── mask unit tests ───────────────────────────────────────────────────────

    #[test]
    fn mask_round_trip_basic() {
        let mut mask = Array2::<bool>::from_elem((3, 4), false);
        mask[[0, 0]] = true;
        mask[[2, 3]] = true;

        let bytes = mask_to_bytes(&mask);
        assert_eq!(bytes.len(), 12);
        assert_eq!(bytes[0], 1);
        assert_eq!(bytes[11], 1);
        assert_eq!(bytes[1], 0);

        let loaded = mask_from_bytes(&bytes, 3, 4).unwrap();
        assert_eq!(loaded[[0, 0]], true);
        assert_eq!(loaded[[2, 3]], true);
        assert_eq!(loaded[[1, 1]], false);
    }

    #[test]
    fn mask_all_true() {
        let mask = Array2::<bool>::from_elem((2, 3), true);
        let bytes = mask_to_bytes(&mask);
        assert!(bytes.iter().all(|&b| b == 1));
        let loaded = mask_from_bytes(&bytes, 2, 3).unwrap();
        assert!(loaded.iter().all(|&b| b));
    }

    #[test]
    fn mask_all_false() {
        let mask = Array2::<bool>::from_elem((2, 3), false);
        let bytes = mask_to_bytes(&mask);
        assert!(bytes.iter().all(|&b| b == 0));
        let loaded = mask_from_bytes(&bytes, 2, 3).unwrap();
        assert!(loaded.iter().all(|&b| !b));
    }

    #[test]
    fn mask_nonzero_byte_becomes_true() {
        // Any non-zero byte in input should decode as true
        let data = vec![0u8, 2u8, 127u8, 255u8];
        let loaded = mask_from_bytes(&data, 2, 2).unwrap();
        assert_eq!(loaded[[0, 0]], false);
        assert_eq!(loaded[[0, 1]], true);
        assert_eq!(loaded[[1, 0]], true);
        assert_eq!(loaded[[1, 1]], true);
    }

    #[test]
    fn mask_1x1_true() {
        let mask = Array2::<bool>::from_elem((1, 1), true);
        let bytes = mask_to_bytes(&mask);
        let loaded = mask_from_bytes(&bytes, 1, 1).unwrap();
        assert!(loaded[[0, 0]]);
    }

    #[test]
    fn mask_empty() {
        let mask = Array2::<bool>::from_elem((0, 0), false);
        let bytes = mask_to_bytes(&mask);
        assert_eq!(bytes.len(), 0);
        let loaded = mask_from_bytes(&bytes, 0, 0).unwrap();
        assert_eq!(loaded.len(), 0);
    }

    #[test]
    fn mask_from_bytes_too_short() {
        assert!(mask_from_bytes(&[0u8; 5], 3, 4).is_err());
        assert!(mask_from_bytes(&[], 1, 1).is_err());
    }

    #[test]
    fn mask_from_bytes_extra_data_ignored() {
        // Extra bytes beyond rows*cols should be silently ignored
        let data = vec![1u8, 0u8, 99u8, 99u8];
        let loaded = mask_from_bytes(&data, 1, 2).unwrap();
        assert_eq!(loaded[[0, 0]], true);
        assert_eq!(loaded[[0, 1]], false);
    }

    // ── proptest: binary format ───────────────────────────────────────────────

    /// Arbitrary f32 including edge cases (but not NaN, since NaN != NaN breaks equality checks).
    fn finite_f32() -> impl Strategy<Value = f32> {
        prop_oneof![
            Just(0.0f32),
            Just(-0.0f32),
            Just(f32::MAX),
            Just(f32::MIN),
            Just(f32::MIN_POSITIVE),
            Just(-1.0f32),
            Just(1.0f32),
            (-1e10f32..=1e10f32),
        ]
    }

    proptest! {
        #[test]
        fn prop_binary_round_trip(
            rows in 0usize..=16,
            cols in 0usize..=16,
            // flat list of optional (x,y,z) for each cell; None means hole
            coords in prop::collection::vec(
                prop_oneof![
                    Just(None),
                    (finite_f32(), finite_f32(), finite_f32()).prop_map(|(x, y, z)| Some((x, y, z))),
                ],
                0..=256,
            ),
        ) {
            let n = rows * cols;
            let mut s = Surface::new(rows, cols, "id".into(), "n".into());
            for (i, opt) in coords.iter().take(n).enumerate() {
                let r = i / cols.max(1);
                let c = i % cols.max(1);
                if r < rows && c < cols {
                    if let Some((x, y, z)) = opt {
                        s.grid[[r, c]] = Some(Vec3::new(*x, *y, *z));
                    }
                }
            }

            let bytes = to_binary(&s);
            let loaded = from_binary(&bytes, "id".into(), "n".into()).unwrap();

            prop_assert_eq!(loaded.rows(), s.rows());
            prop_assert_eq!(loaded.cols(), s.cols());
            for r in 0..s.rows() {
                for c in 0..s.cols() {
                    match (&s.grid[[r, c]], &loaded.grid[[r, c]]) {
                        (Some(a), Some(b)) => {
                            prop_assert_eq!(a.x.to_bits(), b.x.to_bits());
                            prop_assert_eq!(a.y.to_bits(), b.y.to_bits());
                            prop_assert_eq!(a.z.to_bits(), b.z.to_bits());
                        }
                        (None, None) => {}
                        _ => prop_assert!(false, "None/Some mismatch at ({r},{c})"),
                    }
                }
            }
        }

        #[test]
        fn prop_mask_round_trip(
            rows in 0usize..=32,
            cols in 0usize..=32,
            values in prop::collection::vec(prop::bool::ANY, 0..=1024),
        ) {
            let n = rows * cols;
            let mask = if n == 0 || values.is_empty() {
                Array2::<bool>::from_elem((rows, cols), false)
            } else {
                let flat: Vec<bool> = values.iter().copied().cycle().take(n).collect();
                Array2::from_shape_vec((rows, cols), flat).unwrap()
            };

            let bytes = mask_to_bytes(&mask);
            prop_assert_eq!(bytes.len(), n);

            let loaded = mask_from_bytes(&bytes, rows, cols).unwrap();
            for r in 0..rows {
                for c in 0..cols {
                    prop_assert_eq!(loaded[[r, c]], mask[[r, c]]);
                }
            }
        }

        #[test]
        fn prop_binary_size(rows in 0usize..=64, cols in 0usize..=64) {
            let s = Surface::new(rows, cols, "id".into(), "n".into());
            let bytes = to_binary(&s);
            prop_assert_eq!(bytes.len(), 8 + rows * cols * 13);
        }

        #[test]
        fn prop_mask_size(rows in 0usize..=64, cols in 0usize..=64) {
            let mask = Array2::<bool>::from_elem((rows, cols), false);
            let bytes = mask_to_bytes(&mask);
            prop_assert_eq!(bytes.len(), rows * cols);
        }
    }

    // ── vcgrid format tests ───────────────────────────────────────────────────

    fn make_vcgrid_surface() -> Surface {
        let mut s = Surface::new(3, 4, "id".into(), "name".into());
        s.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
        s.grid[[1, 2]] = Some(Vec3::new(-10.5, 0.0, 100.25));
        s.grid[[2, 3]] = Some(Vec3::new(f32::MAX, f32::MIN_POSITIVE, -1.0));
        s
    }

    #[test]
    fn vcgrid_round_trip() {
        let s = make_vcgrid_surface();
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();

        // Header: 32 bytes, data: 3*4*12 = 144 bytes
        assert_eq!(buf.len(), 32 + 3 * 4 * 12);

        let loaded = read_vcgrid(&mut buf.as_slice(), "id".into(), "name".into()).unwrap();
        assert_eq!(loaded.rows(), s.rows());
        assert_eq!(loaded.cols(), s.cols());

        for r in 0..s.rows() {
            for c in 0..s.cols() {
                match (&s.grid[[r, c]], &loaded.grid[[r, c]]) {
                    (Some(a), Some(b)) => {
                        assert!((a.x - b.x).abs() < 1e-5, "x mismatch at ({r},{c}): {} vs {}", a.x, b.x);
                        assert!((a.y - b.y).abs() < 1e-5, "y mismatch at ({r},{c})");
                        assert!((a.z - b.z).abs() < 1e-5, "z mismatch at ({r},{c})");
                    }
                    (None, None) => {}
                    _ => panic!("None/Some mismatch at ({r},{c})"),
                }
            }
        }
    }

    #[test]
    fn vcgrid_none_round_trips_as_none() {
        let s = Surface::new(2, 2, "id".into(), "n".into());
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();
        let loaded = read_vcgrid(&mut buf.as_slice(), "id".into(), "n".into()).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!(loaded.grid[[r, c]].is_none(), "expected None at ({r},{c})");
            }
        }
    }

    #[test]
    fn vcgrid_header_correct() {
        let s = Surface::new(5, 7, "id".into(), "n".into());
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();
        assert_eq!(&buf[0..4], b"VCGD");
        assert_eq!(buf[4], 0x01); // version
        assert_eq!(buf[5], 0x01); // dtype f32
        let rows = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let cols = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        assert_eq!(rows, 5);
        assert_eq!(cols, 7);
    }

    #[test]
    fn vcgrid_bad_magic_returns_error() {
        let mut bad = vec![0u8; 64];
        bad[0..4].copy_from_slice(b"NOPE");
        let err = read_vcgrid(&mut bad.as_slice(), "id".into(), "n".into()).err().unwrap();
        assert!(matches!(err, SurfaceIoError::BadMagic));
    }

    #[test]
    fn vcgrid_bad_version_returns_error() {
        let s = Surface::new(1, 1, "id".into(), "n".into());
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();
        buf[4] = 0xFF; // corrupt version
        let err = read_vcgrid(&mut buf.as_slice(), "id".into(), "n".into()).err().unwrap();
        assert!(matches!(err, SurfaceIoError::BadVersion(0xFF)));
    }

    #[test]
    fn vcgrid_bad_dtype_returns_error() {
        let s = Surface::new(1, 1, "id".into(), "n".into());
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();
        buf[5] = 0x02; // unsupported dtype
        let err = read_vcgrid(&mut buf.as_slice(), "id".into(), "n".into()).err().unwrap();
        assert!(matches!(err, SurfaceIoError::BadDtype(0x02)));
    }

    #[test]
    fn vcgrid_empty_surface_write_error() {
        let s = Surface::new(0, 4, "id".into(), "n".into());
        let mut buf = Vec::new();
        let err = write_vcgrid(&s, &mut buf).unwrap_err();
        assert!(matches!(err, SurfaceIoError::EmptySurface));
    }

    #[test]
    fn vcgrid_empty_surface_zero_cols_write_error() {
        let s = Surface::new(4, 0, "id".into(), "n".into());
        let mut buf = Vec::new();
        let err = write_vcgrid(&s, &mut buf).unwrap_err();
        assert!(matches!(err, SurfaceIoError::EmptySurface));
    }

    #[test]
    fn vcgrid_read_zero_rows_returns_error() {
        // Craft a header with rows=0
        let s = Surface::new(2, 2, "id".into(), "n".into());
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();
        // Overwrite rows with 0
        buf[8..12].copy_from_slice(&0u32.to_le_bytes());
        let err = read_vcgrid(&mut buf.as_slice(), "id".into(), "n".into()).err().unwrap();
        assert!(matches!(err, SurfaceIoError::EmptySurface));
    }

    #[test]
    fn vcgrid_1x1_valid() {
        let mut s = Surface::new(1, 1, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(7.0, 8.5, -3.25));
        let mut buf = Vec::new();
        write_vcgrid(&s, &mut buf).unwrap();
        let loaded = read_vcgrid(&mut buf.as_slice(), "id".into(), "n".into()).unwrap();
        let v = loaded.grid[[0, 0]].unwrap();
        assert!((v.x - 7.0).abs() < 1e-6);
        assert!((v.y - 8.5).abs() < 1e-6);
        assert!((v.z - (-3.25)).abs() < 1e-6);
    }

    proptest! {
        #[test]
        fn prop_vcgrid_round_trip(
            rows in 1usize..=16,
            cols in 1usize..=16,
            coords in prop::collection::vec(
                prop_oneof![
                    Just(None),
                    (finite_f32(), finite_f32(), finite_f32()).prop_map(|(x, y, z)| Some((x, y, z))),
                ],
                0..=256,
            ),
        ) {
            let n = rows * cols;
            let mut s = Surface::new(rows, cols, "id".into(), "n".into());
            for (i, opt) in coords.iter().take(n).enumerate() {
                let r = i / cols;
                let c = i % cols;
                if r < rows && c < cols {
                    if let Some((x, y, z)) = opt {
                        s.grid[[r, c]] = Some(Vec3::new(*x, *y, *z));
                    }
                }
            }

            let mut buf = Vec::new();
            write_vcgrid(&s, &mut buf).unwrap();
            let loaded = read_vcgrid(&mut buf.as_slice(), "id".into(), "n".into()).unwrap();

            prop_assert_eq!(loaded.rows(), rows);
            prop_assert_eq!(loaded.cols(), cols);

            for r in 0..rows {
                for c in 0..cols {
                    match (&s.grid[[r, c]], &loaded.grid[[r, c]]) {
                        (Some(a), Some(b)) => {
                            prop_assert!((a.x - b.x).abs() < 1e-5,
                                "x mismatch at ({r},{c}): {} vs {}", a.x, b.x);
                            prop_assert!((a.y - b.y).abs() < 1e-5,
                                "y mismatch at ({r},{c})");
                            prop_assert!((a.z - b.z).abs() < 1e-5,
                                "z mismatch at ({r},{c})");
                        }
                        (None, None) => {}
                        _ => prop_assert!(false, "None/Some mismatch at ({r},{c})"),
                    }
                }
            }
        }
    }

    // ── tifxyz tests (native only) ────────────────────────────────────────────

    #[cfg(not(target_arch = "wasm32"))]
    mod tifxyz_tests {
        use super::super::tifxyz;
        use crate::surface::{Surface, Vec3};
        use ndarray::Array2;
        use tempfile::TempDir;

        fn make_surface() -> Surface {
            let mut s = Surface::new(4, 5, "surf-id".into(), "My Surface".into());
            s.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
            s.grid[[1, 2]] = Some(Vec3::new(10.5, 20.5, 30.5));
            s.grid[[3, 4]] = Some(Vec3::new(-5.0, 0.0, 100.0));
            s
        }

        #[test]
        fn tifxyz_round_trip() {
            let dir = TempDir::new().unwrap();
            let original = make_surface();

            tifxyz::save(&original, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();

            assert_eq!(loaded.id, original.id);
            assert_eq!(loaded.name, original.name);
            assert_eq!(loaded.rows(), original.rows());
            assert_eq!(loaded.cols(), original.cols());

            for r in 0..original.rows() {
                for c in 0..original.cols() {
                    match (&original.grid[[r, c]], &loaded.grid[[r, c]]) {
                        (Some(a), Some(b)) => {
                            // f32 tiff is lossless for finite values
                            assert_eq!(a.x.to_bits(), b.x.to_bits(), "x at ({r},{c})");
                            assert_eq!(a.y.to_bits(), b.y.to_bits(), "y at ({r},{c})");
                            assert_eq!(a.z.to_bits(), b.z.to_bits(), "z at ({r},{c})");
                        }
                        (None, None) => {}
                        _ => panic!("None/Some mismatch at ({r},{c})"),
                    }
                }
            }
        }

        #[test]
        fn tifxyz_all_none() {
            let dir = TempDir::new().unwrap();
            let s = Surface::new(2, 3, "id".into(), "name".into());
            tifxyz::save(&s, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();
            for r in 0..2 {
                for c in 0..3 {
                    assert!(loaded.grid[[r, c]].is_none(), "expected None at ({r},{c})");
                }
            }
        }

        #[test]
        fn tifxyz_1x1_valid() {
            let dir = TempDir::new().unwrap();
            let mut s = Surface::new(1, 1, "id".into(), "n".into());
            s.grid[[0, 0]] = Some(Vec3::new(42.0, -7.5, 0.0));
            tifxyz::save(&s, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();
            let v = loaded.grid[[0, 0]].unwrap();
            assert_eq!(v.x.to_bits(), 42.0f32.to_bits());
            assert_eq!(v.y.to_bits(), (-7.5f32).to_bits());
            assert_eq!(v.z.to_bits(), 0.0f32.to_bits());
        }

        #[test]
        fn tifxyz_1x1_none() {
            let dir = TempDir::new().unwrap();
            let s = Surface::new(1, 1, "id".into(), "n".into());
            tifxyz::save(&s, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();
            assert!(loaded.grid[[0, 0]].is_none());
        }

        #[test]
        fn tifxyz_special_chars_in_meta() {
            let dir = TempDir::new().unwrap();
            let s = Surface::new(
                2,
                2,
                r#"id-with-"quotes""#.into(),
                r#"name\with\backslash"#.into(),
            );
            tifxyz::save(&s, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();
            assert_eq!(loaded.id, s.id);
            assert_eq!(loaded.name, s.name);
        }

        #[test]
        fn tifxyz_meta_empty_strings() {
            let dir = TempDir::new().unwrap();
            let s = Surface::new(1, 1, "".into(), "".into());
            tifxyz::save(&s, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();
            assert_eq!(loaded.id, "");
            assert_eq!(loaded.name, "");
        }

        #[test]
        fn tifxyz_negative_and_zero_coords() {
            let dir = TempDir::new().unwrap();
            let mut s = Surface::new(2, 2, "id".into(), "n".into());
            s.grid[[0, 0]] = Some(Vec3::new(-100.0, 0.0, 0.001));
            s.grid[[1, 1]] = Some(Vec3::new(0.0, -0.0, f32::MAX));
            tifxyz::save(&s, dir.path()).unwrap();
            let loaded = tifxyz::load(dir.path()).unwrap();
            let v00 = loaded.grid[[0, 0]].unwrap();
            let v11 = loaded.grid[[1, 1]].unwrap();
            assert_eq!(v00.x.to_bits(), (-100.0f32).to_bits());
            assert_eq!(v11.z.to_bits(), f32::MAX.to_bits());
        }

        #[test]
        fn tifxyz_load_missing_file_errors() {
            let dir = TempDir::new().unwrap();
            assert!(tifxyz::load(dir.path()).is_err());
        }

        #[test]
        fn tifxyz_files_exist_after_save() {
            let dir = TempDir::new().unwrap();
            let s = Surface::new(2, 2, "id".into(), "n".into());
            tifxyz::save(&s, dir.path()).unwrap();
            assert!(dir.path().join("x.tif").exists());
            assert!(dir.path().join("y.tif").exists());
            assert!(dir.path().join("z.tif").exists());
            assert!(dir.path().join("meta.json").exists());
        }

        #[test]
        fn mask_file_round_trip() {
            let dir = TempDir::new().unwrap();
            let mut mask = Array2::<bool>::from_elem((3, 5), false);
            mask[[0, 0]] = true;
            mask[[2, 4]] = true;

            let path = dir.path().join("mask.bin");
            tifxyz::save_mask(&mask, &path).unwrap();
            let loaded = tifxyz::load_mask(&path, 3, 5).unwrap();

            assert_eq!(loaded[[0, 0]], true);
            assert_eq!(loaded[[2, 4]], true);
            assert_eq!(loaded[[1, 2]], false);
        }

        #[test]
        fn mask_file_all_true() {
            let dir = TempDir::new().unwrap();
            let mask = Array2::<bool>::from_elem((4, 4), true);
            let path = dir.path().join("mask.bin");
            tifxyz::save_mask(&mask, &path).unwrap();
            let loaded = tifxyz::load_mask(&path, 4, 4).unwrap();
            assert!(loaded.iter().all(|&b| b));
        }

        #[test]
        fn mask_file_load_missing_errors() {
            let dir = TempDir::new().unwrap();
            assert!(tifxyz::load_mask(&dir.path().join("nope.bin"), 2, 2).is_err());
        }
    }

    // ── OBJ format tests ──────────────────────────────────────────────────────

    fn make_flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "id".into(), "name".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    #[test]
    fn obj_export_3x3_vertex_face_counts() {
        let s = make_flat_surface(3, 3);
        let obj = to_obj(&s);
        let vcount = obj.lines().filter(|l| l.starts_with("v ")).count();
        let fcount = obj.lines().filter(|l| l.starts_with("f ")).count();
        // 3×3 = 9 vertices, 2×2 quads × 2 triangles = 8 faces
        assert_eq!(vcount, 9, "expected 9 vertices, got {vcount}");
        assert_eq!(fcount, 8, "expected 8 faces, got {fcount}");
    }

    #[test]
    fn obj_export_empty_surface() {
        let s = Surface::new(0, 0, "id".into(), "n".into());
        let obj = to_obj(&s);
        assert!(obj.contains("empty"), "expected '# empty' marker");
        assert!(!obj.contains("\nv "), "expected no vertex lines");
    }

    #[test]
    fn obj_export_1x1_no_faces() {
        let mut s = Surface::new(1, 1, "id".into(), "n".into());
        s.grid[[0, 0]] = Some(Vec3::new(1.0, 2.0, 3.0));
        let obj = to_obj(&s);
        let vcount = obj.lines().filter(|l| l.starts_with("v ")).count();
        let fcount = obj.lines().filter(|l| l.starts_with("f ")).count();
        assert_eq!(vcount, 1);
        assert_eq!(fcount, 0, "1x1 grid has no quads");
    }

    #[test]
    fn obj_export_holes_skip_incomplete_quads() {
        // 2×2 with a hole at (0,0) — the only quad should be skipped
        let mut s = Surface::new(2, 2, "id".into(), "n".into());
        s.grid[[0, 1]] = Some(Vec3::new(1.0, 0.0, 0.0));
        s.grid[[1, 0]] = Some(Vec3::new(0.0, 1.0, 0.0));
        s.grid[[1, 1]] = Some(Vec3::new(1.0, 1.0, 0.0));
        // (0,0) is None → quad incomplete
        let obj = to_obj(&s);
        let fcount = obj.lines().filter(|l| l.starts_with("f ")).count();
        assert_eq!(fcount, 0, "incomplete quad should be skipped");
    }

    #[test]
    fn obj_export_face_indices_1based() {
        let s = make_flat_surface(2, 2);
        let obj = to_obj(&s);
        // All face vertex indices must be >= 1
        for line in obj.lines().filter(|l| l.starts_with("f ")) {
            for token in line[2..].split_whitespace() {
                let idx: usize = token.parse().unwrap();
                assert!(idx >= 1, "OBJ face index must be 1-based, got {idx}");
            }
        }
    }

    #[test]
    fn obj_round_trip_flat_surface() {
        let s = make_flat_surface(4, 5);
        let obj = to_obj(&s);
        let loaded = from_obj(&obj, "id".into(), "name".into()).unwrap();

        // The grid dimensions should match
        assert_eq!(loaded.rows(), s.rows(), "rows mismatch after round-trip");
        assert_eq!(loaded.cols(), s.cols(), "cols mismatch after round-trip");

        // All vertices should be present and close to original
        for r in 0..s.rows() {
            for c in 0..s.cols() {
                let orig = s.grid[[r, c]].unwrap();
                let loaded_v = loaded.grid[[r, c]];
                assert!(loaded_v.is_some(), "missing vertex at ({r},{c}) after round-trip");
                let lv = loaded_v.unwrap();
                assert!((lv.x - orig.x).abs() < 0.01, "x mismatch at ({r},{c}): {} vs {}", lv.x, orig.x);
                assert!((lv.y - orig.y).abs() < 0.01, "y mismatch at ({r},{c}): {} vs {}", lv.y, orig.y);
            }
        }
    }

    #[test]
    fn obj_import_hand_crafted() {
        let obj = "# hand-crafted\nv 0 0 1\nv 1 0 2\nv 0 1 3\nv 1 1 4\nf 1 2 4\nf 1 4 3\n";
        let s = from_obj(obj, "t".into(), "t".into()).unwrap();
        // Should produce a 2×2 grid
        assert_eq!(s.rows(), 2);
        assert_eq!(s.cols(), 2);
        // All four positions should be filled
        for r in 0..2 {
            for c in 0..2 {
                assert!(s.grid[[r, c]].is_some(), "missing vertex at ({r},{c})");
            }
        }
    }

    #[test]
    fn obj_import_empty_string() {
        let s = from_obj("", "id".into(), "n".into()).unwrap();
        assert_eq!(s.rows(), 0);
        assert_eq!(s.cols(), 0);
    }

    #[test]
    fn obj_import_only_comments() {
        let s = from_obj("# no vertices here\n# just comments\n", "id".into(), "n".into()).unwrap();
        assert_eq!(s.rows(), 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn obj_save_load_file_round_trip() {
        use tempfile::TempDir;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.obj");

        let s = make_flat_surface(3, 4);
        save_obj(&s, &path).unwrap();
        let loaded = load_obj(&path).unwrap();

        assert_eq!(loaded.rows(), 3);
        assert_eq!(loaded.cols(), 4);
        for r in 0..3 {
            for c in 0..4 {
                assert!(loaded.grid[[r, c]].is_some(), "missing vertex at ({r},{c})");
            }
        }
    }
}
