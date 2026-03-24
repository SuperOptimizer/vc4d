use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use vc4d_core::chunk::{ChunkKey, ChunkStore, ZarrsChunkStore};
use vc4d_core::compositing::{CompositeMethod, CompositeParams};
use vc4d_core::filters;
use vc4d_core::flattening;
use vc4d_core::growth::{self, GrowthConfig};
use vc4d_core::normals;
use vc4d_core::surface_io;
use vc4d_core::surface_render::{RenderParams, SampleMethod};
use vc4d_core::umbilicus::Umbilicus;
use vc4d_core::volume::{self, VolumeInfo};

#[derive(Parser)]
#[command(name = "vc4d", about = "Volume cartography tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show volume info (shape, dtype, levels, chunk size)
    Info { path: PathBuf },

    /// Export a single slice as TIFF or PNG
    Slice {
        path: PathBuf,
        #[arg(long)]
        z: u64,
        #[arg(long, default_value = "0")]
        level: u8,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Read and print a chunk's metadata (for debugging)
    Chunk {
        path: PathBuf,
        #[arg(long)]
        level: u8,
        #[arg(long)]
        z: u32,
        #[arg(long)]
        y: u32,
        #[arg(long)]
        x: u32,
    },

    /// List segments in a volume
    Segments { path: PathBuf },

    /// Benchmark: read N random chunks and report throughput
    Bench {
        path: PathBuf,
        #[arg(long, default_value = "100")]
        chunks: usize,
    },

    /// Compute structure tensor for a volume region
    StructureTensor {
        path: PathBuf,
        #[arg(long, default_value = "1.0")]
        noise_sigma: f32,
        #[arg(long, default_value = "3.0")]
        feature_sigma: f32,
        #[arg(long)]
        z_start: u64,
        #[arg(long)]
        z_end: u64,
        /// Output path for binary eigenvalue data
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Apply Frangi sheetness filter to detect papyrus layers
    Sheetness {
        path: PathBuf,
        #[arg(long)]
        z_start: u64,
        #[arg(long)]
        z_end: u64,
        /// Output path for f32 sheetness TIFF
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Start embedded server mode (placeholder)
    Serve {
        #[arg(long, default_value = ".")]
        data: PathBuf,
        #[arg(long, default_value_t = 3333)]
        port: u16,
    },

    /// Import a tifxyz segment into vc4d binary format
    ImportSegment {
        /// Path to tifxyz directory (containing x.tif, y.tif, z.tif, meta.json)
        #[arg(long)]
        input: PathBuf,
        /// Output path for the binary grid file
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Convert a surface between formats
    Convert {
        /// Input file/directory
        input: PathBuf,
        /// Output file/directory
        #[arg(short, long)]
        output: PathBuf,
        /// Input format: tifxyz, binary
        #[arg(long, default_value = "tifxyz")]
        from: String,
        /// Output format: tifxyz, binary
        #[arg(long, default_value = "binary")]
        to: String,
    },

    /// Show surface info (dimensions, valid vertex count, bounding box)
    SurfaceInfo {
        /// Path to surface (tifxyz directory or binary file)
        path: PathBuf,
    },

    /// Grow a surface by N steps
    Grow {
        /// Path to zarr volume
        #[arg(long)]
        volume: PathBuf,
        /// Path to input surface (tifxyz dir or binary)
        #[arg(long)]
        surface: PathBuf,
        /// Number of growth steps
        #[arg(long, default_value = "10")]
        steps: u32,
        /// Output surface path
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Flatten a surface to 2D UV coordinates
    Flatten {
        #[arg(long)]
        surface: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Compute winding numbers for a surface relative to an umbilicus
    Winding {
        #[arg(long)]
        surface: PathBuf,
        /// JSON file with umbilicus control points
        #[arg(long)]
        umbilicus: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Render a surface to a 2D texture by sampling the volume
    Render {
        #[arg(long)]
        volume: PathBuf,
        #[arg(long)]
        surface: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Compositing method: mean, max, min
        #[arg(long, default_value = "mean")]
        composite: String,
    },
}

/// Open a volume from a path or URL.
fn open_auto(path: &PathBuf) -> Result<vc4d_core::volume::Volume> {
    let s = path.to_string_lossy();
    if s.starts_with("http://") || s.starts_with("https://") {
        volume::open_volume_http(&s).with_context(|| format!("opening URL {s}"))
    } else {
        volume::open_volume(path).with_context(|| format!("opening {}", path.display()))
    }
}

fn cmd_info(path: &PathBuf) -> Result<()> {
    let vol = open_auto(path)?;
    let info: &VolumeInfo = &vol.info;
    println!("id:          {}", info.id);
    println!("name:        {}", info.name);
    println!("shape:       {}z x {}y x {}x", info.shape[0], info.shape[1], info.shape[2]);
    println!("dtype:       {}", info.dtype);
    println!("levels:      {}", info.num_levels);
    println!("chunk_shape: {}z x {}y x {}x", info.chunk_shape[0], info.chunk_shape[1], info.chunk_shape[2]);
    println!("voxel_size:  {} µm", info.voxel_size);
    Ok(())
}

fn cmd_chunk(path: &PathBuf, level: u8, z: u32, y: u32, x: u32) -> Result<()> {
    let store = ZarrsChunkStore::open(path).with_context(|| format!("opening {}", path.display()))?;
    let key = ChunkKey { level, z, y, x };
    let chunk = store.get(key).with_context(|| format!("chunk not found: level={level} z={z} y={y} x={x}"))?;
    println!("shape:        {}z x {}y x {}x", chunk.shape[0], chunk.shape[1], chunk.shape[2]);
    println!("element_size: {} bytes", chunk.element_size);
    println!("total_size:   {} bytes", chunk.bytes.len());
    let preview: Vec<_> = chunk.bytes.iter().take(10).collect();
    println!("first 10 bytes: {:?}", preview);
    Ok(())
}

fn cmd_slice(path: &PathBuf, z: u64, level: u8, output: &PathBuf) -> Result<()> {
    use image::{GrayImage, ImageBuffer, Luma};

    let vol = volume::open_volume(path).with_context(|| format!("opening {}", path.display()))?;
    let store = ZarrsChunkStore::open(path).with_context(|| format!("opening chunk store {}", path.display()))?;

    let shape = vol.shape_at_level(level);
    let cs = vol.info.chunk_shape;
    let width = shape[2] as u32;
    let height = shape[1] as u32;

    let chunks_per_axis = vol.chunks_per_axis(level);
    let z_chunk = (z / cs[0] as u64) as u32;

    let mut img: GrayImage = ImageBuffer::new(width, height);

    for cy in 0..chunks_per_axis[1] {
        for cx in 0..chunks_per_axis[2] {
            let key = ChunkKey { level, z: z_chunk, y: cy, x: cx };
            let chunk = match store.get(key) {
                Some(c) => c,
                None => continue,
            };

            let z_local = (z % cs[0] as u64) as u32;
            let chunk_y = cy * cs[1];
            let chunk_x = cx * cs[2];

            for ly in 0..chunk.shape[1] {
                for lx in 0..chunk.shape[2] {
                    let voxel_idx = (z_local * chunk.shape[1] * chunk.shape[2]
                        + ly * chunk.shape[2]
                        + lx) as usize;
                    let byte_offset = voxel_idx * chunk.element_size as usize;

                    let val: u8 = match chunk.element_size {
                        1 => chunk.bytes.get(byte_offset).copied().unwrap_or(0),
                        2 => {
                            if byte_offset + 1 < chunk.bytes.len() {
                                let raw = u16::from_le_bytes([
                                    chunk.bytes[byte_offset],
                                    chunk.bytes[byte_offset + 1],
                                ]);
                                (raw >> 8) as u8
                            } else {
                                0
                            }
                        }
                        _ => 0,
                    };

                    let px = chunk_x + lx;
                    let py = chunk_y + ly;
                    if px < width && py < height {
                        img.put_pixel(px, py, Luma([val]));
                    }
                }
            }
        }
    }

    img.save(output).with_context(|| format!("saving {}", output.display()))?;
    println!("saved {}x{} slice to {}", width, height, output.display());
    Ok(())
}

fn cmd_segments(path: &PathBuf) -> Result<()> {
    let entries = std::fs::read_dir(path)
        .with_context(|| format!("reading directory {}", path.display()))?;
    let mut found = false;
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".vcps") || name.ends_with(".obj") || name.ends_with(".ply") {
            println!("{}", entry.path().display());
            found = true;
        }
    }
    if !found {
        println!("no segments found in {}", path.display());
    }
    Ok(())
}

fn cmd_bench(path: &PathBuf, num_chunks: usize) -> Result<()> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let vol = volume::open_volume(path).with_context(|| format!("opening {}", path.display()))?;
    let store = ZarrsChunkStore::open(path).with_context(|| format!("opening chunk store {}", path.display()))?;

    let cpa = vol.chunks_per_axis(0);
    let total_chunks = cpa[0] as u64 * cpa[1] as u64 * cpa[2] as u64;

    if total_chunks == 0 {
        anyhow::bail!("volume has no chunks");
    }

    let mut total_bytes: u64 = 0;
    let mut hits: usize = 0;

    let start = Instant::now();

    for i in 0..num_chunks {
        let mut hasher = DefaultHasher::new();
        i.hash(&mut hasher);
        let idx = hasher.finish() % total_chunks;
        let z = (idx / (cpa[1] as u64 * cpa[2] as u64)) as u32;
        let rem = idx % (cpa[1] as u64 * cpa[2] as u64);
        let y = (rem / cpa[2] as u64) as u32;
        let x = (rem % cpa[2] as u64) as u32;

        let key = ChunkKey { level: 0, z, y, x };
        if let Some(chunk) = store.get(key) {
            total_bytes += chunk.bytes.len() as u64;
            hits += 1;
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let mb = total_bytes as f64 / (1024.0 * 1024.0);
    println!("chunks requested: {num_chunks}");
    println!("chunks read:      {hits}");
    println!("total data:       {mb:.2} MB");
    println!("elapsed:          {elapsed:.3}s");
    if elapsed > 0.0 {
        println!("throughput:       {:.1} chunks/sec", hits as f64 / elapsed);
        println!("throughput:       {:.2} MB/sec", mb / elapsed);
    }
    Ok(())
}

/// Load a z-slab [z_start, z_end) from a zarr volume as a flat f32 array.
/// Normalises u8 to [0,1] and u16 to [0,1] by dividing by the type max.
fn load_slab_f32(path: &PathBuf, z_start: u64, z_end: u64) -> Result<(Vec<f32>, [u32; 3])> {
    let vol = volume::open_volume(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let store = ZarrsChunkStore::open(path)
        .with_context(|| format!("opening chunk store {}", path.display()))?;

    let depth = (z_end.saturating_sub(z_start)) as u32;
    let height = vol.info.shape[1] as u32;
    let width = vol.info.shape[2] as u32;
    let shape = [depth, height, width];
    let n = (depth as usize) * (height as usize) * (width as usize);
    if n == 0 {
        return Ok((Vec::new(), shape));
    }

    let cs = vol.info.chunk_shape;
    let cpa = vol.chunks_per_axis(0);

    let scale = match vol.info.dtype.as_str() {
        "uint8" | "int8" => 1.0f32 / 255.0,
        "uint16" | "int16" => 1.0f32 / 65535.0,
        _ => 1.0f32 / 65535.0,
    };

    let mut data = vec![0.0f32; n];

    for z_abs in z_start..z_end {
        let z_local = (z_abs - z_start) as u32;
        let z_chunk = (z_abs / cs[0] as u64) as u32;
        let z_in_chunk = (z_abs % cs[0] as u64) as u32;

        for cy in 0..cpa[1] {
            for cx in 0..cpa[2] {
                let key = ChunkKey { level: 0, z: z_chunk, y: cy, x: cx };
                let chunk = match store.get(key) {
                    Some(c) => c,
                    None => continue,
                };
                let chunk_y_off = cy * cs[1];
                let chunk_x_off = cx * cs[2];

                for ly in 0..chunk.shape[1] {
                    for lx in 0..chunk.shape[2] {
                        let py = chunk_y_off + ly;
                        let px = chunk_x_off + lx;
                        if py >= height || px >= width {
                            continue;
                        }
                        let voxel_idx = (z_in_chunk * chunk.shape[1] * chunk.shape[2]
                            + ly * chunk.shape[2]
                            + lx) as usize;
                        let byte_off = voxel_idx * chunk.element_size as usize;

                        let raw_val: f32 = match chunk.element_size {
                            1 => chunk.bytes.get(byte_off).copied().unwrap_or(0) as f32,
                            2 => {
                                if byte_off + 1 < chunk.bytes.len() {
                                    u16::from_le_bytes([
                                        chunk.bytes[byte_off],
                                        chunk.bytes[byte_off + 1],
                                    ]) as f32
                                } else {
                                    0.0
                                }
                            }
                            _ => 0.0,
                        };

                        let out_idx = z_local as usize * (height as usize * width as usize)
                            + py as usize * width as usize
                            + px as usize;
                        data[out_idx] = raw_val * scale;
                    }
                }
            }
        }
    }

    Ok((data, shape))
}

fn cmd_structure_tensor(
    path: &PathBuf,
    noise_sigma: f32,
    feature_sigma: f32,
    z_start: u64,
    z_end: u64,
    output: &PathBuf,
) -> Result<()> {
    let (data, shape) = load_slab_f32(path, z_start, z_end)?;
    println!("loaded slab {}x{}x{} ({} voxels)", shape[0], shape[1], shape[2], data.len());

    let st = filters::structure_tensor(&data, shape, noise_sigma, feature_sigma);
    println!("computed structure tensor ({} eigenvalue triples)", st.eigenvalues.len());

    // Binary format: magic(4) + shape(12) + count(4) + eigenvalues(count*12)
    let count = st.eigenvalues.len() as u32;
    let mut bytes = Vec::with_capacity(20 + count as usize * 12);
    bytes.extend_from_slice(b"ST\x01\x00");
    for &d in &shape { bytes.extend_from_slice(&d.to_le_bytes()); }
    bytes.extend_from_slice(&count.to_le_bytes());
    for &[l0, l1, l2] in &st.eigenvalues {
        bytes.extend_from_slice(&l0.to_le_bytes());
        bytes.extend_from_slice(&l1.to_le_bytes());
        bytes.extend_from_slice(&l2.to_le_bytes());
    }

    std::fs::write(output, &bytes)
        .with_context(|| format!("writing eigenvalues to {}", output.display()))?;
    println!("written {} bytes to {}", bytes.len(), output.display());
    Ok(())
}

fn cmd_sheetness(
    path: &PathBuf,
    z_start: u64,
    z_end: u64,
    output: &PathBuf,
) -> Result<()> {
    use image::{ImageBuffer, Luma};

    let (data, shape) = load_slab_f32(path, z_start, z_end)?;
    println!("loaded slab {}x{}x{} ({} voxels)", shape[0], shape[1], shape[2], data.len());

    let st = filters::structure_tensor(&data, shape, 1.0, 3.0);
    let sheetness = filters::frangi_sheetness(&st, 0.5, 0.5, 0.0);
    println!("computed sheetness ({} voxels)", sheetness.len());

    // Save each z-slice as a page in a multi-page TIFF, or just the first slice
    // as a single f32 TIFF. Use the middle z-slice for a representative output.
    let depth = shape[0] as usize;
    let height = shape[1] as usize;
    let width = shape[2] as usize;
    if depth == 0 || height == 0 || width == 0 {
        anyhow::bail!("empty slab — nothing to save");
    }

    // Write the middle z-slice as a grayscale u8 TIFF (scaled from [0,1]).
    let mid_z = depth / 2;
    let slice_off = mid_z * height * width;
    let img: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_fn(
        width as u32,
        height as u32,
        |x, y| {
            let v = sheetness
                .get(slice_off + y as usize * width + x as usize)
                .copied()
                .unwrap_or(0.0);
            Luma([(v.clamp(0.0, 1.0) * 255.0) as u8])
        },
    );
    img.save(output)
        .with_context(|| format!("saving sheetness TIFF to {}", output.display()))?;
    println!("saved {}x{} sheetness slice to {}", width, height, output.display());
    Ok(())
}

fn cmd_serve(data: &PathBuf, port: u16) -> Result<()> {
    println!("use vc4d-server directly:");
    println!("  cargo run -p vc4d-server -- --data {} --port {}", data.display(), port);
    Ok(())
}

/// Build a volume sampler closure from a ZarrsChunkStore.
///
/// The sampler takes a [z, y, x] position (in voxel coords), looks up
/// the enclosing chunk, and returns a [0, 1] normalised f32 value.
/// Returns 0.0 for out-of-bounds positions or missing chunks.
fn make_sampler(
    store: std::sync::Arc<ZarrsChunkStore>,
    vol_info: vc4d_core::volume::VolumeInfo,
) -> impl Fn([f32; 3]) -> f32 {
    let cs = vol_info.chunk_shape;
    let shape = vol_info.shape;
    let element_size = match vol_info.dtype.as_str() {
        "uint8" | "int8" => 1u8,
        _ => 2u8,
    };
    let scale = if element_size == 1 { 1.0f32 / 255.0 } else { 1.0f32 / 65535.0 };

    move |pos: [f32; 3]| {
        let z = pos[0];
        let y = pos[1];
        let x = pos[2];
        if z < 0.0 || y < 0.0 || x < 0.0
            || z >= shape[0] as f32
            || y >= shape[1] as f32
            || x >= shape[2] as f32
        {
            return 0.0;
        }
        let iz = z as u32;
        let iy = y as u32;
        let ix = x as u32;
        let cz = iz / cs[0];
        let cy = iy / cs[1];
        let cx = ix / cs[2];
        let lz = iz % cs[0];
        let ly = iy % cs[1];
        let lx = ix % cs[2];

        let key = ChunkKey { level: 0, z: cz, y: cy, x: cx };
        let chunk = match store.get(key) {
            Some(c) => c,
            None => return 0.0,
        };
        let voxel_idx = (lz * chunk.shape[1] * chunk.shape[2]
            + ly * chunk.shape[2]
            + lx) as usize;
        let byte_off = voxel_idx * chunk.element_size as usize;
        let raw: f32 = match chunk.element_size {
            1 => chunk.bytes.get(byte_off).copied().unwrap_or(0) as f32,
            2 => {
                if byte_off + 1 < chunk.bytes.len() {
                    u16::from_le_bytes([chunk.bytes[byte_off], chunk.bytes[byte_off + 1]]) as f32
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        raw * scale
    }
}

fn cmd_grow(vol_path: &PathBuf, surface_path: &PathBuf, steps: u32, output: &PathBuf) -> Result<()> {
    let surface = load_surface_auto(surface_path)?;
    let vol = volume::open_volume(vol_path)
        .with_context(|| format!("opening volume {}", vol_path.display()))?;
    let store = std::sync::Arc::new(
        ZarrsChunkStore::open(vol_path)
            .with_context(|| format!("opening chunk store {}", vol_path.display()))?,
    );
    let sampler = make_sampler(store, vol.info);

    let config = GrowthConfig { steps, ..GrowthConfig::default() };
    let grown = growth::grow(&surface, &sampler, &config);

    let valid_in = surface.grid.iter().filter(|v| v.is_some()).count();
    let valid_out = grown.grid.iter().filter(|v| v.is_some()).count();
    println!("grew {}x{} surface ({} → {} valid vertices) over {} steps",
        grown.rows(), grown.cols(), valid_in, valid_out, steps);

    let bytes = surface_io::to_binary(&grown);
    std::fs::write(output, &bytes)
        .with_context(|| format!("writing grown surface to {}", output.display()))?;
    println!("written {} bytes to {}", bytes.len(), output.display());
    Ok(())
}

fn cmd_flatten(surface_path: &PathBuf, output: &PathBuf) -> Result<()> {
    let surface = load_surface_auto(surface_path)?;
    let flat = flattening::flatten_projection(&surface)
        .with_context(|| "flattening surface")?;

    // Binary format: rows(4) cols(4) then per-vertex: valid(1) u(4) v(4)
    let mut bytes = Vec::with_capacity(8 + flat.rows * flat.cols * 9);
    bytes.extend_from_slice(&(flat.rows as u32).to_le_bytes());
    bytes.extend_from_slice(&(flat.cols as u32).to_le_bytes());
    for opt in flat.uv.iter() {
        match opt {
            Some([u, v]) => {
                bytes.push(1u8);
                bytes.extend_from_slice(&u.to_le_bytes());
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            None => bytes.extend_from_slice(&[0u8; 9]),
        }
    }

    let valid = flat.uv.iter().filter(|v| v.is_some()).count();
    println!("flattened {}x{} surface ({} valid UV coords)", flat.rows, flat.cols, valid);
    std::fs::write(output, &bytes)
        .with_context(|| format!("writing UV coords to {}", output.display()))?;
    println!("written {} bytes to {}", bytes.len(), output.display());
    Ok(())
}

fn cmd_winding(surface_path: &PathBuf, umbilicus_path: &PathBuf, output: &PathBuf) -> Result<()> {
    let surface = load_surface_auto(surface_path)?;
    let json_bytes = std::fs::read(umbilicus_path)
        .with_context(|| format!("reading umbilicus {}", umbilicus_path.display()))?;
    let umbilicus = Umbilicus::from_json(&json_bytes)
        .with_context(|| format!("parsing umbilicus JSON from {}", umbilicus_path.display()))?;

    let windings = umbilicus.surface_windings(&surface);
    let valid = windings.iter().filter(|v| v.is_some()).count();
    println!("computed winding numbers for {}x{} surface ({} valid)",
        surface.rows(), surface.cols(), valid);

    // Binary: rows(4) cols(4) then per-vertex: valid(1) winding(4 f32le)
    let mut bytes = Vec::with_capacity(8 + surface.rows() * surface.cols() * 5);
    bytes.extend_from_slice(&(surface.rows() as u32).to_le_bytes());
    bytes.extend_from_slice(&(surface.cols() as u32).to_le_bytes());
    for opt in windings.iter() {
        match opt {
            Some(w) => {
                bytes.push(1u8);
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            None => bytes.extend_from_slice(&[0u8; 5]),
        }
    }

    std::fs::write(output, &bytes)
        .with_context(|| format!("writing windings to {}", output.display()))?;
    println!("written {} bytes to {}", bytes.len(), output.display());
    Ok(())
}

fn cmd_render(
    vol_path: &PathBuf,
    surface_path: &PathBuf,
    output: &PathBuf,
    composite_name: &str,
) -> Result<()> {
    let composite_method = match composite_name {
        "mean" => CompositeMethod::Mean,
        "max" => CompositeMethod::Max,
        "min" => CompositeMethod::Min,
        other => anyhow::bail!("unknown composite method: {other}. Use: mean, max, min"),
    };

    let surface = load_surface_auto(surface_path)?;
    let vol = volume::open_volume(vol_path)
        .with_context(|| format!("opening volume {}", vol_path.display()))?;
    let store = std::sync::Arc::new(
        ZarrsChunkStore::open(vol_path)
            .with_context(|| format!("opening chunk store {}", vol_path.display()))?,
    );
    let sampler = make_sampler(store, vol.info);
    let surface_normals = normals::estimate_normals(&surface);

    let params = RenderParams {
        composite: CompositeParams {
            method: composite_method,
            layers_front: 2,
            layers_behind: 2,
            step: 1.0,
        },
        sample_method: SampleMethod::Clamp,
        output_width: surface.cols() as u32,
        output_height: surface.rows() as u32,
    };

    let texture = vc4d_core::surface_render::render_surface_texture(
        &surface, &sampler, &surface_normals, &params,
    );
    println!("rendered {}x{} texture", texture.width, texture.height);

    texture.save_png(output)
        .with_context(|| format!("saving PNG to {}", output.display()))?;
    println!("saved to {}", output.display());
    Ok(())
}

fn load_surface_auto(path: &PathBuf) -> Result<vc4d_core::surface::Surface> {
    if path.is_dir() {
        surface_io::tifxyz::load(path)
            .with_context(|| format!("loading tifxyz surface from {}", path.display()))
    } else {
        let data = std::fs::read(path)
            .with_context(|| format!("reading binary surface {}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("surface")
            .to_string();
        surface_io::from_binary(&data, name.clone(), name)
            .with_context(|| format!("parsing binary surface {}", path.display()))
    }
}

fn cmd_import_segment(input: &PathBuf, output: &PathBuf) -> Result<()> {
    let surface = surface_io::tifxyz::load(input)
        .with_context(|| format!("loading tifxyz from {}", input.display()))?;

    let valid = surface.grid.iter().filter(|v| v.is_some()).count();
    let total = surface.rows() * surface.cols();
    println!("loaded: {}x{} grid, {}/{} valid vertices", surface.rows(), surface.cols(), valid, total);

    let bytes = surface_io::to_binary(&surface);
    std::fs::write(output, &bytes)
        .with_context(|| format!("writing binary to {}", output.display()))?;
    println!("written: {} bytes to {}", bytes.len(), output.display());
    Ok(())
}

fn cmd_convert(input: &PathBuf, output: &PathBuf, from: &str, to: &str) -> Result<()> {
    let surface = match from {
        "tifxyz" => surface_io::tifxyz::load(input)
            .with_context(|| format!("loading tifxyz from {}", input.display()))?,
        "binary" => {
            let data = std::fs::read(input)
                .with_context(|| format!("reading binary surface {}", input.display()))?;
            let name = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("surface")
                .to_string();
            surface_io::from_binary(&data, name.clone(), name)
                .with_context(|| format!("parsing binary surface {}", input.display()))?
        }
        other => anyhow::bail!("unknown input format: {other}. Use: tifxyz, binary"),
    };

    match to {
        "binary" => {
            let bytes = surface_io::to_binary(&surface);
            std::fs::write(output, &bytes)
                .with_context(|| format!("writing binary to {}", output.display()))?;
            println!("written {} bytes to {}", bytes.len(), output.display());
        }
        "tifxyz" => {
            surface_io::tifxyz::save(&surface, output)
                .with_context(|| format!("saving tifxyz to {}", output.display()))?;
            println!("saved tifxyz surface to {}", output.display());
        }
        other => anyhow::bail!("unknown output format: {other}. Use: tifxyz, binary"),
    }
    Ok(())
}

fn cmd_surface_info(path: &PathBuf) -> Result<()> {
    let surface = load_surface_auto(path)?;

    let rows = surface.rows();
    let cols = surface.cols();
    let total = rows * cols;
    let valid_count = surface.grid.iter().filter(|v| v.is_some()).count();

    println!("dimensions:    {}x{} ({} vertices total)", rows, cols, total);
    println!("valid:         {} ({:.1}%)", valid_count, valid_count as f64 / total.max(1) as f64 * 100.0);

    // Bounding box over valid vertices
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    for opt in surface.grid.iter() {
        if let Some(v) = opt {
            min_x = min_x.min(v.x);
            min_y = min_y.min(v.y);
            min_z = min_z.min(v.z);
            max_x = max_x.max(v.x);
            max_y = max_y.max(v.y);
            max_z = max_z.max(v.z);
        }
    }

    if valid_count > 0 {
        println!("bbox x:        [{:.3}, {:.3}]", min_x, max_x);
        println!("bbox y:        [{:.3}, {:.3}]", min_y, max_y);
        println!("bbox z:        [{:.3}, {:.3}]", min_z, max_z);
    } else {
        println!("bbox:          (no valid vertices)");
    }

    let mask_true = surface.mask.iter().filter(|&&b| b).count();
    println!("mask true:     {}/{}", mask_true, total);

    Ok(())
}

fn main() -> Result<()> {
    env_logger::init();
    let cli = Cli::parse();
    match &cli.command {
        Command::Info { path } => cmd_info(path),
        Command::Chunk { path, level, z, y, x } => cmd_chunk(path, *level, *z, *y, *x),
        Command::Slice { path, z, level, output } => cmd_slice(path, *z, *level, output),
        Command::Segments { path } => cmd_segments(path),
        Command::Bench { path, chunks } => cmd_bench(path, *chunks),
        Command::ImportSegment { input, output } => cmd_import_segment(input, output),
        Command::Convert { input, output, from, to } => cmd_convert(input, output, from, to),
        Command::SurfaceInfo { path } => cmd_surface_info(path),
        Command::StructureTensor { path, noise_sigma, feature_sigma, z_start, z_end, output } => {
            cmd_structure_tensor(path, *noise_sigma, *feature_sigma, *z_start, *z_end, output)
        }
        Command::Sheetness { path, z_start, z_end, output } => {
            cmd_sheetness(path, *z_start, *z_end, output)
        }
        Command::Serve { data, port } => cmd_serve(data, *port),
        Command::Grow { volume, surface, steps, output } => {
            cmd_grow(volume, surface, *steps, output)
        }
        Command::Flatten { surface, output } => cmd_flatten(surface, output),
        Command::Winding { surface, umbilicus, output } => {
            cmd_winding(surface, umbilicus, output)
        }
        Command::Render { volume, surface, output, composite } => {
            cmd_render(volume, surface, output, composite)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;
    use zarrs::array::{ArrayBuilder, FillValue};

    /// Write a small zarr array (8x8x8, u8, 4x4x4 chunks) at path "/".
    fn write_u8_zarr(dir: &TempDir) {
        let store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
            zarrs_filesystem::FilesystemStore::new(dir.path()).unwrap(),
        );
        let array = ArrayBuilder::new(
            vec![8u64, 8, 8],
            vec![4u64, 4, 4],
            zarrs::array::data_type::uint8(),
            FillValue::from(0u8),
        )
        .build(store.clone(), "/")
        .unwrap();
        array.store_metadata().unwrap();
        for z in 0u64..2 {
            for y in 0u64..2 {
                for x in 0u64..2 {
                    let val = ((z * 4 + y * 2 + x) as u8).wrapping_mul(10);
                    let data: Vec<u8> = (0u8..64).map(|i| val.wrapping_add(i)).collect();
                    array.store_chunk_elements::<u8>(&[z, y, x], &data).unwrap();
                }
            }
        }
    }

    /// Write a small zarr array (8x8x8, u16, 4x4x4 chunks) at path "/".
    fn write_u16_zarr(dir: &TempDir) {
        let store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
            zarrs_filesystem::FilesystemStore::new(dir.path()).unwrap(),
        );
        let array = ArrayBuilder::new(
            vec![8u64, 8, 8],
            vec![4u64, 4, 4],
            zarrs::array::data_type::uint16(),
            FillValue::from(0u16),
        )
        .build(store.clone(), "/")
        .unwrap();
        array.store_metadata().unwrap();
        for z in 0u64..2 {
            for y in 0u64..2 {
                for x in 0u64..2 {
                    let data: Vec<u16> = (0u16..64).map(|i| i * 1000).collect();
                    array.store_chunk_elements::<u16>(&[z, y, x], &data).unwrap();
                }
            }
        }
    }

    // --- cmd_info ---

    #[test]
    fn info_u8_volume() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        cmd_info(&dir.path().to_path_buf()).unwrap();
    }

    #[test]
    fn info_u16_volume() {
        let dir = tempfile::tempdir().unwrap();
        write_u16_zarr(&dir);
        cmd_info(&dir.path().to_path_buf()).unwrap();
    }

    #[test]
    fn info_nonexistent_path_errors() {
        let result = cmd_info(&PathBuf::from("/nonexistent/path/to/volume"));
        assert!(result.is_err());
    }

    // --- cmd_chunk ---

    #[test]
    fn chunk_reads_existing_chunk() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        cmd_chunk(&dir.path().to_path_buf(), 0, 0, 0, 0).unwrap();
    }

    #[test]
    fn chunk_all_corners() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        let path = dir.path().to_path_buf();
        // 8x8x8 with 4x4x4 chunks → 2x2x2 chunk grid
        for z in 0..2u32 {
            for y in 0..2u32 {
                for x in 0..2u32 {
                    cmd_chunk(&path, 0, z, y, x).unwrap();
                }
            }
        }
    }

    #[test]
    fn chunk_missing_level_errors() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        let result = cmd_chunk(&dir.path().to_path_buf(), 5, 0, 0, 0);
        assert!(result.is_err());
    }

    #[test]
    fn chunk_out_of_bounds_returns_fill_value() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        // zarr fills out-of-bounds chunks with the fill value — not an error
        let result = cmd_chunk(&dir.path().to_path_buf(), 0, 99, 99, 99);
        assert!(result.is_ok());
    }

    // --- cmd_slice ---

    #[test]
    fn slice_u8_produces_png() {
        let vol_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let out_dir = tempfile::tempdir().unwrap();
        let out = out_dir.path().join("slice.png");
        cmd_slice(&vol_dir.path().to_path_buf(), 0, 0, &out).unwrap();
        assert!(out.exists());
        let img = image::open(&out).unwrap();
        assert_eq!(img.width(), 8);
        assert_eq!(img.height(), 8);
    }

    #[test]
    fn slice_u8_produces_tiff() {
        let vol_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let out_dir = tempfile::tempdir().unwrap();
        let out = out_dir.path().join("slice.tiff");
        cmd_slice(&vol_dir.path().to_path_buf(), 0, 0, &out).unwrap();
        assert!(out.exists());
    }

    #[test]
    fn slice_u16_downscales_to_u8() {
        let vol_dir = tempfile::tempdir().unwrap();
        write_u16_zarr(&vol_dir);
        let out_dir = tempfile::tempdir().unwrap();
        let out = out_dir.path().join("slice.png");
        cmd_slice(&vol_dir.path().to_path_buf(), 0, 0, &out).unwrap();
        assert!(out.exists());
    }

    #[test]
    fn slice_last_z_plane() {
        let vol_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let out_dir = tempfile::tempdir().unwrap();
        let out = out_dir.path().join("slice.png");
        // z=7 is the last valid plane in an 8-deep volume
        cmd_slice(&vol_dir.path().to_path_buf(), 7, 0, &out).unwrap();
        assert!(out.exists());
    }

    // --- cmd_segments ---

    #[test]
    fn segments_empty_dir() {
        let dir = tempfile::tempdir().unwrap();
        // No error, just prints "no segments found"
        cmd_segments(&dir.path().to_path_buf()).unwrap();
    }

    #[test]
    fn segments_finds_vcps_obj_ply() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("seg1.vcps"), b"").unwrap();
        std::fs::write(dir.path().join("mesh.obj"), b"").unwrap();
        std::fs::write(dir.path().join("cloud.ply"), b"").unwrap();
        std::fs::write(dir.path().join("ignored.txt"), b"").unwrap();
        // Should succeed (doesn't assert which files — output goes to stdout)
        cmd_segments(&dir.path().to_path_buf()).unwrap();
    }

    #[test]
    fn segments_nonexistent_path_errors() {
        let result = cmd_segments(&PathBuf::from("/no/such/dir"));
        assert!(result.is_err());
    }

    // --- cmd_bench ---

    #[test]
    fn bench_reads_chunks() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        cmd_bench(&dir.path().to_path_buf(), 8).unwrap();
    }

    #[test]
    fn bench_zero_chunks() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        // n=0: loop doesn't execute, elapsed may be 0 — should not panic
        cmd_bench(&dir.path().to_path_buf(), 0).unwrap();
    }

    #[test]
    fn bench_large_n_wraps_around() {
        let dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&dir);
        // n > total chunks (8): must mod correctly and not panic
        cmd_bench(&dir.path().to_path_buf(), 50).unwrap();
    }

    // --- u16 scaling logic ---

    #[test]
    fn u16_to_u8_scaling_zero() {
        let raw: u16 = 0;
        let scaled = (raw >> 8) as u8;
        assert_eq!(scaled, 0);
    }

    #[test]
    fn u16_to_u8_scaling_max() {
        let raw: u16 = u16::MAX;
        let scaled = (raw >> 8) as u8;
        assert_eq!(scaled, 255);
    }

    #[test]
    fn u16_to_u8_scaling_midpoint() {
        let raw: u16 = 0x8000;
        let scaled = (raw >> 8) as u8;
        assert_eq!(scaled, 128);
    }

    // --- proptest: chunk index arithmetic ---

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn bench_chunk_index_always_in_bounds(
            cpa_z in 1u64..16,
            cpa_y in 1u64..16,
            cpa_x in 1u64..16,
            i in 0usize..1000,
        ) {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};

            let total = cpa_z * cpa_y * cpa_x;
            let mut hasher = DefaultHasher::new();
            i.hash(&mut hasher);
            let idx = hasher.finish() % total;
            let z = idx / (cpa_y * cpa_x);
            let rem = idx % (cpa_y * cpa_x);
            let y = rem / cpa_x;
            let x = rem % cpa_x;

            prop_assert!(z < cpa_z, "z={z} >= cpa_z={cpa_z}");
            prop_assert!(y < cpa_y, "y={y} >= cpa_y={cpa_y}");
            prop_assert!(x < cpa_x, "x={x} >= cpa_x={cpa_x}");
        }

        #[test]
        fn u16_shift_to_u8_monotone(a in 0u16..=u16::MAX, b in 0u16..=u16::MAX) {
            // scaling must be monotonically non-decreasing
            let sa = (a >> 8) as u8;
            let sb = (b >> 8) as u8;
            if a <= b {
                prop_assert!(sa <= sb);
            }
        }
    }

    // ── surface I/O helpers ───────────────────────────────────────────────────

    use vc4d_core::surface::Surface;
    use vc4d_core::surface_io;

    /// Build a small 4x6 surface with known values for round-trip testing.
    fn make_test_surface() -> Surface {
        let mut s = Surface::new(4, 6, "test-id".into(), "test-surface".into());
        for r in 0..4usize {
            for c in 0..6usize {
                // Leave (1,1) and (3,5) as None to test hole handling
                if (r, c) != (1, 1) && (r, c) != (3, 5) {
                    s.grid[[r, c]] = Some(vc4d_core::surface::Vec3::new(
                        r as f32 * 10.0,
                        c as f32 * 5.0,
                        (r * 6 + c) as f32,
                    ));
                }
            }
        }
        s
    }

    fn grids_approx_eq(a: &Surface, b: &Surface) {
        assert_eq!(a.rows(), b.rows());
        assert_eq!(a.cols(), b.cols());
        for r in 0..a.rows() {
            for c in 0..a.cols() {
                match (&a.grid[[r, c]], &b.grid[[r, c]]) {
                    (None, None) => {}
                    (Some(va), Some(vb)) => {
                        assert!((va.x - vb.x).abs() < 1e-4, "x mismatch at ({r},{c})");
                        assert!((va.y - vb.y).abs() < 1e-4, "y mismatch at ({r},{c})");
                        assert!((va.z - vb.z).abs() < 1e-4, "z mismatch at ({r},{c})");
                    }
                    _ => panic!("validity mismatch at ({r},{c}): {:?} vs {:?}", a.grid[[r,c]], b.grid[[r,c]]),
                }
            }
        }
    }

    // --- cmd_import_segment ---

    #[test]
    fn import_segment_produces_binary_file() {
        let src_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        surface_io::tifxyz::save(&surface, src_dir.path()).unwrap();

        let out_path = out_dir.path().join("out.bin");
        cmd_import_segment(&src_dir.path().to_path_buf(), &out_path).unwrap();

        assert!(out_path.exists());
        // binary format: 8 header bytes + rows*cols*13 vertex bytes
        let expected_size = 8 + surface.rows() * surface.cols() * 13;
        assert_eq!(std::fs::metadata(&out_path).unwrap().len() as usize, expected_size);
    }

    #[test]
    fn import_segment_binary_is_valid() {
        let src_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        surface_io::tifxyz::save(&surface, src_dir.path()).unwrap();

        let out_path = out_dir.path().join("out.bin");
        cmd_import_segment(&src_dir.path().to_path_buf(), &out_path).unwrap();

        let bytes = std::fs::read(&out_path).unwrap();
        let loaded = surface_io::from_binary(&bytes, "test-id".into(), "test-surface".into()).unwrap();
        grids_approx_eq(&surface, &loaded);
    }

    #[test]
    fn import_segment_nonexistent_input_errors() {
        let out_dir = tempfile::tempdir().unwrap();
        let result = cmd_import_segment(
            &PathBuf::from("/no/such/tifxyz"),
            &out_dir.path().join("out.bin"),
        );
        assert!(result.is_err());
    }

    // --- cmd_convert ---

    #[test]
    fn convert_tifxyz_to_binary() {
        let src_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        surface_io::tifxyz::save(&surface, src_dir.path()).unwrap();

        let out_path = out_dir.path().join("surface.bin");
        cmd_convert(
            &src_dir.path().to_path_buf(),
            &out_path,
            "tifxyz",
            "binary",
        ).unwrap();

        assert!(out_path.exists());
        let bytes = std::fs::read(&out_path).unwrap();
        let loaded = surface_io::from_binary(&bytes, "t".into(), "t".into()).unwrap();
        grids_approx_eq(&surface, &loaded);
    }

    #[test]
    fn convert_binary_to_tifxyz() {
        let out_dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let bin_path = out_dir.path().join("surface.bin");
        std::fs::write(&bin_path, surface_io::to_binary(&surface)).unwrap();

        let tifxyz_dir = out_dir.path().join("out_tifxyz");
        cmd_convert(&bin_path, &tifxyz_dir, "binary", "tifxyz").unwrap();

        assert!(tifxyz_dir.join("x.tif").exists());
        assert!(tifxyz_dir.join("y.tif").exists());
        assert!(tifxyz_dir.join("z.tif").exists());
        assert!(tifxyz_dir.join("meta.json").exists());
    }

    #[test]
    fn convert_tifxyz_binary_tifxyz_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();

        // tifxyz → binary → tifxyz
        let tifxyz1 = dir.path().join("src");
        surface_io::tifxyz::save(&surface, &tifxyz1).unwrap();

        let bin_path = dir.path().join("mid.bin");
        cmd_convert(&tifxyz1, &bin_path, "tifxyz", "binary").unwrap();

        let tifxyz2 = dir.path().join("dst");
        cmd_convert(&bin_path, &tifxyz2, "binary", "tifxyz").unwrap();

        let reloaded = surface_io::tifxyz::load(&tifxyz2).unwrap();
        grids_approx_eq(&surface, &reloaded);
    }

    #[test]
    fn convert_unknown_from_format_errors() {
        let dir = tempfile::tempdir().unwrap();
        let result = cmd_convert(
            &dir.path().to_path_buf(),
            &dir.path().join("out"),
            "obj",
            "binary",
        );
        assert!(result.is_err());
    }

    #[test]
    fn convert_unknown_to_format_errors() {
        let src_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        surface_io::tifxyz::save(&surface, src_dir.path()).unwrap();

        let result = cmd_convert(
            &src_dir.path().to_path_buf(),
            &out_dir.path().join("out"),
            "tifxyz",
            "obj",
        );
        assert!(result.is_err());
    }

    // --- cmd_surface_info ---

    #[test]
    fn surface_info_from_tifxyz() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        surface_io::tifxyz::save(&surface, dir.path()).unwrap();
        cmd_surface_info(&dir.path().to_path_buf()).unwrap();
    }

    #[test]
    fn surface_info_from_binary() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let bin_path = dir.path().join("surface.bin");
        std::fs::write(&bin_path, surface_io::to_binary(&surface)).unwrap();
        cmd_surface_info(&bin_path).unwrap();
    }

    #[test]
    fn surface_info_all_none() {
        let dir = tempfile::tempdir().unwrap();
        let surface = Surface::new(3, 3, "empty".into(), "empty".into());
        let bin_path = dir.path().join("empty.bin");
        std::fs::write(&bin_path, surface_io::to_binary(&surface)).unwrap();
        // Should not panic; valid_count=0 triggers "no valid vertices" path
        cmd_surface_info(&bin_path).unwrap();
    }

    #[test]
    fn surface_info_shows_correct_dimensions() {
        // Verify via load_surface_auto that the right grid size is returned
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let bin_path = dir.path().join("s.bin");
        std::fs::write(&bin_path, surface_io::to_binary(&surface)).unwrap();

        let loaded = load_surface_auto(&bin_path).unwrap();
        assert_eq!(loaded.rows(), 4);
        assert_eq!(loaded.cols(), 6);
    }

    #[test]
    fn surface_info_nonexistent_errors() {
        let result = cmd_surface_info(&PathBuf::from("/no/such/surface.bin"));
        assert!(result.is_err());
    }

    // --- cmd_structure_tensor ---

    #[test]
    fn structure_tensor_produces_binary_file() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let out = out_dir.path().join("st.bin");
        cmd_structure_tensor(&vol_dir.path().to_path_buf(), 0.5, 1.0, 0, 4, &out).unwrap();
        assert!(out.exists());
        // magic check
        let bytes = std::fs::read(&out).unwrap();
        assert_eq!(&bytes[0..4], b"ST\x01\x00");
    }

    #[test]
    fn structure_tensor_output_has_correct_count() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let out = out_dir.path().join("st.bin");
        // slab z=0..4: 4 * 8 * 8 = 256 voxels
        cmd_structure_tensor(&vol_dir.path().to_path_buf(), 0.5, 1.0, 0, 4, &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        assert_eq!(count, 4 * 8 * 8);
        // file size: 20 header + count*12 eigenvalue bytes
        assert_eq!(bytes.len(), 20 + count * 12);
    }

    #[test]
    fn structure_tensor_nonexistent_path_errors() {
        let out_dir = tempfile::tempdir().unwrap();
        let result = cmd_structure_tensor(
            &PathBuf::from("/no/such/vol"),
            1.0, 3.0, 0, 4,
            &out_dir.path().join("out.bin"),
        );
        assert!(result.is_err());
    }

    // --- cmd_sheetness ---

    #[test]
    fn sheetness_produces_tiff() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let out = out_dir.path().join("sheetness.tiff");
        cmd_sheetness(&vol_dir.path().to_path_buf(), 0, 4, &out).unwrap();
        assert!(out.exists());
        let img = image::open(&out).unwrap();
        assert_eq!(img.width(), 8);
        assert_eq!(img.height(), 8);
    }

    #[test]
    fn sheetness_nonexistent_path_errors() {
        let out_dir = tempfile::tempdir().unwrap();
        let result = cmd_sheetness(
            &PathBuf::from("/no/such/vol"),
            0, 4,
            &out_dir.path().join("sheetness.tiff"),
        );
        assert!(result.is_err());
    }

    // --- cmd_serve ---

    #[test]
    fn serve_prints_redirect_message() {
        // serve is a pure print, no I/O side effects — just verify it succeeds
        cmd_serve(&PathBuf::from("/data/vol"), 3333).unwrap();
    }

    #[test]
    fn serve_custom_port_succeeds() {
        cmd_serve(&PathBuf::from("."), 8080).unwrap();
    }

    // --- cmd_grow ---

    #[test]
    fn grow_produces_binary_surface() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let surface = make_test_surface();
        let surf_path = out_dir.path().join("in.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();

        let out = out_dir.path().join("grown.bin");
        cmd_grow(&vol_dir.path().to_path_buf(), &surf_path, 1, &out).unwrap();

        assert!(out.exists());
        let bytes = std::fs::read(&out).unwrap();
        // valid binary surface: 8 header bytes + rows*cols*13
        assert_eq!(bytes.len(), 8 + surface.rows() * surface.cols() * 13);
    }

    #[test]
    fn grow_zero_steps_returns_unchanged_surface() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let surface = make_test_surface();
        let surf_path = out_dir.path().join("in.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let out = out_dir.path().join("grown.bin");
        cmd_grow(&vol_dir.path().to_path_buf(), &surf_path, 0, &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let loaded = surface_io::from_binary(&bytes, "t".into(), "t".into()).unwrap();
        assert_eq!(loaded.rows(), surface.rows());
        assert_eq!(loaded.cols(), surface.cols());
    }

    #[test]
    fn grow_nonexistent_volume_errors() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let result = cmd_grow(
            &PathBuf::from("/no/such/vol"),
            &surf_path,
            1,
            &dir.path().join("out.bin"),
        );
        assert!(result.is_err());
    }

    // --- cmd_flatten ---

    #[test]
    fn flatten_produces_uv_binary() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let out = dir.path().join("uv.bin");
        cmd_flatten(&surf_path, &out).unwrap();
        assert!(out.exists());
        let bytes = std::fs::read(&out).unwrap();
        // header: 8 bytes + rows*cols*9 per-vertex bytes
        assert_eq!(bytes.len(), 8 + surface.rows() * surface.cols() * 9);
    }

    #[test]
    fn flatten_rows_cols_in_header() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface(); // 4x6
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let out = dir.path().join("uv.bin");
        cmd_flatten(&surf_path, &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let rows = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let cols = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(rows, 4);
        assert_eq!(cols, 6);
    }

    #[test]
    fn flatten_all_none_surface_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let surface = Surface::new(3, 3, "e".into(), "e".into());
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let out = dir.path().join("uv.bin");
        cmd_flatten(&surf_path, &out).unwrap();
        assert!(out.exists());
    }

    #[test]
    fn flatten_nonexistent_surface_errors() {
        let dir = tempfile::tempdir().unwrap();
        assert!(cmd_flatten(&PathBuf::from("/no/s.bin"), &dir.path().join("uv.bin")).is_err());
    }

    // --- cmd_winding ---

    fn write_umbilicus_json(path: &std::path::Path) {
        use vc4d_core::umbilicus::Umbilicus;
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        std::fs::write(path, u.to_json().unwrap()).unwrap();
    }

    #[test]
    fn winding_produces_binary_output() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let umb_path = dir.path().join("u.json");
        write_umbilicus_json(&umb_path);
        let out = dir.path().join("winding.bin");
        cmd_winding(&surf_path, &umb_path, &out).unwrap();
        assert!(out.exists());
        // header: rows(4) cols(4) + per vertex: valid(1) + f32(4) = 5 bytes
        let bytes = std::fs::read(&out).unwrap();
        assert_eq!(bytes.len(), 8 + surface.rows() * surface.cols() * 5);
    }

    #[test]
    fn winding_header_has_correct_dimensions() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface(); // 4x6
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let umb_path = dir.path().join("u.json");
        write_umbilicus_json(&umb_path);
        let out = dir.path().join("winding.bin");
        cmd_winding(&surf_path, &umb_path, &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let rows = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let cols = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(rows, 4);
        assert_eq!(cols, 6);
    }

    #[test]
    fn winding_bad_umbilicus_json_errors() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let bad_json = dir.path().join("bad.json");
        std::fs::write(&bad_json, b"not json").unwrap();
        assert!(cmd_winding(&surf_path, &bad_json, &dir.path().join("out.bin")).is_err());
    }

    // --- cmd_render ---

    #[test]
    fn render_produces_png() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let surface = make_test_surface();
        let surf_path = out_dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let out = out_dir.path().join("render.png");
        cmd_render(&vol_dir.path().to_path_buf(), &surf_path, &out, "mean").unwrap();
        assert!(out.exists());
        let img = image::open(&out).unwrap();
        assert_eq!(img.width(), surface.cols() as u32);
        assert_eq!(img.height(), surface.rows() as u32);
    }

    #[test]
    fn render_max_composite() {
        let vol_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        write_u8_zarr(&vol_dir);
        let surface = make_test_surface();
        let surf_path = out_dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let out = out_dir.path().join("render_max.png");
        cmd_render(&vol_dir.path().to_path_buf(), &surf_path, &out, "max").unwrap();
        assert!(out.exists());
    }

    #[test]
    fn render_unknown_composite_errors() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        let result = cmd_render(
            &dir.path().to_path_buf(),
            &surf_path,
            &dir.path().join("out.png"),
            "median",
        );
        assert!(result.is_err());
        assert!(format!("{}", result.unwrap_err()).contains("unknown composite method"));
    }

    #[test]
    fn render_nonexistent_volume_errors() {
        let dir = tempfile::tempdir().unwrap();
        let surface = make_test_surface();
        let surf_path = dir.path().join("s.bin");
        std::fs::write(&surf_path, surface_io::to_binary(&surface)).unwrap();
        assert!(cmd_render(
            &PathBuf::from("/no/such/vol"),
            &surf_path,
            &dir.path().join("out.png"),
            "mean",
        ).is_err());
    }
}
