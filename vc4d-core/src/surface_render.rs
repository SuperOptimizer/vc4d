use ndarray::Array2;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::compositing::{composite, CompositeParams};
use crate::error::{Result, Vc4dError};
use crate::surface::{Surface, Vec3};

/// How volume coordinates are sampled at each layer position.
#[derive(Clone, Copy, Debug)]
pub enum SampleMethod {
    /// Return 0.0 for out-of-bounds positions.
    Zero,
    /// Clamp to the boundary value for out-of-bounds positions.
    Clamp,
}

/// Parameters controlling the surface-to-texture render.
#[derive(Clone, Debug)]
pub struct RenderParams {
    pub composite: CompositeParams,
    pub sample_method: SampleMethod,
    /// Output image width in pixels (must equal surface cols if 1:1 mapping).
    pub output_width: u32,
    /// Output image height in pixels (must equal surface rows if 1:1 mapping).
    pub output_height: u32,
}

/// A rendered 2D texture produced from a 3D surface.
pub struct RenderedTexture {
    /// Normalized [0, 1] grayscale pixels in row-major order.
    pub pixels: Vec<f32>,
    pub width: u32,
    pub height: u32,
}

impl RenderedTexture {
    /// Convert to 8-bit grayscale (clamps to [0, 255]).
    pub fn to_u8(&self) -> Vec<u8> {
        self.pixels
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    /// Convert to RGBA using a 256-entry colormap.
    pub fn to_rgba(&self, colormap: &[[u8; 4]; 256]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for &v in &self.pixels {
            let idx = (v.clamp(0.0, 1.0) * 255.0).round() as usize;
            let rgba = colormap[idx.min(255)];
            out.extend_from_slice(&rgba);
        }
        out
    }

    /// Save as 8-bit grayscale PNG.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_png(&self, path: &Path) -> Result<()> {
        use image::{GrayImage, Luma};
        let buf = self.to_u8();
        let img = GrayImage::from_fn(self.width, self.height, |x, y| {
            Luma([buf[(y * self.width + x) as usize]])
        });
        img.save(path).map_err(Vc4dError::ImageIo)
    }

    /// Save as 32-bit float grayscale TIFF.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_tiff(&self, path: &Path) -> Result<()> {
        use std::fs::File;
        use std::io::BufWriter;
        use tiff::encoder::colortype::Gray32Float;
        use tiff::encoder::TiffEncoder;

        let file = File::create(path).map_err(Vc4dError::Io)?;
        let mut encoder = TiffEncoder::new(BufWriter::new(file))
            .map_err(|e| Vc4dError::Serialization(e.to_string()))?;
        encoder
            .write_image::<Gray32Float>(self.width, self.height, &self.pixels)
            .map_err(|e| Vc4dError::Serialization(e.to_string()))?;
        Ok(())
    }
}

/// Render a surface to a 2D texture by sampling the volume along surface normals.
///
/// For each pixel (row, col):
/// 1. Gets the surface vertex position and normal
/// 2. Samples the volume at offsets along the normal (layers_front to layers_behind)
/// 3. Composites the samples into a single pixel value
///
/// `volume_sampler` takes a `[z, y, x]` world position and returns a value in [0, 1].
/// `normals` must match the surface grid dimensions.
/// Output is resampled to `params.output_width × params.output_height`.
pub fn render_surface_texture(
    surface: &Surface,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    normals: &Array2<Option<Vec3>>,
    params: &RenderParams,
) -> RenderedTexture {
    let surf_rows = surface.rows();
    let surf_cols = surface.cols();
    let out_h = params.output_height as usize;
    let out_w = params.output_width as usize;

    let total_layers = (params.composite.layers_front + params.composite.layers_behind + 1) as usize;
    let step = params.composite.step;
    let layers_front = params.composite.layers_front as f32;

    let mut pixels = vec![0.0f32; out_h * out_w];

    for out_r in 0..out_h {
        for out_c in 0..out_w {
            // Map output pixel to surface grid position (nearest neighbor).
            let surf_r = if surf_rows > 1 {
                (out_r * (surf_rows - 1) + (out_h - 1) / 2) / out_h.max(1)
            } else {
                0
            };
            let surf_c = if surf_cols > 1 {
                (out_c * (surf_cols - 1) + (out_w - 1) / 2) / out_w.max(1)
            } else {
                0
            };

            let surf_r = surf_r.min(surf_rows.saturating_sub(1));
            let surf_c = surf_c.min(surf_cols.saturating_sub(1));

            let Some(pos) = surface.grid[[surf_r, surf_c]] else {
                // None vertex → black pixel
                pixels[out_r * out_w + out_c] = 0.0;
                continue;
            };

            let Some(normal) = normals[[surf_r, surf_c]] else {
                // No normal → sample at surface position only
                pixels[out_r * out_w + out_c] =
                    sample_volume(volume_sampler, pos, params.sample_method);
                continue;
            };

            // Sample along normal at each layer offset.
            let mut samples = Vec::with_capacity(total_layers);
            for li in 0..total_layers {
                let offset = li as f32 - layers_front;
                let sample_pos = pos + normal * (offset * step);
                let v = sample_volume(volume_sampler, sample_pos, params.sample_method);
                samples.push(v);
            }

            pixels[out_r * out_w + out_c] = composite(&samples, &params.composite);
        }
    }

    RenderedTexture { pixels, width: params.output_width, height: params.output_height }
}

#[inline(always)]
fn sample_volume(
    sampler: &impl Fn([f32; 3]) -> f32,
    pos: Vec3,
    _method: SampleMethod,
) -> f32 {
    // The sampler itself handles bounds — it receives world coordinates and
    // returns 0.0 for out-of-bounds positions (Zero) or a clamped value (Clamp).
    // We pass through and clamp the result to [0, 1] for safety.
    sampler([pos.z, pos.y, pos.x]).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compositing::{CompositeMethod, CompositeParams};
    use crate::normals::estimate_normals;
    use crate::surface::Surface;
    use nalgebra::Vector3;

    fn flat_surface(rows: usize, cols: usize, z: f32) -> Surface {
        let mut s = Surface::new(rows, cols, "flat".into(), "Flat".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vector3::new(c as f32, r as f32, z));
            }
        }
        s
    }

    fn default_params(rows: u32, cols: u32) -> RenderParams {
        RenderParams {
            composite: CompositeParams {
                method: CompositeMethod::Max,
                layers_front: 0,
                layers_behind: 0,
                step: 1.0,
            },
            sample_method: SampleMethod::Zero,
            output_width: cols,
            output_height: rows,
        }
    }

    /// A volume sampler that returns a constant slice at fixed z.
    fn flat_volume_sampler(z_value: f32) -> impl Fn([f32; 3]) -> f32 {
        move |[z, _y, _x]| if (z - z_value).abs() < 0.5 { 0.8 } else { 0.0 }
    }

    #[test]
    fn correct_dimensions() {
        let s = flat_surface(4, 6, 100.0);
        let normals = estimate_normals(&s);
        let params = default_params(4, 6);
        let tex = render_surface_texture(&s, &flat_volume_sampler(100.0), &normals, &params);
        assert_eq!(tex.width, 6);
        assert_eq!(tex.height, 4);
        assert_eq!(tex.pixels.len(), 24);
    }

    #[test]
    fn flat_surface_mip_matches_slice() {
        // A flat surface at z=100 with MIP composite and no layer offset
        // should sample at exactly z=100 for every pixel.
        let rows = 5;
        let cols = 5;
        let s = flat_surface(rows, cols, 100.0);
        let normals = estimate_normals(&s);
        let params = default_params(rows as u32, cols as u32);
        let expected_value = 0.8_f32;
        let tex =
            render_surface_texture(&s, &flat_volume_sampler(100.0), &normals, &params);
        for (i, &v) in tex.pixels.iter().enumerate() {
            assert!(
                (v - expected_value).abs() < 1e-5,
                "pixel {i}: expected {expected_value}, got {v}"
            );
        }
    }

    #[test]
    fn none_vertices_give_black_pixels() {
        let rows = 3;
        let cols = 3;
        let s = Surface::new(rows, cols, "empty".into(), "Empty".into());
        let normals = estimate_normals(&s);
        let params = default_params(rows as u32, cols as u32);
        let tex = render_surface_texture(&s, &|_| 1.0, &normals, &params);
        for &v in &tex.pixels {
            assert_eq!(v, 0.0, "None vertex should produce black pixel");
        }
    }

    #[test]
    fn to_u8_clamps_to_0_255() {
        let tex = RenderedTexture {
            pixels: vec![-0.5, 0.0, 0.5, 1.0, 1.5],
            width: 5,
            height: 1,
        };
        let bytes = tex.to_u8();
        assert_eq!(bytes[0], 0);   // -0.5 → clamped to 0
        assert_eq!(bytes[1], 0);   // 0.0 → 0
        assert_eq!(bytes[2], 128); // 0.5 → 128 (rounded)
        assert_eq!(bytes[3], 255); // 1.0 → 255
        assert_eq!(bytes[4], 255); // 1.5 → clamped to 255
    }

    #[test]
    fn to_rgba_applies_colormap() {
        let mut colormap = [[0u8; 4]; 256];
        // Make index 0 = red, index 255 = blue.
        colormap[0] = [255, 0, 0, 255];
        colormap[255] = [0, 0, 255, 255];

        let tex = RenderedTexture { pixels: vec![0.0, 1.0], width: 2, height: 1 };
        let rgba = tex.to_rgba(&colormap);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[0, 0, 255, 255]);
    }

    #[test]
    fn to_u8_len_matches_pixels() {
        let tex = RenderedTexture {
            pixels: vec![0.5; 12],
            width: 4,
            height: 3,
        };
        assert_eq!(tex.to_u8().len(), 12);
    }

    #[test]
    fn to_rgba_len_is_4x_pixels() {
        let colormap = [[128u8; 4]; 256];
        let tex = RenderedTexture { pixels: vec![0.5; 6], width: 3, height: 2 };
        assert_eq!(tex.to_rgba(&colormap).len(), 24);
    }

    #[test]
    fn multi_layer_mean_composite() {
        // Flat surface at z=50. Sampler returns 0.4 at z=50, 0.6 at z=51.
        // layers_front=0, layers_behind=1 → samples at z=50 and z=51 (normal points +z).
        // Mean = 0.5.
        let rows = 2;
        let cols = 2;
        let s = flat_surface(rows, cols, 50.0);
        let normals = estimate_normals(&s);
        let params = RenderParams {
            composite: CompositeParams {
                method: CompositeMethod::Mean,
                layers_front: 0,
                layers_behind: 1,
                step: 1.0,
            },
            sample_method: SampleMethod::Zero,
            output_width: cols as u32,
            output_height: rows as u32,
        };
        let sampler = |[z, _y, _x]: [f32; 3]| {
            if (z - 50.0).abs() < 0.5 {
                0.4
            } else if (z - 51.0).abs() < 0.5 {
                0.6
            } else {
                0.0
            }
        };
        let tex = render_surface_texture(&s, &sampler, &normals, &params);
        for &v in &tex.pixels {
            assert!((v - 0.5).abs() < 1e-5, "expected 0.5, got {v}");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn save_load_png_round_trip() {
        let tex = RenderedTexture {
            pixels: vec![0.0, 0.5, 1.0, 0.25],
            width: 2,
            height: 2,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.png");
        tex.save_png(&path).unwrap();

        // Load back and verify approximate round-trip (8-bit quantization).
        let img = image::ImageReader::open(&path).unwrap().decode().unwrap().into_luma8();
        let pixels: Vec<f32> = img.pixels().map(|p| p.0[0] as f32 / 255.0).collect();
        let expected = tex.to_u8().iter().map(|&b| b as f32 / 255.0).collect::<Vec<_>>();
        for (a, b) in pixels.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1.0 / 255.0 + 1e-5, "PNG round-trip: {a} vs {b}");
        }
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_pixels_in_unit_range(
            rows in 2usize..6,
            cols in 2usize..6,
        ) {
            let s = flat_surface(rows, cols, 10.0);
            let normals = estimate_normals(&s);
            let params = default_params(rows as u32, cols as u32);
            let tex = render_surface_texture(&s, &|_| 0.7, &normals, &params);
            for &v in &tex.pixels {
                prop_assert!(v >= 0.0 && v <= 1.0, "pixel out of range: {v}");
            }
        }

        #[test]
        fn prop_to_u8_all_valid(
            len in 1usize..20,
        ) {
            let pixels: Vec<f32> = (0..len).map(|i| i as f32 / len as f32).collect();
            let tex = RenderedTexture { pixels, width: len as u32, height: 1 };
            let bytes = tex.to_u8();
            prop_assert_eq!(bytes.len(), len);
        }
    }
}
