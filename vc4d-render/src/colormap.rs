use wgpu::util::DeviceExt;

/// A 256-entry RGBA colormap (1 byte per channel, alpha always 255).
pub struct Colormap {
    pub name: &'static str,
    pub data: [[u8; 4]; 256],
}

// ── grayscale ─────────────────────────────────────────────────────────────────

static GRAYSCALE: Colormap = Colormap {
    name: "grayscale",
    data: {
        let mut d = [[0u8; 4]; 256];
        let mut i = 0usize;
        while i < 256 {
            let v = i as u8;
            d[i] = [v, v, v, 255];
            i += 1;
        }
        d
    },
};

// ── viridis ───────────────────────────────────────────────────────────────────
// Approximation of the Matplotlib viridis LUT using piecewise linear segments
// between the well-known anchor points (dark purple → blue-green → yellow).

static VIRIDIS: Colormap = Colormap {
    name: "viridis",
    data: gen_viridis(),
};

const fn gen_viridis() -> [[u8; 4]; 256] {
    // Anchor points [r, g, b] at t=0, 64, 128, 192, 255
    const ANCHORS: [[u8; 3]; 5] = [
        [68, 1, 84],    // t=0   dark purple
        [59, 82, 139],  // t=64  blue
        [33, 145, 140], // t=128 teal
        [94, 201, 98],  // t=192 green
        [253, 231, 37], // t=255 yellow
    ];
    lerp_colormap(ANCHORS)
}

// ── inferno ───────────────────────────────────────────────────────────────────

static INFERNO: Colormap = Colormap {
    name: "inferno",
    data: gen_inferno(),
};

const fn gen_inferno() -> [[u8; 4]; 256] {
    const ANCHORS: [[u8; 3]; 5] = [
        [0, 0, 4],       // t=0   black
        [40, 11, 84],    // t=64  dark purple
        [101, 21, 110],  // t=128 deep magenta
        [204, 71, 120],  // t=192 pink-red
        [252, 255, 164], // t=255 pale yellow
    ];
    lerp_colormap(ANCHORS)
}

// ── hot ───────────────────────────────────────────────────────────────────────
// Black → red (0..85) → yellow (85..170) → white (170..255)

static HOT: Colormap = Colormap {
    name: "hot",
    data: {
        let mut d = [[0u8; 4]; 256];
        let mut i = 0usize;
        while i < 256 {
            let v = i as u32;
            let r = if v < 86 { v * 255 / 85 } else { 255 };
            let g = if v < 86 { 0 } else if v < 171 { (v - 85) * 255 / 85 } else { 255 };
            let b = if v < 171 { 0 } else { (v - 170) * 255 / 85 };
            d[i] = [r as u8, g as u8, b as u8, 255];
            i += 1;
        }
        d
    },
};

// ── bone ──────────────────────────────────────────────────────────────────────
// Grayscale with a slight blue tint (matches matplotlib bone formula).

static BONE: Colormap = Colormap {
    name: "bone",
    data: {
        let mut d = [[0u8; 4]; 256];
        let mut i = 0usize;
        while i < 256 {
            let v = i as u32;
            // bone: r = 7/8 * v, g = 7/8 * v + 1/8 * sat, b = v (roughly)
            // Simplified: r lags slightly, b leads slightly
            let r = (v * 7 / 8) as u8;
            let g = (v * 7 / 8 + v / 16) as u8;
            let b_raw = v * 7 / 8 + v / 8;
            let b = (if b_raw > 255 { 255 } else { b_raw }) as u8;
            d[i] = [r, g, b, 255];
            i += 1;
        }
        d
    },
};

// ── helpers ───────────────────────────────────────────────────────────────────

/// Build a 256-entry LUT by linearly interpolating between 5 anchor points
/// at t = 0, 64, 128, 192, 255.
const fn lerp_colormap(anchors: [[u8; 3]; 5]) -> [[u8; 4]; 256] {
    // Anchor t-positions
    const T: [u32; 5] = [0, 64, 128, 192, 255];
    let mut d = [[0u8; 4]; 256];
    let mut i = 0u32;
    while i < 256 {
        // Find which segment i falls in
        let seg = if i < 64 { 0usize }
                  else if i < 128 { 1 }
                  else if i < 192 { 2 }
                  else { 3 };
        let t0 = T[seg];
        let t1 = T[seg + 1];
        let span = t1 - t0;
        let frac = i - t0; // 0..span
        let [r0, g0, b0] = anchors[seg];
        let [r1, g1, b1] = anchors[seg + 1];
        let r = (r0 as u32 * (span - frac) + r1 as u32 * frac) / span;
        let g = (g0 as u32 * (span - frac) + g1 as u32 * frac) / span;
        let b = (b0 as u32 * (span - frac) + b1 as u32 * frac) / span;
        d[i as usize] = [r as u8, g as u8, b as u8, 255];
        i += 1;
    }
    d
}

// ── registry ──────────────────────────────────────────────────────────────────

static ALL_NAMES: &[&str] = &["grayscale", "viridis", "inferno", "hot", "bone"];

/// Return the grayscale colormap.
pub fn grayscale() -> &'static Colormap { &GRAYSCALE }
/// Return the viridis colormap.
pub fn viridis() -> &'static Colormap { &VIRIDIS }
/// Return the inferno colormap.
pub fn inferno() -> &'static Colormap { &INFERNO }
/// Return the hot colormap.
pub fn hot() -> &'static Colormap { &HOT }
/// Return the bone colormap.
pub fn bone() -> &'static Colormap { &BONE }

/// List all available colormap names.
pub fn available() -> &'static [&'static str] { ALL_NAMES }

/// Look up a colormap by name (case-sensitive). Returns `None` if not found.
pub fn by_name(name: &str) -> Option<&'static Colormap> {
    match name {
        "grayscale" => Some(&GRAYSCALE),
        "viridis"   => Some(&VIRIDIS),
        "inferno"   => Some(&INFERNO),
        "hot"       => Some(&HOT),
        "bone"      => Some(&BONE),
        _           => None,
    }
}

// ── GPU upload ────────────────────────────────────────────────────────────────

/// Upload a colormap as a 256×1 `Rgba8Unorm` texture for use in shaders.
///
/// The returned texture is suitable for colormap lookup: sample at u=[0,1]
/// to map a normalized intensity to an RGBA color.
pub fn create_colormap_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    colormap: &Colormap,
) -> wgpu::Texture {
    let flat: &[u8] = bytemuck::cast_slice(&colormap.data);
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("colormap texture"),
            size: wgpu::Extent3d { width: 256, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        flat,
    )
}

// ── tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_colormaps_have_256_entries() {
        for name in available() {
            let cm = by_name(name).unwrap();
            assert_eq!(cm.data.len(), 256, "{name} has wrong entry count");
        }
    }

    #[test]
    fn grayscale_entry_zero_is_black() {
        assert_eq!(grayscale().data[0], [0, 0, 0, 255]);
    }

    #[test]
    fn grayscale_entry_255_is_white() {
        assert_eq!(grayscale().data[255], [255, 255, 255, 255]);
    }

    #[test]
    fn grayscale_monotone() {
        let cm = grayscale();
        for i in 0..256 {
            assert_eq!(cm.data[i], [i as u8, i as u8, i as u8, 255]);
        }
    }

    #[test]
    fn all_entries_have_full_alpha() {
        for name in available() {
            let cm = by_name(name).unwrap();
            for (i, entry) in cm.data.iter().enumerate() {
                assert_eq!(entry[3], 255, "{name}[{i}] alpha != 255");
            }
        }
    }

    #[test]
    fn by_name_known_returns_some() {
        for name in available() {
            assert!(by_name(name).is_some(), "by_name({name}) returned None");
        }
    }

    #[test]
    fn by_name_unknown_returns_none() {
        assert!(by_name("invalid").is_none());
        assert!(by_name("").is_none());
        assert!(by_name("VIRIDIS").is_none()); // case-sensitive
    }

    #[test]
    fn available_contains_all_five() {
        let names = available();
        assert_eq!(names.len(), 5);
        for expected in ["grayscale", "viridis", "inferno", "hot", "bone"] {
            assert!(names.contains(&expected), "missing {expected}");
        }
    }

    #[test]
    fn hot_starts_black_ends_white() {
        assert_eq!(hot().data[0], [0, 0, 0, 255]);
        assert_eq!(hot().data[255], [255, 255, 255, 255]);
    }

    #[test]
    fn viridis_cast_slice_len() {
        // Verifies bytemuck::cast_slice won't panic in create_colormap_texture.
        let flat: &[u8] = bytemuck::cast_slice(&viridis().data);
        assert_eq!(flat.len(), 256 * 4);
    }

    #[test]
    fn colormap_names_match_name_field() {
        for name in available() {
            assert_eq!(by_name(name).unwrap().name, *name);
        }
    }

    #[test]
    fn viridis_first_entry_is_dark_purple() {
        // Entry 0 should be very dark — all channels low.
        let e = viridis().data[0];
        assert!(e[0] < 100 && e[1] < 10 && e[2] > 50, "viridis[0] should be dark purple");
    }

    #[test]
    fn viridis_last_entry_is_yellow() {
        // Entry 255 should be bright yellow-ish — high R, high G, low B.
        let e = viridis().data[255];
        assert!(e[0] > 200 && e[1] > 180 && e[2] < 100, "viridis[255] should be yellow");
    }
}
