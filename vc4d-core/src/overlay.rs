use serde::{Deserialize, Serialize};

/// An overlay is a secondary data layer co-registered with a volume.
/// Same chunk grid, same coordinate system, different dtype/meaning.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayInfo {
    pub id: String,
    pub name: String,
    pub volume_id: String,
    pub overlay_type: OverlayType,
    pub dtype: String,
    pub shape: [u64; 3],
    pub chunk_shape: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum OverlayType {
    InkProbability,
    LabelMask,
    FiberDirection,
    Custom,
}

/// An overlay chunk — same addressing as volume chunks but different data.
pub struct OverlayChunk {
    pub bytes: Vec<u8>,
    pub shape: [u32; 3],
    pub element_size: u8,
}

impl OverlayChunk {
    /// Number of elements in the chunk.
    pub fn element_count(&self) -> usize {
        self.shape[0] as usize * self.shape[1] as usize * self.shape[2] as usize
    }

    /// Expected byte length for this chunk's dtype.
    pub fn expected_bytes(&self) -> usize {
        self.element_count() * self.element_size as usize
    }
}

/// Composite an overlay on top of a volume slice for visualization.
/// Returns RGBA pixels where overlay values modulate color/alpha.
///
/// Volume intensity maps to greyscale base; overlay blends on top.
#[inline(always)]
pub fn composite_overlay(
    volume_value: f32,
    overlay_value: f32,
    overlay_type: OverlayType,
    overlay_opacity: f32,
    overlay_color: [f32; 3],
) -> [f32; 4] {
    let base = volume_value.clamp(0.0, 1.0);
    let opacity = overlay_opacity.clamp(0.0, 1.0);

    let (oc_r, oc_g, oc_b, oa) = match overlay_type {
        OverlayType::InkProbability => {
            // overlay_value is confidence → alpha scales with confidence × opacity
            let alpha = overlay_value.clamp(0.0, 1.0) * opacity;
            (overlay_color[0], overlay_color[1], overlay_color[2], alpha)
        }
        OverlayType::LabelMask => {
            // 0 = background (transparent), >0 = labeled (solid at opacity)
            let alpha = if overlay_value > 0.0 { opacity } else { 0.0 };
            (overlay_color[0], overlay_color[1], overlay_color[2], alpha)
        }
        OverlayType::FiberDirection => {
            // Interpret overlay_value as a hue angle in [0, 1] → HSV → RGB
            let h = overlay_value.clamp(0.0, 1.0);
            let (r, g, b) = hsv_to_rgb(h, 1.0, 1.0);
            (r, g, b, opacity)
        }
        OverlayType::Custom => {
            // Scalar: map to overlay_color at opacity
            let alpha = overlay_value.clamp(0.0, 1.0) * opacity;
            (overlay_color[0], overlay_color[1], overlay_color[2], alpha)
        }
    };

    // Alpha-blend overlay over greyscale base
    let inv = 1.0 - oa;
    [
        oc_r * oa + base * inv,
        oc_g * oa + base * inv,
        oc_b * oa + base * inv,
        1.0_f32.min(base + oa),
    ]
}

/// HSV to RGB conversion (h in [0,1], s in [0,1], v in [0,1]).
#[inline(always)]
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let h6 = h * 6.0;
    let i = h6.floor() as u32 % 6;
    let f = h6 - h6.floor();
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // --- OverlayInfo serialization ---

    #[test]
    fn overlay_info_json_roundtrip() {
        let info = OverlayInfo {
            id: "ov1".into(),
            name: "Ink Probability".into(),
            volume_id: "vol1".into(),
            overlay_type: OverlayType::InkProbability,
            dtype: "float32".into(),
            shape: [100, 200, 300],
            chunk_shape: [64, 64, 64],
        };
        let json = serde_json::to_string(&info).unwrap();
        let decoded: OverlayInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.id, info.id);
        assert_eq!(decoded.shape, info.shape);
        assert_eq!(decoded.chunk_shape, info.chunk_shape);
        assert_eq!(decoded.dtype, info.dtype);
    }

    #[test]
    fn overlay_type_all_variants_roundtrip() {
        for t in [
            OverlayType::InkProbability,
            OverlayType::LabelMask,
            OverlayType::FiberDirection,
            OverlayType::Custom,
        ] {
            let j = serde_json::to_string(&t).unwrap();
            let d: OverlayType = serde_json::from_str(&j).unwrap();
            assert_eq!(d, t);
        }
    }

    // --- composite_overlay: InkProbability ---

    #[test]
    fn ink_prob_zero_is_transparent() {
        let px = composite_overlay(0.5, 0.0, OverlayType::InkProbability, 1.0, [1.0, 0.0, 0.0]);
        // alpha contribution from overlay = 0; output should equal base grey
        // alpha of overlay blend = 0, so R = 0 * 0 + 0.5 * 1.0 = 0.5
        assert!((px[0] - 0.5).abs() < 1e-5, "R should be base grey: {:?}", px);
        assert!((px[1] - 0.5).abs() < 1e-5, "G should be base grey: {:?}", px);
        assert!((px[2] - 0.5).abs() < 1e-5, "B should be base grey: {:?}", px);
    }

    #[test]
    fn ink_prob_one_fully_colored() {
        let color = [1.0_f32, 0.0, 0.0];
        let px = composite_overlay(0.0, 1.0, OverlayType::InkProbability, 1.0, color);
        // overlay_alpha = 1.0, inv = 0.0 → output = color
        assert!((px[0] - 1.0).abs() < 1e-5, "R should be 1.0: {:?}", px);
        assert!((px[1] - 0.0).abs() < 1e-5, "G should be 0.0: {:?}", px);
        assert!((px[2] - 0.0).abs() < 1e-5, "B should be 0.0: {:?}", px);
    }

    #[test]
    fn ink_prob_opacity_scales_blend() {
        let px_half = composite_overlay(0.0, 1.0, OverlayType::InkProbability, 0.5, [1.0, 0.0, 0.0]);
        // oa = 0.5, inv = 0.5, base = 0.0 → R = 1.0*0.5 + 0.0*0.5 = 0.5
        assert!((px_half[0] - 0.5).abs() < 1e-5, "half opacity: {:?}", px_half);
    }

    // --- composite_overlay: LabelMask ---

    #[test]
    fn label_mask_zero_is_transparent() {
        let px = composite_overlay(0.8, 0.0, OverlayType::LabelMask, 1.0, [0.0, 1.0, 0.0]);
        // alpha=0, so all channels = base grey 0.8
        assert!((px[0] - 0.8).abs() < 1e-5, "label 0 transparent: {:?}", px);
        assert!((px[1] - 0.8).abs() < 1e-5, "label 0 transparent: {:?}", px);
    }

    #[test]
    fn label_mask_nonzero_is_colored() {
        let color = [0.0_f32, 0.0, 1.0];
        let px = composite_overlay(0.0, 1.0, OverlayType::LabelMask, 1.0, color);
        // oa=1.0, inv=0.0 → output = color
        assert!((px[2] - 1.0).abs() < 1e-5, "label 1 blue: {:?}", px);
        assert!((px[0]).abs() < 1e-5, "label 1 not red: {:?}", px);
    }

    // --- OverlayChunk ---

    #[test]
    fn overlay_chunk_expected_bytes_float32() {
        let chunk = OverlayChunk {
            bytes: vec![0u8; 64 * 64 * 64 * 4],
            shape: [64, 64, 64],
            element_size: 4,
        };
        assert_eq!(chunk.expected_bytes(), 64 * 64 * 64 * 4);
        assert_eq!(chunk.element_count(), 64 * 64 * 64);
    }

    #[test]
    fn overlay_chunk_expected_bytes_uint8() {
        let chunk = OverlayChunk {
            bytes: vec![0u8; 32 * 32 * 32],
            shape: [32, 32, 32],
            element_size: 1,
        };
        assert_eq!(chunk.expected_bytes(), 32768);
    }

    // --- property tests ---

    proptest! {
        /// composite_overlay output is always in [0,1] for all types.
        #[test]
        fn prop_output_in_unit_interval(
            vol in 0.0f32..=1.0f32,
            ov  in 0.0f32..=1.0f32,
            opacity in 0.0f32..=1.0f32,
            cr in 0.0f32..=1.0f32,
            cg in 0.0f32..=1.0f32,
            cb in 0.0f32..=1.0f32,
        ) {
            for ot in [
                OverlayType::InkProbability,
                OverlayType::LabelMask,
                OverlayType::FiberDirection,
                OverlayType::Custom,
            ] {
                let px = composite_overlay(vol, ov, ot, opacity, [cr, cg, cb]);
                for &ch in &px {
                    prop_assert!(ch >= 0.0 && ch <= 1.0 + 1e-5, "channel out of range: {:?}", px);
                }
            }
        }

        /// InkProbability with opacity=0 → overlay contributes nothing → output = greyscale base.
        #[test]
        fn prop_zero_opacity_is_passthrough(vol in 0.0f32..=1.0f32, ov in 0.0f32..=1.0f32) {
            let px = composite_overlay(vol, ov, OverlayType::InkProbability, 0.0, [1.0, 0.0, 0.0]);
            let base = vol.clamp(0.0, 1.0);
            prop_assert!((px[0] - base).abs() < 1e-5);
            prop_assert!((px[1] - base).abs() < 1e-5);
            prop_assert!((px[2] - base).abs() < 1e-5);
        }

        /// OverlayInfo round-trips through MessagePack.
        #[test]
        fn prop_overlay_info_msgpack_roundtrip(
            id in "[a-z]{1,8}",
            x in 1u64..512,
            y in 1u64..512,
            z in 1u64..512,
        ) {
            let info = OverlayInfo {
                id: id.clone(),
                name: "test".into(),
                volume_id: "v1".into(),
                overlay_type: OverlayType::LabelMask,
                dtype: "uint8".into(),
                shape: [x, y, z],
                chunk_shape: [64, 64, 64],
            };
            let bytes = rmp_serde::to_vec(&info).unwrap();
            let decoded: OverlayInfo = rmp_serde::from_slice(&bytes).unwrap();
            prop_assert_eq!(decoded.id, info.id);
            prop_assert_eq!(decoded.shape, info.shape);
        }
    }
}
