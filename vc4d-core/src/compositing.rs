use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum CompositeMethod {
    Mean,
    Max,
    Min,
    AlphaBlend { opacity: f32 },
    BeerLambert { extinction: f32, emission: f32, ambient: f32 },
}

#[derive(Clone, Debug)]
pub struct CompositeParams {
    pub method: CompositeMethod,
    /// Number of layers in front of the surface.
    pub layers_front: u32,
    /// Number of layers behind the surface.
    pub layers_behind: u32,
    /// Spacing between layers in voxels.
    pub step: f32,
}

/// Composite multiple sample values along a normal direction into a single
/// value in [0, 1]. `samples` is ordered front-to-back.
///
/// Returns 0.0 for empty input.
#[inline(always)]
pub fn composite(samples: &[f32], params: &CompositeParams) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    match params.method {
        CompositeMethod::Mean => mean(samples),
        CompositeMethod::Max => max_intensity(samples),
        CompositeMethod::Min => min_intensity(samples),
        CompositeMethod::AlphaBlend { opacity } => alpha_blend(samples, opacity),
        CompositeMethod::BeerLambert { extinction, emission, ambient } => {
            beer_lambert(samples, extinction, emission, ambient)
        }
    }
}

#[inline(always)]
fn mean(samples: &[f32]) -> f32 {
    let sum: f32 = samples.iter().sum();
    sum / samples.len() as f32
}

#[inline(always)]
fn max_intensity(samples: &[f32]) -> f32 {
    samples.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
}

#[inline(always)]
fn min_intensity(samples: &[f32]) -> f32 {
    samples.iter().cloned().fold(f32::INFINITY, f32::min)
}

/// Front-to-back alpha compositing with constant per-layer opacity.
///
/// Each layer contributes `opacity` of its remaining transparency.
/// Accumulated colour starts at 0, accumulated alpha starts at 0.
/// `out = sum(sample[i] * opacity * (1 - alpha_acc)) for i in 0..n`
#[inline(always)]
fn alpha_blend(samples: &[f32], opacity: f32) -> f32 {
    let mut accumulated = 0.0_f32;
    let mut alpha_acc = 0.0_f32;

    for &s in samples {
        let remaining = 1.0 - alpha_acc;
        accumulated += s * opacity * remaining;
        alpha_acc += opacity * remaining;
        if alpha_acc >= 1.0 {
            break;
        }
    }
    accumulated.clamp(0.0, 1.0)
}

/// Beer-Lambert absorption model.
///
/// `I = ambient + emission * (1 - exp(-extinction * Σ samples))`
///
/// With zero extinction the exponential term vanishes and the result is
/// `ambient`, matching physical intuition (no absorption → no signal above
/// background).
#[inline(always)]
fn beer_lambert(samples: &[f32], extinction: f32, emission: f32, ambient: f32) -> f32 {
    let sum: f32 = samples.iter().sum();
    let result = ambient + emission * (1.0 - (-extinction * sum).exp());
    result.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(method: CompositeMethod) -> CompositeParams {
        CompositeParams { method, layers_front: 0, layers_behind: 0, step: 1.0 }
    }

    // --- basic correctness ---

    #[test]
    fn mean_of_three() {
        let p = params(CompositeMethod::Mean);
        let v = composite(&[0.0, 0.5, 1.0], &p);
        assert!((v - 0.5).abs() < 1e-6, "mean={v}");
    }

    #[test]
    fn max_mip() {
        let p = params(CompositeMethod::Max);
        let v = composite(&[0.1, 0.9, 0.3], &p);
        assert!((v - 0.9).abs() < 1e-6, "max={v}");
    }

    #[test]
    fn min_intensity() {
        let p = params(CompositeMethod::Min);
        let v = composite(&[0.1, 0.9, 0.3], &p);
        assert!((v - 0.1).abs() < 1e-6, "min={v}");
    }

    #[test]
    fn empty_samples_returns_zero() {
        for method in [
            CompositeMethod::Mean,
            CompositeMethod::Max,
            CompositeMethod::Min,
            CompositeMethod::AlphaBlend { opacity: 0.5 },
            CompositeMethod::BeerLambert { extinction: 1.0, emission: 1.0, ambient: 0.0 },
        ] {
            let v = composite(&[], &params(method));
            assert_eq!(v, 0.0, "method {:?} returned {v} for empty input", method);
        }
    }

    #[test]
    fn alpha_blend_converges_to_opaque_at_high_opacity() {
        // Many fully-bright samples at high opacity → result approaches 1.0.
        let p = params(CompositeMethod::AlphaBlend { opacity: 0.99 });
        let samples = vec![1.0_f32; 100];
        let v = composite(&samples, &p);
        assert!(v > 0.99, "expected near-opaque, got {v}");
    }

    #[test]
    fn alpha_blend_zero_opacity_returns_zero() {
        let p = params(CompositeMethod::AlphaBlend { opacity: 0.0 });
        let v = composite(&[1.0, 1.0, 1.0], &p);
        assert_eq!(v, 0.0);
    }

    #[test]
    fn alpha_blend_single_layer() {
        let opacity = 0.4_f32;
        let p = params(CompositeMethod::AlphaBlend { opacity });
        let v = composite(&[1.0], &p);
        assert!((v - opacity).abs() < 1e-6, "single layer: {v}");
    }

    #[test]
    fn beer_lambert_zero_extinction_equals_ambient() {
        let ambient = 0.2_f32;
        let p = params(CompositeMethod::BeerLambert {
            extinction: 0.0,
            emission: 1.0,
            ambient,
        });
        let v = composite(&[1.0, 1.0, 1.0], &p);
        // exp(-0 * sum) = 1, so emission term = 0, result = ambient.
        assert!((v - ambient).abs() < 1e-5, "zero extinction: {v}");
    }

    #[test]
    fn beer_lambert_high_extinction_saturates() {
        let p = params(CompositeMethod::BeerLambert {
            extinction: 100.0,
            emission: 1.0,
            ambient: 0.0,
        });
        let v = composite(&[1.0; 10], &p);
        // exp(-100*10) ≈ 0, so result ≈ ambient + emission = 1.0.
        assert!(v > 0.999, "high extinction should saturate, got {v}");
    }

    #[test]
    fn beer_lambert_clamps_to_one() {
        let p = params(CompositeMethod::BeerLambert {
            extinction: 1.0,
            emission: 2.0, // emission > 1 would exceed [0,1] without clamp
            ambient: 0.5,
        });
        let v = composite(&[1.0; 20], &p);
        assert!(v <= 1.0, "must be clamped to 1.0, got {v}");
    }

    #[test]
    fn single_sample_all_methods() {
        let s = 0.7_f32;
        assert!((composite(&[s], &params(CompositeMethod::Mean)) - s).abs() < 1e-6);
        assert!((composite(&[s], &params(CompositeMethod::Max)) - s).abs() < 1e-6);
        assert!((composite(&[s], &params(CompositeMethod::Min)) - s).abs() < 1e-6);
    }

    // --- property tests ---

    use proptest::prelude::*;

    proptest! {
        /// Mean is always in [min(samples), max(samples)].
        #[test]
        fn prop_mean_in_range(samples in prop::collection::vec(0.0f32..=1.0f32, 1..50)) {
            let p = params(CompositeMethod::Mean);
            let v = composite(&samples, &p);
            let lo = samples.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = samples.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            prop_assert!(v >= lo - 1e-5 && v <= hi + 1e-5, "mean={v} outside [{lo},{hi}]");
        }

        /// Max is always >= every sample.
        #[test]
        fn prop_max_is_max(samples in prop::collection::vec(0.0f32..=1.0f32, 1..50)) {
            let p = params(CompositeMethod::Max);
            let v = composite(&samples, &p);
            for &s in &samples {
                prop_assert!(v >= s - 1e-6, "max={v} < sample={s}");
            }
        }

        /// Min is always <= every sample.
        #[test]
        fn prop_min_is_min(samples in prop::collection::vec(0.0f32..=1.0f32, 1..50)) {
            let p = params(CompositeMethod::Min);
            let v = composite(&samples, &p);
            for &s in &samples {
                prop_assert!(v <= s + 1e-6, "min={v} > sample={s}");
            }
        }

        /// Alpha blend output is always in [0, 1].
        #[test]
        fn prop_alpha_blend_in_unit_interval(
            samples in prop::collection::vec(0.0f32..=1.0f32, 0..50),
            opacity in 0.0f32..=1.0f32,
        ) {
            let p = params(CompositeMethod::AlphaBlend { opacity });
            let v = composite(&samples, &p);
            prop_assert!(v >= 0.0 && v <= 1.0, "alpha_blend={v}");
        }

        /// Beer-Lambert output is always in [0, 1].
        #[test]
        fn prop_beer_lambert_in_unit_interval(
            samples in prop::collection::vec(0.0f32..=1.0f32, 0..50),
            extinction in 0.0f32..10.0f32,
            emission in 0.0f32..1.0f32,
            ambient in 0.0f32..1.0f32,
        ) {
            let p = params(CompositeMethod::BeerLambert { extinction, emission, ambient });
            let v = composite(&samples, &p);
            prop_assert!(v >= 0.0 && v <= 1.0, "beer_lambert={v}");
        }

        /// CompositeMethod round-trips through JSON.
        #[test]
        fn prop_method_json_roundtrip(
            extinction in 0.0f32..10.0f32,
            emission in 0.0f32..1.0f32,
            ambient in 0.0f32..1.0f32,
            opacity in 0.0f32..1.0f32,
        ) {
            for method in [
                CompositeMethod::Mean,
                CompositeMethod::Max,
                CompositeMethod::Min,
                CompositeMethod::AlphaBlend { opacity },
                CompositeMethod::BeerLambert { extinction, emission, ambient },
            ] {
                let json = serde_json::to_string(&method).unwrap();
                let decoded: CompositeMethod = serde_json::from_str(&json).unwrap();
                // Verify by running both on the same input.
                let samples = [0.2_f32, 0.5, 0.8];
                let p1 = params(method);
                let p2 = params(decoded);
                let v1 = composite(&samples, &p1);
                let v2 = composite(&samples, &p2);
                prop_assert!((v1 - v2).abs() < 1e-6, "roundtrip mismatch: {v1} vs {v2}");
            }
        }
    }
}
