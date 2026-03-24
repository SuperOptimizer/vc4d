/// A numeric type that can participate in the C3D codec pipeline.
///
/// All internal transforms use f64. This trait provides lossless
/// conversion to/from f64 and the range bounds needed for normalization.
pub trait C3dElement: Copy + bytemuck::Pod + 'static {
    /// Lossless (or widening) conversion to f64 for arithmetic.
    fn to_f64(self) -> f64;
    /// Convert an f64 back to this type with correct rounding.
    /// For unsigned integers: clamp then `(v + 0.5).floor()` (round-half-up).
    /// For signed integers: clamp then `.round()`.
    /// For f32: saturating cast.
    fn from_f64(v: f64) -> Self;
    fn zero() -> Self;
    /// Maximum representable value as f64 (e.g. 255.0 for u8).
    fn max_val() -> f64;
    /// Minimum representable value as f64 (0.0 for unsigned, −32768.0 for i16, …).
    fn min_val() -> f64;
    /// Dtype tag written into the compressed header.
    fn dtype_tag() -> u8;
}

macro_rules! impl_uint {
    ($t:ty, $tag:expr, $max:expr) => {
        impl C3dElement for $t {
            #[inline] fn to_f64(self) -> f64 { self as f64 }
            #[inline] fn from_f64(v: f64) -> Self {
                let clamped = v.clamp(0.0, $max as f64);
                // round-half-away-from-zero for unsigned
                (clamped + 0.5).floor() as $t
            }
            #[inline] fn zero() -> Self { 0 }
            #[inline] fn max_val() -> f64 { $max as f64 }
            #[inline] fn min_val() -> f64 { 0.0 }
            #[inline] fn dtype_tag() -> u8 { $tag }
        }
    };
}

macro_rules! impl_sint {
    ($t:ty, $tag:expr, $min:expr, $max:expr) => {
        impl C3dElement for $t {
            #[inline] fn to_f64(self) -> f64 { self as f64 }
            #[inline] fn from_f64(v: f64) -> Self {
                v.clamp($min as f64, $max as f64).round() as $t
            }
            #[inline] fn zero() -> Self { 0 }
            #[inline] fn max_val() -> f64 { $max as f64 }
            #[inline] fn min_val() -> f64 { $min as f64 }
            #[inline] fn dtype_tag() -> u8 { $tag }
        }
    };
}

impl_uint!(u8,  0, u8::MAX);
impl_uint!(u16, 1, u16::MAX);
impl_uint!(u32, 2, u32::MAX);
impl_sint!(i8,  3, i8::MIN,  i8::MAX);
impl_sint!(i16, 4, i16::MIN, i16::MAX);
impl_sint!(i32, 5, i32::MIN, i32::MAX);

impl C3dElement for f32 {
    #[inline] fn to_f64(self) -> f64 { self as f64 }
    #[inline] fn from_f64(v: f64) -> Self { v as f32 }
    #[inline] fn zero() -> Self { 0.0 }
    #[inline] fn max_val() -> f64 { f32::MAX as f64 }
    #[inline] fn min_val() -> f64 { f32::MIN as f64 }
    #[inline] fn dtype_tag() -> u8 { 6 }
}

/// Return the `C3dElement` dtype tag without a value — static dispatch helper.
pub fn dtype_tag_of<T: C3dElement>() -> u8 {
    T::dtype_tag()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u8_roundtrip() {
        assert_eq!(u8::from_f64(0.0), 0u8);
        assert_eq!(u8::from_f64(255.0), 255u8);
        assert_eq!(u8::from_f64(127.4), 127u8); // floor(127.4+0.5)=127
        assert_eq!(u8::from_f64(127.5), 128u8); // floor(127.5+0.5)=128
        assert_eq!(u8::from_f64(-1.0), 0u8);    // clamped
        assert_eq!(u8::from_f64(300.0), 255u8); // clamped
    }

    #[test]
    fn i16_roundtrip() {
        assert_eq!(i16::from_f64(0.0), 0i16);
        assert_eq!(i16::from_f64(-1.5), -2i16); // round(-1.5) = -2
        assert_eq!(i16::from_f64(1.5), 2i16);   // round(1.5) = 2
        assert_eq!(i16::from_f64(32767.6), i16::MAX);
    }

    #[test]
    fn f32_passthrough() {
        assert_eq!(f32::from_f64(1.5f64), 1.5f32);
    }
}
