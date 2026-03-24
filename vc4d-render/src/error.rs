use thiserror::Error;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("failed to request wgpu adapter")]
    NoAdapter,

    #[error("wgpu device request failed: {0}")]
    DeviceRequest(#[from] wgpu::RequestDeviceError),

    #[error("unsupported dtype: {0}")]
    UnsupportedDtype(String),

    #[error("slice data length {actual} does not match expected {expected} for {width}x{height} {dtype}")]
    DataSizeMismatch {
        actual: usize,
        expected: usize,
        width: u32,
        height: u32,
        dtype: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_adapter_message() {
        let e = RenderError::NoAdapter;
        assert_eq!(e.to_string(), "failed to request wgpu adapter");
    }

    #[test]
    fn unsupported_dtype_message() {
        let e = RenderError::UnsupportedDtype("f64".into());
        assert_eq!(e.to_string(), "unsupported dtype: f64");
    }

    #[test]
    fn data_size_mismatch_message() {
        let e = RenderError::DataSizeMismatch {
            actual: 10,
            expected: 32,
            width: 4,
            height: 4,
            dtype: "U16".into(),
        };
        let msg = e.to_string();
        assert!(msg.contains("10"), "actual missing: {msg}");
        assert!(msg.contains("32"), "expected missing: {msg}");
        assert!(msg.contains("4x4"), "dims missing: {msg}");
    }
}
