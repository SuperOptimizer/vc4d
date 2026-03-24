use crate::error::RenderError;

/// Request a wgpu adapter and device with default limits.
///
/// On native this selects a high-performance GPU if available.
/// On WASM this connects to the browser WebGPU backend.
pub async fn create_device() -> Result<(wgpu::Device, wgpu::Queue), RenderError> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .map_err(|_e| RenderError::NoAdapter)?;

    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vc4d-render device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            },
        )
        .await?;

    Ok((device, queue))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies `create_device` is async and returns the right type.
    /// This is a compile-time check only; the test body is skipped to avoid
    /// requiring GPU hardware in CI.
    #[allow(dead_code)]
    fn _assert_create_device_signature() {
        // If this compiles, the signature is correct.
        let _: std::pin::Pin<Box<dyn std::future::Future<Output = Result<(wgpu::Device, wgpu::Queue), RenderError>>>> =
            Box::pin(create_device());
    }

    /// Smoke test: create_device does not panic synchronously (the async poll is not driven).
    #[test]
    fn create_device_future_is_constructible() {
        let _fut = create_device();
        // If we get here, the future was constructed without a panic.
    }
}
