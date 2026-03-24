// vc4d-client: WASM browser client

mod fetch;
pub mod adaptive;
pub mod autosave;
pub mod keybinds;
pub mod sync;

use wasm_bindgen::prelude::*;

use vc4d_render::{SliceDtype, SliceRenderParams, SliceRenderer};
use vc4d_render::slice_renderer::UploadWorkspace;

/// Current loaded slice data.
struct SliceData {
    data: Vec<u8>,
    width: u32,
    height: u32,
    dtype: SliceDtype,
}

/// Map the wire dtype byte (0 = U8, 1 = U16) to a `SliceDtype`.
/// Returns `None` for unknown values — pure function, no WASM calls.
pub(crate) fn parse_dtype(dtype: u8) -> Option<SliceDtype> {
    match dtype {
        0 => Some(SliceDtype::U8),
        1 => Some(SliceDtype::U16),
        _ => None,
    }
}

/// The main viewer handle exposed to TypeScript.
#[wasm_bindgen]
pub struct Viewer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    slice_renderer: SliceRenderer,
    upload_ws: UploadWorkspace,
    params: SliceRenderParams,
    current_slice: Option<SliceData>,
}

/// Initialize the viewer on a canvas element.
/// Called once from TypeScript when the app loads.
#[wasm_bindgen]
pub async fn init_viewer(canvas_id: &str) -> Result<Viewer, JsValue> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = canvas_id;
        return Err(JsValue::from_str("init_viewer only available on WASM"));
    }

    #[cfg(target_arch = "wasm32")]
    {
        use web_sys::HtmlCanvasElement;

        let window = web_sys::window().unwrap();
        let document = window.document().unwrap();
        let canvas: HtmlCanvasElement = document
            .get_element_by_id(canvas_id)
            .ok_or_else(|| JsValue::from_str(&format!("canvas #{canvas_id} not found")))?
            .dyn_into()?;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| JsValue::from_str(&format!("create_surface: {e}")))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|_| JsValue::from_str("no WebGPU adapter available"))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vc4d-client device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
                ..Default::default()
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("request_device: {e}")))?;

        let width = canvas.width();
        let height = canvas.height();

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let slice_renderer = SliceRenderer::new(&device, &queue, surface_format);

        Ok(Viewer {
            device,
            queue,
            surface,
            surface_config,
            slice_renderer,
            upload_ws: UploadWorkspace::new(),
            params: SliceRenderParams::default(),
            current_slice: None,
        })
    }
}

#[wasm_bindgen]
impl Viewer {
    /// Update window/level.
    pub fn set_window(&mut self, center: f32, width: f32) {
        self.params.window_center = center;
        self.params.window_width = width;
    }

    /// Update pan.
    pub fn set_pan(&mut self, x: f32, y: f32) {
        self.params.pan_x = x;
        self.params.pan_y = y;
    }

    /// Update zoom.
    pub fn set_zoom(&mut self, zoom: f32) {
        self.params.zoom = zoom;
    }

    /// Load a slice from raw bytes (called after fetch from server).
    /// `dtype`: 0 = U8, 1 = U16.
    pub fn load_slice(&mut self, data: &[u8], width: u32, height: u32, dtype: u8) -> Result<(), JsValue> {
        let slice_dtype = parse_dtype(dtype)
            .ok_or_else(|| JsValue::from_str(&format!("unknown dtype: {dtype}")))?;

        self.slice_renderer
            .upload_slice(&self.device, &self.queue, data, width, height, slice_dtype, &mut self.upload_ws)
            .map_err(|e| JsValue::from_str(&format!("upload_slice: {e}")))?;

        self.current_slice = Some(SliceData {
            data: data.to_vec(),
            width,
            height,
            dtype: slice_dtype,
        });

        Ok(())
    }

    /// Render the current state to the canvas.
    pub fn render(&mut self) -> Result<(), JsValue> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Timeout => {
                return Err(JsValue::from_str("surface timeout"))
            }
            wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
            wgpu::CurrentSurfaceTexture::Outdated
            | wgpu::CurrentSurfaceTexture::Lost
            | wgpu::CurrentSurfaceTexture::Validation => {
                self.surface.configure(&self.device, &self.surface_config);
                return Ok(());
            }
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vc4d frame"),
        });

        self.slice_renderer.render(&mut encoder, &view, &self.params, &self.queue);

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();

        Ok(())
    }

    /// Resize the canvas surface.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- dtype parsing ---
    // parse_dtype returns JsValue errors which panic on non-wasm32 if inspected,
    // so we only test the Ok paths and is_err() natively; message inspection is
    // wasm32-only.

    #[test]
    fn parse_dtype_u8() {
        assert!(matches!(parse_dtype(0), Some(SliceDtype::U8)));
    }

    #[test]
    fn parse_dtype_u16() {
        assert!(matches!(parse_dtype(1), Some(SliceDtype::U16)));
    }

    #[test]
    fn parse_dtype_invalid_returns_none() {
        assert!(parse_dtype(2).is_none());
        assert!(parse_dtype(255).is_none());
    }

    #[test]
    fn parse_dtype_boundary() {
        // 0 and 1 are the only valid values.
        assert!(parse_dtype(0).is_some());
        assert!(parse_dtype(1).is_some());
        assert!(parse_dtype(2).is_none());
    }

    // --- SliceRenderParams defaults ---

    #[test]
    fn slice_render_params_default_zoom_is_one() {
        assert_eq!(SliceRenderParams::default().zoom, 1.0);
    }

    #[test]
    fn slice_render_params_default_pan_is_zero() {
        let p = SliceRenderParams::default();
        assert_eq!(p.pan_x, 0.0);
        assert_eq!(p.pan_y, 0.0);
    }

    #[test]
    fn slice_render_params_window_defaults_full_range() {
        let p = SliceRenderParams::default();
        // Default window should span the u16 range (0–65535).
        assert!(p.window_width > 0.0);
        assert!(p.window_center > 0.0);
    }
}
