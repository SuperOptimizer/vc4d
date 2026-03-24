// vc4d-render: wgpu-based rendering for native + WASM

pub mod colormap;
pub mod error;
pub mod gpu;
pub mod label_renderer;
pub mod overlay_renderer;
pub mod postprocess;
pub mod slice_renderer;
pub mod volume_renderer;

pub use colormap::{Colormap, available as colormaps_available, by_name as colormap_by_name,
                   create_colormap_texture};
pub use error::RenderError;
pub use gpu::create_device;
pub use label_renderer::{LabelRenderer, LabelParams};
pub use overlay_renderer::{OverlayRenderer, OverlayVertex};
pub use postprocess::{PostProcessPipeline, PostProcessParams};
pub use slice_renderer::{SliceDtype, SliceRenderParams, SliceRenderer};
pub use volume_renderer::{Camera, RenderMode, VolumeRenderParams, VolumeRenderer};
