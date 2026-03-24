use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use clap::Parser;
use egui_wgpu::{RendererOptions, ScreenDescriptor};
use vc4d_core::approval::ApprovalMask;
use vc4d_core::chunk::{ChunkKey, ChunkStore, ZarrsChunkStore};
use vc4d_core::surface::{EditHistory, SegmentationTool, Surface, SurfaceEdit, Vec3, WorldPos};
use vc4d_core::surface_io;
use vc4d_core::tools::{BrushTool, LineTool, PushPullTool, find_nearest_vertex};
use vc4d_core::volume::{Volume, VolumeInfo, open_volume};
use winit::application::ApplicationHandler;
use winit::event::{MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "vc4d-desktop", about = "Volume cartographer desktop viewer")]
struct Args {
    /// Path to zarr volume or volpkg directory
    path: Option<PathBuf>,
    /// Path to surface directory (tifxyz: x.tif/y.tif/z.tif/meta.json, or surface.bin)
    #[arg(long)]
    surface: Option<PathBuf>,
    /// Server URL to connect to (alternative to local path)
    #[arg(long)]
    server: Option<String>,
}

fn main() -> anyhow::Result<()> {
    env_logger::init();
    let args = Args::parse();
    let event_loop = EventLoop::new()?;
    let mut app = App::new(args);
    event_loop.run_app(&mut app)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tool state
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq)]
enum ActiveTool {
    None,
    Brush { radius: f32, sigma: f32 },
    Line { radius: f32, sigma: f32 },
    PushPull { radius: f32, sigma: f32, step: f32 },
    Approval { radius: f32, approve: bool },
}

impl ActiveTool {
    fn name(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Brush { .. } => "Brush",
            Self::Line { .. } => "Line",
            Self::PushPull { .. } => "Push/Pull",
            Self::Approval { .. } => "Approval",
        }
    }

    fn radius(&self) -> f32 {
        match self {
            Self::None => 10.0,
            Self::Brush { radius, .. } => *radius,
            Self::Line { radius, .. } => *radius,
            Self::PushPull { radius, .. } => *radius,
            Self::Approval { radius, .. } => *radius,
        }
    }

    fn with_radius(self, r: f32) -> Self {
        match self {
            Self::Brush { sigma, .. } => Self::Brush { radius: r, sigma },
            Self::Line { sigma, .. } => Self::Line { radius: r, sigma },
            Self::PushPull { sigma, step, .. } => Self::PushPull { radius: r, sigma, step },
            Self::Approval { approve, .. } => Self::Approval { radius: r, approve },
            Self::None => Self::None,
        }
    }
}

// ---------------------------------------------------------------------------
// Surface state
// ---------------------------------------------------------------------------

struct SurfaceState {
    surface: Surface,
    history: EditHistory,
    approval: ApprovalMask,
    /// Internal tool driver — rebuilt when ActiveTool changes.
    tool_driver: ToolDriver,
    /// Currently mid-stroke pending edits (accumulated during drag).
    stroke_edits: Vec<SurfaceEdit>,
}

/// Wraps the concrete tool implementations so we don't need dyn Trait.
enum ToolDriver {
    Brush(BrushTool),
    Line(LineTool),
    PushPull(PushPullTool),
    Approval { radius: u32, approve: bool },
    None,
}

impl SurfaceState {
    fn open(path: &std::path::Path) -> anyhow::Result<Self> {
        let surface = if path.join("x.tif").exists() {
            surface_io::tifxyz::load(path)
                .map_err(|e| anyhow::anyhow!("tifxyz load failed: {e}"))?
        } else if path.join("surface.bin").exists() {
            let bytes = std::fs::read(path.join("surface.bin"))?;
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("surface").to_string();
            surface_io::from_binary(&bytes, name.clone(), name)
                .map_err(|e| anyhow::anyhow!("binary surface load failed: {e}"))?
        } else {
            anyhow::bail!("no surface found at {:?} (expected x.tif or surface.bin)", path);
        };

        let (rows, cols) = (surface.rows(), surface.cols());
        Ok(Self {
            surface,
            history: EditHistory::new(),
            approval: ApprovalMask::new(rows, cols),
            tool_driver: ToolDriver::None,
            stroke_edits: Vec::new(),
        })
    }

    fn valid_vertex_count(&self) -> usize {
        self.surface.grid.iter().filter(|v| v.is_some()).count()
    }

    fn sync_driver(&mut self, tool: &ActiveTool) {
        self.tool_driver = match tool {
            ActiveTool::Brush { radius, sigma } => ToolDriver::Brush(BrushTool::new(*radius, *sigma)),
            ActiveTool::Line { radius, sigma } => ToolDriver::Line(LineTool::new(*radius, *sigma)),
            ActiveTool::PushPull { radius, sigma, step } => {
                ToolDriver::PushPull(PushPullTool::new(*radius, *sigma, *step))
            }
            ActiveTool::Approval { radius, approve } => {
                ToolDriver::Approval { radius: *radius as u32, approve: *approve }
            }
            ActiveTool::None => ToolDriver::None,
        };
    }

    fn pointer_down(&mut self, world: WorldPos) {
        let edits = match &mut self.tool_driver {
            ToolDriver::Brush(t) => t.on_pointer_down(world, &self.surface),
            ToolDriver::Line(t) => t.on_pointer_down(world, &self.surface),
            ToolDriver::PushPull(t) => t.on_pointer_down(world, &self.surface),
            ToolDriver::Approval { .. } => Vec::new(),
            ToolDriver::None => Vec::new(),
        };
        self.stroke_edits.extend(edits);
    }

    fn pointer_move(&mut self, world: WorldPos) {
        let edits = match &mut self.tool_driver {
            ToolDriver::Brush(t) => t.on_pointer_move(world, &self.surface),
            ToolDriver::Line(t) => t.on_pointer_move(world, &self.surface),
            ToolDriver::PushPull(t) => t.on_pointer_move(world, &self.surface),
            ToolDriver::Approval { radius, approve } => {
                if let Some((r, c)) = find_nearest_vertex(&self.surface, world) {
                    if *approve {
                        self.approval.approve_region(r, c, *radius);
                    } else {
                        self.approval.invalidate_region(r, c, *radius);
                    }
                }
                Vec::new()
            }
            ToolDriver::None => Vec::new(),
        };
        if !edits.is_empty() {
            self.surface.apply_edits(&edits);
            self.stroke_edits.extend(edits);
        }
    }

    fn pointer_up(&mut self, world: WorldPos) {
        // LineTool needs finish() to get the final edits.
        let final_edits = match &mut self.tool_driver {
            ToolDriver::Line(t) => t.finish(world, &self.surface),
            ToolDriver::Brush(t) => t.on_pointer_up(),
            ToolDriver::PushPull(t) => t.on_pointer_up(),
            ToolDriver::Approval { .. } | ToolDriver::None => Vec::new(),
        };
        if !final_edits.is_empty() {
            self.surface.apply_edits(&final_edits);
            self.stroke_edits.extend(final_edits);
        }
        if !self.stroke_edits.is_empty() {
            self.history.push(std::mem::take(&mut self.stroke_edits));
        }
    }

    fn undo(&mut self) {
        if let Some(edits) = self.history.undo() {
            // Reverse: apply inverse edits.  For Displace, negate offsets.
            let inverse: Vec<SurfaceEdit> = edits
                .iter()
                .map(|e| match e {
                    SurfaceEdit::Displace { vertices, offsets, falloff } => {
                        SurfaceEdit::Displace {
                            vertices: vertices.clone(),
                            offsets: offsets.iter().map(|&[x, y, z]| [-x, -y, -z]).collect(),
                            falloff: falloff.clone(),
                        }
                    }
                    SurfaceEdit::SetMask { vertices, value } => SurfaceEdit::SetMask {
                        vertices: vertices.clone(),
                        value: !value,
                    },
                })
                .collect();
            self.surface.apply_edits(&inverse);
        }
    }

    fn redo(&mut self) {
        if let Some(edits) = self.history.redo() {
            self.surface.apply_edits(&edits);
        }
    }
}

// ---------------------------------------------------------------------------
// Volume state
// ---------------------------------------------------------------------------

struct VolumeState {
    info: VolumeInfo,
    store: ZarrsChunkStore,
    cached_slice: Option<(u64, f32, f32, egui::TextureHandle)>,
    last_chunk_count: usize,
}

impl VolumeState {
    fn open(path: &std::path::Path) -> anyhow::Result<Self> {
        let vol: Volume = open_volume(path)?;
        let store = ZarrsChunkStore::open(path)?;
        Ok(Self { info: vol.info, store, cached_slice: None, last_chunk_count: 0 })
    }

    fn ensure_slice(&mut self, slice_z: u64, wc: f32, ww: f32, ctx: &egui::Context) {
        if let Some((z, c, w, _)) = &self.cached_slice {
            if *z == slice_z && (*c - wc).abs() < 0.5 && (*w - ww).abs() < 0.5 {
                return;
            }
        }
        let cs = self.info.chunk_shape;
        // Auto-select pyramid level to stay within 2048px (egui texture limit).
        let max_tex = 2048u64;
        let mut level: u8 = 0;
        let mut lshape = self.info.shape;
        while (lshape[1] > max_tex || lshape[2] > max_tex) && level < self.info.num_levels.saturating_sub(1) {
            level += 1;
            lshape = [
                self.info.shape[0] >> level,
                self.info.shape[1] >> level,
                self.info.shape[2] >> level,
            ];
        }
        let width_px = lshape[2] as u32;
        let height_px = lshape[1] as u32;
        let scale = 1u64 << level;
        let scaled_z = slice_z / scale;
        let chunk_z_idx = (scaled_z / cs[0] as u64) as u32;
        let z_within = (scaled_z % cs[0] as u64) as u32;
        let chunks_y = height_px.div_ceil(cs[1]);
        let chunks_x = width_px.div_ceil(cs[2]);
        let lo = wc - ww * 0.5;
        let range = ww.max(1.0);
        let mut pixels = vec![egui::Color32::BLACK; (width_px * height_px) as usize];
        let mut cnt = 0usize;
        for cy in 0..chunks_y {
            for cx in 0..chunks_x {
                let key = ChunkKey { level, z: chunk_z_idx, y: cy, x: cx };
                let Some(chunk) = self.store.get(key) else { continue };
                cnt += 1;
                let chy = chunk.shape[1];
                let chx = chunk.shape[2];
                let base_y = cy * cs[1];
                let base_x = cx * cs[2];
                let out_y = chy.min(height_px.saturating_sub(base_y));
                let out_x = chx.min(width_px.saturating_sub(base_x));
                let elem = chunk.element_size as usize;
                for py in 0..out_y {
                    for px in 0..out_x {
                        let vi = (z_within as usize * chy as usize * chx as usize
                            + py as usize * chx as usize
                            + px as usize)
                            * elem;
                        if vi + elem > chunk.bytes.len() { continue; }
                        let raw: f32 = match elem {
                            1 => chunk.bytes[vi] as f32,
                            2 => u16::from_le_bytes([chunk.bytes[vi], chunk.bytes[vi + 1]]) as f32,
                            4 => f32::from_le_bytes(
                                chunk.bytes[vi..vi + 4].try_into().unwrap_or([0; 4]),
                            ),
                            _ => chunk.bytes[vi] as f32,
                        };
                        let t = ((raw - lo) / range).clamp(0.0, 1.0);
                        pixels[((base_y + py) * width_px + (base_x + px)) as usize] =
                            egui::Color32::from_gray((t * 255.0) as u8);
                    }
                }
            }
        }
        self.last_chunk_count = cnt;
        let img = egui::ColorImage {
            size: [width_px as usize, height_px as usize],
            pixels,
            source_size: egui::Vec2::new(width_px as f32, height_px as f32),
        };
        let h = ctx.load_texture("volume_slice", img, egui::TextureOptions::LINEAR);
        self.cached_slice = Some((slice_z, wc, ww, h));
    }

    fn texture(&self) -> Option<&egui::TextureHandle> {
        self.cached_slice.as_ref().map(|(_, _, _, h)| h)
    }
}

// ---------------------------------------------------------------------------
// UI mutation commands
// ---------------------------------------------------------------------------

#[derive(Default)]
struct UiMutations {
    new_slice: Option<u64>,
    new_center: Option<f32>,
    new_width: Option<f32>,
    new_zoom: Option<f32>,
    new_tool: Option<ActiveTool>,
    new_radius: Option<f32>,
    wl_drag_started: bool,
    wl_drag_delta: Option<(f32, f32)>,
    tool_pointer_down: Option<egui::Pos2>,
    tool_pointer_move: Option<egui::Pos2>,
    tool_pointer_up: Option<egui::Pos2>,
    load_surface_path: Option<PathBuf>,
    undo: bool,
    redo: bool,
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

struct App {
    volume_path: Option<PathBuf>,
    surface_path: Option<PathBuf>,
    #[allow(dead_code)]
    server_url: Option<String>,
    state: Option<AppState>,
}

impl App {
    fn new(args: Args) -> Self {
        Self {
            volume_path: args.path,
            surface_path: args.surface,
            server_url: args.server,
            state: None,
        }
    }
}

struct AppState {
    window: Arc<Window>,
    gpu: GpuState,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    current_slice: u64,
    window_center: f32,
    window_width: f32,
    zoom: f32,
    volume: Option<VolumeState>,
    surface: Option<SurfaceState>,
    active_tool: ActiveTool,
    /// Image rect on screen (set during draw, used to map mouse → texture coords).
    image_rect: Option<egui::Rect>,
    drag_start_center: f32,
    drag_start_width: f32,
}

// ---------------------------------------------------------------------------
// GPU state
// ---------------------------------------------------------------------------

struct GpuState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

impl GpuState {
    fn new(window: Arc<Window>) -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance.create_surface(Arc::clone(&window))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .context("no wgpu adapter found")?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vc4d-desktop"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
                experimental_features: Default::default(),
                trace: Default::default(),
            },
        ))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().find(|f| f.is_srgb()).copied().unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        Ok(Self { device, queue, surface, config })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 { return; }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }
}

// ---------------------------------------------------------------------------
// ApplicationHandler
// ---------------------------------------------------------------------------

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() { return; }

        let window_attrs = Window::default_attributes()
            .with_title("vc4d — Volume Cartographer Desktop")
            .with_inner_size(winit::dpi::LogicalSize::new(1280u32, 800u32));
        let window = Arc::new(
            event_loop.create_window(window_attrs).expect("failed to create window"),
        );

        let gpu = GpuState::new(Arc::clone(&window)).expect("failed to init wgpu");
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(), egui::ViewportId::ROOT, &window,
            Some(window.scale_factor() as f32), None, None,
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, gpu.config.format, RendererOptions::default());

        let volume = self.volume_path.as_deref().and_then(|p| {
            match VolumeState::open(p) {
                Ok(v) => { log::info!("opened '{}' {:?} {}", v.info.name, v.info.shape, v.info.dtype); Some(v) }
                Err(e) => { log::warn!("volume: {e}"); None }
            }
        });

        let surface = self.surface_path.as_deref().and_then(|p| {
            match SurfaceState::open(p) {
                Ok(s) => { log::info!("loaded surface '{}' {}×{}", s.surface.name, s.surface.rows(), s.surface.cols()); Some(s) }
                Err(e) => { log::warn!("surface: {e}"); None }
            }
        });

        let (center, width) = match volume.as_ref().map(|v| v.info.dtype.as_str()) {
            Some("uint8") => (127.5_f32, 255.0_f32),
            _ => (32767.5_f32, 65535.0_f32),
        };

        self.state = Some(AppState {
            window,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            current_slice: 0,
            window_center: center,
            window_width: width,
            zoom: 1.0,
            volume,
            surface,
            active_tool: ActiveTool::Brush { radius: 10.0, sigma: 5.0 },
            image_rect: None,
            drag_start_center: center,
            drag_start_width: width,
        });

        log::info!("window ready");
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else { return };
        let response = state.egui_state.on_window_event(&state.window, &event);
        if response.consumed { return; }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                state.gpu.resize(size.width, size.height);
                state.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event: key, .. } => {
                use winit::keyboard::{Key, NamedKey};
                if key.state == winit::event::ElementState::Pressed {
                    let depth = state.volume.as_ref().map(|v| v.info.shape[0]).unwrap_or(1000);
                    let ctrl = key.location == winit::keyboard::KeyLocation::Standard;
                    let _ = ctrl; // modifiers handled via egui input below
                    match key.logical_key.as_ref() {
                        Key::Named(NamedKey::ArrowUp) | Key::Character("k") => {
                            state.current_slice = state.current_slice.saturating_add(1).min(depth - 1);
                            invalidate_volume_cache(state);
                            state.window.request_redraw();
                        }
                        Key::Named(NamedKey::ArrowDown) | Key::Character("j") => {
                            state.current_slice = state.current_slice.saturating_sub(1);
                            invalidate_volume_cache(state);
                            state.window.request_redraw();
                        }
                        Key::Character("b") => {
                            state.active_tool = ActiveTool::Brush { radius: state.active_tool.radius(), sigma: 5.0 };
                            sync_tool_driver(state);
                        }
                        Key::Character("l") => {
                            state.active_tool = ActiveTool::Line { radius: state.active_tool.radius(), sigma: 5.0 };
                            sync_tool_driver(state);
                        }
                        Key::Character("p") => {
                            state.active_tool = ActiveTool::PushPull { radius: state.active_tool.radius(), sigma: 5.0, step: 1.0 };
                            sync_tool_driver(state);
                        }
                        Key::Character("a") => {
                            state.active_tool = ActiveTool::Approval { radius: state.active_tool.radius(), approve: true };
                            sync_tool_driver(state);
                        }
                        Key::Character("[") => {
                            let r = (state.active_tool.radius() - 2.0).max(1.0);
                            state.active_tool = state.active_tool.clone().with_radius(r);
                            sync_tool_driver(state);
                        }
                        Key::Character("]") => {
                            let r = (state.active_tool.radius() + 2.0).min(200.0);
                            state.active_tool = state.active_tool.clone().with_radius(r);
                            sync_tool_driver(state);
                        }
                        Key::Named(NamedKey::Escape) => event_loop.exit(),
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 20.0,
                };
                let depth = state.volume.as_ref().map(|v| v.info.shape[0]).unwrap_or(1000);
                if lines > 0.0 {
                    state.current_slice = state.current_slice.saturating_add(lines.abs() as u64).min(depth - 1);
                } else {
                    state.current_slice = state.current_slice.saturating_sub(lines.abs() as u64);
                }
                invalidate_volume_cache(state);
                state.window.request_redraw();
            }
            WindowEvent::RedrawRequested => redraw(state),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

fn invalidate_volume_cache(state: &mut AppState) {
    if let Some(vol) = state.volume.as_mut() {
        vol.cached_slice = None;
    }
}

fn sync_tool_driver(state: &mut AppState) {
    if let Some(surf) = state.surface.as_mut() {
        surf.sync_driver(&state.active_tool);
    }
}

// ---------------------------------------------------------------------------
// Render
// ---------------------------------------------------------------------------

fn redraw(state: &mut AppState) {
    if let Some(vol) = state.volume.as_mut() {
        vol.ensure_slice(state.current_slice, state.window_center, state.window_width, &state.egui_ctx);
    }

    let output = match state.gpu.surface.get_current_texture() {
        Ok(t) => t,
        Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
            let size = state.window.inner_size();
            state.gpu.resize(size.width, size.height);
            return;
        }
        Err(e) => { log::warn!("surface error: {e}"); return; }
    };

    let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());

    let snap = UiSnapshot {
        current_slice: state.current_slice,
        window_center: state.window_center,
        window_width: state.window_width,
        zoom: state.zoom,
        vol_info: state.volume.as_ref().map(|v| v.info.clone()),
        tex_id: state.volume.as_ref().and_then(|v| v.texture()).map(|h| h.id()),
        last_chunk_count: state.volume.as_ref().map(|v| v.last_chunk_count).unwrap_or(0),
        active_tool: state.active_tool.clone(),
        surf_name: state.surface.as_ref().map(|s| s.surface.name.clone()),
        surf_dims: state.surface.as_ref().map(|s| (s.surface.rows(), s.surface.cols())),
        surf_valid: state.surface.as_ref().map(|s| s.valid_vertex_count()),
        can_undo: state.surface.as_ref().map_or(false, |s| s.history.can_undo()),
        can_redo: state.surface.as_ref().map_or(false, |s| s.history.can_redo()),
    };

    let raw_input = state.egui_state.take_egui_input(&state.window);
    let mut mutations = UiMutations::default();
    let full_output = state.egui_ctx.run(raw_input, |ctx| {
        // Check Ctrl+Z / Ctrl+Shift+Z inside egui (works alongside winit events).
        ctx.input(|i| {
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                if i.modifiers.shift { mutations.redo = true; } else { mutations.undo = true; }
            }
        });
        draw_ui(ctx, &snap, &mut mutations);
    });
    state.egui_state.handle_platform_output(&state.window, full_output.platform_output.clone());

    apply_mutations(state, mutations);

    let mut encoder = state.gpu.device.create_command_encoder(
        &wgpu::CommandEncoderDescriptor { label: Some("frame") },
    );
    {
        let _rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bg"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.05, b: 0.05, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
    }

    let screen = ScreenDescriptor {
        size_in_pixels: [state.gpu.config.width, state.gpu.config.height],
        pixels_per_point: state.egui_ctx.pixels_per_point(),
    };
    let tris = state.egui_ctx.tessellate(full_output.shapes, screen.pixels_per_point);
    for (id, delta) in &full_output.textures_delta.set {
        state.egui_renderer.update_texture(&state.gpu.device, &state.gpu.queue, *id, delta);
    }
    state.egui_renderer.update_buffers(&state.gpu.device, &state.gpu.queue, &mut encoder, &tris, &screen);
    {
        let mut rp = encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            })
            .forget_lifetime();
        state.egui_renderer.render(&mut rp, &tris, &screen);
    }
    for id in &full_output.textures_delta.free { state.egui_renderer.free_texture(id); }
    state.gpu.queue.submit(std::iter::once(encoder.finish()));
    output.present();
}

/// Convert a screen position (inside the image rect) to a WorldPos by finding
/// the nearest surface vertex whose projected x,y is closest to the texel coords.
fn screen_to_world(
    pos: egui::Pos2,
    image_rect: egui::Rect,
    vol_info: &VolumeInfo,
    slice_z: u64,
    surf: &Surface,
) -> Option<WorldPos> {
    // Map screen pos → texel coords.
    let tx = (pos.x - image_rect.min.x) / image_rect.width() * vol_info.shape[2] as f32;
    let ty = (pos.y - image_rect.min.y) / image_rect.height() * vol_info.shape[1] as f32;
    let world_approx = Vec3::new(tx, ty, slice_z as f32);

    // Find the vertex whose 3D position is closest to the approximate world point.
    let result = find_nearest_vertex(surf, WorldPos(world_approx));
    result.and_then(|(r, c)| surf.grid[[r as usize, c as usize]]).map(WorldPos)
}

// ---------------------------------------------------------------------------
// UI snapshot
// ---------------------------------------------------------------------------

struct UiSnapshot {
    current_slice: u64,
    window_center: f32,
    window_width: f32,
    zoom: f32,
    vol_info: Option<VolumeInfo>,
    tex_id: Option<egui::TextureId>,
    last_chunk_count: usize,
    active_tool: ActiveTool,
    surf_name: Option<String>,
    surf_dims: Option<(usize, usize)>,
    surf_valid: Option<usize>,
    can_undo: bool,
    can_redo: bool,
}

// ---------------------------------------------------------------------------
// egui UI
// ---------------------------------------------------------------------------

fn draw_ui(ctx: &egui::Context, snap: &UiSnapshot, m: &mut UiMutations) {
    let depth = snap.vol_info.as_ref().map(|v| v.shape[0]).unwrap_or(1000);

    // Toolbar
    egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label("Slice:");
            let mut sv = snap.current_slice as f64;
            if ui.add(egui::DragValue::new(&mut sv).range(0.0..=(depth - 1) as f64)).changed() {
                m.new_slice = Some(sv as u64);
            }
            ui.separator();
            ui.label("W/L:");
            let mut center = snap.window_center;
            let mut width = snap.window_width;
            if ui.add(egui::DragValue::new(&mut center).speed(10.0).prefix("C:")).changed() {
                m.new_center = Some(center);
            }
            if ui.add(egui::DragValue::new(&mut width).speed(10.0).prefix("W:")).changed() {
                m.new_width = Some(width);
            }
            ui.separator();
            ui.label(format!("Zoom: {:.1}x", snap.zoom));
            ui.separator();
            ui.label(format!("Tool: {}", snap.active_tool.name()));
        });
    });

    // Status bar
    egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
        ui.horizontal(|ui| {
            if let Some(info) = &snap.vol_info {
                let s = &info.shape;
                ui.label(format!("{}  {}×{}×{}  {}", info.name, s[2], s[1], s[0], info.dtype));
                ui.separator();
                ui.label(format!("Slice {}/{}", snap.current_slice, s[0].saturating_sub(1)));
                ui.separator();
                ui.label(format!("Chunks: {}", snap.last_chunk_count));
            } else {
                ui.label("No volume loaded");
            }
            if let Some(name) = &snap.surf_name {
                ui.separator();
                ui.label(format!("Surface: {name}"));
            }
        });
    });

    // Left panel — tools + surface info
    egui::SidePanel::left("tools").min_width(160.0).show(ctx, |ui| {
        ui.heading("Tools");

        let tools = [
            ("Brush (B)", ActiveTool::Brush { radius: snap.active_tool.radius(), sigma: 5.0 }),
            ("Line (L)", ActiveTool::Line { radius: snap.active_tool.radius(), sigma: 5.0 }),
            ("Push/Pull (P)", ActiveTool::PushPull { radius: snap.active_tool.radius(), sigma: 5.0, step: 1.0 }),
            ("Approval (A)", ActiveTool::Approval { radius: snap.active_tool.radius(), approve: true }),
        ];
        for (label, tool) in tools {
            let active = std::mem::discriminant(&snap.active_tool) == std::mem::discriminant(&tool);
            if ui.selectable_label(active, label).clicked() {
                m.new_tool = Some(tool);
            }
        }

        ui.separator();
        ui.label("Radius ([/]):");
        let mut r = snap.active_tool.radius();
        if ui.add(egui::Slider::new(&mut r, 1.0..=200.0)).changed() {
            m.new_radius = Some(r);
        }

        ui.separator();
        ui.horizontal(|ui| {
            let undo_btn = ui.add_enabled(snap.can_undo, egui::Button::new("Undo"));
            if undo_btn.clicked() { m.undo = true; }
            let redo_btn = ui.add_enabled(snap.can_redo, egui::Button::new("Redo"));
            if redo_btn.clicked() { m.redo = true; }
        });

        ui.separator();
        ui.heading("Surface");
        if let (Some(name), Some((rows, cols)), Some(valid)) =
            (&snap.surf_name, snap.surf_dims, snap.surf_valid)
        {
            ui.label(name.as_str());
            ui.label(format!("Grid: {rows}×{cols}"));
            ui.label(format!("Valid: {valid}"));
        } else {
            ui.label("(none)");
            if ui.button("Load Surface…").clicked() {
                // Trigger a file picker via a path request — handled below as a
                // fixed path stub (real file dialog requires a crate out of scope).
                // For now, load from a hard-coded relative path if the user types it.
                m.load_surface_path = Some(PathBuf::from("surface"));
            }
        }

        ui.separator();
        ui.heading("Info");
        if let Some(info) = &snap.vol_info {
            ui.label(format!("W: {:.0}", snap.window_width));
            ui.label(format!("C: {:.0}", snap.window_center));
            ui.label(format!("Levels: {}", info.num_levels));
        }
        ui.separator();
        ui.weak("J/K/↑↓: slice   Scroll: slice");
        ui.weak("B/L/P/A: tool   [/]: radius");
        ui.weak("Ctrl+Z/Shift+Z: undo/redo");
        ui.weak("Drag (no tool): W/L");
        ui.weak("Ctrl+scroll: zoom   Esc: quit");
    });

    // Central panel — volume image + tool overlay
    egui::CentralPanel::default().show(ctx, |ui| {
        if let (Some(tex_id), Some(info)) = (snap.tex_id, &snap.vol_info) {
            let avail = ui.available_size();
            let display_size = egui::vec2(
                (info.shape[2] as f32 * snap.zoom).min(avail.x),
                (info.shape[1] as f32 * snap.zoom).min(avail.y),
            );

            let img = egui::Image::from_texture(egui::load::SizedTexture { id: tex_id, size: display_size });
            let resp = ui.add(img.sense(egui::Sense::click_and_drag()));
            let img_rect = resp.rect;

            // Tool pointer events
            let has_surface = snap.surf_name.is_some();
            let tool_active = !matches!(snap.active_tool, ActiveTool::None);
            if has_surface && tool_active {
                if resp.drag_started() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        m.tool_pointer_down = Some(pos);
                    }
                }
                if resp.dragged() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        m.tool_pointer_move = Some(pos);
                    }
                }
                if resp.drag_stopped() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        m.tool_pointer_up = Some(pos);
                    }
                }
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        m.tool_pointer_down = Some(pos);
                        m.tool_pointer_up = Some(pos);
                    }
                }
            } else {
                // No surface / no tool — drag adjusts W/L
                if resp.drag_started() { m.wl_drag_started = true; }
                if resp.dragged() {
                    let d = resp.drag_delta();
                    m.wl_drag_delta = Some((d.x, d.y));
                }
            }

            // Brush radius circle overlay at cursor
            let cursor = ui.input(|i| i.pointer.hover_pos());
            if let Some(pos) = cursor {
                if img_rect.contains(pos) && tool_active {
                    let radius_px = snap.active_tool.radius()
                        * (display_size.x / info.shape[2] as f32);
                    let painter = ui.painter();
                    painter.circle_stroke(
                        pos,
                        radius_px,
                        egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(255, 200, 0, 200)),
                    );
                }
            }

            // Ctrl+scroll zoom
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if ui.input(|i| i.modifiers.ctrl) && scroll.abs() > 0.0 {
                m.new_zoom = Some((snap.zoom * (1.0 + scroll * 0.001)).clamp(0.1, 20.0));
            }

            // Store image rect so apply_mutations can map mouse → world coords.
            // We write it into a thread-local since we can't return it from here.
            IMAGE_RECT.with(|cell| cell.set(Some(img_rect)));
        } else {
            ui.centered_and_justified(|ui| {
                ui.heading("No volume loaded");
                ui.label("Pass --path <zarr_dir> on the command line");
            });
        }
    });
}

// Thread-local to pass image_rect from draw_ui back to apply_mutations.
std::thread_local! {
    static IMAGE_RECT: std::cell::Cell<Option<egui::Rect>> = const { std::cell::Cell::new(None) };
}

// Called after egui run to pick up the image rect.
fn apply_mutations(state: &mut AppState, m: UiMutations) {
    // Pick up image rect from thread-local set during draw_ui.
    if let Some(rect) = IMAGE_RECT.with(|c| c.get()) {
        state.image_rect = Some(rect);
    }

    if let Some(s) = m.new_slice { state.current_slice = s; invalidate_volume_cache(state); }
    if let Some(c) = m.new_center { state.window_center = c; invalidate_volume_cache(state); }
    if let Some(w) = m.new_width { state.window_width = w; invalidate_volume_cache(state); }
    if let Some(z) = m.new_zoom { state.zoom = z; }

    if let Some(tool) = m.new_tool {
        state.active_tool = tool;
        sync_tool_driver(state);
    }
    if let Some(r) = m.new_radius {
        state.active_tool = state.active_tool.clone().with_radius(r);
        sync_tool_driver(state);
    }

    if m.wl_drag_started {
        state.drag_start_center = state.window_center;
        state.drag_start_width = state.window_width;
    }
    if let Some((dx, dy)) = m.wl_drag_delta {
        state.window_width = (state.drag_start_width + dx * 100.0).max(1.0);
        state.window_center = state.drag_start_center - dy * 50.0;
        invalidate_volume_cache(state);
    }

    if m.undo { if let Some(s) = state.surface.as_mut() { s.undo(); } }
    if m.redo { if let Some(s) = state.surface.as_mut() { s.redo(); } }

    if let Some(path) = m.load_surface_path {
        match SurfaceState::open(&path) {
            Ok(mut ss) => {
                ss.sync_driver(&state.active_tool);
                state.surface = Some(ss);
            }
            Err(e) => log::warn!("load surface: {e}"),
        }
    }

    // Tool pointer events — compute world positions via immutable borrow first,
    // then apply via mutable borrow to satisfy the borrow checker.
    let (Some(rect), Some(vol)) = (state.image_rect, state.volume.as_ref()) else { return };
    let slice_z = state.current_slice;
    let vol_info = vol.info.clone();

    let w_down = m.tool_pointer_down.and_then(|pos| {
        state.surface.as_ref().and_then(|ss| screen_to_world(pos, rect, &vol_info, slice_z, &ss.surface))
    });
    let w_move = m.tool_pointer_move.and_then(|pos| {
        state.surface.as_ref().and_then(|ss| screen_to_world(pos, rect, &vol_info, slice_z, &ss.surface))
    });
    let w_up = m.tool_pointer_up.and_then(|pos| {
        state.surface.as_ref().and_then(|ss| screen_to_world(pos, rect, &vol_info, slice_z, &ss.surface))
    });

    if let Some(w) = w_down { if let Some(ss) = state.surface.as_mut() { ss.pointer_down(w); } }
    if let Some(w) = w_move { if let Some(ss) = state.surface.as_mut() { ss.pointer_move(w); } }
    if let Some(w) = w_up   { if let Some(ss) = state.surface.as_mut() { ss.pointer_up(w); } }
}
