// Slice renderer shader
// Renders a 2D volume slice with window/level normalization.
// Uses a fullscreen triangle (3 vertices, no vertex buffer).
// Optional colormap lookup via binding 2/3 (use_colormap flag in uniforms).

struct Uniforms {
    window_center: f32,
    window_width: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    tex_width: f32,
    tex_height: f32,
    use_colormap: u32,  // 0 = grayscale, 1 = colormap lookup
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var slice_tex: texture_2d<u32>;
// Integer textures use textureLoad — no sampler binding needed for slice_tex.
@group(0) @binding(2) var colormap_tex: texture_2d<f32>;
@group(0) @binding(3) var colormap_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// Fullscreen triangle: no vertex buffer needed.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let clip = vec4<f32>(positions[vi], 0.0, 1.0);
    let uv = vec2<f32>(
        (positions[vi].x + 1.0) * 0.5,
        (1.0 - positions[vi].y) * 0.5,
    );
    var out: VertexOutput;
    out.clip_pos = clip;
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Apply zoom and pan: transform UV so center is the anchor.
    let centered = in.uv - vec2<f32>(0.5, 0.5);
    let zoomed = centered / u.zoom;
    let panned = zoomed + vec2<f32>(u.pan_x, u.pan_y) / vec2<f32>(u.tex_width, u.tex_height);
    let tex_uv = panned + vec2<f32>(0.5, 0.5);

    // Out-of-bounds → black
    if tex_uv.x < 0.0 || tex_uv.x > 1.0 || tex_uv.y < 0.0 || tex_uv.y > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Sample the integer texture
    let tex_coord = vec2<i32>(
        i32(tex_uv.x * u.tex_width),
        i32(tex_uv.y * u.tex_height),
    );
    let raw = textureLoad(slice_tex, tex_coord, 0).r;

    // Window/level normalization: map [center-width/2, center+width/2] → [0,1]
    let lo = u.window_center - u.window_width * 0.5;
    let normalized = clamp((f32(raw) - lo) / u.window_width, 0.0, 1.0);

    if u.use_colormap != 0u {
        // Sample the 256×1 colormap texture at the normalized intensity.
        // U coordinate maps [0,1] → [1/512, 511/512] to hit texel centres.
        let cm_u = normalized * (255.0 / 256.0) + (0.5 / 256.0);
        return textureSample(colormap_tex, colormap_sampler, vec2<f32>(cm_u, 0.5));
    } else {
        return vec4<f32>(normalized, normalized, normalized, 1.0);
    }
}
