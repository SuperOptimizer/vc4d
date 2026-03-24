// Post-processing shader
// Fullscreen fragment pass: brightness, contrast, sharpness, edge overlay.
// All effects run in sequence; individual effects are skipped when their
// parameter is at its neutral value (sharpness=0, edge_overlay=0).

struct Params {
    brightness: f32,    // -1..1, 0 = no change
    contrast: f32,      // 0..3,  1 = no change
    sharpness: f32,     // 0..2,  0 = no sharpen
    edge_overlay: f32,  // 0..1,  0 = no edges
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var input_tex: texture_2d<f32>;
@group(0) @binding(2) var input_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let pos = positions[vi];
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    return out;
}

// Sample helper: clamps to [0,1] UV range.
fn samp(uv: vec2<f32>) -> vec3<f32> {
    return textureSample(input_tex, input_sampler, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    var col = samp(uv);

    // 1. Brightness
    col = col + vec3(p.brightness);

    // 2. Contrast: pivot around mid-gray
    col = (col - vec3(0.5)) * p.contrast + vec3(0.5);

    // 3. Unsharp mask sharpening (skipped when sharpness == 0)
    if p.sharpness > 0.0 {
        // One-texel offset (approximated; exact size not available in fragment)
        // Use a fixed small offset that works for typical screen resolutions.
        let d = 1.0 / 1024.0;
        let blur = (samp(uv + vec2( d,  0.0)) +
                    samp(uv + vec2(-d,  0.0)) +
                    samp(uv + vec2( 0.0,  d)) +
                    samp(uv + vec2( 0.0, -d))) * 0.25;
        col = col + (col - blur) * p.sharpness;
    }

    // 4. Sobel edge detection overlay (skipped when edge_overlay == 0)
    if p.edge_overlay > 0.0 {
        let d = 1.0 / 1024.0;
        // Sobel kernels on luminance
        let lum = vec3(0.299, 0.587, 0.114);
        let tl = dot(samp(uv + vec2(-d,  d)), lum);
        let tc = dot(samp(uv + vec2( 0.0,  d)), lum);
        let tr = dot(samp(uv + vec2( d,  d)), lum);
        let ml = dot(samp(uv + vec2(-d,  0.0)), lum);
        let mr = dot(samp(uv + vec2( d,  0.0)), lum);
        let bl = dot(samp(uv + vec2(-d, -d)), lum);
        let bc = dot(samp(uv + vec2( 0.0, -d)), lum);
        let br = dot(samp(uv + vec2( d, -d)), lum);
        let gx = -tl - 2.0*ml - bl + tr + 2.0*mr + br;
        let gy = -tl - 2.0*tc - tr + bl + 2.0*bc + br;
        let edge = clamp(sqrt(gx*gx + gy*gy) * 4.0, 0.0, 1.0);
        // Overlay: blend edges on top as a dark outline
        col = mix(col, vec3(0.0), edge * p.edge_overlay);
    }

    col = clamp(col, vec3(0.0), vec3(1.0));
    return vec4<f32>(col, 1.0);
}
