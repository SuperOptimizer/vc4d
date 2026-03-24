// Volume renderer shader
// Ray-marches through a 3D texture to produce MIP, alpha-composite, or isosurface rendering.
// Uses a fullscreen triangle (3 vertices, no vertex buffer).

struct VolumeParams {
    inv_view_proj: mat4x4<f32>,
    volume_min: vec3<f32>,
    window_center: f32,
    volume_max: vec3<f32>,
    window_width: f32,
    step_size: f32,
    max_steps: u32,
    render_mode: u32,   // 0=MIP, 1=alpha composite, 2=isosurface
    iso_threshold: f32,
}

@group(0) @binding(0) var<uniform> params: VolumeParams;
@group(0) @binding(1) var volume_tex: texture_3d<f32>;
@group(0) @binding(2) var volume_sampler: sampler;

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

// Intersect ray with AABB. Returns (tmin, tmax); tmin > tmax means miss.
fn ray_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, box_min: vec3<f32>, box_max: vec3<f32>) -> vec2<f32> {
    let t0 = (box_min - ro) * inv_rd;
    let t1 = (box_max - ro) * inv_rd;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return vec2<f32>(tmin, tmax);
}

// Convert world-space position to volume UV [0,1]^3.
fn world_to_uvw(p: vec3<f32>) -> vec3<f32> {
    return (p - params.volume_min) / (params.volume_max - params.volume_min);
}

// Gradient via central differences (isosurface normal).
fn gradient(uvw: vec3<f32>) -> vec3<f32> {
    let e = vec3<f32>(0.005, 0.0, 0.0);
    let dx = textureSampleLevel(volume_tex, volume_sampler, uvw + e.xyz, 0.0).r
           - textureSampleLevel(volume_tex, volume_sampler, uvw - e.xyz, 0.0).r;
    let dy = textureSampleLevel(volume_tex, volume_sampler, uvw + e.zxy, 0.0).r
           - textureSampleLevel(volume_tex, volume_sampler, uvw - e.zxy, 0.0).r;
    let dz = textureSampleLevel(volume_tex, volume_sampler, uvw + e.yzx, 0.0).r
           - textureSampleLevel(volume_tex, volume_sampler, uvw - e.yzx, 0.0).r;
    return vec3<f32>(dx, dy, dz);
}

fn apply_window(raw: f32) -> f32 {
    let lo = params.window_center - params.window_width * 0.5;
    return clamp((raw - lo) / params.window_width, 0.0, 1.0);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Reconstruct NDC ray endpoints at near (z=-1) and far (z=1) planes.
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let near_h = params.inv_view_proj * vec4<f32>(ndc, -1.0, 1.0);
    let far_h  = params.inv_view_proj * vec4<f32>(ndc,  1.0, 1.0);
    let near_w = near_h.xyz / near_h.w;
    let far_w  = far_h.xyz  / far_h.w;
    let rd = normalize(far_w - near_w);
    let ro = near_w;

    let inv_rd = 1.0 / rd;
    let t_range = ray_aabb(ro, inv_rd, params.volume_min, params.volume_max);
    if t_range.x > t_range.y {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let t_start = max(t_range.x, 0.0);
    let t_end   = t_range.y;
    let box_size = params.volume_max - params.volume_min;
    let step_world = params.step_size * min(box_size.x, min(box_size.y, box_size.z));

    var mip_val: f32 = 0.0;
    var color_accum: vec3<f32> = vec3<f32>(0.0);
    var alpha_accum: f32 = 0.0;

    var t = t_start;
    for (var i: u32 = 0u; i < params.max_steps; i++) {
        if t > t_end { break; }

        let p = ro + rd * t;
        let uvw = world_to_uvw(p);
        let raw = textureSampleLevel(volume_tex, volume_sampler, uvw, 0.0).r;

        if params.render_mode == 0u {
            // MIP
            mip_val = max(mip_val, raw);
        } else if params.render_mode == 1u {
            // Alpha compositing — simple opacity from windowed value
            let v = apply_window(raw);
            let sample_alpha = v * 0.05;
            color_accum += (1.0 - alpha_accum) * v * sample_alpha;
            alpha_accum += (1.0 - alpha_accum) * sample_alpha;
            if alpha_accum >= 0.99 { break; }
        } else {
            // Isosurface — first threshold crossing
            if raw >= params.iso_threshold {
                let grad = gradient(uvw);
                let n = normalize(grad);
                // Simple diffuse shading with a fixed light direction
                let light = normalize(vec3<f32>(0.57, 0.57, 0.57));
                let diffuse = clamp(dot(n, light), 0.0, 1.0) * 0.8 + 0.2;
                return vec4<f32>(diffuse, diffuse, diffuse, 1.0);
            }
        }

        t += step_world;
    }

    if params.render_mode == 0u {
        let v = apply_window(mip_val);
        return vec4<f32>(v, v, v, 1.0);
    } else if params.render_mode == 1u {
        return vec4<f32>(color_accum, 1.0);
    }
    // Isosurface miss
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
