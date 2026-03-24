// Label overlay shader
// Renders a 2D label mask or probability map over existing slice content.
// Transparent (alpha=0) where label==0 / probability==0.

struct Params {
    opacity: f32,
    ink_r: f32,
    ink_g: f32,
    ink_b: f32,
    no_ink_r: f32,
    no_ink_g: f32,
    no_ink_b: f32,
    probability_mode: u32,
    // _pad: f32 (not needed in shader, just pads the uniform block)
    _pad: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var label_tex: texture_2d<f32>;
@group(0) @binding(2) var label_sampler: sampler;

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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let val = textureSample(label_tex, label_sampler, in.uv).r;

    var color: vec3<f32>;
    var alpha: f32;

    let ink_color   = vec3<f32>(p.ink_r,    p.ink_g,    p.ink_b);
    let no_ink_color = vec3<f32>(p.no_ink_r, p.no_ink_g, p.no_ink_b);

    if p.probability_mode != 0u {
        // Continuous probability: 0.0 = transparent, >0 = interpolate no_ink→ink.
        if val <= 0.0 {
            discard;
        }
        color = mix(no_ink_color, ink_color, val);
        alpha = p.opacity;
    } else {
        // Discrete labels: 0=none, 1=ink, 2=no_ink.
        // Stored as normalized float: 0/255=0.0, 1/255≈0.004, 2/255≈0.008.
        // Round to nearest integer for comparison.
        let label = u32(round(val * 255.0));
        if label == 0u {
            discard;
        } else if label == 1u {
            color = ink_color;
        } else {
            color = no_ink_color;
        }
        alpha = p.opacity;
    }

    return vec4<f32>(color, alpha);
}
