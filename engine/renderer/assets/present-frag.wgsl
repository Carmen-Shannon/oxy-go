// Exact piecewise sRGB transfer function (linear -> sRGB), matching the encode
// the GPU applies when rendering into an *-srgb attachment format. Browsers do
// not support sRGB canvas formats, so this pass performs the encode in-shader.
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = pow(c, vec3<f32>(1.0 / 2.4)) * 1.055 - 0.055;
    // select(f, t, cond) returns t where cond is true: use the linear branch
    // for small values, the power branch otherwise.
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn hash_u32(x: u32) -> u32 {
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn dither_noise(p: vec2<u32>) -> f32 {
    let n1 = f32(hash_u32(p.x * 1973u + p.y * 9277u + 0x9e3779b9u) >> 8u) / 16777216.0;
    let n2 = f32(hash_u32(p.x * 1973u + p.y * 9277u + 0x85ebca6bu) >> 8u) / 16777216.0;
    return (n1 + n2 - 1.0) / 255.0;
}

@group(0) @binding(0) var scene_tex: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let linear = textureLoad(scene_tex, vec2<u32>(pos.xy), 0);
    let srgb = linear_to_srgb(linear.rgb);
    let dither = dither_noise(vec2<u32>(u32(pos.x), u32(pos.y)));
    return vec4<f32>(saturate(srgb + vec3<f32>(dither)), 1.0);
}
