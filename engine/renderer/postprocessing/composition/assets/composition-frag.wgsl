// composition-frag.wgsl — Full-screen composition fragment shader.
// Samples the HDR lit texture and optional SSR texture, applies ACES tone mapping
// and gamma correction, then writes the final LDR color to the swapchain.

//@oxy:include composition_params

@group(0) @binding(0) var hdr_texture: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
@group(0) @binding(2) var ssr_texture: texture_2d<f32>;
@group(0) @binding(3) var ssr_sampler: sampler;
//@oxy:group 0 4 storage_uniform composition_params composition_params
@group(0) @binding(5) var<storage, read> exposure_buffer: f32;
@group(0) @binding(6) var bloom_texture: texture_2d<f32>;

// aces_tonemap applies the ACES filmic tone mapping curve.
// Reference: https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = pow(c, vec3<f32>(1.0 / 2.4)) * 1.055 - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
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

@fragment
fn fs_main(@location(0) uv: vec2<f32>, @builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_texture, hdr_sampler, uv).rgb;
    let ssr = textureSample(ssr_texture, ssr_sampler, uv);

    // Blend SSR based on alpha (confidence factor from ray march hit quality).
    let combined = hdr + ssr.rgb * ssr.a;

    // Apply exposure scaling before tone mapping so HDR values land in
    // the sweet-spot of the ACES curve.
    var exposure: f32;
    if composition_params.auto_exposure_enabled != 0u {
        exposure = exposure_buffer;
    } else {
        exposure = composition_params.exposure;
    }
    var color = combined * exposure;

    // Add bloom contribution after exposure, before tone mapping.
    if composition_params.bloom_enabled != 0u {
        let bloom = textureSample(bloom_texture, hdr_sampler, uv).rgb;
        color = color + bloom * composition_params.bloom_intensity;
    }

    if (composition_params.tone_mapping_enabled != 0u) {
        color = aces_tonemap(color);
    }

    // Dither in sRGB space before the 8-bit sRGB swapchain quantizes the
    // result; triangular +/-1 LSB noise breaks up contour banding on smooth
    // gradients. Native swapchains are sRGB, so convert back to linear and
    // let the hardware sRGB encode perform the final conversion.
    let srgb = linear_to_srgb(saturate(color));
    let px = vec2<u32>(u32(pos.x), u32(pos.y));
    let encoded = saturate(srgb + vec3<f32>(dither_noise(px)));
    return vec4<f32>(srgb_to_linear(encoded), 1.0);
}
