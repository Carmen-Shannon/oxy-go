// Fluid depth-only prepass fragment shader.
//
// Discards fragments outside the pool/air material clip bounds and writes only
// depth through the render pipeline's ColorWriteMaskNone.

//@oxy:include camera
//@oxy:group 0 0 storage_uniform camera camera

struct PrepassFragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct MaterialParams {
    alpha_cutoff: f32,
    shadow_normal_bias_scale: f32,
    contact_shadow_excluded: f32,
    shadow_normal_bias_floor: f32,
    ssr_excluded: f32,
    fluid_surface: f32,
    fluid_clip_min: f32,
    fluid_clip_max: f32,
};

@group(2) @binding(6) var<uniform> material_params: MaterialParams;

@fragment
fn fs_main(input: PrepassFragmentInput) -> @location(0) vec4<f32> {
    if (input.color.a <= 0.001) {
        discard;
    }
    if (input.world_position.y < material_params.fluid_clip_min ||
        input.world_position.y >= material_params.fluid_clip_max) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
