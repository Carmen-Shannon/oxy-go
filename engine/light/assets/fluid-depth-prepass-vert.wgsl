// Fluid depth-only prepass vertex shader.
//
// Outputs only clip position and world position so the translucent fluid
// forward depth prepass avoids the full lit vertex varying set. The per-fluid
// material clip bounds are evaluated in the fragment shader to keep the
// pool/air bucket split consistent with the blended color pass.

//@oxy:include vertex
//@oxy:include camera
//@oxy:include instance_data

struct PrepassVertexOutput {
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

//@oxy:group 0 0 storage_uniform camera camera
//@oxy:group 1 0 storage_read instance_buffer array<instance_data>

@vertex
fn vs_main(
    vertex: VertexInput,
    @builtin(instance_index) instance_idx: u32,
) -> PrepassVertexOutput {
    let model_matrix = instance_buffer[instance_idx].model;
    let world_pos = model_matrix * vec4<f32>(vertex.position, 1.0);
    var out: PrepassVertexOutput;
    out.clip_position = camera.view_proj * world_pos;
    out.world_position = world_pos.xyz;
    out.color = vertex.color;
    return out;
}
