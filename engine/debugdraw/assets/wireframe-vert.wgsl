// Wireframe debug draw vertex shader
//
// Transforms each debug line vertex from world space to clip space using the
// camera's view-projection matrix and passes the per-vertex color through to
// the fragment stage. Vertices are uploaded as model.GPUVertex data, but only
// position and color are consumed.

//@oxy:include vertex
//@oxy:include camera

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color:         vec4<f32>,
};

//@oxy:group 0 0 storage_uniform camera camera

@vertex
fn vs_main(vertex: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4<f32>(vertex.position, 1.0);
    out.color = vertex.color;
    return out;
}
