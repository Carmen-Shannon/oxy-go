// Wireframe debug draw fragment shader
//
// Returns the interpolated per-vertex color produced by the wireframe vertex
// shader. No bind groups or includes are required.

struct FragmentInput {
    @location(0) color: vec4<f32>,
};

@fragment
fn fs_main(in: FragmentInput) -> @location(0) vec4<f32> {
    return in.color;
}
