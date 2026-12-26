// Surface Bounds Reset — Stage of GPU fluid surface extraction
//
// Runs a single invocation that resets the active surface AABB scratch buffer
// to the atomic-reduce identity: minimum keys start at 0xFFFFFFFF and maximum
// keys start at 0. The surface_bounds_reduce stage then folds live particle
// positions into these six order-preserving float keys.
//
// Bindings (group 0):
//   binding 33 storage, read_write — surface_bounds array<u32>

@group(0) @binding(33) var<storage, read_write> surface_bounds: array<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    surface_bounds[0] = 0xFFFFFFFFu;
    surface_bounds[1] = 0xFFFFFFFFu;
    surface_bounds[2] = 0xFFFFFFFFu;
    surface_bounds[3] = 0u;
    surface_bounds[4] = 0u;
    surface_bounds[5] = 0u;
}
