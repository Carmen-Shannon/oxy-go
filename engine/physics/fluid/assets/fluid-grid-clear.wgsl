// Grid clear — Stage 2a of the GPU PBF fluid solver
//
// Zeroes the per-cell count array. One invocation per grid cell. The count
// buffer is a raw u32 array rather than a WGSL struct, so it is declared
// manually instead of through an Oxy group annotation. grid_cursor is fully
// initialized by fluid-grid-finalize.wgsl before scatter and needs no clear.
//
// Binding layout (3 bindings):
//   @binding(1) uniform             — FluidGlobals (grid constants)
//   @binding(2) uniform             — FluidGridParams (grid_dims.w = total cells)
//   @binding(3) storage, read_write — grid_counts array<u32>

//@oxy:include fluid_globals
//@oxy:include fluid_grid_params

//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Grid counts buffer is declared manually — raw array<u32> storage.
@group(0) @binding(3) var<storage, read_write> grid_counts: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= grid_params.grid_dims.w) {
        return;
    }
    grid_counts[idx] = 0u;
}
