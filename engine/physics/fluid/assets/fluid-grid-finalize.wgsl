// Grid finalize — Stage 2e of the GPU PBF fluid solver
//
// Combines each cell's in-block exclusive prefix with its block offset to
// produce the final per-cell start offset, and initializes the scatter cursor
// to the same value.
//
// Binding layout (4 bindings):
//   @binding(2) uniform             — FluidGridParams (grid_dims.w = total cells)
//   @binding(4) storage, read_write — grid_start array<u32>
//   @binding(5) storage, read_write — grid_cursor array<u32>
//   @binding(8) storage, read       — grid_block_sums array<u32>

//@oxy:include fluid_grid_params

//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Start, cursor, and block-sums buffers are declared manually — raw array<u32>.
@group(0) @binding(4) var<storage, read_write> grid_start: array<u32>;
@group(0) @binding(5) var<storage, read_write> grid_cursor: array<u32>;
@group(0) @binding(8) var<storage, read> grid_block_sums: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let cell = global_id.x;
    let total = grid_params.grid_dims.w;
    if (cell >= total) {
        return;
    }
    let start = grid_start[cell] + grid_block_sums[cell / 256u];
    grid_start[cell] = start;
    grid_cursor[cell] = start;
}
