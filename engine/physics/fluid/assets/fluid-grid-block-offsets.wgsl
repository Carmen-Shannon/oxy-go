// Grid block offsets — Stage 2d of the GPU PBF fluid solver
//
// Single-invocation serial exclusive prefix sum over the per-block totals,
// converting block sums into block start offsets for the finalize stage.
//
// Binding layout (2 bindings):
//   @binding(2) uniform             — FluidGridParams (grid_dims.w = total cells)
//   @binding(8) storage, read_write — grid_block_sums array<u32>

//@oxy:include fluid_grid_params

//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Block-sums buffer is declared manually — raw array<u32>.
@group(0) @binding(8) var<storage, read_write> grid_block_sums: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let blocks = (grid_params.grid_dims.w + 255u) / 256u;
    var running: u32 = 0u;
    for (var b: u32 = 0u; b < blocks; b = b + 1u) {
        let count = grid_block_sums[b];
        grid_block_sums[b] = running;
        running = running + count;
    }
}
