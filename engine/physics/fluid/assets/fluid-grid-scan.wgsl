// Grid scan — Stage 2c of the GPU PBF fluid solver
//
// Blocked Hillis-Steele exclusive prefix sum over the per-cell counts. One
// workgroup of 256 invocations per 256-cell block. Produces per-cell start
// offsets and, per block, the block total written to grid_block_sums. All 256
// invocations must participate in the barriers, so there are no early returns.
//
// Binding layout (4 bindings):
//   @binding(2) uniform             — FluidGridParams (grid_dims.w = total cells)
//   @binding(3) storage, read       — grid_counts array<u32>
//   @binding(4) storage, read_write — grid_start array<u32>
//   @binding(8) storage, read_write — grid_block_sums array<u32>

//@oxy:include fluid_grid_params

//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Counts, start, and block-sums buffers are declared manually — raw array<u32>.
@group(0) @binding(3) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> grid_start: array<u32>;
@group(0) @binding(8) var<storage, read_write> grid_block_sums: array<u32>;

var<workgroup> temp: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let cell = global_id.x;
    let total = grid_params.grid_dims.w;

    var own_count: u32 = 0u;
    if (cell < total) {
        own_count = grid_counts[cell];
    }
    temp[lid] = own_count;

    workgroupBarrier();

    // Hillis-Steele inclusive scan with uniform-flow barriers.
    var offset: u32 = 1u;
    var add: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        add = 0u;
        if (lid >= offset) {
            add = temp[lid - offset];
        }
        workgroupBarrier();
        temp[lid] = temp[lid] + add;
        workgroupBarrier();
        offset = offset * 2u;
    }

    let exclusive = temp[lid] - own_count;
    if (cell < total) {
        grid_start[cell] = exclusive;
    }
    if (lid == 0u) {
        grid_block_sums[cell / 256u] = temp[255u];
    }
}
