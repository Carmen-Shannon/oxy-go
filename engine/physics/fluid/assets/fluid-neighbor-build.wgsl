// Neighbor Build — builds a compact per-particle neighbor list once per
// substep after the spatial grid scatter, so the density and correct stages
// can reuse it across all solver iterations instead of re-scanning 27 grid
// cells every iteration.
//
// Runs one invocation per live particle. Scans the 3x3x3 spatial-grid cell
// neighborhood around the particle's cell and appends every particle within
// the kernel radius to its fixed-capacity neighbor list. The particle itself
// is always placed at slot 0, so the density stage's Poly6 self term is never
// truncated by the neighbor capacity in dense regions.
//
// Binding layout (8 bindings, 6 storage):
//   @binding(0)  storage, read       — FluidParticle array (position, prev_position.w live flag)
//   @binding(1)  uniform             — FluidGlobals (particle_count, kernel_radius)
//   @binding(2)  uniform             — FluidGridParams (origin, cell size, dims)
//   @binding(3)  storage, read       — grid_counts array<u32>
//   @binding(4)  storage, read       — grid_start array<u32>
//   @binding(6)  storage, read       — sorted_indices array<u32>
//   @binding(26) storage, read_write — neighbor_list array<u32>
//   @binding(27) storage, read_write — neighbor_counts array<u32>

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_grid_params

//@oxy:group 0 0 storage_read particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Counts, start, sorted-indices, neighbor-list, and neighbor-count buffers are
// declared manually — raw array<u32>.
@group(0) @binding(3) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(4) var<storage, read> grid_start: array<u32>;
@group(0) @binding(6) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(26) var<storage, read_write> neighbor_list: array<u32>;
@group(0) @binding(27) var<storage, read_write> neighbor_counts: array<u32>;

const NEIGHBOR_CAP: u32 = 64u; // Must match fluid.NeighborListCapacity.

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    if (i >= arrayLength(&neighbor_counts)) {
        return;
    }
    if (i >= arrayLength(&particles)) {
        return;
    }
    if (particles[i].prev_position.w <= 0.0) {
        neighbor_counts[i] = 0u;
        return;
    }

    let h = globals.kernel_radius;
    let h2 = h * h;
    let p_i = particles[i].position.xyz;

    let cell_f = clamp(floor((p_i - grid_params.grid_origin.xyz) / grid_params.grid_origin.w),
                       vec3<f32>(0.0, 0.0, 0.0),
                       vec3<f32>(f32(grid_params.grid_dims.x) - 1.0,
                                 f32(grid_params.grid_dims.y) - 1.0,
                                 f32(grid_params.grid_dims.z) - 1.0));
    let cx = u32(cell_f.x);
    let cy = u32(cell_f.y);
    let cz = u32(cell_f.z);

    let base = i * NEIGHBOR_CAP;
    // Self is always slot 0 so the density stage's Poly6 self term is never
    // truncated by the neighbor capacity in dense regions.
    neighbor_list[base] = i;
    var count: u32 = 1u;

    // Hoist buffer lengths so the innermost neighbor loop does not re-query
    // them for every candidate particle.
    let particle_len = arrayLength(&particles);
    let sorted_len = arrayLength(&sorted_indices);

    // Scan the 3x3x3 cell neighborhood (27 cells) around the particle's cell,
    // with the cell bounds clamped once outside the loops.
    let dim_x = i32(grid_params.grid_dims.x);
    let dim_y = i32(grid_params.grid_dims.y);
    let dim_z = i32(grid_params.grid_dims.z);
    let min_x = max(i32(cx) - 1, 0);
    let max_x = min(i32(cx) + 1, dim_x - 1);
    let min_y = max(i32(cy) - 1, 0);
    let max_y = min(i32(cy) + 1, dim_y - 1);
    let min_z = max(i32(cz) - 1, 0);
    let max_z = min(i32(cz) + 1, dim_z - 1);
    let stride_y = grid_params.grid_dims.x;
    let stride_z = stride_y * grid_params.grid_dims.y;
    for (var nz: i32 = min_z; nz <= max_z && count < NEIGHBOR_CAP; nz = nz + 1) {
        for (var ny: i32 = min_y; ny <= max_y && count < NEIGHBOR_CAP; ny = ny + 1) {
            for (var nx: i32 = min_x; nx <= max_x && count < NEIGHBOR_CAP; nx = nx + 1) {
                let flat = u32(nx) + u32(ny) * stride_y + u32(nz) * stride_z;
                let start = grid_start[flat];
                let count_cell = grid_counts[flat];
                for (var n: u32 = 0u; n < count_cell && count < NEIGHBOR_CAP; n = n + 1u) {
                    let slot = start + n;
                    if (slot >= sorted_len) {
                        break;
                    }
                    let j = sorted_indices[slot];
                    if (j >= particle_len) {
                        continue;
                    }
                    if (j == i) {
                        continue;
                    }
                    let delta = p_i - particles[j].position.xyz;
                    if (dot(delta, delta) >= h2) {
                        continue;
                    }
                    neighbor_list[base + count] = j;
                    count = count + 1u;
                }
            }
        }
    }

    neighbor_counts[i] = count;
}
