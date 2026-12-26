// Grid scatter — Stage 2f of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Atomically claims a slot from the
// cell's cursor and writes the particle index into sorted_indices, producing a
// contiguous per-cell particle list.
//
// Binding layout (5 bindings):
//   @binding(0) storage, read       — FluidParticle array (position, prev_position.w live flag)
//   @binding(1) uniform             — FluidGlobals (particle_count)
//   @binding(2) uniform             — FluidGridParams (origin, cell size, dims)
//   @binding(5) storage, read_write — grid_cursor array<atomic<u32>>
//   @binding(6) storage, read_write — sorted_indices array<u32>

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_grid_params

//@oxy:group 0 0 storage_read particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Grid cursor buffer is declared manually — requires atomic<u32> access.
@group(0) @binding(5) var<storage, read_write> grid_cursor: array<atomic<u32>>;
// Sorted indices buffer is declared manually — raw array<u32>.
@group(0) @binding(6) var<storage, read_write> sorted_indices: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= globals.particle_count) {
        return;
    }
    if (particles[idx].prev_position.w <= 0.0) {
        return;
    }

    let p = particles[idx].position.xyz;
    let cell_f = clamp(floor((p - grid_params.grid_origin.xyz) / grid_params.grid_origin.w),
                       vec3<f32>(0.0, 0.0, 0.0),
                       vec3<f32>(f32(grid_params.grid_dims.x) - 1.0,
                                 f32(grid_params.grid_dims.y) - 1.0,
                                 f32(grid_params.grid_dims.z) - 1.0));
    let cell = u32(cell_f.x) + u32(cell_f.y) * grid_params.grid_dims.x
             + u32(cell_f.z) * grid_params.grid_dims.x * grid_params.grid_dims.y;

    let slot = atomicAdd(&grid_cursor[cell], 1u);
    if (slot < arrayLength(&sorted_indices)) {
        sorted_indices[slot] = idx;
    }
}
