// Grid count — Stage 2b of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Computes the particle's spatial-hash
// cell (clamped to the grid) and atomically increments that cell's count.
// Integer atomics only — the counting-sort grid has no per-cell slot limit,
// unlike the rigid-body grid.
//
// Binding layout (4 bindings):
//   @binding(0) storage, read       — FluidParticle array (position, prev_position.w live flag)
//   @binding(1) uniform             — FluidGlobals (particle_count)
//   @binding(2) uniform             — FluidGridParams (origin, cell size, dims)
//   @binding(3) storage, read_write — grid_counts array<atomic<u32>>

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_grid_params

//@oxy:group 0 0 storage_read particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Grid counts buffer is declared manually — requires atomic<u32> access.
@group(0) @binding(3) var<storage, read_write> grid_counts: array<atomic<u32>>;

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

    atomicAdd(&grid_counts[cell], 1u);
}
