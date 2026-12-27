// Apply correction — Stage 4b of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Adds the accumulated delta_pos
// correction to the particle position while preserving the density stored in
// position.w.
//
// Binding layout (3 bindings):
//   @binding(0) storage, read_write — FluidParticle array (position)
//   @binding(1) uniform             — FluidGlobals (particle_count)
//   @binding(7) storage, read       — delta_pos array<vec4<f32>>

//@oxy:include fluid_particle
//@oxy:include fluid_globals

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals

// Delta position buffer is declared manually — raw array<vec4<f32>>.
@group(0) @binding(7) var<storage, read> delta_pos: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    if (particles[i].prev_position.w <= 0.0) {
        return;
    }

    particles[i].position = vec4<f32>(
        particles[i].position.xyz + delta_pos[i].xyz,
        particles[i].position.w);
}
