// Despawn — particle lifecycle stage of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Particles that sink below their
// source's despawn depth are marked dead and their slot index is appended to
// the free list for later reuse.
//
// Binding layout (5 bindings):
//   @binding(0)  storage, read_write — FluidParticle array
//   @binding(1)  uniform             — FluidGlobals
//   @binding(13) storage, read       — FluidSource array
//   @binding(14) storage, read_write — free list array<u32>
//   @binding(15) storage, read_write — lifecycle counters array<atomic<u32>>

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_source

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 13 storage_read sources array<fluid_source>

// The free list and lifecycle counters are raw buffers rather than WGSL
// structs, so they are declared manually instead of through an Oxy group
// annotation.
@group(0) @binding(14) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(15) var<storage, read_write> lifecycle: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    if (particles[i].prev_position.w <= 0.0) {
        return;
    }

    if (globals.source_count == 0u) {
        return;
    }

    let source_idx = bitcast<u32>(particles[i].vorticity.w);
    if (source_idx >= globals.source_count) {
        return;
    }

    let src = sources[source_idx];
    if (particles[i].position.y < src.origin.y - src.params.w) {
        particles[i].prev_position.w = 0.0;
        loop {
            let n = atomicLoad(&lifecycle[0]);
            if (n >= arrayLength(&free_list)) {
                break;
            }
            let res = atomicCompareExchangeWeak(&lifecycle[0], n, n + 1u);
            if (res.exchanged) {
                free_list[n] = i;
                break;
            }
        }
    }
}
