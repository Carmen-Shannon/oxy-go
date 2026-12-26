// Spawn — GPU stream spawner stage of the GPU PBF fluid solver
//
// Runs one invocation per fluid source. Each invocation emits particles for
// its source kind, acquiring slots from the free list (recycled dead
// particles) first, then from the fresh-slot frontier. Newly spawned
// particles are marked live with prev_position.w = 1.0.
//
// Source kinds (src.meta_data.x):
//   - 0 (continuous): emits at the configured rate per second inside a flat
//     XZ disk with downward velocity. A fractional accumulator stored in
//     meta_data.z smooths sub-frame emission counts (capped at 64 per
//     dispatch).
//   - 1 (burst): emits particles on a rest-density cubic lattice clipped to
//     the sphere at spacing kernel_radius * 0.5, capped by Rate (may emit
//     slightly fewer lattice points than the cap depending on sphere radius /
//     lattice alignment). Radius (origin.w) is the sphere radius, Velocity
//     (params.y) is the downward launch speed, and Jitter (params.z) is the
//     seconds between bursts (<= 0 fires one burst then latches off in
//     meta_data.w).
//
// Binding layout (5 bindings):
//   @binding(0)  storage, read_write — FluidParticle array
//   @binding(1)  uniform             — FluidGlobals
//   @binding(13) storage, read_write — FluidSource array
//   @binding(14) storage, read_write — free list array<u32>
//   @binding(15) storage, read_write — lifecycle counters array<atomic<u32>>

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_source

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 13 storage_read_write sources array<fluid_source>

// The free list and lifecycle counters are raw buffers rather than WGSL
// structs, so they are declared manually instead of through an Oxy group
// annotation.
@group(0) @binding(14) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(15) var<storage, read_write> lifecycle: array<atomic<u32>>;

// hash_u32 mixes a u32 seed into a well-distributed pseudo-random u32.
fn hash_u32(x: u32) -> u32 {
    var h: u32 = x;
    h = (h ^ 61u) ^ (h >> 16u);
    h = h + (h << 3u);
    h = h ^ (h >> 4u);
    h = h * 73244475u;
    h = h ^ (h >> 15u);
    return h;
}

// rand01 derives a deterministic pseudo-random value in [0, 1) from a seed.
fn rand01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0xFFFFFFu) / 16777216.0;
}

// abs_i returns the absolute value of v.
fn abs_i(v: i32) -> i32 {
    if (v < 0) {
        return -v;
    }
    return v;
}

// alloc_slot acquires a particle slot from the free list (recycled dead
// particles) first, then from the fresh-slot frontier. It returns the slot
// index, or -1 when the particle pool is full.
fn alloc_slot() -> i32 {
    loop {
        let n = atomicLoad(&lifecycle[0]);
        if (n == 0u || n > arrayLength(&free_list)) {
            break;
        }
        let res = atomicCompareExchangeWeak(&lifecycle[0], n, n - 1u);
        if (res.exchanged) {
            return i32(free_list[n - 1u]);
        }
    }
    loop {
        let cur = atomicLoad(&lifecycle[1]);
        let max_particles = atomicLoad(&lifecycle[3]);
        if (cur >= max_particles) {
            break;
        }
        let res = atomicCompareExchangeWeak(&lifecycle[1], cur, cur + 1u);
        if (res.exchanged) {
            return i32(cur);
        }
    }
    return -1;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= globals.source_count || idx >= arrayLength(&sources)) {
        return;
    }

    let src = sources[idx];
    if (!(src.params.x > 0.0)) {
        return;
    }

    let dt = max(globals.delta_time, 1e-5);
    let kind = src.meta_data.x;

    if (kind == 1u) {
        // Burst source: emit particles on a rest-density cubic lattice
        // clipped to the sphere. Rate (params.x) is the maximum particle
        // count per burst and Jitter (params.z) is the seconds between bursts
        // (<= 0 fires one burst then latches off).
        let requested = u32(clamp(floor(src.params.x + 0.5), 0.0, 1024.0));
        let interval = src.params.z;
        var burst_count = 0u;
        if (interval > 0.0) {
            let accum = bitcast<f32>(src.meta_data.z) + dt;
            if (accum >= interval) {
                burst_count = requested;
                sources[idx].meta_data.z = bitcast<u32>(accum - interval);
            } else {
                sources[idx].meta_data.z = bitcast<u32>(accum);
            }
        } else {
            // One-shot: fire once, then latch off so no more bursts spawn.
            if (src.meta_data.w == 0u) {
                burst_count = requested;
                sources[idx].meta_data.w = 1u;
            }
        }
        if (burst_count == 0u) {
            return;
        }

        let origin = src.origin.xyz;
        let radius = max(src.origin.w, 0.0);
        let s = max(globals.kernel_radius * 0.5, 1e-4);
        let max_side = i32(ceil(radius / s)) + 1;
        var spawned = 0u;
        var full = false;
        for (var shell = 0; shell <= max_side; shell = shell + 1) {
            for (var lx = -shell; lx <= shell; lx = lx + 1) {
                for (var ly = -shell; ly <= shell; ly = ly + 1) {
                    for (var lz = -shell; lz <= shell; lz = lz + 1) {
                        if (spawned >= burst_count || full) {
                            break;
                        }
                        if (max(abs_i(lx), max(abs_i(ly), abs_i(lz))) != shell) {
                            continue;
                        }
                        let offset = vec3<f32>(f32(lx) + 0.5, f32(ly) + 0.5, f32(lz) + 0.5) * s;
                        if (dot(offset, offset) > radius * radius) {
                            continue;
                        }
                        let slot_i = alloc_slot();
                        if (slot_i < 0) {
                            full = true;
                            break;
                        }
                        let slot = u32(slot_i);
                        if (slot >= arrayLength(&particles)) {
                            full = true;
                            break;
                        }
                        particles[slot].position = vec4<f32>(origin + offset, 0.0);
                        particles[slot].velocity = vec4<f32>(0.0, -src.params.y, 0.0, 0.0);
                        particles[slot].prev_position = vec4<f32>(origin + offset, 1.0);
                        particles[slot].vorticity = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(idx));
                        spawned = spawned + 1u;
                    }
                    if (spawned >= burst_count || full) {
                        break;
                    }
                }
                if (spawned >= burst_count || full) {
                    break;
                }
            }
            if (spawned >= burst_count || full) {
                break;
            }
        }
        return;
    }

    // Continuous source: emit at a steady rate, accumulating a fractional
    // count in meta_data.z (capped at 64 particles per dispatch).
    let prev_acc = bitcast<f32>(src.meta_data.z);
    let total = min(prev_acc + src.params.x * dt, 64.0);
    var spawn_count = u32(floor(total));
    let residual = total - f32(spawn_count);
    sources[idx].meta_data.z = bitcast<u32>(residual);

    for (var k = 0u; k < spawn_count; k = k + 1u) {
        let slot_i = alloc_slot();
        if (slot_i < 0) {
            break;
        }
        let slot = u32(slot_i);
        if (slot >= arrayLength(&particles)) {
            break;
        }

        let seed = hash_u32(idx * 2654435761u + slot * 40503u + k);
        let rx = rand01(seed);
        let ry = rand01(seed + 1u);
        let rz = rand01(seed + 2u);

        let origin = src.origin.xyz;
        let radius = max(src.origin.w, 0.0);
        let jitter = max(src.params.z, 0.0);
        let pos = origin + vec3<f32>(
            (rx * 2.0 - 1.0) * (radius + jitter),
            (ry * 2.0 - 1.0) * jitter,
            (rz * 2.0 - 1.0) * (radius + jitter));
        let vel = vec3<f32>(0.0, -src.params.y, 0.0);

        particles[slot].position = vec4<f32>(pos, 0.0);
        particles[slot].velocity = vec4<f32>(vel, 0.0);
        particles[slot].prev_position = vec4<f32>(pos, 1.0);
        particles[slot].vorticity = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(idx));
    }
}
