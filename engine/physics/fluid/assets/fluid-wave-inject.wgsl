// Wave Inject — surface wave impulse injection stage
//
// Runs one invocation per live particle after the velocity stage. Detects
// particles crossing downward through the configured wave level and atomically
// injects a Gaussian impulse into the 16-bit fixed-point impulse grid consumed
// by the wave_step stage. Inactive waves, dead particles, particles outside
// the wave bounds, and impacts slower than the minimum impact speed are
// skipped.
//
// Bindings (group 0):
//   binding 0  storage, read        — FluidParticle array
//   binding 1  uniform              — FluidGlobals
//   binding 31 uniform              — WaveParams
//   binding 32 storage, read_write  — wave_impulse array<atomic<i32>>

//@oxy:include fluid_particle
//@oxy:include fluid_globals

//@oxy:group 0 0 storage_read particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals

struct WaveParams {
    origin: vec4<f32>, // minX, minZ, cellSize, levelY
    dims: vec4<u32>,   // nx, nz, curSlice, prevSlice
    params: vec4<f32>, // waveSpeed, damping, dt, active
    inject: vec4<f32>, // injectionHeight, minImpactSpeed, sigmaCells, unused
};

@group(0) @binding(31) var<uniform> wave_params: WaveParams;
@group(0) @binding(32) var<storage, read_write> wave_impulse: array<atomic<i32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (wave_params.params.w < 0.5) {
        return;
    }
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    let particle = particles[i];
    if (particle.prev_position.w <= 0.0) {
        return;
    }

    let level = wave_params.origin.w;
    let cell = max(wave_params.origin.z, 1e-6);
    let min_x = wave_params.origin.x;
    let min_z = wave_params.origin.y;
    let max_x = min_x + f32(wave_params.dims.x) * cell;
    let max_z = min_z + f32(wave_params.dims.y) * cell;

    let pos = particle.position.xyz;
    let prev = particle.prev_position.xyz;
    let vel = particle.velocity.xyz;

    if (pos.x < min_x || pos.x >= max_x || pos.z < min_z || pos.z >= max_z) {
        return;
    }

    let min_impact = wave_params.inject.y;
    if (prev.y >= level && pos.y < level && vel.y < -min_impact) {
        let gx = (pos.x - min_x) / cell;
        let gz = (pos.z - min_z) / cell;
        let sigma = wave_params.inject.z;
        let radius = min(i32(ceil(sigma * 2.5)), 8);
        let strength = wave_params.inject.x;

        for (var dz: i32 = -radius; dz <= radius; dz = dz + 1) {
            for (var dx: i32 = -radius; dx <= radius; dx = dx + 1) {
                let ix = i32(floor(gx)) + dx;
                let iz = i32(floor(gz)) + dz;
                if (ix < 0 || iz < 0 || ix >= i32(wave_params.dims.x) || iz >= i32(wave_params.dims.y)) {
                    continue;
                }
                let fx = f32(dx);
                let fz = f32(dz);
                let w = exp(-0.5 * ((fx * fx + fz * fz) / (sigma * sigma)));
                let val = clamp(strength * w * 65536.0, 0.0, 1e9);
                let iv = i32(val);
                if (iv > 0) {
                    let cell_idx = u32(ix) + u32(iz) * wave_params.dims.x;
                    atomicAdd(&wave_impulse[cell_idx], iv);
                }
            }
        }
    }
}
