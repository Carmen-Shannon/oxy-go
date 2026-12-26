// Wave Step — 2D surface wave propagation stage
//
// Runs one invocation per surface wave cell. Advances the classical 2D wave
// equation with low damping over the three-slice ping-pong heightfield,
// consumes and clears the fixed-point impulse grid, and applies an absorbing
// border: the outer cell ring is pinned to zero (Dirichlet) with a three-cell
// sponge layer that damps energy before it reaches the walls, so waves decay
// at the pool edges instead of reflecting into wall/standing modes. The
// result is written to the next slice, which becomes the current slice
// sampled by the surface gradient and mesh stages.
//
// Bindings (group 0):
//   binding 30 storage, read_write  — wave_state array<f32> (3 slices)
//   binding 31 uniform              — WaveParams
//   binding 32 storage, read_write  — wave_impulse array<atomic<i32>>

struct WaveParams {
    origin: vec4<f32>, // minX, minZ, cellSize, levelY
    dims: vec4<u32>,   // nx, nz, curSlice, prevSlice
    params: vec4<f32>, // waveSpeed, damping, dt, active
    inject: vec4<f32>, // injectionHeight, minImpactSpeed, sigmaCells, unused
};

@group(0) @binding(30) var<storage, read_write> wave_state: array<f32>;
@group(0) @binding(31) var<uniform> wave_params: WaveParams;
@group(0) @binding(32) var<storage, read_write> wave_impulse: array<atomic<i32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (wave_params.params.w < 0.5) {
        return;
    }
    let idx = global_id.x;
    let nx = wave_params.dims.x;
    let nz = wave_params.dims.y;
    let n = nx * nz;
    if (idx >= n) {
        return;
    }

    let cell = max(wave_params.origin.z, 1e-6);
    let ix = i32(idx % nx);
    let iz = i32(idx / nx);

    // Absorbing border/sponge: distance in cells to the nearest wave-grid
    // edge. The outer ring (edge == 0) is a zero Dirichlet boundary that
    // absorbs incident waves, and the three cells inside it form a sponge
    // layer that damps energy before it reaches the walls, preventing
    // reflective wall/standing-mode buildup.
    let edge = min(min(ix, i32(nx - 1u) - ix), min(iz, i32(nz - 1u) - iz));

    let cur_base = wave_params.dims.z * n;
    let prev_base = wave_params.dims.w * n;
    let new_base = (3u - wave_params.dims.z - wave_params.dims.w) * n;

    if (edge == 0) {
        let discarded_impulse = atomicExchange(&wave_impulse[idx], 0);
        wave_state[new_base + idx] = 0.0;
        return;
    }

    // Clamp each neighbor coordinate into the grid rather than wrapping so
    // interior cells sample the zero border at the edge.
    let x_l = max(ix - 1, 0);
    let x_r = min(ix + 1, i32(nx - 1u));
    let z_u = max(iz - 1, 0);
    let z_d = min(iz + 1, i32(nz - 1u));

    let h = wave_state[cur_base + idx];
    let hp = wave_state[prev_base + idx];
    let h_l = wave_state[cur_base + u32(x_l) + u32(iz) * nx];
    let h_r = wave_state[cur_base + u32(x_r) + u32(iz) * nx];
    let h_u = wave_state[cur_base + u32(ix) + u32(z_u) * nx];
    let h_d = wave_state[cur_base + u32(ix) + u32(z_d) * nx];

    let lap = (h_l + h_r + h_u + h_d - 4.0 * h) / (cell * cell);

    let speed = wave_params.params.x;
    let dt = wave_params.params.z;
    let c2dt2 = speed * speed * dt * dt;

    // Consume and clear the impulse, converting from 16-bit fixed point.
    let imp = f32(atomicExchange(&wave_impulse[idx], 0)) / 65536.0;
    let damping = clamp(wave_params.params.y, 0.0, 0.2);

    var h_new = h + (h - hp) * (1.0 - damping) + c2dt2 * lap - imp;
    if (edge < 4) {
        // Sponge layer: damp wave energy more strongly closer to the border
        // (0.925 at edge 1, 0.95 at edge 2, 0.975 at edge 3).
        h_new *= 0.90 + 0.025 * f32(edge);
    }
    wave_state[new_base + idx] = clamp(h_new, -0.75, 0.75);
}
