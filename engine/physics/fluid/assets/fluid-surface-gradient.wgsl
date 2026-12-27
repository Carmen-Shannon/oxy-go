// Surface Gradient — Stage 1c of GPU fluid surface extraction
//
// Runs one invocation per surface-grid node. Computes central-difference
// normals directly from the already 5x5x5-smoothed surface density field. No
// additional blur is applied: the separable binomial smoothing stages (the
// separated X and YZ passes) have already suppressed cell-scale
// density ripples, so the mesh stage can trilinearly interpolate a continuous
// normal field across cell boundaries without re-sampling density per triangle.
//
// Bindings (group 0):
//   binding 20 uniform             — FluidSurfaceParams
//   binding 28 storage, read_write — surface_gradients array<vec4<f32>>
//   binding 29 storage, read       — surface_smoothed_density array<f32>
//   binding 30 storage, read       — wave_state array<f32>
//   binding 31 uniform             — WaveParams
//   binding 33 storage, read       — surface_bounds array<u32> (active surface AABB keys)

//@oxy:include fluid_surface_params
//@oxy:group 0 20 storage_uniform surface_params fluid_surface_params

@group(0) @binding(28) var<storage, read_write> surface_gradients: array<vec4<f32>>;
@group(0) @binding(29) var<storage, read> surface_smoothed_density: array<f32>;
@group(0) @binding(33) var<storage, read> surface_bounds: array<u32>;

// bounds_key_to_float decodes an order-preserving u32 float key back to a float.
fn bounds_key_to_float(k: u32) -> f32 {
    var b: u32;
    if ((k & 0x80000000u) != 0u) {
        b = k ^ 0x80000000u;
    } else {
        b = ~k;
    }
    return bitcast<f32>(b);
}

// inside_active_bounds reports whether p falls inside the live-particle AABB
// expanded by margin on every axis.
fn inside_active_bounds(p: vec3<f32>, margin: f32) -> bool {
    if (surface_bounds[0] == 0xFFFFFFFFu) {
        return false;
    }
    let mn = vec3<f32>(bounds_key_to_float(surface_bounds[0]),
                       bounds_key_to_float(surface_bounds[1]),
                       bounds_key_to_float(surface_bounds[2]));
    let mx = vec3<f32>(bounds_key_to_float(surface_bounds[3]),
                       bounds_key_to_float(surface_bounds[4]),
                       bounds_key_to_float(surface_bounds[5]));
    return p.x >= mn.x - margin && p.y >= mn.y - margin && p.z >= mn.z - margin &&
           p.x <= mx.x + margin && p.y <= mx.y + margin && p.z <= mx.z + margin;
}

struct WaveParams {
    origin: vec4<f32>, // minX, minZ, cellSize, levelY
    dims: vec4<u32>,   // nx, nz, curSlice, prevSlice
    params: vec4<f32>, // waveSpeed, damping, dt, active
    inject: vec4<f32>, // injectionHeight, minImpactSpeed, sigmaCells, unused
};

@group(0) @binding(30) var<storage, read> wave_state: array<f32>;
@group(0) @binding(31) var<uniform> wave_params: WaveParams;

// wave_height_at bilinearly samples the current wave slice at world-space
// position (x, z). Returns 0 when the wave overlay is inactive, the wave grid
// has zero dimensions, or the sample falls outside the wave grid. The sampled
// height is edge-tapered so displacement fades smoothly to zero at the
// wave-grid bounds (the pool walls).
fn wave_height_at(x: f32, z: f32) -> f32 {
    if (wave_params.params.w < 0.5) {
        return 0.0;
    }
    let nx = wave_params.dims.x;
    let nz = wave_params.dims.y;
    if (nx == 0u || nz == 0u) {
        return 0.0;
    }
    let cell = max(wave_params.origin.z, 1e-6);
    let gx = (x - wave_params.origin.x) / cell;
    let gz = (z - wave_params.origin.y) / cell;
    if (gx < 0.0 || gz < 0.0 || gx > f32(nx) - 1.0 || gz > f32(nz) - 1.0) {
        return 0.0;
    }
    let x0 = i32(floor(gx));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(nx - 1u));
    let z1 = min(z0 + 1, i32(nz - 1u));
    let tx = gx - floor(gx);
    let tz = gz - floor(gz);
    let new_slice = 3u - wave_params.dims.z - wave_params.dims.w;
    let base = new_slice * (wave_params.dims.x * wave_params.dims.y);
    let h00 = wave_state[base + u32(x0) + u32(z0) * nx];
    let h10 = wave_state[base + u32(x1) + u32(z0) * nx];
    let h01 = wave_state[base + u32(x0) + u32(z1) * nx];
    let h11 = wave_state[base + u32(x1) + u32(z1) * nx];
    let h0 = mix(h00, h10, tx);
    let h1 = mix(h01, h11, tx);
    let sampled = mix(h0, h1, tz);

    // Edge taper: fade the sampled height to zero near all four wave-grid
    // bounds so the displaced surface meets the pool walls at its base level.
    let min_x = wave_params.origin.x;
    let min_z = wave_params.origin.y;
    let max_x = min_x + f32(wave_params.dims.x) * wave_params.origin.z;
    let max_z = min_z + f32(wave_params.dims.y) * wave_params.origin.z;
    let fade_width = max(wave_params.origin.z * 4.0, 1e-4);
    let dist_x = min(x - min_x, max_x - x);
    let dist_z = min(z - min_z, max_z - z);
    let edge_t = clamp(min(dist_x, dist_z) / fade_width, 0.0, 1.0);
    let edge_fade = edge_t * edge_t * (3.0 - 2.0 * edge_t);
    return sampled * edge_fade;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    let nx = surface_params.dims.x + 1u;
    let ny = surface_params.dims.y + 1u;
    let nz = surface_params.dims.z + 1u;
    if (idx >= nx * ny * nz) {
        return;
    }

    let iz = idx / (nx * ny);
    let rem = idx % (nx * ny);
    let iy = rem / nx;
    let ix = rem % nx;
    let cell = max(surface_params.origin.w, 1e-6);

    let p = surface_params.origin.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz)) * cell;
    if (!inside_active_bounds(p, 6.0 * cell)) {
        surface_gradients[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let xm = max(ix, 1u) - 1u;
    let xp = min(ix + 1u, nx - 1u);
    let ym = max(iy, 1u) - 1u;
    let yp = min(iy + 1u, ny - 1u);
    let zm = max(iz, 1u) - 1u;
    let zp = min(iz + 1u, nz - 1u);

    let d_xp = surface_smoothed_density[xp + nx * (iy + ny * iz)];
    let d_xm = surface_smoothed_density[xm + nx * (iy + ny * iz)];
    let d_yp = surface_smoothed_density[ix + nx * (yp + ny * iz)];
    let d_ym = surface_smoothed_density[ix + nx * (ym + ny * iz)];
    let d_zp = surface_smoothed_density[ix + nx * (iy + ny * zp)];
    let d_zm = surface_smoothed_density[ix + nx * (iy + ny * zm)];

    var dx = (d_xp - d_xm) / (f32(xp - xm) * cell);
    let dy = (d_yp - d_ym) / (f32(yp - ym) * cell);
    var dz = (d_zp - d_zm) / (f32(zp - zm) * cell);

    // Tilt the density-gradient normal by the surface wave slope near the
    // configured wave level. The mesh stage displaces vertices by the same
    // heightfield, so folding the slope into the gradient keeps normals
    // consistent with the displaced geometry. Wave height and slope are both
    // edge-tapered, so the tilt fades to zero at the wave-grid bounds.
    if (wave_params.params.w >= 0.5 &&
        p.x >= wave_params.origin.x && p.x <= wave_params.origin.x + f32(wave_params.dims.x) * wave_params.origin.z &&
        p.z >= wave_params.origin.y && p.z <= wave_params.origin.y + f32(wave_params.dims.y) * wave_params.origin.z &&
        abs(p.y - wave_params.origin.w) < 0.75) {
        let wave_cell = max(wave_params.origin.z, 1e-6);
        let wx = (wave_height_at(p.x + wave_cell, p.z) - wave_height_at(p.x - wave_cell, p.z)) / (2.0 * wave_cell);
        let wz = (wave_height_at(p.x, p.z + wave_cell) - wave_height_at(p.x, p.z - wave_cell)) / (2.0 * wave_cell);
        dx = dx - dy * wx;
        dz = dz - dy * wz;
    }

    surface_gradients[idx] = vec4<f32>(dx, dy, dz, 0.0);
}
