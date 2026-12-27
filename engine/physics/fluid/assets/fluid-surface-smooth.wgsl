// Surface Smooth — Stage 1b of GPU fluid surface extraction
//
// Runs one invocation per surface-grid node. Second half of the separable
// 5x5x5 binomial smoothing pass ([1, 4, 6, 4, 1] per axis) over the Poly6
// surface_density field. The X-axis 5-tap convolution was already applied by
// the surface_smooth_x stage and written back into binding 21; this pass
// completes the Y and Z convolutions and writes the full 5x5x5 binomial blur
// to surface_smoothed_density (binding 29). The static-SDF wall mask is applied
// after smoothing so masked solid zeros are not blurred into fluid nodes near
// walls.
//
// Bindings (group 0):
//   binding 9  storage, read        — static SDF samples array<f32>
//   binding 10 uniform              — FluidSDFParams
//   binding 20 uniform              — FluidSurfaceParams
//   binding 21 storage, read        — surface_density array<f32> (X-blurred)
//   binding 29 storage, read_write  — surface_smoothed_density array<f32>
//   binding 33 storage, read        — surface_bounds array<u32> (active surface AABB keys)
//   binding 35 storage, read        — surface_mask array<u32> (per-node surface culling mask)

//@oxy:include fluid_surface_params
//@oxy:include fluid_sdf_params

//@oxy:group 0 10 storage_uniform sdf_params fluid_sdf_params
//@oxy:group 0 20 storage_uniform surface_params fluid_surface_params

// Static SDF samples, the X-blurred density field, and the smoothed density
// field are declared manually.
@group(0) @binding(9) var<storage, read> static_sdf: array<f32>;
@group(0) @binding(21) var<storage, read> surface_density: array<f32>;
@group(0) @binding(29) var<storage, read_write> surface_smoothed_density: array<f32>;
@group(0) @binding(33) var<storage, read> surface_bounds: array<u32>;
// Per-node surface culling mask: 0 = computed surface band, 1 = full interior
// (rest-density sentinel), 2 = empty space.
@group(0) @binding(35) var<storage, read> surface_mask: array<u32>;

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

// sdf_index flattens a static SDF grid coordinate into its row-major index.
fn sdf_index(x: i32, y: i32, z: i32) -> i32 {
    return x + i32(sdf_params.dims.x) * (y + i32(sdf_params.dims.y) * z);
}

// sdf_sample trilinearly samples the baked static SDF at a world-space position
// using the cell-center convention (p - origin) / cell - 0.5.
fn sdf_sample(p: vec3<f32>) -> f32 {
    let cell = sdf_params.origin.w;
    let g = (p - sdf_params.origin.xyz) / cell - vec3<f32>(0.5);
    let gx = clamp(g.x, 0.0, f32(sdf_params.dims.x - 1u));
    let gy = clamp(g.y, 0.0, f32(sdf_params.dims.y - 1u));
    let gz = clamp(g.z, 0.0, f32(sdf_params.dims.z - 1u));
    let x0 = i32(floor(gx));
    let y0 = i32(floor(gy));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(sdf_params.dims.x - 1u));
    let y1 = min(y0 + 1, i32(sdf_params.dims.y - 1u));
    let z1 = min(z0 + 1, i32(sdf_params.dims.z - 1u));
    let tx = gx - floor(gx);
    let ty = gy - floor(gy);
    let tz = gz - floor(gz);

    let c000 = static_sdf[sdf_index(x0, y0, z0)];
    let c100 = static_sdf[sdf_index(x1, y0, z0)];
    let c010 = static_sdf[sdf_index(x0, y1, z0)];
    let c110 = static_sdf[sdf_index(x1, y1, z0)];
    let c001 = static_sdf[sdf_index(x0, y0, z1)];
    let c101 = static_sdf[sdf_index(x1, y0, z1)];
    let c011 = static_sdf[sdf_index(x0, y1, z1)];
    let c111 = static_sdf[sdf_index(x1, y1, z1)];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

// binom5 returns the 5-tap binomial weight [1, 4, 6, 4, 1] for a signed
// per-axis smoothing offset.
fn binom5(i: i32) -> f32 {
    let a = abs(i);
    if (a == 0) {
        return 6.0;
    }
    if (a == 1) {
        return 4.0;
    }
    return 1.0;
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

    let cell = surface_params.origin.w;
    let p = surface_params.origin.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz)) * cell;
    if (!inside_active_bounds(p, 5.0 * cell)) {
        surface_smoothed_density[idx] = 0.0;
        return;
    }

    let mask = surface_mask[idx];
    if (mask == 1u) {
        surface_smoothed_density[idx] = surface_density[idx];
        return;
    }
    if (mask == 2u) {
        surface_smoothed_density[idx] = 0.0;
        return;
    }

    var sum: f32 = 0.0;
    var weight_sum: f32 = 0.0;
    for (var dz: i32 = -2; dz <= 2; dz = dz + 1) {
        let wz = binom5(dz);
        let sz = clamp(i32(iz) + dz, 0, i32(nz) - 1);
        for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
            let wy = binom5(dy);
            let sy = clamp(i32(iy) + dy, 0, i32(ny) - 1);
            let weight = wy * wz;
            let neighbor_idx = u32(ix) + nx * (u32(sy) + ny * u32(sz));
            sum = sum + weight * surface_density[neighbor_idx];
            weight_sum = weight_sum + weight;
        }
    }
    let smoothed = sum / max(weight_sum, 1e-6);

    if (sdf_params.dims.w != 0u && sdf_sample(p) < -surface_params.origin.w) {
        surface_smoothed_density[idx] = 0.0;
        return;
    }
    surface_smoothed_density[idx] = smoothed;
}
