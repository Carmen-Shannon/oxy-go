// Surface Smooth X — Stage 1a of GPU fluid surface extraction
//
// Runs one invocation per surface-grid node. First half of a separable 5x5x5
// binomial smoothing pass ([1, 4, 6, 4, 1] per axis) over the raw Poly6
// surface_density field, suppressing particle-scale density noise so it does
// not reach the gradient and mesh stages. The binomial support is ±2 surface
// cells, matching the kernel radius at the current 0.3 m cell size. This pass
// performs the X-axis 5-tap convolution only: it reads the raw density copy at
// binding 29 (written by the surface_density stage) and writes the X-blurred
// density back into binding 21, overwriting the raw field that the final YZ
// pass (surface_smooth) consumes.
//
// Bindings (group 0):
//   binding 20 uniform             — FluidSurfaceParams
//   binding 21 storage, read_write — surface_density array<f32> (X-blurred output)
//   binding 29 storage, read       — surface_smoothed_density array<f32> (raw copy input)
//   binding 33 storage, read       — surface_bounds array<u32> (active surface AABB keys)
//   binding 35 storage, read       — surface_mask array<u32> (per-node surface culling mask)

//@oxy:include fluid_surface_params
//@oxy:group 0 20 storage_uniform surface_params fluid_surface_params

// The raw density copy (binding 29, the X-smoothing ping-pong source) and the
// density field (binding 21, the X-blurred output) are declared manually.
@group(0) @binding(21) var<storage, read_write> surface_density: array<f32>;
@group(0) @binding(29) var<storage, read> surface_smoothed_density: array<f32>;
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
    if (!inside_active_bounds(p, 3.0 * cell)) {
        surface_density[idx] = 0.0;
        return;
    }

    let mask = surface_mask[idx];
    if (mask == 1u) {
        surface_density[idx] = surface_smoothed_density[idx];
        return;
    }
    if (mask == 2u) {
        surface_density[idx] = 0.0;
        return;
    }

    var sum: f32 = 0.0;
    var weight_sum: f32 = 0.0;
    for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
        let wx = binom5(dx);
        let sx = clamp(i32(ix) + dx, 0, i32(nx) - 1);
        sum = sum + wx * surface_smoothed_density[u32(sx) + nx * (iy + ny * iz)];
        weight_sum = weight_sum + wx;
    }
    let x_blurred = sum / max(weight_sum, 1e-6);

    surface_density[idx] = x_blurred;
}
