// Surface Density — Stage 1 of GPU fluid surface extraction
//
// Runs one invocation per node of the surface grid. Gathers neighbors over the
// 27 surrounding spatial-grid cells and accumulates the Poly6 density field
// consumed by the marching-tetrahedra surface pass. Raw density is computed
// everywhere; static-SDF wall masking is applied by the surface_smooth stage
// so the smoothing kernel does not blur masked solid zeros into fluid nodes
// near walls.
//
// Bindings (group 0):
//   binding 0  storage, read        — FluidParticle array
//   binding 1  uniform              — FluidGlobals
//   binding 2  uniform              — FluidGridParams
//   binding 3  storage, read        — grid_counts array<u32>
//   binding 4  storage, read        — grid_start array<u32>
//   binding 6  storage, read        — sorted_indices array<u32>
//   binding 20 uniform              — FluidSurfaceParams
//   binding 21 storage, read_write  — surface_density array<f32>
//   binding 29 storage, read_write  — surface_smoothed_density array<f32> (raw density copy for the X smoothing pass)
//   binding 33 storage, read        — surface_bounds array<u32> (active surface AABB keys)
//   binding 35 storage, read_write  — surface_mask array<u32> (per-node surface culling mask)

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_grid_params
//@oxy:include fluid_surface_params

//@oxy:group 0 0 storage_read particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params

// Spatial-grid neighbor lookup buffers are declared manually — raw array<u32>.
@group(0) @binding(3) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(4) var<storage, read> grid_start: array<u32>;
@group(0) @binding(6) var<storage, read> sorted_indices: array<u32>;

//@oxy:group 0 20 storage_uniform surface_params fluid_surface_params

@group(0) @binding(21) var<storage, read_write> surface_density: array<f32>;
// Raw density copy written alongside surface_density. It is the ping-pong
// source for the separate X-axis smoothing pass (fluid-surface-smooth-x.wgsl).
@group(0) @binding(29) var<storage, read_write> surface_smoothed_density: array<f32>;
// Active surface AABB keys: [minX, minY, minZ, maxX, maxY, maxZ] stored as
// order-preserving u32 float keys written by surface_bounds_reset/reduce.
@group(0) @binding(33) var<storage, read> surface_bounds: array<u32>;
// Per-node surface culling mask: 0 = computed surface band, 1 = full interior
// (rest-density sentinel), 2 = empty space.
@group(0) @binding(35) var<storage, read_write> surface_mask: array<u32>;

const PI: f32 = 3.14159265358979323846;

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

// poly6 evaluates the Poly6 smoothing kernel W(r^2) used for density.
fn poly6(r2: f32, h: f32) -> f32 {
    let h2 = h * h;
    if (r2 >= h2) {
        return 0.0;
    }
    let h3 = h2 * h;
    let h9 = h3 * h3 * h3;
    let term = h2 - r2;
    return 315.0 / (64.0 * PI * h9) * term * term * term;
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

    let p = surface_params.origin.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz)) * surface_params.origin.w;

    let margin = globals.kernel_radius + surface_params.origin.w;
    if (!inside_active_bounds(p, margin)) {
        surface_density[idx] = 0.0;
        surface_smoothed_density[idx] = 0.0;
        surface_mask[idx] = 0u;
        return;
    }

    let h = globals.kernel_radius;
    let h2 = h * h;

    let cell_f = clamp(floor((p - grid_params.grid_origin.xyz) / grid_params.grid_origin.w),
                       vec3<f32>(0.0, 0.0, 0.0),
                       vec3<f32>(f32(grid_params.grid_dims.x) - 1.0,
                                 f32(grid_params.grid_dims.y) - 1.0,
                                 f32(grid_params.grid_dims.z) - 1.0));
    let cx = u32(cell_f.x);
    let cy = u32(cell_f.y);
    let cz = u32(cell_f.z);

    // Occupancy classification: cull fully-interior and fully-empty surface
    // nodes by scanning the 3x3x3 spatial-grid cell neighborhood (which covers
    // the kernel support). Only the surface band falls through to the exact
    // particle gather below.
    let rest_occupancy = (grid_params.grid_origin.w * grid_params.grid_origin.w * grid_params.grid_origin.w) * globals.rest_density / max(globals.particle_mass, 1e-6);
    let interior_min = max(u32(rest_occupancy * 0.75 + 0.5), 1u);

    var total_count: u32 = 0u;
    var all_interior: bool = true;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let gx = i32(cx) + dx;
                let gy = i32(cy) + dy;
                let gz = i32(cz) + dz;
                if (gx < 0 || gy < 0 || gz < 0 ||
                    gx >= i32(grid_params.grid_dims.x) ||
                    gy >= i32(grid_params.grid_dims.y) ||
                    gz >= i32(grid_params.grid_dims.z)) {
                    all_interior = false;
                    continue;
                }
                let flat = u32(gx) + u32(gy) * grid_params.grid_dims.x
                         + u32(gz) * grid_params.grid_dims.x * grid_params.grid_dims.y;
                let count = grid_counts[flat];
                total_count = total_count + count;
                if (count < interior_min) {
                    all_interior = false;
                }
            }
        }
    }

    if (total_count == 0u) {
        surface_density[idx] = 0.0;
        surface_smoothed_density[idx] = 0.0;
        surface_mask[idx] = 2u;
        return;
    }
    if (all_interior) {
        surface_density[idx] = globals.rest_density;
        surface_smoothed_density[idx] = globals.rest_density;
        surface_mask[idx] = 1u;
        return;
    }
    surface_mask[idx] = 0u;

    var density: f32 = 0.0;

    // Gather neighbors over the 3x3x3 spatial-grid cell neighborhood.
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let gx = i32(cx) + dx;
                let gy = i32(cy) + dy;
                let gz = i32(cz) + dz;
                if (gx < 0 || gy < 0 || gz < 0 ||
                    gx >= i32(grid_params.grid_dims.x) ||
                    gy >= i32(grid_params.grid_dims.y) ||
                    gz >= i32(grid_params.grid_dims.z)) {
                    continue;
                }
                let flat = u32(gx) + u32(gy) * grid_params.grid_dims.x
                         + u32(gz) * grid_params.grid_dims.x * grid_params.grid_dims.y;
                let start = grid_start[flat];
                let count = grid_counts[flat];
                for (var n: u32 = 0u; n < count; n = n + 1u) {
                    if (start + n >= arrayLength(&sorted_indices)) {
                        break;
                    }
                    let j = sorted_indices[start + n];
                    if (particles[j].prev_position.w <= 0.0) {
                        continue;
                    }
                    let delta = p - particles[j].position.xyz;
                    let r2 = dot(delta, delta);
                    if (r2 >= h2) {
                        continue;
                    }
                    density = density + globals.particle_mass * poly6(r2, h);
                }
            }
        }
    }

    surface_density[idx] = density;
    surface_smoothed_density[idx] = density;
}
