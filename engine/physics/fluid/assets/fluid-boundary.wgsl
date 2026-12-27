// Boundary — fluid boundary constraint stage of the GPU PBF solver
//
// Runs one invocation per live fluid particle. Projects particles that have
// penetrated the baked static SDF back to its zero isosurface along the SDF
// gradient, then pushes particles below a configured heightmap back up onto
// the terrain surface, then resolves collisions against dynamic/kinematic
// body local SDF grids. The position is finally clamped to the solver domain.
// The stage also accumulates the analytic ghost boundary density (the missing
// kernel mass inside solids): the ghost fraction is written to ghost_fraction
// (binding 24) and the ghost gradient to vorticity.xyz, preserving vorticity.w
// (source index); density/correct consume these fields.
//
// Binding layout (10 bindings):
//   @binding(0)  storage, read_write — FluidParticle array
//   @binding(1)  uniform             — FluidGlobals
//   @binding(9)  storage, read       — static SDF samples array<f32>
//   @binding(10) uniform             — FluidSDFParams
//   @binding(11) storage, read       — heightmap heights array<f32>
//   @binding(12) uniform             — FluidHeightmapParams
//   @binding(16) storage, read       — FluidBodySDFHeader array
//   @binding(17) storage, read       — body SDF atlas array<f32>
//   @binding(18) storage, read       — Body array
//   @binding(24) storage, read_write — ghost_fraction array<f32>

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_sdf_params
//@oxy:include fluid_heightmap_params
//@oxy:include physics_body
//@oxy:include fluid_body_sdf_header

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 10 storage_uniform sdf_params fluid_sdf_params
//@oxy:group 0 12 storage_uniform heightmap_params fluid_heightmap_params
//@oxy:group 0 16 storage_read body_sdf_headers array<fluid_body_sdf_header>
//@oxy:group 0 18 storage_read rigid_bodies array<physics_body>

// Static SDF, heightmap, and body SDF samples are raw f32 arrays rather than
// WGSL structs, so they are declared manually instead of through an Oxy group
// annotation.
@group(0) @binding(9) var<storage, read> static_sdf: array<f32>;
@group(0) @binding(11) var<storage, read> heightmap_heights: array<f32>;
@group(0) @binding(17) var<storage, read> body_sdf_atlas: array<f32>;
@group(0) @binding(24) var<storage, read_write> ghost_fraction: array<f32>;

fn sdf_index(x: i32, y: i32, z: i32) -> i32 {
    return x + i32(sdf_params.dims.x) * (y + i32(sdf_params.dims.y) * z);
}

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

fn sdf_gradient(p: vec3<f32>) -> vec3<f32> {
    let e = sdf_params.origin.w * 0.5;
    let dx = sdf_sample(p + vec3<f32>(e, 0.0, 0.0)) - sdf_sample(p - vec3<f32>(e, 0.0, 0.0));
    let dy = sdf_sample(p + vec3<f32>(0.0, e, 0.0)) - sdf_sample(p - vec3<f32>(0.0, e, 0.0));
    let dz = sdf_sample(p + vec3<f32>(0.0, 0.0, e)) - sdf_sample(p - vec3<f32>(0.0, 0.0, e));
    return vec3<f32>(dx, dy, dz) / (2.0 * e);
}

fn heightmap_sample_grid(fx: f32, fz: f32) -> f32 {
    let gx = clamp(fx, 0.0, f32(heightmap_params.dims.x - 1u));
    let gz = clamp(fz, 0.0, f32(heightmap_params.dims.y - 1u));
    let x0 = i32(floor(gx));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(heightmap_params.dims.x - 1u));
    let z1 = min(z0 + 1, i32(heightmap_params.dims.y - 1u));
    let tx = gx - floor(gx);
    let tz = gz - floor(gz);
    let w = i32(heightmap_params.dims.x);
    let h00 = heightmap_heights[z0 * w + x0];
    let h10 = heightmap_heights[z0 * w + x1];
    let h01 = heightmap_heights[z1 * w + x0];
    let h11 = heightmap_heights[z1 * w + x1];
    let h0 = mix(h00, h10, tx);
    let h1 = mix(h01, h11, tx);
    return mix(h0, h1, tz);
}

fn heightmap_height(x: f32, z: f32) -> f32 {
    let cell = heightmap_params.origin.z;
    let fx = (x - heightmap_params.origin.x) / cell;
    let fz = (z - heightmap_params.origin.y) / cell;
    return heightmap_sample_grid(fx, fz);
}

fn heightmap_normal(x: f32, z: f32) -> vec3<f32> {
    let cell = heightmap_params.origin.z;
    let fx = (x - heightmap_params.origin.x) / cell;
    let fz = (z - heightmap_params.origin.y) / cell;
    let dhdx = (heightmap_sample_grid(fx + 1.0, fz) - heightmap_sample_grid(fx - 1.0, fz)) / (2.0 * cell);
    let dhdz = (heightmap_sample_grid(fx, fz + 1.0) - heightmap_sample_grid(fx, fz - 1.0)) / (2.0 * cell);
    return normalize(vec3<f32>(-dhdx, 1.0, -dhdz));
}

// quat_rotate_vec3 rotates a vector by a unit quaternion.
// Quaternion layout: (x, y, z, w) where w is the scalar part.
fn quat_rotate_vec3(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let w = q.w;
    let uv = cross(u, v);
    return v + 2.0 * (w * uv + cross(u, uv));
}

// body_sdf_index computes the flat atlas offset for a body-local grid sample.
fn body_sdf_index(header: FluidBodySDFHeader, x: i32, y: i32, z: i32) -> u32 {
    return header.sample_offset + u32(x + i32(header.dims.x) * (y + i32(header.dims.y) * z));
}

// body_sdf_sample trilinearly samples a body-local SDF grid at a local-space
// position using the cell-center convention (local - origin) / cell - 0.5.
fn body_sdf_sample(header: FluidBodySDFHeader, p: vec3<f32>) -> f32 {
    let cell = header.origin.w;
    let g = (p - header.origin.xyz) / cell - vec3<f32>(0.5);
    let gx = clamp(g.x, 0.0, f32(header.dims.x - 1u));
    let gy = clamp(g.y, 0.0, f32(header.dims.y - 1u));
    let gz = clamp(g.z, 0.0, f32(header.dims.z - 1u));
    let x0 = i32(floor(gx));
    let y0 = i32(floor(gy));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(header.dims.x - 1u));
    let y1 = min(y0 + 1, i32(header.dims.y - 1u));
    let z1 = min(z0 + 1, i32(header.dims.z - 1u));
    let tx = gx - floor(gx);
    let ty = gy - floor(gy);
    let tz = gz - floor(gz);

    let c000 = body_sdf_atlas[body_sdf_index(header, x0, y0, z0)];
    let c100 = body_sdf_atlas[body_sdf_index(header, x1, y0, z0)];
    let c010 = body_sdf_atlas[body_sdf_index(header, x0, y1, z0)];
    let c110 = body_sdf_atlas[body_sdf_index(header, x1, y1, z0)];
    let c001 = body_sdf_atlas[body_sdf_index(header, x0, y0, z1)];
    let c101 = body_sdf_atlas[body_sdf_index(header, x1, y0, z1)];
    let c011 = body_sdf_atlas[body_sdf_index(header, x0, y1, z1)];
    let c111 = body_sdf_atlas[body_sdf_index(header, x1, y1, z1)];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

// body_sdf_gradient evaluates the central-difference gradient of a body-local
// SDF field at a local-space position.
fn body_sdf_gradient(header: FluidBodySDFHeader, p: vec3<f32>) -> vec3<f32> {
    let eps = header.origin.w * 0.5;
    let dx = body_sdf_sample(header, p + vec3<f32>(eps, 0.0, 0.0)) - body_sdf_sample(header, p - vec3<f32>(eps, 0.0, 0.0));
    let dy = body_sdf_sample(header, p + vec3<f32>(0.0, eps, 0.0)) - body_sdf_sample(header, p - vec3<f32>(0.0, eps, 0.0));
    let dz = body_sdf_sample(header, p + vec3<f32>(0.0, 0.0, eps)) - body_sdf_sample(header, p - vec3<f32>(0.0, 0.0, eps));
    return vec3<f32>(dx, dy, dz) / (2.0 * eps);
}

struct GhostBoundaryState {
    avail: f32,
    grad: vec3<f32>,
};

// ghost_density_fraction returns the fraction of the Poly6 kernel volume that
// lies inside a planar solid at distance s from the particle center (0.5 at
// the surface, 0 at s >= h).
fn ghost_density_fraction(s: f32, h: f32) -> f32 {
    if (s <= 0.0) {
        return 0.5;
    }
    if (s >= h) {
        return 0.0;
    }
    let t = s / h;
    let t2 = t * t;
    let integral = t * (1.0 + t2 * (-4.0 / 3.0 + t2 * (6.0 / 5.0 + t2 * (-4.0 / 7.0 + t2 * (1.0 / 9.0)))));
    return max(0.5 - (315.0 / 256.0) * integral, 0.0);
}

// ghost_density_gradient returns dF/ds for the ghost density fraction.
fn ghost_density_gradient(s: f32, h: f32) -> f32 {
    if (h <= 0.0) {
        return 0.0;
    }
    if (s <= 0.0) {
        return -(315.0 / 256.0) / h;
    }
    if (s >= h) {
        return 0.0;
    }
    let t = s / h;
    let t2 = t * t;
    let edge = 1.0 - t2;
    return -(315.0 / 256.0) / h * edge * edge * edge * edge;
}

// accumulate_ghost_boundary folds one boundary surface into the running ghost
// state using a product-of-available-fractions combination for corners.
fn accumulate_ghost_boundary(state: GhostBoundaryState, s: f32, n: vec3<f32>, h: f32) -> GhostBoundaryState {
    if (s >= h) {
        return state;
    }
    let sc = max(s, 0.0);
    let f = ghost_density_fraction(sc, h);
    let dFds = ghost_density_gradient(sc, h);
    var out: GhostBoundaryState;
    out.grad = state.grad * (1.0 - f) + n * (dFds * state.avail);
    out.avail = state.avail * (1.0 - f);
    return out;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    if (particles[i].prev_position.w <= 0.0) {
        return;
    }

    var p = particles[i].position.xyz;
    var ghost = GhostBoundaryState(1.0, vec3<f32>(0.0, 0.0, 0.0));

    if (sdf_params.dims.w != 0u) {
        let s = sdf_sample(p);
        if (s < globals.kernel_radius) {
            let grad = sdf_gradient(p);
            let gl = length(grad);
            if (gl > 1e-5) {
                let n = grad / gl;
                if (s < 0.0) {
                    p = p + n * (-s);
                }
                ghost = accumulate_ghost_boundary(ghost, s, n, globals.kernel_radius);
            }
        }
    }

    if (heightmap_params.dims.z != 0u) {
        let cell = heightmap_params.origin.z;
        let hxmin = heightmap_params.origin.x;
        let hxmax = heightmap_params.origin.x + f32(heightmap_params.dims.x - 1u) * cell;
        let hzmin = heightmap_params.origin.y;
        let hzmax = heightmap_params.origin.y + f32(heightmap_params.dims.y - 1u) * cell;
        if (p.x >= hxmin && p.x <= hxmax && p.z >= hzmin && p.z <= hzmax) {
            let h = heightmap_height(p.x, p.z);
            let n = heightmap_normal(p.x, p.z);
            let s = (p.y - h) * n.y;
            if (s < 0.0) {
                p = p - n * s;
                p.y = max(p.y, h);
            }
            ghost = accumulate_ghost_boundary(ghost, s, n, globals.kernel_radius);
        }
    }

    for (var bi = 0u; bi < globals.body_sdf_count; bi = bi + 1u) {
        if (bi >= arrayLength(&body_sdf_headers)) {
            break;
        }
        let header = body_sdf_headers[bi];
        if (header.dims.w == 0u) {
            continue;
        }
        if (header.body_index >= arrayLength(&rigid_bodies)) {
            continue;
        }
        if (header.sample_offset >= arrayLength(&body_sdf_atlas) ||
            header.dims.w > arrayLength(&body_sdf_atlas) - header.sample_offset) {
            continue;
        }
        let body = rigid_bodies[header.body_index];
        if (body.flags == 0u) {
            continue;
        }
        let q = body.quaternion;
        let local = quat_rotate_vec3(vec4<f32>(-q.xyz, q.w), p - body.position.xyz);
        let cell = header.origin.w;
        let lmin = header.origin.xyz;
        let lmax = lmin + vec3<f32>(header.dims.xyz) * cell;
        if (local.x < lmin.x || local.y < lmin.y || local.z < lmin.z ||
            local.x > lmax.x || local.y > lmax.y || local.z > lmax.z) {
            continue;
        }
        let s = body_sdf_sample(header, local);
        if (s < globals.kernel_radius) {
            let gl = body_sdf_gradient(header, local);
            let wg = quat_rotate_vec3(q, gl);
            let wlen = length(wg);
            if (wlen > 1e-5) {
                let n = wg / wlen;
                if (s < 0.0) {
                    p = p + n * (-s);
                }
                ghost = accumulate_ghost_boundary(ghost, s, n, globals.kernel_radius);
            }
        }
    }

    p = clamp(p, globals.domain_min.xyz, globals.domain_max.xyz);

    ghost_fraction[i] = 1.0 - ghost.avail;
    particles[i].vorticity.x = ghost.grad.x;
    particles[i].vorticity.y = ghost.grad.y;
    particles[i].vorticity.z = ghost.grad.z;

    particles[i].position = vec4<f32>(p, particles[i].position.w);
}
