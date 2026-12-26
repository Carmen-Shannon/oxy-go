// Velocity — Stage 5 of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Recovers the final velocity by finite
// differencing the corrected position against the pre-prediction position,
// guarding against a zero timestep, then applies XSPH viscosity blending
// (tuning.viscosity) and Akinci-style pairwise cohesion/surface tension
// (tuning.surface_tension), followed by solid-wall contact: wall-normal
// velocity is reflected with the configured restitution coefficient
// (tuning.boundary_restitution, clamped to [0,1]) and tangential velocity is
// damped with CONTACT_FRICTION when the particle is within skin distance of
// the static SDF. The prev_position live flag is preserved.
//
// Binding layout (7 bindings):
//   @binding(0)  storage, read_write — FluidParticle array (velocity)
//   @binding(1)  uniform             — FluidGlobals (delta_time, particle_count)
//   @binding(9)  storage, read       — static SDF samples array<f32>
//   @binding(10) uniform             — FluidSDFParams
//   @binding(26) storage, read       — neighbor_list array<u32>
//   @binding(27) storage, read       — neighbor_counts array<u32>
//   @binding(34) uniform             — FluidTuningParams (viscosity, boundary_restitution, surface_tension)

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_sdf_params
//@oxy:include fluid_tuning_params

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 10 storage_uniform sdf_params fluid_sdf_params
//@oxy:group 0 34 storage_uniform tuning fluid_tuning_params

// The static SDF samples are a raw f32 array rather than a WGSL struct, so it
// is declared manually instead of through an Oxy group annotation.
@group(0) @binding(9) var<storage, read> static_sdf: array<f32>;
// Compact per-particle neighbor list and counts built once per substep by the
// neighbor-build stage and reused here for the XSPH velocity blend and the
// pairwise cohesion/surface-tension pass.
@group(0) @binding(26) var<storage, read> neighbor_list: array<u32>;
@group(0) @binding(27) var<storage, read> neighbor_counts: array<u32>;

const NEIGHBOR_CAP: u32 = 64u; // Must match fluid.NeighborListCapacity.

const PI: f32 = 3.14159265358979323846;

// poly6 evaluates the Poly6 smoothing kernel W(r^2) used to weight the XSPH
// neighbor velocity blend.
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

// CONTACT_FRICTION damps tangential velocity for particles in contact with
// static solid walls. It is deliberately light so fluid can still spill over
// wall tops and rims; wall-normal inward velocity is still removed.
const CONTACT_FRICTION: f32 = 0.003;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    if (particles[i].prev_position.w <= 0.0) {
        return;
    }

    let dt = max(globals.delta_time, 1e-6);
    let pos = particles[i].position.xyz;
    var vel = (pos - particles[i].prev_position.xyz) / dt;

    // XSPH viscosity and pairwise cohesion (surface tension). When the user
    // sets a positive XSPH coefficient (tuning.viscosity), this particle's
    // velocity is blended toward a kernel-weighted average of its neighbors'
    // post-solve velocities to damp high-frequency motion. When the surface
    // tension coefficient (tuning.surface_tension) is positive, an Akinci-style
    // cohesion kernel pulls the particle toward its neighbors; symmetric
    // interior neighbor weights cancel, so only asymmetric surface/cluster
    // neighborhoods receive a net inward pull, emulating cohesion/surface
    // tension and reducing droplet fragmentation on impact. Slot 0 of each
    // neighbor list is the particle itself, so the loop starts at 1. Neighbor
    // velocities are recovered from positions rather than reading
    // particles[j].velocity, which this pass writes in parallel.
    let visc = max(tuning.viscosity, 0.0);
    let tension = max(tuning.surface_tension, 0.0);
    if (visc > 0.0 || tension > 0.0) {
        let h = globals.kernel_radius;
        let h2 = h * h;
        let h3 = h * h * h;
        let h9 = h3 * h3 * h3;
        let cohesion_coeff = 32.0 / (PI * max(h9, 1e-12));
        let mass_ratio = globals.particle_mass / max(globals.rest_density, 1e-6);
        var accum = vec3<f32>(0.0, 0.0, 0.0);
        var pull = vec3<f32>(0.0, 0.0, 0.0);
        if (i < arrayLength(&neighbor_counts)) {
            let neighbor_count = neighbor_counts[i];
            let base = i * NEIGHBOR_CAP;
            for (var n: u32 = 1u; n < neighbor_count; n = n + 1u) {
                let j = neighbor_list[base + n];
                if (j >= arrayLength(&particles)) {
                    continue;
                }
                if (particles[j].prev_position.w <= 0.0) {
                    continue;
                }
                let delta = pos - particles[j].position.xyz;
                let r2 = dot(delta, delta);
                if (r2 >= h2) {
                    continue;
                }
                let r = sqrt(r2);
                if (visc > 0.0) {
                    let v_j = (particles[j].position.xyz - particles[j].prev_position.xyz) / dt;
                    accum = accum + (v_j - vel) * (poly6(r2, h) * mass_ratio);
                }
                if (tension > 0.0 && r > 1e-5) {
                    let hmr = max(h - r, 0.0);
                    let cohesion_kernel = cohesion_coeff * hmr * hmr * hmr * r2 * r;
                    let dir_to_neighbor = -delta / r;
                    pull = pull + dir_to_neighbor * (cohesion_kernel * mass_ratio);
                }
            }
        }
        if (visc > 0.0) {
            vel = vel + accum * visc;
        }
        if (tension > 0.0) {
            vel = vel + pull * tension * dt;
        }
    }

    if (sdf_params.dims.w != 0u) {
        let s = sdf_sample(pos);
        let skin = sdf_params.origin.w * 0.5;
        if (s < skin) {
            // Boundary restitution reflects the wall-normal velocity with the
            // configured coefficient (tuning.boundary_restitution, clamped to [0,1]).
            // A value of 0 preserves the original inelastic stop.
            let restitution = clamp(tuning.boundary_restitution, 0.0, 1.0);
            let grad = sdf_gradient(pos);
            let gl = length(grad);
            if (gl > 1e-5) {
                let n = grad / gl;
                let vn = dot(vel, n);
                if (vn < 0.0) {
                    vel = vel - n * vn * (1.0 + restitution);
                }
                let vt = vel - n * dot(vel, n);
                vel = n * dot(vel, n) + vt * (1.0 - CONTACT_FRICTION);
            }
        }
    }

    particles[i].velocity = vec4<f32>(vel, 0.0);
}
