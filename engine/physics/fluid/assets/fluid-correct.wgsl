// Correction — Stage 4 of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Walks the compact per-particle
// neighbor list built once per substep and accumulates the pairwise position
// correction, including the surface-tension-style s_corr term, into the
// delta_pos scratch buffer. A separate apply stage writes the result back to
// the particle positions.
//
// Reference: Macklin & Müller, "Position Based Fluids", ACM TOG 2013 §3
//   Eq. (14): s_corr = -k (W(p_i - p_j, h) / W(delta q, h))^n
//   Eq. (15): delta_p_i += grad_w * (lambda_i + lambda_j + s_corr) * m / rho0
//
// Binding layout (5 bindings):
//   @binding(0)  storage, read       — FluidParticle array (positions, velocity.w = lambda, vorticity.xyz = ghost boundary gradient)
//   @binding(1)  uniform             — FluidGlobals (kernel, rest density, s_corr, particle mass, count)
//   @binding(7)  storage, read_write — delta_pos array<vec4<f32>>
//   @binding(26) storage, read       — neighbor_list array<u32>
//   @binding(27) storage, read       — neighbor_counts array<u32>

//@oxy:include fluid_particle
//@oxy:include fluid_globals

//@oxy:group 0 0 storage_read particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals

// Delta position buffer is declared manually — raw array<vec4<f32>>.
@group(0) @binding(7) var<storage, read_write> delta_pos: array<vec4<f32>>;
// Compact per-particle neighbor list and counts built once per substep.
@group(0) @binding(26) var<storage, read> neighbor_list: array<u32>;
@group(0) @binding(27) var<storage, read> neighbor_counts: array<u32>;

const NEIGHBOR_CAP: u32 = 64u; // Must match fluid.NeighborListCapacity.

const PI: f32 = 3.14159265358979323846;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= globals.particle_count) {
        return;
    }
    if (particles[i].prev_position.w <= 0.0) {
        delta_pos[i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let h = globals.kernel_radius;
    let h2 = h * h;
    let rest_density = max(globals.rest_density, 1e-6);
    let p_i = particles[i].position.xyz;
    let lambda_i = particles[i].velocity.w;

    let h3 = h2 * h;
    let h6 = h3 * h3;
    let h9 = h3 * h3 * h3;
    let poly6_coeff = 315.0 / (64.0 * PI * h9);
    let spiky_coeff = -45.0 / (PI * h6);
    let mass_over_rest = globals.particle_mass / rest_density;

    let dq_r2 = (0.2 * h) * (0.2 * h);
    let dq_term = h2 - dq_r2;
    let w_dq = poly6_coeff * dq_term * dq_term * dq_term;

    var delta_p: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);

    let neighbor_count = neighbor_counts[i];
    let neighbor_base = i * NEIGHBOR_CAP;
    for (var n: u32 = 0u; n < neighbor_count; n = n + 1u) {
        let j = neighbor_list[neighbor_base + n];
        if (j == i) {
            continue;
        }
        let delta = p_i - particles[j].position.xyz;
        let r2 = dot(delta, delta);
        if (r2 >= h2) {
            continue;
        }
        let term = h2 - r2;
        let w = poly6_coeff * term * term * term;
        let ratio = w / max(w_dq, 1e-6);
        let ratio2 = ratio * ratio;
        let s_corr = -globals.s_corr_k * ratio2 * ratio2;
        let r = sqrt(r2);
        if (r > 0.0) {
            let scale = spiky_coeff * (h - r) * (h - r) / r;
            let grad_w = scale * delta;
            delta_p = delta_p + grad_w * (lambda_i + particles[j].velocity.w + s_corr)
                      * mass_over_rest;
        }
    }

    // Ghost boundary self-gradient from the boundary stage (vorticity.xyz): the
    // particle's own pressure constraint reacts against nearby solids.
    delta_p = delta_p + particles[i].vorticity.xyz * lambda_i;

    // Cap the per-iteration correction to a smaller fraction of the kernel
    // radius so a single solver iteration cannot jump through thin solid
    // boundaries and to limit pressure-driven wall run-up. The smaller cap
    // still allows normal rest-density corrections, which are millimetric.
    let max_correction = globals.kernel_radius * 0.1;
    let correction_len = length(delta_p);
    if (correction_len > max_correction) {
        delta_p = delta_p * (max_correction / correction_len);
    }

    delta_pos[i] = vec4<f32>(delta_p, 0.0);
}
