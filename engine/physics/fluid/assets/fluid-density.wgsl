// Density — Stage 3 of the GPU PBF fluid solver
//
// Runs one invocation per live particle. Walks the compact per-particle
// neighbor list built once per substep by the neighbor-build stage and
// accumulates Poly6 density plus the spiky gradient terms required for the
// constraint denominator. The resulting density is stored in position.w and
// the XPBD lambda in velocity.w.
//
// Reference: Macklin & Müller, "Position Based Fluids", ACM TOG 2013 §3
//   Eq. (7):  rho_i = sum_j m_j W(p_i - p_j, h)
//   Eq. (10): lambda_i = -C_i / (sum_k |grad C_k|^2 + epsilon)
//
// Binding layout (5 bindings):
//   @binding(0)  storage, read_write — FluidParticle array (position.w = density, velocity.w = outgoing lambda, vorticity.xyz = incoming ghost gradient)
//   @binding(1)  uniform             — FluidGlobals (kernel, rest density, particle mass, count)
//   @binding(24) storage, read       — ghost_fraction array<f32>
//   @binding(26) storage, read       — neighbor_list array<u32>
//   @binding(27) storage, read       — neighbor_counts array<u32>

//@oxy:include fluid_particle
//@oxy:include fluid_globals

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals

// Singleton ghost-boundary density fraction written by the boundary stage.
@group(0) @binding(24) var<storage, read> ghost_fraction: array<f32>;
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
        return;
    }

    let h = globals.kernel_radius;
    let h2 = h * h;
    let rest_density = max(globals.rest_density, 1e-6);
    let p_i = particles[i].position.xyz;

    let h3 = h2 * h;
    let h6 = h3 * h3;
    let h9 = h3 * h3 * h3;
    let poly6_coeff = 315.0 / (64.0 * PI * h9);
    let spiky_coeff = -45.0 / (PI * h6);
    let particle_mass = globals.particle_mass;
    let mass_over_rest = particle_mass / rest_density;

    var density: f32 = 0.0;
    var grad_sum: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);
    var grad_sq_sum: f32 = 0.0;

    let neighbor_count = neighbor_counts[i];
    let neighbor_base = i * NEIGHBOR_CAP;
    for (var n: u32 = 0u; n < neighbor_count; n = n + 1u) {
        let j = neighbor_list[neighbor_base + n];
        let delta = p_i - particles[j].position.xyz;
        let r2 = dot(delta, delta);
        if (r2 >= h2) {
            continue;
        }
        let term = h2 - r2;
        let w = poly6_coeff * term * term * term;
        density = density + particle_mass * w;
        if (j != i) {
            let r = sqrt(r2);
            if (r > 0.0) {
                let scale = spiky_coeff * (h - r) * (h - r) / r;
                let g = mass_over_rest * (scale * delta);
                grad_sum = grad_sum + g;
                grad_sq_sum = grad_sq_sum + dot(g, g);
            }
        }
    }

    // The boundary stage stores the ghost boundary density fraction in
    // ghost_fraction (binding 24) and its gradient in vorticity.xyz before
    // this stage runs.
    let ghost_frac = ghost_fraction[i];
    let ghost_grad = particles[i].vorticity.xyz;
    grad_sum = grad_sum + ghost_grad;
    grad_sq_sum = grad_sq_sum + dot(ghost_grad, ghost_grad);

    let denominator = dot(grad_sum, grad_sum) + grad_sq_sum + globals.relaxation_epsilon;
    // Clamp the density constraint to non-negative so the fluid only resists
    // compression; this avoids negative-pressure attraction in sparse,
    // free-falling regions that would fling particles together. ghost_frac
    // restores the kernel mass cut off by nearby solid boundaries.
    let constraint = max(density / rest_density - 1.0 + ghost_frac, 0.0);
    let lambda = -constraint / max(denominator, 1e-6);

    particles[i].position.w = density;
    particles[i].velocity.w = lambda;
}
