// Fluid coupling — fluid → rigid body reaction force stage
//
// Runs one invocation per rigid particle of a dynamic body. Gathers fluid
// neighbors over the 27 surrounding grid cells and accumulates the pressure
// and drag reaction forces that the fluid exerts on the rigid particle. The
// accumulated force is added to the rigid particle's force vector while
// preserving the .w contact-torque channel from collision-reaction.
//
// Binding layout (8 bindings):
//   @binding(0)  storage, read       — FluidParticle array
//   @binding(1)  uniform             — FluidGlobals
//   @binding(2)  uniform             — FluidGridParams
//   @binding(3)  storage, read       — grid_counts array<u32>
//   @binding(4)  storage, read       — grid_start array<u32>
//   @binding(6)  storage, read       — sorted_indices array<u32>
//   @binding(18) storage, read       — Body array
//   @binding(19) storage, read_write — Particle array

//@oxy:include fluid_particle
//@oxy:include fluid_globals
//@oxy:include fluid_grid_params
//@oxy:include physics_particle
//@oxy:include physics_body

//@oxy:group 0 0 storage_read fluid_particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 2 storage_uniform grid_params fluid_grid_params
//@oxy:group 0 18 storage_read rigid_bodies array<physics_body>
//@oxy:group 0 19 storage_read_write rigid_particles array<physics_particle>

// Grid counts, start, and sorted-indices buffers are declared manually — raw array<u32>.
@group(0) @binding(3) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(4) var<storage, read> grid_start: array<u32>;
@group(0) @binding(6) var<storage, read> sorted_indices: array<u32>;

//@oxy:inject FLAG_STATIC u32 flag_static
//@oxy:inject FLAG_KINEMATIC u32 flag_kinematic
//@oxy:inject BODY_IDX_MASK u32 body_idx_mask

const PI: f32 = 3.14159265358979323846;

// COUPLING_DRAG_SCALE scales the fluid drag reaction force applied to rigid
// particles. Kept small to avoid destabilizing the rigid integrator.
const COUPLING_DRAG_SCALE: f32 = 0.001;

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

// spiky_grad evaluates the spiky gradient of the smoothing kernel with respect
// to delta = p_i - p_j. Returns zero when r is zero or r >= h.
fn spiky_grad(delta: vec3<f32>, r: f32, h: f32) -> vec3<f32> {
    if (r <= 0.0 || r >= h) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let h2 = h * h;
    let h6 = h2 * h2 * h2;
    let scale = -45.0 / (PI * h6) * (h - r) * (h - r) / r;
    return scale * delta;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= arrayLength(&rigid_particles)) {
        return;
    }
    if (rigid_particles[idx].world_position.w < 0.0) {
        return;
    }

    let body_idx = bitcast<u32>(rigid_particles[idx].local_position.w) & BODY_IDX_MASK;
    if (body_idx >= arrayLength(&rigid_bodies)) {
        return;
    }
    let body = rigid_bodies[body_idx];
    if (body.flags == 0u || (body.flags & (FLAG_STATIC | FLAG_KINEMATIC)) != 0u) {
        return;
    }

    let rigid_pos = rigid_particles[idx].world_position.xyz;
    let rigid_vel = rigid_particles[idx].velocity.xyz;

    let h = globals.kernel_radius;
    let h2 = h * h;
    let rho0 = max(globals.rest_density, 1e-6);
    let mass = globals.particle_mass;
    let dt = max(globals.delta_time, 1e-5);
    let w0 = max(poly6(0.0, h), 1e-6);

    let cell_f = clamp(floor((rigid_pos - grid_params.grid_origin.xyz) / grid_params.grid_origin.w),
                       vec3<f32>(0.0, 0.0, 0.0),
                       vec3<f32>(f32(grid_params.grid_dims.x) - 1.0,
                                 f32(grid_params.grid_dims.y) - 1.0,
                                 f32(grid_params.grid_dims.z) - 1.0));
    let cx = u32(cell_f.x);
    let cy = u32(cell_f.y);
    let cz = u32(cell_f.z);

    var force_sum = vec3<f32>(0.0, 0.0, 0.0);

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = i32(cx) + dx;
                let ny = i32(cy) + dy;
                let nz = i32(cz) + dz;
                if (nx < 0 || ny < 0 || nz < 0 ||
                    nx >= i32(grid_params.grid_dims.x) ||
                    ny >= i32(grid_params.grid_dims.y) ||
                    nz >= i32(grid_params.grid_dims.z)) {
                    continue;
                }
                let flat = u32(nx) + u32(ny) * grid_params.grid_dims.x
                         + u32(nz) * grid_params.grid_dims.x * grid_params.grid_dims.y;
                let start = grid_start[flat];
                let count = grid_counts[flat];
                for (var n: u32 = 0u; n < count; n = n + 1u) {
                    if (start + n >= arrayLength(&sorted_indices)) {
                        continue;
                    }
                    let j = sorted_indices[start + n];
                    if (j >= arrayLength(&fluid_particles)) {
                        continue;
                    }
                    if (fluid_particles[j].prev_position.w <= 0.0) {
                        continue;
                    }
                    let delta = fluid_particles[j].position.xyz - rigid_pos;
                    let r2 = dot(delta, delta);
                    if (r2 >= h2 || r2 <= 1e-12) {
                        continue;
                    }
                    let r = sqrt(r2);
                    let w = poly6(r2, h);
                    let grad = spiky_grad(delta, r, h);

                    // Pressure reaction: positive compression pushes the rigid
                    // particle away from the fluid along the spiky gradient.
                    let compression = max(fluid_particles[j].position.w / rho0 - 1.0, 0.0);
                    force_sum = force_sum + grad * (compression * mass);

                    // Drag reaction: scaled velocity difference weighted by the
                    // normalized kernel falloff.
                    let weight = w / w0;
                    force_sum = force_sum + (fluid_particles[j].velocity.xyz - rigid_vel)
                              * (COUPLING_DRAG_SCALE * mass * weight / dt);
                }
            }
        }
    }

    let old = rigid_particles[idx].force;
    rigid_particles[idx].force = vec4<f32>(old.xyz + force_sum, old.w);
}
