// Collision detection & contact force computation — Stage 3 of the GPU rigid body pipeline
//
// Runs one invocation per particle. For each particle, searches the 27
// neighboring grid cells for nearby particles, performs sphere-sphere
// distance checks, and accumulates contact forces using a contact-active
// dashpot (normal damping that does not vanish at rest), a bounce→damping-ratio
// mapping, Coulomb/static friction, and a clamped rolling-resistance torque.
//
// The bounded normal-damping impulse and the Coulomb impulse clamp together form
// an in-contact velocity deadband (A5): normal damping never reverses the
// relative normal velocity and Coulomb friction cancels small tangential
// relative velocities. Bodies remain fully active — this is contact
// stabilization, NOT sleep/deactivation; no body is ever removed from the
// active set.
//
// Reference: GPU Gems 3, Chapter 29 §29.2.5 — Collision Detection and Reaction
//   Eq. 10: f_spring = -k (d - |r_ij|) n_ij        — repulsive spring
//
// Binding layout (7 bindings):
//   @binding(0) storage, read       — GridCell array  (neighbor lookup)
//   @binding(1) storage, read_write — Particle array  (read positions/velocities; write force)
//   @binding(2) storage, read       — GridParams      (grid origin, dims)
//   @binding(3) uniform             — PhysicsGlobals  (DEM coefficients, particle_diameter)
//   @binding(4) storage, read       — Body array      (per-body mass/inertia/momentum)
//   @binding(5) storage, read       — BodyProps array (per-body friction/bounce/rolling resistance)
//   @binding(6) storage, read       — collider_data: array<u32> (packed static mesh BVH colliders)

//@oxy:include physics_grid
//@oxy:include physics_particle
//@oxy:include physics_grid_params
//@oxy:include physics_globals
//@oxy:include physics_body
//@oxy:include physics_body_props

//@oxy:group 0 0 storage_read grid array<physics_grid>
//@oxy:group 0 1 storage_read_write particles array<physics_particle>
//@oxy:group 0 2 storage_read grid_params physics_grid_params
//@oxy:group 0 3 storage_uniform globals physics_globals
//@oxy:group 0 4 storage_read bodies array<physics_body>
//@oxy:group 0 5 storage_read body_props array<physics_body_props>

// Manual binding for canonical physics buffer 8 (packed static mesh BVH
// collider data). The scene maps this by the exact variable name below, so
// there is deliberately no Oxy group annotation for it.
@group(0) @binding(6) var<storage, read> collider_data: array<u32>;

// physics_contact is a single particle-particle contact record emitted by the
// collision shader for CPU-side scripting events. One record is written per
// unordered body pair, deduped on the GPU via the body_i < body_j guard.
struct physics_contact {
    body_a: u32,
    body_b: u32,
    depth: f32,
    _pad: u32,
    point: vec3<f32>,
    _pad2: f32,
    normal: vec3<f32>,
    _pad3: f32,
};

// Manual bindings for canonical physics buffers 9 (contact counter) and 10
// (contact records). The scene maps these by the exact variable names below,
// so there is deliberately no Oxy group annotation for them.
@group(0) @binding(7) var<storage, read_write> contact_counter: atomic<u32>;
@group(0) @binding(8) var<storage, read_write> contacts: array<physics_contact>;

//@oxy:inject EMPTY u32 empty_sentinel
//@oxy:inject FLAG_KINEMATIC u32 flag_kinematic
//@oxy:inject MESH_COLLIDER_DESC_WORDS u32 mesh_collider_desc_words
//@oxy:inject BVH_NODE_WORDS u32 bvh_node_words
//@oxy:inject MESH_TRIANGLE_WORDS u32 mesh_triangle_words
//@oxy:inject FLAG_MESH_COLLIDER_STATIC u32 flag_mesh_collider_static
//@oxy:inject FLAG_MESH_COLLIDER_SKINNED u32 flag_mesh_collider_skinned
//@oxy:inject MESH_COLLIDER_OWNER_SHIFT u32 mesh_collider_owner_shift

// PI is used by the bounce→damping-ratio mapping (A2).
const PI: f32 = 3.141592653589793;

// bounce_to_zeta maps a restitution coefficient e to a damping ratio ζ using
// the standard relation ζ = -ln(e) / sqrt(π² + ln²(e)) (A2).
// e is clamped to (0, 1) so ln(e) stays finite; e=0.05 → ζ≈0.69, e=0.4 → ζ≈0.28.
fn bounce_to_zeta(e: f32) -> f32 {
    let ec = clamp(e, 0.0001, 0.9999);
    let l = log(ec);
    return -l / sqrt(PI * PI + l * l);
}

// effective_mass returns the reduced mass of a contact pair from their inverse
// masses: 1 / (inv_m_i + inv_m_j). Returns 0 for static-static contacts
// (both inverse masses zero) so damping/friction on those pairs is inert.
fn effective_mass(inv_m_i: f32, inv_m_j: f32) -> f32 {
    let inv_sum = inv_m_i + inv_m_j;
    if (inv_sum <= 1e-8) {
        return 0.0;
    }
    return 1.0 / inv_sum;
}

// quat_to_mat3 converts a unit quaternion to a 3×3 rotation matrix.
// Returns column-major mat3x3 matching WGSL convention.
fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;

    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;

    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;

    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    return mat3x3<f32>(
        vec3<f32>(1.0 - (yy + zz), xy + wz,         xz - wy),         // column 0
        vec3<f32>(xy - wz,          1.0 - (xx + zz), yz + wx),         // column 1
        vec3<f32>(xz + wy,          yz - wx,          1.0 - (xx + yy)) // column 2
    );
}

// body_angular_velocity computes the world-space angular velocity of a body from
// its quaternion, body-space inverse inertia tensor, and angular momentum.
// Matches the derivation in particle-values.wgsl (Eq. 6).
fn body_angular_velocity(b: Body) -> vec3<f32> {
    let r = quat_to_mat3(b.quaternion);
    let inv_i_world = r * b.inv_inertia_tensor_body * transpose(r);
    return inv_i_world * b.angular_momentum.xyz;
}

// collider_f32 reads the f32 value stored in the packed collider word buffer at
// word_index via a bitcast (all collider fields are packed as u32 words).
fn collider_f32(word_index: u32) -> f32 {
    return bitcast<f32>(collider_data[word_index]);
}

// sphere_hits_collider_node reports whether the sphere centered at p with radius
// r overlaps the BVH node AABB whose min corner words start at word_base and
// whose max corner words start at word_base + 4.
fn sphere_hits_collider_node(p: vec3<f32>, r: f32, word_base: u32) -> bool {
    let mn = vec3<f32>(
        collider_f32(word_base + 0u),
        collider_f32(word_base + 1u),
        collider_f32(word_base + 2u),
    );
    let mx = vec3<f32>(
        collider_f32(word_base + 4u),
        collider_f32(word_base + 5u),
        collider_f32(word_base + 6u),
    );
    let q = clamp(p, mn, mx);
    let d = p - q;
    return dot(d, d) <= r * r;
}

// closest_point_on_triangle returns the point on triangle (a, b, c) closest to p
// using Ericson's Voronoi region test (Real-Time Collision Detection §5.1.5).
fn closest_point_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / max(d1 - d3, 1e-8);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / max(d2 - d6, 1e-8);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let denom = max((d4 - d3) + (d5 - d6), 1e-8);
        let w = (d4 - d3) / denom;
        return b + (c - b) * w;
    }

    let denom = max(va + vb + vc, 1e-8);
    let v = vb / denom;
    let w = vc / denom;
    return a + ab * v + ac * w;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= globals.particle_count) {
        return;
    }

    // Skip dead particles — no forces to compute.
    if (particles[idx].world_position.w < 0.0) {
        particles[idx].force = vec4<f32>(0.0);
        return;
    }

    let pos_i = particles[idx].world_position.xyz;
    let vel_i = particles[idx].velocity.xyz;
    let body_i = bitcast<u32>(particles[idx].local_position.w) & 0xFFFFFFu;

    // Per-body state for this particle's owner: mass/inertia, material props,
    // and derived contact-law coefficients. globals.spring_coeff remains the
    // contact spring; globals.damping_coeff / globals.shear_coeff stay on the
    // globals struct for API compatibility but are no longer used by this
    // contact law (per-body bounce/friction replace them).
    let body_i_data = bodies[body_i];
    let inv_m_i = body_i_data.inverse_mass;
    let props_i = body_props[body_i];
    let zeta_i = bounce_to_zeta(props_i.bounce);
    let mu_i = max(props_i.friction, 0.0);
    let dt = max(globals.delta_time, 1e-6);
    let k_spring = globals.spring_coeff;

    let diameter = globals.particle_diameter;
    let radius = diameter * 0.5;
    let cell_size = grid_params.grid_origin.w;
    let dims = grid_params.grid_dims.xyz;

    // Eq. 9: particle's grid cell using the effective cell_size from
    // grid_build_params. When the grid is proportionally scaled to fit
    // max_grid_cells, cell_size > diameter so indices naturally fit within
    // dims. Clamp retained as a float-precision safety net.
    let g_raw = vec3<i32>(floor((pos_i - grid_params.grid_origin.xyz) / cell_size));
    let g = clamp(g_raw, vec3<i32>(0), vec3<i32>(dims) - vec3<i32>(1));

    var force = vec3<f32>(0.0);

    // Per-axis wall force accumulators (Fix B). Contacts from perpendicular
    // wall faces are bucketed by the dominant axis of the wall's surface
    // normal and averaged independently. This prevents floor contacts from
    // diluting side-wall containment and vice versa at corners.
    var wall_force_x = vec3<f32>(0.0);
    var wall_count_x = 0u;
    var wall_force_y = vec3<f32>(0.0);
    var wall_count_y = 0u;
    var wall_force_z = vec3<f32>(0.0);
    var wall_count_z = 0u;

    var pp_force = vec3<f32>(0.0);    // force from dynamic body (fluid) particles
    var pp_contacts = 0u;             // dynamic particle-particle contact count

    // Surface contact torque accumulators — the contact arm from body center
    // to the contact surface is -radius * n. The torque from each contact is
    // cross(-radius * n, f_contact). This produces rolling torque from shear
    // (friction) forces and is essential for single-particle bodies where the
    // standard torque formula cross(rel_pos, f) yields zero.
    var wall_torque_x = vec3<f32>(0.0);
    var wall_torque_y = vec3<f32>(0.0);
    var wall_torque_z = vec3<f32>(0.0);
    var pp_torque = vec3<f32>(0.0);
    var kin_force = vec3<f32>(0.0);
    var kin_contacts = 0u;
    var kin_torque = vec3<f32>(0.0);
    var bp_torque = vec3<f32>(0.0);
    var mesh_force = vec3<f32>(0.0);
    var mesh_torque = vec3<f32>(0.0);
    var mesh_contacts = 0u;

    // Search the 27 neighbor cells (3×3×3 block centered on the particle's
    // cell), walking each cell's linked list of particles.
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let nc = g + vec3<i32>(dx, dy, dz);

                // Skip out-of-bounds cells
                if (any(nc < vec3<i32>(0)) || any(nc >= vec3<i32>(dims))) {
                    continue;
                }

                let cell = u32(nc.x) + u32(nc.y) * dims.x + u32(nc.z) * dims.x * dims.y;

                // Walk this cell's linked list of particles
                var j = grid[cell].head;
                var guard = 0u;
                while (j != EMPTY && guard < 4096u) {
                    let next_j = particles[j].next_index;
                    guard += 1u;

                    if (j == idx) {
                        j = next_j;
                        continue;
                    }

                    // Skip same-body collisions
                    let body_j = bitcast<u32>(particles[j].local_position.w) & 0xFFFFFFu;
                    if (body_j == body_i) {
                        j = next_j;
                        continue;
                    }

                    let pos_j = particles[j].world_position.xyz;
                    let r_ij = pos_i - pos_j;
                    let dist = length(r_ij);

                    if (dist >= diameter || dist < 1e-8) {
                        j = next_j;
                        continue;
                    }

                    // Contact normal (points from j toward i)
                    let n = r_ij / dist;
                    let penetration = diameter - dist;

                    // Emit one contact record per particle pair for CPU-side
                    // scripting events. The pair is visited from both sides,
                    // so only the body_i < body_j direction writes a record.
                    if (body_i < body_j) {
                        let slot = atomicAdd(&contact_counter, 1u);
                        if (slot < arrayLength(&contacts)) {
                            contacts[slot] = physics_contact(
                                body_i,
                                body_j,
                                penetration,
                                0u,
                                (pos_i + pos_j) * 0.5,
                                0.0,
                                n,
                                0.0,
                            );
                        }
                    }

                    // Relative velocity
                    let vel_j = particles[j].velocity.xyz;
                    let v_rel = vel_i - vel_j;

                    // Eq. 10: repulsive spring force (shared by all contact paths)
                    // n points from j toward i (outward), so positive coefficient
                    // pushes i away from j (repulsive).
                    let f_spring = k_spring * penetration * n;

                    // Kinematic bodies (e.g. the animated fox) also use
                    // world_position.w = 1.0, but must NOT share the static
                    // wall bucket/averaging path: classify them via body flags.
                    let is_kinematic = (bodies[body_j].flags & FLAG_KINEMATIC) != 0u;
                    let is_wall = !is_kinematic && particles[j].world_position.w > 0.5;
                    if (is_wall) {
                        let sn = particles[j].surface_normal;

                        // Determine wall contact force and bucketing axis.
                        var wall_f: vec3<f32>;
                        var wall_t: vec3<f32>;
                        var bucket_axis: vec3<f32>;

                        // Wall contacts treat the wall as infinite mass: reduced
                        // mass comes from particle i alone, and the damping ratio /
                        // friction use particle i's per-body props only.
                        let m_eff_wall = effective_mass(inv_m_i, 0.0);
                        let c_wall = min(2.0 * zeta_i * sqrt(k_spring * m_eff_wall), 1.8 * m_eff_wall / dt);

                        if (sn.w > 0.5) {
                            // Fix A: Surface-normal-directed DEM for static walls.
                            // Instead of using the center-to-center contact normal n
                            // (which reverses direction once the fluid particle passes
                            // the wall particle, actively ejecting it through the wall),
                            // redirect all contact components along the wall's stored
                            // surface normal sn. The surface normal always points toward
                            // the box interior, so the spring ALWAYS pushes the fluid
                            // particle back inside — whether it's approaching the wall,
                            // resting on it, or has penetrated past the surface.
                            let sn_dir = sn.xyz;

                            // Spring along surface normal — always restoring
                            let f_spring_sn = k_spring * penetration * sn_dir;

                            // Contact-active normal damping (A1/A2): full dashpot
                            // damping whenever contact exists, independent of
                            // penetration depth. The impulse is clamped so damping
                            // never reverses the relative normal velocity (A5).
                            let v_n_sn_scalar = dot(v_rel, sn_dir);
                            let j_desired_sn = -c_wall * v_n_sn_scalar * dt;
                            let j_damp_sn = clamp(j_desired_sn, -m_eff_wall * abs(v_n_sn_scalar), m_eff_wall * abs(v_n_sn_scalar));
                            let f_damp_sn = (j_damp_sn / dt) * sn_dir;

                            // Coulomb/static friction (A3): static regime below
                            // μ|f_n|, kinetic ramp η|v_t| above it. Cancels small
                            // tangential relative velocities (in-contact deadband, A5).
                            let f_n_sn_mag = abs(dot(f_spring_sn + f_damp_sn, sn_dir));
                            let v_t_sn = v_rel - v_n_sn_scalar * sn_dir;
                            let v_t_sn_len = length(v_t_sn);
                            let f_t_sn_mag = min(mu_i * f_n_sn_mag, (m_eff_wall / dt) * v_t_sn_len);
                            var f_shear_sn = vec3<f32>(0.0);
                            if (v_t_sn_len > 1e-6) {
                                f_shear_sn = -(f_t_sn_mag / v_t_sn_len) * v_t_sn;
                            }

                            wall_f = f_spring_sn + f_damp_sn + f_shear_sn;
                            wall_t = cross(-radius * sn_dir, wall_f);
                            bucket_axis = abs(sn_dir);
                        } else {
                            // Kinematic/dynamic wall without surface normal: use
                            // the contact normal n with the original DEM spring and
                            // the contact-active dashpot + Coulomb friction.
                            let v_n_scalar = dot(v_rel, n);
                            let j_desired = -c_wall * v_n_scalar * dt;
                            let j_damp = clamp(j_desired, -m_eff_wall * abs(v_n_scalar), m_eff_wall * abs(v_n_scalar));
                            let f_damp = (j_damp / dt) * n;

                            let f_n_mag = abs(dot(f_spring + f_damp, n));
                            let v_t = v_rel - v_n_scalar * n;
                            let v_t_len = length(v_t);
                            let f_t_mag = min(mu_i * f_n_mag, (m_eff_wall / dt) * v_t_len);
                            var f_shear = vec3<f32>(0.0);
                            if (v_t_len > 1e-6) {
                                f_shear = -(f_t_mag / v_t_len) * v_t;
                            }

                            let f_contact_wall = f_spring + f_damp + f_shear;
                            wall_f = f_contact_wall;
                            wall_t = cross(-radius * n, f_contact_wall);
                            bucket_axis = abs(n);
                        }

                        // Fix B: per-axis bucketing by dominant axis
                        if (bucket_axis.x >= bucket_axis.y && bucket_axis.x >= bucket_axis.z) {
                            wall_force_x += wall_f;
                            wall_count_x += 1u;
                            wall_torque_x += wall_t;
                        } else if (bucket_axis.y >= bucket_axis.z) {
                            wall_force_y += wall_f;
                            wall_count_y += 1u;
                            wall_torque_y += wall_t;
                        } else {
                            wall_force_z += wall_f;
                            wall_count_z += 1u;
                            wall_torque_z += wall_t;
                        }
                    } else if (is_kinematic) {
                        // Kinematic body contact (e.g. animated fox): infinite-mass
                        // partner like a wall, but uses averaged body props and the
                        // kinematic particle velocity (written by bone-particle-update)
                        // rather than being merged into the static wall buckets.
                        let m_eff_k = effective_mass(inv_m_i, bodies[body_j].inverse_mass);
                        let zeta_eff_k = 0.5 * (zeta_i + bounce_to_zeta(body_props[body_j].bounce));
                        let c_kin = min(2.0 * zeta_eff_k * sqrt(k_spring * m_eff_k), 1.8 * m_eff_k / dt);

                        let kin_normal = vec3<f32>(
                            particles[j].normal_x,
                            particles[j].normal_y,
                            particles[j].normal_z,
                        );
                        var n_contact = n;
                        if (length(kin_normal) > 0.5) {
                            n_contact = normalize(kin_normal);
                        }
                        let f_spring_k = k_spring * penetration * n_contact;

                        let v_n_k = dot(v_rel, n_contact);
                        let j_desired_k = -c_kin * v_n_k * dt;
                        let j_damp_k = clamp(j_desired_k, -m_eff_k * abs(v_n_k), m_eff_k * abs(v_n_k));
                        let f_damp_k = (j_damp_k / dt) * n_contact;

                        let f_n_k_mag = abs(dot(f_spring_k + f_damp_k, n_contact));
                        let v_t_k = v_rel - v_n_k * n_contact;
                        let v_t_k_len = length(v_t_k);
                        let mu_eff_k = 0.5 * (mu_i + max(body_props[body_j].friction, 0.0));
                        let f_t_k_mag = min(mu_eff_k * f_n_k_mag, (m_eff_k / dt) * v_t_k_len);
                        var f_shear_k = vec3<f32>(0.0);
                        if (v_t_k_len > 1e-6) {
                            f_shear_k = -(f_t_k_mag / v_t_k_len) * v_t_k;
                        }

                        let f_contact_k = f_spring_k + f_damp_k + f_shear_k;
                        let arm_k = -radius * n_contact;
                        kin_force += f_contact_k;
                        kin_contacts += 1u;
                        kin_torque += cross(arm_k, f_contact_k);
                    } else {
                        // Dynamic body contact: use the contact pair's reduced mass
                        // and the average of both bodies' material props.
                        let m_eff = effective_mass(inv_m_i, bodies[body_j].inverse_mass);
                        let zeta_eff = 0.5 * (zeta_i + bounce_to_zeta(body_props[body_j].bounce));
                        let c_contact = min(2.0 * zeta_eff * sqrt(k_spring * m_eff), 1.8 * m_eff / dt);

                        // Contact-active normal damping (A1/A2)
                        let v_n_scalar = dot(v_rel, n);
                        let j_desired = -c_contact * v_n_scalar * dt;
                        let j_damp = clamp(j_desired, -m_eff * abs(v_n_scalar), m_eff * abs(v_n_scalar));
                        let f_damp = (j_damp / dt) * n;

                        // Coulomb/static friction (A3)
                        let f_n_mag = abs(dot(f_spring + f_damp, n));
                        let v_t = v_rel - v_n_scalar * n;
                        let v_t_len = length(v_t);
                        let mu_eff = 0.5 * (mu_i + max(body_props[body_j].friction, 0.0));
                        let f_t_mag = min(mu_eff * f_n_mag, (m_eff / dt) * v_t_len);
                        var f_shear = vec3<f32>(0.0);
                        if (v_t_len > 1e-6) {
                            f_shear = -(f_t_mag / v_t_len) * v_t;
                        }

                        let f_contact = f_spring + f_damp + f_shear;

                        let contact_arm = -radius * n;
                        let torque_contrib = cross(contact_arm, f_contact);
                        pp_force += f_contact;
                        pp_contacts += 1u;
                        pp_torque += torque_contrib;
                    }

                    j = next_j;
                }
            }
        }
    }

    // Per-axis wall force averaging (Fix B). Each axis group is averaged
    // independently so perpendicular wall faces maintain full containment
    // force at corners. With Fix A redirecting forces along the surface
    // normal, all contacts in a group push in the same direction — averaging
    // yields effective k = k_spring (500), well within the stability limit
    // of 4m/dt² = 2880.
    //
    // Multi-axis attenuation: when multiple axis groups are active (corners),
    // the combined wall force magnitude would be √2× or √3× a single wall.
    // Dividing by √(active_count) normalizes the total magnitude so that
    // corners don't eject particles upward — matching observed fluid behavior
    // where corners are calm zones, not pressure amplifiers.
    var wall_axes_active = 0u;
    if (wall_count_x > 0u) { wall_axes_active += 1u; }
    if (wall_count_y > 0u) { wall_axes_active += 1u; }
    if (wall_count_z > 0u) { wall_axes_active += 1u; }
    let corner_atten = select(1.0, inverseSqrt(f32(wall_axes_active)), wall_axes_active > 1u);

    if (wall_count_x > 0u) {
        force += wall_force_x / f32(wall_count_x) * corner_atten;
    }
    if (wall_count_y > 0u) {
        force += wall_force_y / f32(wall_count_y) * corner_atten;
    }
    if (wall_count_z > 0u) {
        force += wall_force_z / f32(wall_count_z) * corner_atten;
    }

    // Average fluid-fluid forces across contacts to prevent multi-contact
    // instability. With N contacts, the raw accumulated DEM force has
    // effective coefficients N×k, N×c, N×μ — easily blowing past the
    // explicit Euler stability limit c < 2m/dt. Dividing by N keeps
    // per-particle effective coefficients bounded.
    if (pp_contacts > 0u) {
        force += pp_force / f32(pp_contacts);
    }
    if (kin_contacts > 0u) {
        force += kin_force / f32(kin_contacts);
    }

    // Analytical boundary plane collision — each plane yields exactly one contact,
    // eliminating the multi-contact force amplification caused by particle-based walls.
    // Plane convention: (normal.xyz, d) where normal points INTO the containment volume
    // and dot(n, p) + d >= 0 means the point p is inside.
    // Each plane has a Y activation range (y_min, y_max) so walls stop at a finite height.
    for (var bp = 0u; bp < globals.boundary_count; bp++) {
        let plane = globals.boundary_planes[bp];
        let n_bp = plane.xyz;
        let d_bp = plane.w;

        // Y activation range — skip this plane when the particle is outside the range
        let yr = globals.boundary_y_ranges[bp];
        if (pos_i.y < yr.x || pos_i.y > yr.y) {
            continue;
        }

        // Signed distance from particle center to plane surface
        let sd = dot(n_bp, pos_i) + d_bp;

        // Only interact when particle center is inside the container (sd > 0).
        // If sd <= 0 the particle has already escaped the boundary — let it
        // free-fall rather than pulling it back in like a vacuum.
        if (sd <= 0.0 || sd >= radius) {
            continue;
        }

        // Clamp penetration to one full diameter to prevent runaway forces
        let pen_bp = min(radius - sd, diameter);

        // Spring: push particle along inward normal (away from wall)
        let f_bp_spring = k_spring * pen_bp * n_bp;

        // Contact-active normal damping (A1/A2): the boundary plane is a
        // stationary infinite mass, so v_rel = vel_i and the contact normal is
        // n_bp. Damping is active whenever the plane is in contact and does not
        // scale with penetration depth.
        let m_eff_bp = effective_mass(inv_m_i, 0.0);
        let c_bp = min(2.0 * zeta_i * sqrt(k_spring * m_eff_bp), 1.8 * m_eff_bp / dt);
        let v_n_bp_scalar = dot(vel_i, n_bp);
        let j_desired_bp = -c_bp * v_n_bp_scalar * dt;
        let j_damp_bp = clamp(j_desired_bp, -m_eff_bp * abs(v_n_bp_scalar), m_eff_bp * abs(v_n_bp_scalar));
        let f_bp_damp = (j_damp_bp / dt) * n_bp;

        // Coulomb/static friction (A3) on the boundary plane — provides friction
        // so that sliding particles experience a rolling torque.
        let f_n_bp_mag = abs(dot(f_bp_spring + f_bp_damp, n_bp));
        let v_t_bp = vel_i - v_n_bp_scalar * n_bp;
        let v_t_bp_len = length(v_t_bp);
        let f_t_bp_mag = min(mu_i * f_n_bp_mag, (m_eff_bp / dt) * v_t_bp_len);
        var f_bp_shear = vec3<f32>(0.0);
        if (v_t_bp_len > 1e-6) {
            f_bp_shear = -(f_t_bp_mag / v_t_bp_len) * v_t_bp;
        }

        let f_bp = f_bp_spring + f_bp_damp + f_bp_shear;
        force += f_bp;

        // Surface contact torque from boundary plane
        let bp_arm = -radius * n_bp;
        bp_torque += cross(bp_arm, f_bp);
    }

    // Static mesh BVH collider traversal — walk each static collider's packed
    // BVH and accumulate sphere-vs-triangle contact responses from the canonical
    // collider buffer mapped to the manual `collider_data` binding.
    for (var ci = 0u; ci < globals.mesh_collider_count; ci++) {
        let desc_base = ci * MESH_COLLIDER_DESC_WORDS;
        let node_start = collider_data[desc_base + 0u];
        let node_count = collider_data[desc_base + 1u];
        let tri_start = collider_data[desc_base + 2u];
        let tri_count = collider_data[desc_base + 3u];
        let root = collider_data[desc_base + 4u];
        let flags = collider_data[desc_base + 5u];

        // Emit at most one contact record per (particle, mesh collider) per
        // dispatch; subsequent triangle hits from the same particle skip the
        // atomic contact-counter increment.
        var emitted_contact = false;

        // Both static (flag 1) and skinned (flag 2) mesh colliders participate;
        // either flag marks a valid mesh collider whose packed triangle records
        // live in the canonical collider buffer.
        if ((flags & (FLAG_MESH_COLLIDER_STATIC | FLAG_MESH_COLLIDER_SKINNED)) == 0u) { continue; }
        if (node_count == 0u || tri_count == 0u) { continue; }
        if (!sphere_hits_collider_node(pos_i, radius, node_start + root * BVH_NODE_WORDS)) {
            continue;
        }

        // Skinned colliders interpolate between the previous and current pose;
        // static colliders keep zero surface velocity and read only the current pose.
        let is_skinned = (flags & FLAG_MESH_COLLIDER_SKINNED) != 0u;
        let prev_tri_start = tri_start + tri_count * MESH_TRIANGLE_WORDS;

        var stack: array<u32, 32>;
        var sp = 1u;
        stack[0u] = root;

        while (sp > 0u) {
            sp -= 1u;
            let node_index = stack[sp];
            if (node_index >= node_count) { continue; }
            let node_word = node_start + node_index * BVH_NODE_WORDS;
            if (!sphere_hits_collider_node(pos_i, radius, node_word)) { continue; }

            let child0 = collider_data[node_word + 3u];
            let child1 = collider_data[node_word + 7u];

            if ((child1 & 0x80000000u) != 0u) {
                let first_tri = child0;
                let leaf_count = child1 & 0x7FFFFFFFu;
                for (var ti = 0u; ti < leaf_count; ti++) {
                    let tri_index = first_tri + ti;
                    if (tri_index >= tri_count) { continue; }
                    let tri_word = tri_start + tri_index * MESH_TRIANGLE_WORDS;
                    let v0_cur = vec3<f32>(collider_f32(tri_word + 0u), collider_f32(tri_word + 1u), collider_f32(tri_word + 2u));
                    let v1_cur = vec3<f32>(collider_f32(tri_word + 3u), collider_f32(tri_word + 4u), collider_f32(tri_word + 5u));
                    let v2_cur = vec3<f32>(collider_f32(tri_word + 6u), collider_f32(tri_word + 7u), collider_f32(tri_word + 8u));

                    var v0 = v0_cur;
                    var v1 = v1_cur;
                    var v2 = v2_cur;
                    var v_tri = vec3<f32>(0.0);

                    if (is_skinned) {
                        let prev_tri_word = prev_tri_start + tri_index * MESH_TRIANGLE_WORDS;
                        let pv0 = vec3<f32>(collider_f32(prev_tri_word + 0u), collider_f32(prev_tri_word + 1u), collider_f32(prev_tri_word + 2u));
                        let pv1 = vec3<f32>(collider_f32(prev_tri_word + 3u), collider_f32(prev_tri_word + 4u), collider_f32(prev_tri_word + 5u));
                        let pv2 = vec3<f32>(collider_f32(prev_tri_word + 6u), collider_f32(prev_tri_word + 7u), collider_f32(prev_tri_word + 8u));
                        let alpha = clamp(globals.mesh_collider_alpha, 0.0, 1.0);
                        v0 = mix(pv0, v0_cur, alpha);
                        v1 = mix(pv1, v1_cur, alpha);
                        v2 = mix(pv2, v2_cur, alpha);
                        let frame_dt = max(globals.mesh_collider_frame_dt, 1e-6);
                        v_tri = ((v0_cur - pv0) + (v1_cur - pv1) + (v2_cur - pv2)) / (3.0 * frame_dt);
                    }

                    let cp = closest_point_on_triangle(pos_i, v0, v1, v2);
                    let delta = pos_i - cp;
                    let d = length(delta);
                    let fn_raw = cross(v1 - v0, v2 - v0);
                    let fn_len = length(fn_raw);
                    if (fn_len < 1e-8) { continue; }
                    var n_contact = fn_raw / fn_len;
                    var penetration = 0.0;

                    let signed_d = dot(pos_i - cp, n_contact);
                    if (d >= radius || d < 1e-8) { continue; }
                    if (signed_d < 0.0) {
                        // Center is inside the mesh volume: push outward along the face normal.
                        penetration = radius - signed_d;
                    } else {
                        n_contact = delta / d;
                        penetration = radius - d;
                    }

                    // Emit one contact record per (particle, mesh collider) per
                    // dispatch for CPU-side scripting events, rather than one per
                    // particle-triangle contact. The owning body slot is packed
                    // into the high bits of the collider descriptor flags
                    // (MESH_COLLIDER_OWNER_SHIFT). Skip particle-vs-owner
                    // contacts the same way the particle-vs-particle path does
                    // (body_j == body_i).
                    if (!emitted_contact) {
                        emitted_contact = true;
                        let owner_body = flags >> MESH_COLLIDER_OWNER_SHIFT;
                        if (body_i != owner_body) {
                            let cslot = atomicAdd(&contact_counter, 1u);
                            if (cslot < arrayLength(&contacts)) {
                                contacts[cslot] = physics_contact(
                                    body_i,
                                    owner_body,
                                    penetration,
                                    0u,
                                    pos_i - n_contact * radius,
                                    0.0,
                                    n_contact,
                                    0.0,
                                );
                            }
                        }
                    }

                    let m_eff = effective_mass(inv_m_i, 0.0);
                    let c_mesh = min(2.0 * zeta_i * sqrt(k_spring * m_eff), 1.8 * m_eff / dt);
                    let vel_mesh = vel_i - v_tri;
                    let v_n = dot(vel_mesh, n_contact);
                    let j_desired = -c_mesh * v_n * dt;
                    let j_damp = clamp(j_desired, -m_eff * abs(v_n), m_eff * abs(v_n));
                    let f_damp = (j_damp / dt) * n_contact;
                    let f_spring_m = k_spring * penetration * n_contact;

                    let f_n_mag = abs(dot(f_spring_m + f_damp, n_contact));
                    let v_t = vel_mesh - v_n * n_contact;
                    let v_t_len = length(v_t);
                    let f_t_mag = min(mu_i * f_n_mag, (m_eff / dt) * v_t_len);
                    var f_shear_m = vec3<f32>(0.0);
                    if (v_t_len > 1e-6) {
                        f_shear_m = -(f_t_mag / v_t_len) * v_t;
                    }

                    let f_mesh = f_spring_m + f_damp + f_shear_m;
                    mesh_force += f_mesh;
                    mesh_contacts += 1u;
                    mesh_torque += cross(-radius * n_contact, f_mesh);
                }
            } else {
                if (sp + 2u <= 32u) {
                    stack[sp] = child0;
                    sp += 1u;
                    stack[sp] = child1;
                    sp += 1u;
                }
            }
        }
    }

    if (mesh_contacts > 0u) {
        force += mesh_force / f32(mesh_contacts);
    }

    // Compute total surface contact torque with per-axis wall averaging
    // matching the force averaging above, including corner attenuation.
    var contact_torque = vec3<f32>(0.0);
    if (wall_count_x > 0u) {
        contact_torque += wall_torque_x / f32(wall_count_x) * corner_atten;
    }
    if (wall_count_y > 0u) {
        contact_torque += wall_torque_y / f32(wall_count_y) * corner_atten;
    }
    if (wall_count_z > 0u) {
        contact_torque += wall_torque_z / f32(wall_count_z) * corner_atten;
    }
    if (pp_contacts > 0u) {
        contact_torque += pp_torque / f32(pp_contacts);
    }
    if (kin_contacts > 0u) {
        contact_torque += kin_torque / f32(kin_contacts);
    }
    contact_torque += bp_torque;
    if (mesh_contacts > 0u) {
        contact_torque += mesh_torque / f32(mesh_contacts);
    }

    // A4 — Rolling resistance: a clamped torque opposing the body's current
    // angular velocity, applied only when there is contact load (so free-falling
    // bodies are unaffected). The torque magnitude is limited both by
    // μ_roll·|f_n|·r and by the angular momentum available to stop this substep,
    // so it can only arrest rolling, never reverse it.
    let contact_load = length(force);
    let body_omega = body_angular_velocity(body_i_data);
    let omega_len = length(body_omega);
    if (contact_load > 1e-6 && omega_len > 1e-6) {
        let ang_mom_len = length(body_i_data.angular_momentum.xyz);
        let max_roll_torque = min(props_i.rolling_resistance * contact_load * radius, ang_mom_len / dt);
        contact_torque += -(max_roll_torque / omega_len) * body_omega;
    }

    // Pack contact torque into unused .w components for compute_momenta:
    //   force.w        = contact_torque.x
    //   velocity.w     = contact_torque.y
    //   rel_position.w = contact_torque.z
    // These .w slots are set to 0.0 by particle_values each substep and are
    // not read by any shader between particle_values and compute_momenta.
    particles[idx].force = vec4<f32>(force, contact_torque.x);
    particles[idx].velocity = vec4<f32>(vel_i, contact_torque.y);
    particles[idx].rel_position = vec4<f32>(particles[idx].rel_position.xyz, contact_torque.z);
}
