// Prediction — Stage 1 of the GPU PBF fluid solver
//
// Runs one invocation per live fluid particle. Applies gravity to the current
// velocity and advances the predicted position forward by one fixed timestep
// (semi-implicit Euler). The pre-prediction position is saved to prev_position
// so the velocity stage can recover the final velocity by finite difference.
//
// Reference: Macklin & Müller, "Position Based Fluids", ACM TOG 2013 §3
//
// Binding layout (2 bindings):
//   @binding(0) storage, read_write — FluidParticle array (position, velocity, prev_position)
//   @binding(1) uniform             — FluidGlobals (delta_time, gravity, particle_count)

//@oxy:include fluid_particle
//@oxy:include fluid_globals

//@oxy:group 0 0 storage_read_write particles array<fluid_particle>
//@oxy:group 0 1 storage_uniform globals fluid_globals

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= globals.particle_count) {
        return;
    }
    if (particles[idx].prev_position.w <= 0.0) {
        return;
    }

    let old_pos = particles[idx].position.xyz;
    let v_pred = particles[idx].velocity.xyz + globals.gravity.xyz * globals.delta_time;

    // Cap the per-substep predicted displacement so a single prediction cannot
    // jump through thin solid geometry. The cap must stay well below half a
    // wall cell/solid thickness; 0.25 * h still leaves normal falling speeds
    // unaffected (0.25 * 0.6 / (1/120) = 18 m/s > ~10 m/s free-fall impact).
    let pred_step = v_pred * globals.delta_time;
    let max_step = globals.kernel_radius * 0.25;
    let step_len = length(pred_step);
    var predicted_v = v_pred;
    var predicted_step = pred_step;
    if (step_len > max_step) {
        predicted_step = pred_step * (max_step / step_len);
        predicted_v = predicted_step / max(globals.delta_time, 1e-6);
    }

    particles[idx].prev_position = vec4<f32>(old_pos, particles[idx].prev_position.w);
    particles[idx].velocity = vec4<f32>(predicted_v, 0.0);
    particles[idx].position = vec4<f32>(old_pos + predicted_step, 0.0);
}
