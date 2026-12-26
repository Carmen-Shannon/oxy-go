struct FluidGlobals {
    delta_time: f32,
    kernel_radius: f32,
    rest_density: f32,
    solver_iterations: u32,
    s_corr_k: f32,
    particle_mass: f32,
    particle_count: u32,
    max_grid_cells: u32,
    relaxation_epsilon: f32,
    surface_threshold: f32,
    source_count: u32,
    body_sdf_count: u32,
    gravity: vec4<f32>,    // xyz = gravity vector, w = reserved padding
    domain_min: vec4<f32>, // xyz = domain AABB minimum, w = reserved padding
    domain_max: vec4<f32>, // xyz = domain AABB maximum, w = reserved padding
};
