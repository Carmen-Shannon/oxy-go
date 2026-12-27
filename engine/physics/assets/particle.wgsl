struct Particle {
    world_position: vec4<f32>,
    velocity:       vec4<f32>,
    rel_position:   vec4<f32>,
    force:          vec4<f32>,
    local_position: vec4<f32>,
    surface_normal: vec4<f32>,
    next_index:     u32,
    normal_x:       f32,
    normal_y:       f32,
    normal_z:       f32,
};
