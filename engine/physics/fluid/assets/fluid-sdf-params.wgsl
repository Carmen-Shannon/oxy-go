struct FluidSDFParams {
    origin: vec4<f32>, // xyz = grid origin, w = cell size
    dims: vec4<u32>,   // xyz = grid dims, w = total sample count (0 = disabled)
};
