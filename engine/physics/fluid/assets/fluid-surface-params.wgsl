struct FluidSurfaceParams {
    origin: vec4<f32>, // xyz = node grid origin, w = cell size
    dims: vec4<u32>,   // xyz = cell dims, w = total cells
    color: vec4<f32>,  // RGBA surface vertex color
};
