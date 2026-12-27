struct FluidBodySDFHeader {
    origin: vec4<f32>, // xyz = local grid origin, w = cell size
    dims: vec4<u32>,   // xyz = grid dims, w = total samples (0 = disabled)
    body_index: u32,   // index into the physics GPUBody buffer
    _pad0: u32,
    sample_offset: u32, // word offset into the body SDF atlas
    _pad1: u32,
};
