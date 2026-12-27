struct FluidHeightmapParams {
    origin: vec4<f32>, // x = originX, y = originZ, z = cell size, w = 0
    dims: vec4<u32>,   // x = width, y = height, z = total sample count (0 = disabled), w = 0
};
