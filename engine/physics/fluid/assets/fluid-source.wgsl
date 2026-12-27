struct FluidSource {
    origin: vec4<f32>, // xyz = spawn origin, w = spawn radius
    params: vec4<f32>, // x = spawn rate, y = spawn velocity, z = jitter, w = despawn depth
    meta_data: vec4<u32>,   // x = source kind (0 continuous, 1 burst), y = source index, z = continuous spawn fractional accumulator OR burst interval timer (f32 bitcast), w = burst one-shot latch (0 pending, 1 consumed)
};
