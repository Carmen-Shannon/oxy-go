struct FluidTuningParams {
    viscosity: f32,            // XSPH velocity blending coefficient
    boundary_restitution: f32, // wall-normal restitution [0,1]
    surface_tension: f32,      // Akinci-style cohesion acceleration (m/s^2)
    reserved: f32,             // padding
};
