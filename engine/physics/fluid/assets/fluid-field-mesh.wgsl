// Fluid Field Mesh — far-field surface mesh generation stage
//
// Runs one invocation per render-grid vertex. Bilinearly samples the latest
// state slice to place each vertex at the fluid surface and derives its normal
// from finite differences. Dry shoreline vertices fade to alpha 0. Each
// vertex is written as four vec4 blocks (64 bytes) matching the lit vertex
// layout consumed by the fluid surface draw path.
//
// Bindings (group 0):
//   binding 0 storage, read        — state array<vec4<f32>> (2 slices)
//   binding 1 uniform              — FluidFieldGlobals
//   binding 2 storage, read_write  — vertices array<vec4<f32>>

struct FluidFieldGlobals {
    origin: vec4<f32>, // minX, minZ, cellSizeX, cellSizeZ
    dims: vec4<u32>,   // cellsX, cellsZ, readSlice, writeSlice
    params: vec4<f32>, // dt, gravity, damping, wetThreshold
    render: vec4<u32>, // renderNodesX, renderNodesZ, renderCellsX, renderCellsZ
    color: vec4<f32>,  // surface rgba
    shore: vec4<f32>,  // shoreFadeDepth, reserved x3
};

@group(0) @binding(0) var<storage, read> state: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> globals: FluidFieldGlobals;
@group(0) @binding(2) var<storage, read_write> vertices: array<vec4<f32>>;

// sample_state bilinearly samples the latest state slice at a render-grid
// normalized coordinate, treating cell centers at min + (i + 0.5) * cellSize
// and clamping grid coordinates to the cell grid bounds.
fn sample_state(u: f32, v: f32) -> vec4<f32> {
    let cells_x = globals.dims.x;
    let cells_z = globals.dims.y;
    let slice = globals.dims.w;
    let cell_count = cells_x * cells_z;

    let gx = clamp(u * f32(cells_x) - 0.5, 0.0, f32(cells_x) - 1.0);
    let gz = clamp(v * f32(cells_z) - 0.5, 0.0, f32(cells_z) - 1.0);

    let x0 = i32(floor(gx));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(cells_x - 1u));
    let z1 = min(z0 + 1, i32(cells_z - 1u));
    let fx = clamp(gx - f32(x0), 0.0, 1.0);
    let fz = clamp(gz - f32(z0), 0.0, 1.0);

    let base = slice * cell_count;
    let s00 = state[base + u32(x0) + u32(z0) * cells_x];
    let s10 = state[base + u32(x1) + u32(z0) * cells_x];
    let s01 = state[base + u32(x0) + u32(z1) * cells_x];
    let s11 = state[base + u32(x1) + u32(z1) * cells_x];

    return mix(mix(s00, s10, fx), mix(s01, s11, fx), fz);
}

// render_surface_lift returns a render-only vertical depth-bias offset that
// keeps the water surface above the aligned terrain in very shallow water,
// exceeding depth-buffer precision at far distances so the shoreline does not
// z-fight. Dry vertices get no lift and sit exactly at the bed, while wet
// vertices reach full lift immediately above the wet threshold. The lift is a
// depth separation only and must not be used when computing normals.
fn render_surface_lift(h: f32) -> f32 {
    let wet_threshold = max(globals.params.w, 0.0);
    let render_lift = 0.20 * max(globals.origin.z, globals.origin.w);
    return render_lift * smoothstep(wet_threshold, wet_threshold + 0.08, max(h, 0.0));
}

// sample_surface returns the true fluid surface elevation (bed + clamped
// depth) at a render-grid normalized coordinate. The render-only lift is
// deliberately excluded so finite-difference normals are computed from the
// real surface; including it would create steep normal spikes at the
// shoreline ramp.
fn sample_surface(u: f32, v: f32) -> f32 {
    let s = sample_state(u, v);
    return s.w + max(s.x, 0.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let render_nodes_x = globals.render.x;
    let render_nodes_z = globals.render.y;
    let render_vertex_count = render_nodes_x * render_nodes_z;

    let vi = global_id.x;
    if (vi >= render_vertex_count) {
        return;
    }

    let gx = vi % render_nodes_x;
    let gz = vi / render_nodes_x;

    let u = f32(gx) / f32(render_nodes_x - 1u);
    let v = f32(gz) / f32(render_nodes_z - 1u);

    let min_x = globals.origin.x;
    let min_z = globals.origin.y;
    let cell_size_x = globals.origin.z;
    let cell_size_z = globals.origin.w;

    let width = f32(globals.dims.x) * cell_size_x;
    let depth = f32(globals.dims.y) * cell_size_z;

    let x = min_x + u * width;
    let z = min_z + v * depth;

    let sampled = sample_state(u, v);
    let h = max(sampled.x, 0.0);
    let surface_y = sampled.w + h + render_surface_lift(h);

    let wet_threshold = max(globals.params.w, 0.0);
    let shore_fade_depth = max(globals.shore.x, wet_threshold * 2.0);
    let wet = smoothstep(wet_threshold, wet_threshold + shore_fade_depth, max(h, 0.0));

    // Finite differences of the sampled surface at x±eps / z±eps.
    let eps = max(cell_size_x, cell_size_z) * 0.5;
    let ux_neg = (x - eps - min_x) / width;
    let ux_pos = (x + eps - min_x) / width;
    let uz_neg = (z - eps - min_z) / depth;
    let uz_pos = (z + eps - min_z) / depth;

    let dydx = (sample_surface(ux_pos, v) - sample_surface(ux_neg, v)) / (2.0 * eps);
    let dydz = (sample_surface(u, uz_pos) - sample_surface(u, uz_neg)) / (2.0 * eps);

    let normal = normalize(vec3<f32>(-dydx, 1.0, -dydz));
    let tangent = normalize(vec3<f32>(1.0, dydx, 0.0));

    let pos = vec3<f32>(x, surface_y, z);

    let off = vi * 4u;
    vertices[off + 0u] = vec4<f32>(pos.x, pos.y, pos.z, normal.x);
    vertices[off + 1u] = vec4<f32>(normal.y, normal.z, u, v);
    vertices[off + 2u] = vec4<f32>(globals.color.rgb, globals.color.a * wet);
    vertices[off + 3u] = vec4<f32>(tangent.x, tangent.y, tangent.z, 1.0);
}
