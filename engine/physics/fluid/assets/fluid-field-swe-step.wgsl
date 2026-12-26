// Fluid Field SWE Step — far-field shallow water propagation stage
//
// Runs one invocation per simulation cell. Advances an explicit
// shallow-water (Saint-Venant) update over a two-slice ping-pong state
// buffer, where each cell stores vec4(depth, u, v, bed). The scheme is a
// stable staggered-grid (C-grid) discretization: depth lives at cell
// centers while u is interpreted as the +X face velocity (between cell
// (ix,iz) and (ix+1,iz)) and v as the +Z face velocity (between cell
// (ix,iz) and (ix,iz+1)). Face velocities are advanced with a symplectic
// momentum step that reads the left/right cell states and the face's own
// previous velocity, so both cells sharing a face derive the identical
// conservative flux. Depth is advanced with an upwind donor-cell continuity
// solve (donor depth is zero when the donor is dry), a wet/dry overtopping
// guard prevents spurious flow onto dry land, and a CFL displacement limiter
// clamps face speeds so mass cannot leap more than one cell per step.
// Boundary faces at ix == cellsX-1 / iz == cellsZ-1 store zero velocity. The
// result is written to the write slice, which becomes the slice sampled by
// the mesh stage.
//
// Bindings (group 0):
//   binding 0 storage, read_write  — state array<vec4<f32>> (2 slices)
//   binding 1 uniform              — FluidFieldGlobals

struct FluidFieldGlobals {
    origin: vec4<f32>, // minX, minZ, cellSizeX, cellSizeZ
    dims: vec4<u32>,   // cellsX, cellsZ, readSlice, writeSlice
    params: vec4<f32>, // dt, gravity, damping, wetThreshold
    render: vec4<u32>, // renderNodesX, renderNodesZ, renderCellsX, renderCellsZ
    color: vec4<f32>,  // surface rgba
    shore: vec4<f32>,  // shoreFadeDepth, reserved x3
};

@group(0) @binding(0) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> globals: FluidFieldGlobals;

// donorDepth returns the upwind donor depth for a cell, zeroing dry cells.
//
// Parameters:
//   - h: cell depth (clamped non-negative for stale/negative state)
//   - wet_threshold: depth at or below which the cell is treated as dry
//
// Returns:
//   - f32: depth if the cell is wet, otherwise 0
fn donorDepth(h: f32, wet_threshold: f32) -> f32 {
    let clamped = max(h, 0.0);
    return select(0.0, clamped, clamped > wet_threshold);
}

// faceVelocity advances a single staggered-grid (C-grid) face velocity.
//
// Parameters:
//   - left: cell state on the -axis side of the face (h, u, v, bed)
//   - right: cell state on the +axis side of the face (h, u, v, bed)
//   - old_velocity: previous velocity stored on the face
//   - gravity: gravitational acceleration constant
//   - dt: timestep
//   - span: face spacing (dx or dz)
//   - damping_factor: exponential damping exp(-damping*dt)
//   - wet_threshold: depth at or below which a cell is dry
//   - max_speed: CFL displacement limiter for the face speed
//   - advection: nonlinear upwind advection term evaluated at this face
//
// Returns:
//   - f32: the updated face velocity
fn faceVelocity(
    left: vec4<f32>,
    right: vec4<f32>,
    old_velocity: f32,
    gravity: f32,
    dt: f32,
    span: f32,
    damping_factor: f32,
    wet_threshold: f32,
    max_speed: f32,
    advection: f32,
) -> f32 {
    let h_l = max(left.x, 0.0);
    let h_r = max(right.x, 0.0);
    let wet_l = h_l > wet_threshold;
    let wet_r = h_r > wet_threshold;

    if (!wet_l && !wet_r) {
        return 0.0;
    }

    var eta_l = left.w + h_l;
    var eta_r = right.w + h_r;

    // Wet/dry overtopping guard: flow may only spill onto dry land when the
    // wet side's free surface rises above the dry bed plus the threshold.
    if (wet_l && !wet_r) {
        if (eta_l <= right.w + wet_threshold) {
            return 0.0;
        }
        eta_r = right.w;
    } else if (!wet_l && wet_r) {
        if (eta_r <= left.w + wet_threshold) {
            return 0.0;
        }
        eta_l = left.w;
    }

    let velocity = (old_velocity + dt * (-gravity * (eta_r - eta_l) / span - advection)) * damping_factor;
    return clamp(velocity, -max_speed, max_speed);
}

// advectXFace evaluates the nonlinear upwind advection of the u-velocity on
// the +X face between cell (face_cell_x, iz) and (face_cell_x+1, iz). On the
// staggered C-grid u lives on +X faces and v on +Z faces, so the transverse
// v-velocity at this face is reconstructed by averaging the four surrounding
// face v-velocities, and both velocity gradients are differenced in the
// upwind direction of their advecting velocity. Returning the explicit (u·∇)u
// term lets the face update retain wave steepening and nonlinear wave-wave
// interaction that a purely linearized pressure gradient lacks.
//
// Parameters:
//   - base: read-slice base offset into the state buffer
//   - face_cell_x: x index of the left cell (must satisfy 0 <= face_cell_x < cells_x-1)
//   - iz: z index of both adjacent cells
//   - cells_x: simulation grid width
//   - cells_z: simulation grid depth
//   - dx: cell spacing along x
//   - dz: cell spacing along z
//   - wet_threshold: depth at or below which a cell is dry
//
// Returns:
//   - f32: the nonlinear advection term for the +X face velocity, or 0 when
//     either adjacent cell is dry
fn advectXFace(base: u32, face_cell_x: i32, iz: i32, cells_x: u32, cells_z: u32, dx: f32, dz: f32, wet_threshold: f32) -> f32 {
    let left = state[base + u32(face_cell_x) + u32(iz) * cells_x];
    let right = state[base + u32(face_cell_x + 1) + u32(iz) * cells_x];
    if (left.x <= wet_threshold || right.x <= wet_threshold) {
        return 0.0;
    }

    let u = left.y;

    var u_left_face = 0.0;
    if (face_cell_x > 0) {
        u_left_face = state[base + u32(face_cell_x - 1) + u32(iz) * cells_x].y;
    }
    let u_right_face = right.y;

    let du_dx = select((u_right_face - u) / dx, (u - u_left_face) / dx, u >= 0.0);

    var v_below_left = 0.0;
    var v_below_right = 0.0;
    if (iz > 0) {
        v_below_left = state[base + u32(face_cell_x) + u32(iz - 1) * cells_x].z;
        v_below_right = state[base + u32(face_cell_x + 1) + u32(iz - 1) * cells_x].z;
    }
    let v_left_center = 0.5 * (left.z + v_below_left);
    let v_right_center = 0.5 * (right.z + v_below_right);
    let v_face = 0.5 * (v_left_center + v_right_center);

    var u_below_face = 0.0;
    if (iz > 0) {
        u_below_face = state[base + u32(face_cell_x) + u32(iz - 1) * cells_x].y;
    }
    var u_above_face = 0.0;
    if (iz < i32(cells_z - 1u)) {
        u_above_face = state[base + u32(face_cell_x) + u32(iz + 1) * cells_x].y;
    }

    let du_dz = select((u_above_face - u) / dz, (u - u_below_face) / dz, v_face >= 0.0);

    return u * du_dx + v_face * du_dz;
}

// advectZFace evaluates the nonlinear upwind advection of the v-velocity on
// the +Z face between cell (ix, face_cell_z) and (ix, face_cell_z+1). This is
// the transpose of advectXFace: the transverse u-velocity at the face is
// reconstructed from the four surrounding face u-velocities and both velocity
// gradients are differenced upwind of their advecting velocity. It returns the
// explicit (v·∇)v term for the +Z face velocity.
//
// Parameters:
//   - base: read-slice base offset into the state buffer
//   - ix: x index of both adjacent cells
//   - face_cell_z: z index of the bottom cell (must satisfy 0 <= face_cell_z < cells_z-1)
//   - cells_x: simulation grid width
//   - cells_z: simulation grid depth
//   - dx: cell spacing along x
//   - dz: cell spacing along z
//   - wet_threshold: depth at or below which a cell is dry
//
// Returns:
//   - f32: the nonlinear advection term for the +Z face velocity, or 0 when
//     either adjacent cell is dry
fn advectZFace(base: u32, ix: i32, face_cell_z: i32, cells_x: u32, cells_z: u32, dx: f32, dz: f32, wet_threshold: f32) -> f32 {
    let bottom = state[base + u32(ix) + u32(face_cell_z) * cells_x];
    let top = state[base + u32(ix) + u32(face_cell_z + 1) * cells_x];
    if (bottom.x <= wet_threshold || top.x <= wet_threshold) {
        return 0.0;
    }

    let v = bottom.z;

    var v_below_face = 0.0;
    if (face_cell_z > 0) {
        v_below_face = state[base + u32(ix) + u32(face_cell_z - 1) * cells_x].z;
    }
    let v_above_face = top.z;

    let dv_dz = select((v_above_face - v) / dz, (v - v_below_face) / dz, v >= 0.0);

    var u_left_bottom = 0.0;
    var u_left_top = 0.0;
    if (ix > 0) {
        u_left_bottom = state[base + u32(ix - 1) + u32(face_cell_z) * cells_x].y;
        u_left_top = state[base + u32(ix - 1) + u32(face_cell_z + 1) * cells_x].y;
    }
    let u_bottom_center = 0.5 * (bottom.y + u_left_bottom);
    let u_top_center = 0.5 * (top.y + u_left_top);
    let u_face = 0.5 * (u_bottom_center + u_top_center);

    var v_left_face = 0.0;
    if (ix > 0) {
        v_left_face = state[base + u32(ix - 1) + u32(face_cell_z) * cells_x].z;
    }
    var v_right_face = 0.0;
    if (ix < i32(cells_x - 1u)) {
        v_right_face = state[base + u32(ix + 1) + u32(face_cell_z) * cells_x].z;
    }

    let dv_dx = select((v_right_face - v) / dx, (v - v_left_face) / dx, u_face >= 0.0);

    return v * dv_dz + u_face * dv_dx;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let cells_x = globals.dims.x;
    let cells_z = globals.dims.y;
    let cell_count = cells_x * cells_z;

    let idx = global_id.x;
    if (idx >= cell_count) {
        return;
    }

    let dx = globals.origin.z;
    let dz = globals.origin.w;
    let dt = globals.params.x;

    if (dx <= 0.0 || dz <= 0.0 || dt <= 0.0) {
        return;
    }

    let ix = i32(idx % cells_x);
    let iz = i32(idx / cells_x);

    let read_slice = globals.dims.z;
    let write_slice = globals.dims.w;
    let read_base = read_slice * cell_count;
    let write_base = write_slice * cell_count;

    let cur = state[read_base + idx];

    let h = cur.x;
    let bed = cur.w;

    let gravity = globals.params.y;
    let damping = globals.params.z;
    let wet_threshold = max(globals.params.w, 0.0);

    let damping_factor = exp(-damping * dt);
    let max_speed = 0.35 * min(dx, dz) / max(dt, 1e-5);

    // +X face of this cell, shared with cell (ix+1, iz). The last face in
    // each row is a boundary face and stores zero velocity. The nonlinear
    // upwind advection term is evaluated once per shared face so both adjacent
    // cells derive the identical momentum flux.
    var u_right = 0.0;
    var flux_right = 0.0;
    if (ix < i32(cells_x - 1u)) {
        let cell_right = state[read_base + idx + 1u];
        let advection_right = advectXFace(read_base, ix, iz, cells_x, cells_z, dx, dz, wet_threshold);
        u_right = faceVelocity(cur, cell_right, cur.y, gravity, dt, dx, damping_factor, wet_threshold, max_speed, advection_right);
        let donor = select(donorDepth(cur.x, wet_threshold), donorDepth(cell_right.x, wet_threshold), u_right < 0.0);
        flux_right = u_right * donor;
    }

    // -X face of this cell, stored as the +X face velocity of cell (ix-1, iz).
    var flux_left = 0.0;
    if (ix > 0) {
        let cell_left = state[read_base + idx - 1u];
        let advection_left = advectXFace(read_base, ix - 1, iz, cells_x, cells_z, dx, dz, wet_threshold);
        let u_left = faceVelocity(cell_left, cur, cell_left.y, gravity, dt, dx, damping_factor, wet_threshold, max_speed, advection_left);
        let donor = select(donorDepth(cell_left.x, wet_threshold), donorDepth(cur.x, wet_threshold), u_left < 0.0);
        flux_left = u_left * donor;
    }

    // +Z face of this cell, shared with cell (ix, iz+1). The last face in
    // each column is a boundary face and stores zero velocity.
    var v_top = 0.0;
    var flux_top = 0.0;
    if (iz < i32(cells_z - 1u)) {
        let cell_top = state[read_base + idx + cells_x];
        let advection_top = advectZFace(read_base, ix, iz, cells_x, cells_z, dx, dz, wet_threshold);
        v_top = faceVelocity(cur, cell_top, cur.z, gravity, dt, dz, damping_factor, wet_threshold, max_speed, advection_top);
        let donor = select(donorDepth(cur.x, wet_threshold), donorDepth(cell_top.x, wet_threshold), v_top < 0.0);
        flux_top = v_top * donor;
    }

    // -Z face of this cell, stored as the +Z face velocity of cell (ix, iz-1).
    var flux_bottom = 0.0;
    if (iz > 0) {
        let cell_bottom = state[read_base + idx - cells_x];
        let advection_bottom = advectZFace(read_base, ix, iz - 1, cells_x, cells_z, dx, dz, wet_threshold);
        let v_bottom = faceVelocity(cell_bottom, cur, cell_bottom.z, gravity, dt, dz, damping_factor, wet_threshold, max_speed, advection_bottom);
        let donor = select(donorDepth(cell_bottom.x, wet_threshold), donorDepth(cur.x, wet_threshold), v_bottom < 0.0);
        flux_bottom = v_bottom * donor;
    }

    // Upwind donor-cell continuity update.
    var h_new = h - dt * (flux_right - flux_left) / dx - dt * (flux_top - flux_bottom) / dz;
    h_new = max(h_new, 0.0);
    if (h_new <= wet_threshold) {
        h_new = 0.0;
    }

    state[write_base + idx] = vec4<f32>(h_new, u_right, v_top, bed);
}
