// Physics sync (skeletal) — bridges GPU physics output to the skeletal Animator's
// per-instance model matrix buffer
//
// Runs one invocation per rigid body before the skeletal Animator's compute shader
// each frame. For each body, reads the position and quaternion produced by the
// previous frame's physics step (one-frame latency), converts the quaternion to a
// model matrix (preserving the instance's existing per-axis scale), and writes the
// result into the skeletal Animator's model_data buffer at the instance slot
// determined by the sync mapping.
//
// Skeletal animators consume per-instance model matrices from
// model_data[instance].model in skeletal-compute.wgsl (binding 6 of the skeletal
// compute bind group provider). The CPU only re-uploads model_data when an
// instance transform is marked dirty, so a GPU sync write to that buffer
// persists across frames.
//
// Unlike the default physics-sync shader (which writes the simple animator's
// 64-byte AnimationData records at binding 2), this shader targets the skeletal
// backend's model_data buffer so physics-driven skinned bodies move correctly.
//
// This runs ONCE per frame, before the skeletal Animator's own compute shader,
// using the body transforms produced by the previous frame's physics step
// (one-frame latency).
//
// Reference: GPU Gems 3, Chapter 29 §29.2.8 — Rendering
//
// Binding layout (4 bindings):
//   @binding(0) storage, read       — Body array          (read position, quaternion, flags)
//   @binding(1) storage, read       — Sync mapping        (body index → Animator instance ID, manual binding)
//   @binding(2) storage, read_write — ModelData array     (write per-instance model matrix)
//   @binding(3) uniform             — PhysicsGlobals       (body_count)

//@oxy:include physics_body
//@oxy:include physics_globals
//@oxy:include model_data

//@oxy:group 0 0 storage_read bodies array<physics_body>
@group(0) @binding(1) var<storage, read> sync_map: array<u32>;
//@oxy:group 0 2 storage_read_write model_data array<model_data>
//@oxy:group 0 3 storage_uniform globals physics_globals

//@oxy:inject FLAG_ACTIVE u32 flag_active
//@oxy:inject FLAG_KINEMATIC u32 flag_kinematic

// quat_to_mat converts a unit quaternion to a column-major rotation matrix,
// matching the convention used by skeletal-compute.wgsl.
fn quat_to_mat(q: vec4<f32>) -> mat4x4<f32> {
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z;
    let wx = w * x; let wy = w * y; let wz = w * z;
    return mat4x4<f32>(
        vec4<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0),
        vec4<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0),
        vec4<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0)
    );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= globals.body_count) {
        return;
    }

    let body = bodies[idx];

    // Only sync active bodies
    if ((body.flags & FLAG_ACTIVE) == 0u) {
        return;
    }

    // Skip kinematic bodies — their transforms come from skeletal animation,
    // not from physics. Writing the model matrix here would overwrite the
    // animation-driven transform and cause ghosting (two conflicting sources).
    if ((body.flags & FLAG_KINEMATIC) != 0u) {
        return;
    }

    // Each sync group owns a separate sync_map buffer where entries for bodies
    // NOT belonging to this group are set to 0xFFFFFFFF (sentinel). Skip them
    // so we only write to model_data slots that belong to our Animator.
    let instance_id = sync_map[idx];
    if (instance_id == 0xFFFFFFFFu) {
        return;
    }

    // Preserve the instance's existing per-axis scale from the current matrix
    // so physics does not clobber non-uniform instance scaling.
    let current = model_data[instance_id].model;
    let sx = length(current[0].xyz);
    let sy = length(current[1].xyz);
    let sz = length(current[2].xyz);

    var m = quat_to_mat(body.quaternion);
    m[0] = m[0] * sx;
    m[1] = m[1] * sy;
    m[2] = m[2] * sz;
    m[3] = vec4<f32>(body.position.xyz, 1.0);

    model_data[instance_id].model = m;
}
