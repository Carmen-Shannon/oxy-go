// Skinned mesh-collider GPU skinning — updates one skinned collider's current and
// previous world triangle records per frame from the animator's bone matrices.
//
// One invocation per ordered triangle. Each invocation skins the triangle's three
// vertices from their bind-pose model-space positions using the instance's slot-0
// bone matrices (scratch_matrices) and the shared skeleton's inverse bind matrices
// (bone_data), then transforms the result to world space with the instance model
// matrix. The previous triangle record is refreshed from the outgoing current
// record before the new record is written, so the BVH refit pass and the contact
// solver always see a consistent previous/current pairing.
//
// Binding layout (5 bindings):
//   @binding(0) storage, read_write — collider_data: array<u32> (packed collider buffer)
//   @binding(1) uniform             — params: ColliderUpdateParams (collider id, bone count, instance)
//   @binding(2) storage, read       — scratch_matrices: array<mat4x4<f32>> (animator slot-0 matrices)
//   @binding(3) storage, read       — model_instances: array<ModelData> (per-instance model matrices)
//   @binding(4) storage, read       — bone_data: array<BoneInfo> (shared skeleton)

//@oxy:include bone_info
//@oxy:include model_data

//@oxy:inject MESH_COLLIDER_DESC_WORDS u32 mesh_collider_desc_words
//@oxy:inject MESH_TRIANGLE_WORDS u32 mesh_triangle_words
//@oxy:inject MESH_VERTEX_SKIN_WORDS u32 mesh_vertex_skin_words
//@oxy:inject FLAG_MESH_COLLIDER_SKINNED u32 flag_mesh_collider_skinned

struct ColliderUpdateParams {
    collider_id:    u32,
    bone_count:     u32,
    instance_index: u32,
    _pad:           u32,
};

@group(0) @binding(0) var<storage, read_write> collider_data: array<u32>;
@group(0) @binding(1) var<uniform> params: ColliderUpdateParams;
@group(0) @binding(2) var<storage, read> scratch_matrices: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read> model_instances: array<ModelData>;
@group(0) @binding(4) var<storage, read> bone_data: array<BoneInfo>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tri_idx = global_id.x;

    let base = params.collider_id * MESH_COLLIDER_DESC_WORDS;
    let tri_start = collider_data[base + 2u];
    let tri_count = collider_data[base + 3u];
    let flags = collider_data[base + 5u];
    let vertex_start = collider_data[base + 6u];
    let vertex_count = collider_data[base + 7u];

    if ((flags & FLAG_MESH_COLLIDER_SKINNED) == 0u) { return; }
    if (params.bone_count == 0u) { return; }
    if (tri_idx >= tri_count) { return; }

    let prev_tri_start = tri_start + tri_count * MESH_TRIANGLE_WORDS;
    let index_start = vertex_start + vertex_count * MESH_VERTEX_SKIN_WORDS;

    let tri_word = tri_start + tri_idx * MESH_TRIANGLE_WORDS;
    let prev_tri_word = prev_tri_start + tri_idx * MESH_TRIANGLE_WORDS;

    // Refresh the previous record from the outgoing current record before overwrite.
    for (var w = 0u; w < MESH_TRIANGLE_WORDS; w++) {
        collider_data[prev_tri_word + w] = collider_data[tri_word + w];
    }

    let base_bone = params.instance_index * (params.bone_count * 2u);
    let model = model_instances[params.instance_index].model;

    var world: array<vec3<f32>, 3>;
    for (var corner = 0u; corner < 3u; corner++) {
        let vertex_index = collider_data[index_start + tri_idx * 3u + corner];
        let vertex_word = vertex_start + vertex_index * MESH_VERTEX_SKIN_WORDS;

        let bind_pos = vec3<f32>(
            bitcast<f32>(collider_data[vertex_word + 0u]),
            bitcast<f32>(collider_data[vertex_word + 1u]),
            bitcast<f32>(collider_data[vertex_word + 2u])
        );

        var skinned = vec3<f32>(0.0);
        for (var influence = 0u; influence < 4u; influence++) {
            let weight = bitcast<f32>(collider_data[vertex_word + 8u + influence]);
            if (weight == 0.0) { continue; }

            let bone_index = min(collider_data[vertex_word + 4u + influence], params.bone_count - 1u);
            let bone_matrix = scratch_matrices[base_bone + bone_index];
            let skin_matrix = bone_matrix * bone_data[bone_index].inverse_bind_matrix;
            skinned += weight * (skin_matrix * vec4<f32>(bind_pos, 1.0)).xyz;
        }

        world[corner] = (model * vec4<f32>(skinned, 1.0)).xyz;
    }

    for (var corner = 0u; corner < 3u; corner++) {
        collider_data[tri_word + corner * 3u + 0u] = bitcast<u32>(world[corner].x);
        collider_data[tri_word + corner * 3u + 1u] = bitcast<u32>(world[corner].y);
        collider_data[tri_word + corner * 3u + 2u] = bitcast<u32>(world[corner].z);
    }
    collider_data[tri_word + 9u] = 0u;
    collider_data[tri_word + 10u] = 0u;
    collider_data[tri_word + 11u] = 0u;
}
