// Skinned mesh-collider BVH refit — recomputes one skinned collider's BVH node
// bounds bottom-up from the current world triangle records each frame.
//
// One invocation is dispatched per collider, and that single invocation walks the
// packed builder node array in descending index order. The builder node array is
// pre-order, so every parent has a smaller index than its children; because one
// invocation processes all nodes sequentially, a node's children (higher indices)
// are deterministically refit before the node itself. Leaves rederive their
// bounds from the current world triangles they cover; internal nodes union their
// two children's bounds. Child0 and Child1 links are left untouched.
//
// Binding layout (2 bindings):
//   @binding(0) storage, read_write — collider_data: array<u32> (packed collider buffer)
//   @binding(1) uniform             — params: ColliderUpdateParams (collider id)

//@oxy:inject MESH_COLLIDER_DESC_WORDS u32 mesh_collider_desc_words
//@oxy:inject BVH_NODE_WORDS u32 bvh_node_words
//@oxy:inject MESH_TRIANGLE_WORDS u32 mesh_triangle_words
//@oxy:inject FLAG_MESH_COLLIDER_SKINNED u32 flag_mesh_collider_skinned

struct ColliderUpdateParams {
    collider_id:    u32,
    bone_count:     u32,
    instance_index: u32,
    _pad:           u32,
};

@group(0) @binding(0) var<storage, read_write> collider_data: array<u32>;
@group(0) @binding(1) var<uniform> params: ColliderUpdateParams;

@compute @workgroup_size(1)
fn main() {
    let base = params.collider_id * MESH_COLLIDER_DESC_WORDS;
    let node_start = collider_data[base + 0u];
    let node_count = collider_data[base + 1u];
    let tri_start = collider_data[base + 2u];
    let tri_count = collider_data[base + 3u];
    let flags = collider_data[base + 5u];

    if ((flags & FLAG_MESH_COLLIDER_SKINNED) == 0u) { return; }

    var idx = node_count;
    while (idx > 0u) {
        idx -= 1u;

        let node_word = node_start + idx * BVH_NODE_WORDS;

        let child0 = collider_data[node_word + 3u];
        let child1 = collider_data[node_word + 7u];

        var bounds_min = vec3<f32>(0.0);
        var bounds_max = vec3<f32>(0.0);

        if ((child1 & 0x80000000u) != 0u) {
            let first_tri = child0;
            let leaf_count = child1 & 0x7FFFFFFFu;
            let prev_tri_start = tri_start + tri_count * MESH_TRIANGLE_WORDS;
            var first = true;
            for (var ti = 0u; ti < leaf_count; ti++) {
                let tri_index = first_tri + ti;
                if (tri_index >= tri_count) { continue; }
                let tri_word = tri_start + tri_index * MESH_TRIANGLE_WORDS;
                let prev_tri_word = prev_tri_start + tri_index * MESH_TRIANGLE_WORDS;
                for (var corner = 0u; corner < 3u; corner++) {
                    let v = vec3<f32>(
                        bitcast<f32>(collider_data[tri_word + corner * 3u + 0u]),
                        bitcast<f32>(collider_data[tri_word + corner * 3u + 1u]),
                        bitcast<f32>(collider_data[tri_word + corner * 3u + 2u])
                    );
                    let pv = vec3<f32>(
                        bitcast<f32>(collider_data[prev_tri_word + corner * 3u + 0u]),
                        bitcast<f32>(collider_data[prev_tri_word + corner * 3u + 1u]),
                        bitcast<f32>(collider_data[prev_tri_word + corner * 3u + 2u])
                    );
                    if (first) {
                        bounds_min = min(v, pv);
                        bounds_max = max(v, pv);
                        first = false;
                    } else {
                        bounds_min = min(bounds_min, min(v, pv));
                        bounds_max = max(bounds_max, max(v, pv));
                    }
                }
            }
        } else {
            let child0_word = node_start + child0 * BVH_NODE_WORDS;
            let child1_word = node_start + child1 * BVH_NODE_WORDS;
            let child0_min = vec3<f32>(
                bitcast<f32>(collider_data[child0_word + 0u]),
                bitcast<f32>(collider_data[child0_word + 1u]),
                bitcast<f32>(collider_data[child0_word + 2u])
            );
            let child0_max = vec3<f32>(
                bitcast<f32>(collider_data[child0_word + 4u]),
                bitcast<f32>(collider_data[child0_word + 5u]),
                bitcast<f32>(collider_data[child0_word + 6u])
            );
            let child1_min = vec3<f32>(
                bitcast<f32>(collider_data[child1_word + 0u]),
                bitcast<f32>(collider_data[child1_word + 1u]),
                bitcast<f32>(collider_data[child1_word + 2u])
            );
            let child1_max = vec3<f32>(
                bitcast<f32>(collider_data[child1_word + 4u]),
                bitcast<f32>(collider_data[child1_word + 5u]),
                bitcast<f32>(collider_data[child1_word + 6u])
            );
            bounds_min = min(child0_min, child1_min);
            bounds_max = max(child0_max, child1_max);
        }

        collider_data[node_word + 0u] = bitcast<u32>(bounds_min.x);
        collider_data[node_word + 1u] = bitcast<u32>(bounds_min.y);
        collider_data[node_word + 2u] = bitcast<u32>(bounds_min.z);
        collider_data[node_word + 4u] = bitcast<u32>(bounds_max.x);
        collider_data[node_word + 5u] = bitcast<u32>(bounds_max.y);
        collider_data[node_word + 6u] = bitcast<u32>(bounds_max.z);
    }
}
