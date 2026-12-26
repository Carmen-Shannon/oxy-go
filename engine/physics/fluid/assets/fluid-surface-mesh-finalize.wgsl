// Surface Mesh Finalize — converts the mesh-stage atomic bucket counters in
// surface_indirect into two DrawIndexedIndirect argument blocks.
//
// The mesh shader uses surface_indirect as an atomic counter array:
//   [0] pool vertex count (grows forward from vertex 0)
//   [1] air vertex count (grows backward from maxVertices-1)
//   [2] total vertices reserved (pool + air)
//   [3] maxVertices (written by the scene reset before the mesh dispatch)
//
// After this pass:
//   binding 23 (surface_indirect)      = pool indirect args at offset 0
//   binding 36 (surface_indirect_air)  = air indirect args at offset 0
// The identity index buffer (0..maxVertices-1) lets the air draw use
// FirstIndex = maxVertices - airCount, IndexCount = airCount, BaseVertex = 0.

@group(0) @binding(23) var<storage, read_write> surface_indirect: array<u32>;
@group(0) @binding(36) var<storage, read_write> surface_indirect_air: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let pool_count = surface_indirect[0];
    let air_count = surface_indirect[1];
    let max_vertices = surface_indirect[3];

    surface_indirect[4] = 0u;
    surface_indirect[3] = 0u;
    surface_indirect[2] = 0u;
    surface_indirect[1] = 1u;
    surface_indirect[0] = pool_count;

    surface_indirect_air[0] = air_count;
    surface_indirect_air[1] = 1u;
    surface_indirect_air[2] = max_vertices - air_count;
    surface_indirect_air[3] = 0u;
    surface_indirect_air[4] = 0u;
}
