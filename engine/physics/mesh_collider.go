package physics

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
)

const (
	// defaultMaxMeshColliders is the default capacity for registered mesh colliders.
	defaultMaxMeshColliders = 16

	// MeshColliderDescWords is the collider descriptor stride in u32 words. Injected into collision-reaction.wgsl, mesh-collider-skin.wgsl, and mesh-collider-refit.wgsl as MESH_COLLIDER_DESC_WORDS (injection key mesh_collider_desc_words).
	MeshColliderDescWords = 8

	// BVHNodeWords is the BVH node stride in u32 words. Injected into collision-reaction.wgsl and mesh-collider-refit.wgsl as BVH_NODE_WORDS (injection key bvh_node_words). Child0 and Child1 sit at +3 and +7.
	BVHNodeWords = 8

	// MeshTriangleWords is the triangle record stride in u32 words. Injected into collision-reaction.wgsl, mesh-collider-refit.wgsl, and mesh-collider-skin.wgsl as MESH_TRIANGLE_WORDS (injection key mesh_triangle_words).
	MeshTriangleWords = 12

	// MeshColliderFlagStatic is the flag bit for static mesh colliders. Injected into collision-reaction.wgsl as FLAG_MESH_COLLIDER_STATIC (injection key flag_mesh_collider_static). The (flags & 3u) test now reads (flags & (FLAG_MESH_COLLIDER_STATIC | FLAG_MESH_COLLIDER_SKINNED)).
	MeshColliderFlagStatic = 1

	// MeshColliderFlagSkinned is the flag bit for skinned mesh colliders. Injected into collision-reaction.wgsl, mesh-collider-skin.wgsl, and mesh-collider-refit.wgsl as FLAG_MESH_COLLIDER_SKINNED (injection key flag_mesh_collider_skinned). The (flags & 2u) test now reads (flags & FLAG_MESH_COLLIDER_SKINNED).
	MeshColliderFlagSkinned = 2

	// MeshVertexSkinWords is the per-vertex skin record stride in u32 words. Injected into mesh-collider-skin.wgsl as MESH_VERTEX_SKIN_WORDS (injection key mesh_vertex_skin_words).
	MeshVertexSkinWords = 12
)

// MeshColliderOwnerShift is the bit position of the owning body slot inside
// the mesh collider descriptor's flags word. Injected into
// collision-reaction.wgsl as MESH_COLLIDER_OWNER_SHIFT (injection key
// mesh_collider_owner_shift).
const MeshColliderOwnerShift = 8

// meshColliderVertex is a decoded vertex used by mesh collision.
//
// For skinned meshes BoneIndices and BoneWeights hold the skinning data stored
// alongside the position; for static meshes both are left zeroed.
type meshColliderVertex struct {
	Position    [3]float32
	BoneIndices [4]uint32
	BoneWeights [4]float32
}

// meshCollider holds CPU-side collision data extracted from a model's mesh.
//
// indices is the compacted list of valid triangle indices, three values per
// triangle. bvh is the bounding volume hierarchy built over those triangles.
// modelMatrix is kept for later GPU skinning or static world transform work
// and is the identity matrix when none was provided. ownerBodyIndex is the
// physics body slot index of the owning rigid body, packed into the high bits
// of the descriptor flags for contact attribution.
type meshCollider struct {
	skinned     bool
	vertices    []meshColliderVertex
	indices     []uint32
	bvh         *meshBVH
	boundsMin   [3]float32
	boundsMax   [3]float32
	modelMatrix [16]float32

	// ownerBodyIndex is the physics body slot index of the owning rigid body.
	// It is packed into the high bits of the descriptor flags word so contact
	// records emitted by the GPU can be attributed back to this object.
	ownerBodyIndex int
}

// buildMeshCollider extracts collision geometry from any triangle model.
//
// Static vertices are decoded at a 64-byte stride and, when a non-identity
// model matrix is supplied, transformed to world space. Skinned vertices are
// decoded at a 96-byte stride with bind-pose positions left untouched and the
// model matrix retained for later GPU skinning. Degenerate and out-of-range
// triangles are skipped before a BVH is built over the remaining geometry.
//
// Parameters:
//   - mdl: the model whose mesh provides the collision geometry.
//   - modelMatrix: optional column-major model transform; nil yields identity.
//
// Returns:
//   - *meshCollider: the extracted collision data.
//   - error: non-nil when the model data is malformed or contains no valid triangles.
func buildMeshCollider(mdl model.Model, modelMatrix *[16]float32) (*meshCollider, error) {
	if mdl == nil {
		return nil, errors.New("physics: cannot build a mesh collider from a nil model")
	}

	vertexData := mdl.VertexData()
	indexData := mdl.IndexData()
	indexCount := mdl.IndexCount()

	if len(vertexData) == 0 {
		return nil, errors.New("physics: mesh collider model has no vertex data")
	}
	if len(indexData) == 0 {
		return nil, errors.New("physics: mesh collider model has no index data")
	}
	if indexCount%3 != 0 {
		return nil, errors.New("physics: mesh collider index count is not divisible by 3")
	}
	if len(indexData) < indexCount*4 {
		return nil, errors.New("physics: mesh collider index data is shorter than the declared index count")
	}

	skinned := mdl.Skinned()
	stride := model.StaticVertexStride
	if skinned {
		stride = model.SkinnedVertexStride
	}
	if len(vertexData)%stride != 0 {
		return nil, errors.New("physics: mesh collider vertex data length is not a multiple of the vertex stride")
	}
	vertexCount := len(vertexData) / stride
	if vertexCount == 0 {
		return nil, errors.New("physics: mesh collider has no vertices")
	}

	vertices := make([]meshColliderVertex, vertexCount)
	for i := 0; i < vertexCount; i++ {
		base := i * stride
		v := meshColliderVertex{
			Position: [3]float32{
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base : base+4])),
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+4 : base+8])),
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+8 : base+12])),
			},
		}
		if skinned {
			v.BoneIndices = [4]uint32{
				binary.LittleEndian.Uint32(vertexData[base+64 : base+68]),
				binary.LittleEndian.Uint32(vertexData[base+68 : base+72]),
				binary.LittleEndian.Uint32(vertexData[base+72 : base+76]),
				binary.LittleEndian.Uint32(vertexData[base+76 : base+80]),
			}
			v.BoneWeights = [4]float32{
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+80 : base+84])),
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+84 : base+88])),
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+88 : base+92])),
				math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+92 : base+96])),
			}
		}
		vertices[i] = v
	}

	matrix := common.Identity4()
	if modelMatrix != nil {
		matrix = *modelMatrix
	}
	if !skinned && !colliderIsIdentityMatrix(&matrix) {
		for i := range vertices {
			vertices[i].Position = common.TransformPoint(matrix[:], vertices[i].Position)
		}
	}

	vertexCountU32 := uint32(vertexCount)
	indices := make([]uint32, 0, indexCount)
	for t := 0; t < indexCount/3; t++ {
		base := t * 12
		i0 := binary.LittleEndian.Uint32(indexData[base : base+4])
		i1 := binary.LittleEndian.Uint32(indexData[base+4 : base+8])
		i2 := binary.LittleEndian.Uint32(indexData[base+8 : base+12])
		if i0 >= vertexCountU32 || i1 >= vertexCountU32 || i2 >= vertexCountU32 {
			continue
		}

		p0 := vertices[i0].Position
		p1 := vertices[i1].Position
		p2 := vertices[i2].Position
		e1 := common.Sub3(p1, p0)
		e2 := common.Sub3(p2, p0)
		cross := common.Cross3(e1, e2)
		if common.Dot3(cross, cross) <= 1e-12 {
			continue
		}

		indices = append(indices, i0, i1, i2)
	}

	if len(indices) == 0 {
		return nil, errors.New("physics: mesh collider contains no valid triangles")
	}

	bvh, err := buildMeshBVH(vertices, indices)
	if err != nil {
		return nil, err
	}

	return &meshCollider{
		skinned:     skinned,
		vertices:    vertices,
		indices:     indices,
		bvh:         bvh,
		boundsMin:   bvh.boundsMin,
		boundsMax:   bvh.boundsMax,
		modelMatrix: matrix,
	}, nil
}

// colliderIsIdentityMatrix reports whether the matrix is a 4x4 identity matrix.
//
// Parameters:
//   - m: the matrix to test.
//
// Returns:
//   - bool: true when the matrix is identity.
func colliderIsIdentityMatrix(m *[16]float32) bool {
	return m[0] == 1 && m[1] == 0 && m[2] == 0 && m[3] == 0 &&
		m[4] == 0 && m[5] == 1 && m[6] == 0 && m[7] == 0 &&
		m[8] == 0 && m[9] == 0 && m[10] == 1 && m[11] == 0 &&
		m[12] == 0 && m[13] == 0 && m[14] == 0 && m[15] == 1
}

// packStaticCollider serializes the collider's BVH nodes and reordered triangles
// into GPU-ready uint32 words for upload into the canonical collider storage buffer.
//
// Each BVH node packs to 8 words (min.xyz, Child0, max.xyz, Child1) with child
// indices left relative to the node array and leaf Child0 left as the start index
// into the ordered triangle list. Each triangle packs to 12 words (three vertex
// positions followed by three zero words), so leaf Child0 indexes contiguously
// into the reordered triangle records.
//
// Parameters:
//   - nodeStart: absolute word offset in the collider buffer where this collider's
//     node records begin.
//
// Returns:
//   - [MeshColliderDescWords]uint32: the 8-word collider descriptor.
//   - []uint32: the concatenated node and triangle words.
//   - error: non-nil when the collider is skinned or malformed.
func (c *meshCollider) packStaticCollider(nodeStart uint32) (descriptor [MeshColliderDescWords]uint32, words []uint32, err error) {
	if c.skinned {
		return descriptor, nil, errors.New("physics: skinned mesh collider GPU update is not implemented yet")
	}
	if c.bvh == nil || len(c.bvh.nodes) == 0 {
		return descriptor, nil, errors.New("physics: mesh collider has no BVH nodes")
	}
	if len(c.bvh.order) == 0 {
		return descriptor, nil, errors.New("physics: mesh collider has no ordered triangles")
	}
	if len(c.bvh.order) != len(c.indices)/3 {
		return descriptor, nil, errors.New("physics: mesh collider triangle order does not match index data")
	}

	nodeCount := len(c.bvh.nodes)
	triCount := len(c.bvh.order)
	nodesWords := nodeCount * BVHNodeWords
	triStart := nodeStart + uint32(nodesWords)

	words = make([]uint32, 0, nodesWords+triCount*MeshTriangleWords)

	for _, node := range c.bvh.nodes {
		words = append(words,
			math.Float32bits(node.Min[0]),
			math.Float32bits(node.Min[1]),
			math.Float32bits(node.Min[2]),
			node.Child0,
			math.Float32bits(node.Max[0]),
			math.Float32bits(node.Max[1]),
			math.Float32bits(node.Max[2]),
			node.Child1,
		)
	}

	for _, triIdx := range c.bvh.order {
		base := int(triIdx) * 3
		v0 := c.vertices[c.indices[base]]
		v1 := c.vertices[c.indices[base+1]]
		v2 := c.vertices[c.indices[base+2]]
		words = append(words,
			math.Float32bits(v0.Position[0]),
			math.Float32bits(v0.Position[1]),
			math.Float32bits(v0.Position[2]),
			math.Float32bits(v1.Position[0]),
			math.Float32bits(v1.Position[1]),
			math.Float32bits(v1.Position[2]),
			math.Float32bits(v2.Position[0]),
			math.Float32bits(v2.Position[1]),
			math.Float32bits(v2.Position[2]),
			0, 0, 0,
		)
	}

	descriptor = [MeshColliderDescWords]uint32{
		nodeStart,         // nodeStart
		uint32(nodeCount), // nodeCount
		triStart,          // triStart
		uint32(triCount),  // triCount
		0,                 // rootNode
		uint32(MeshColliderFlagStatic) | (uint32(c.ownerBodyIndex) << MeshColliderOwnerShift), // flags
		0, // vertexStart
		0, // vertexCount
	}

	return descriptor, words, nil
}

// packSkinnedCollider serializes the collider's BVH nodes, bind-pose world
// triangle records, per-vertex skinning data, and triangle index section into
// GPU-ready uint32 words for upload into the canonical collider storage buffer.
//
// The packed word layout is:
//   - BVH nodes (8 words each, same format as static colliders)
//   - current world triangle records (12 words each: three world positions + zeros)
//   - previous world triangle records (12 words each, initialized to bind pose)
//   - vertex skin records (12 words each: bind position, four bone indices, four weights)
//   - ordered triangle vertex indices (3 words per triangle)
//
// Parameters:
//   - nodeStart: absolute word offset in the collider buffer where this collider's
//     node records begin.
//
// Returns:
//   - [MeshColliderDescWords]uint32: the 8-word collider descriptor.
//   - []uint32: the concatenated node, triangle, skin, and index words.
//   - error: non-nil when the collider is not skinned or is malformed.
func (c *meshCollider) packSkinnedCollider(nodeStart uint32) (descriptor [MeshColliderDescWords]uint32, words []uint32, err error) {
	if !c.skinned {
		return descriptor, nil, errors.New("physics: static mesh collider cannot be packed as skinned")
	}
	if c.bvh == nil || len(c.bvh.nodes) == 0 {
		return descriptor, nil, errors.New("physics: mesh collider has no BVH nodes")
	}
	if len(c.bvh.order) == 0 {
		return descriptor, nil, errors.New("physics: mesh collider has no ordered triangles")
	}
	if len(c.bvh.order) != len(c.indices)/3 {
		return descriptor, nil, errors.New("physics: mesh collider triangle order does not match index data")
	}
	if len(c.vertices) == 0 {
		return descriptor, nil, errors.New("physics: mesh collider has no vertices")
	}
	if !c.hasSkinningData() {
		return descriptor, nil, errors.New("physics: skinned mesh collider has no bone weights")
	}

	nodeCount := len(c.bvh.nodes)
	triCount := len(c.bvh.order)
	vertexCount := len(c.vertices)
	nodesWords := nodeCount * BVHNodeWords
	triStart := nodeStart + uint32(nodesWords)
	prevTriStart := triStart + uint32(triCount)*MeshTriangleWords
	vertexStart := prevTriStart + uint32(triCount)*MeshTriangleWords

	words = make([]uint32, 0, nodesWords+2*triCount*MeshTriangleWords+vertexCount*MeshVertexSkinWords+triCount*3)

	for _, node := range c.bvh.nodes {
		words = append(words,
			math.Float32bits(node.Min[0]),
			math.Float32bits(node.Min[1]),
			math.Float32bits(node.Min[2]),
			node.Child0,
			math.Float32bits(node.Max[0]),
			math.Float32bits(node.Max[1]),
			math.Float32bits(node.Max[2]),
			node.Child1,
		)
	}

	appendTriangle := func(triIdx uint32) {
		base := int(triIdx) * 3
		v0 := c.vertices[c.indices[base]]
		v1 := c.vertices[c.indices[base+1]]
		v2 := c.vertices[c.indices[base+2]]
		w0 := common.TransformPoint(c.modelMatrix[:], v0.Position)
		w1 := common.TransformPoint(c.modelMatrix[:], v1.Position)
		w2 := common.TransformPoint(c.modelMatrix[:], v2.Position)
		words = append(words,
			math.Float32bits(w0[0]),
			math.Float32bits(w0[1]),
			math.Float32bits(w0[2]),
			math.Float32bits(w1[0]),
			math.Float32bits(w1[1]),
			math.Float32bits(w1[2]),
			math.Float32bits(w2[0]),
			math.Float32bits(w2[1]),
			math.Float32bits(w2[2]),
			0, 0, 0,
		)
	}

	for _, triIdx := range c.bvh.order {
		appendTriangle(triIdx)
	}
	for _, triIdx := range c.bvh.order {
		appendTriangle(triIdx)
	}

	for _, v := range c.vertices {
		words = append(words,
			math.Float32bits(v.Position[0]),
			math.Float32bits(v.Position[1]),
			math.Float32bits(v.Position[2]),
			0,
			v.BoneIndices[0],
			v.BoneIndices[1],
			v.BoneIndices[2],
			v.BoneIndices[3],
			math.Float32bits(v.BoneWeights[0]),
			math.Float32bits(v.BoneWeights[1]),
			math.Float32bits(v.BoneWeights[2]),
			math.Float32bits(v.BoneWeights[3]),
		)
	}

	for _, triIdx := range c.bvh.order {
		base := int(triIdx) * 3
		words = append(words,
			c.indices[base],
			c.indices[base+1],
			c.indices[base+2],
		)
	}

	descriptor = [MeshColliderDescWords]uint32{
		nodeStart,         // nodeStart
		uint32(nodeCount), // nodeCount
		triStart,          // triStart
		uint32(triCount),  // triCount
		0,                 // rootNode
		uint32(MeshColliderFlagSkinned) | (uint32(c.ownerBodyIndex) << MeshColliderOwnerShift), // flags
		vertexStart,         // vertexStart
		uint32(vertexCount), // vertexCount
	}

	return descriptor, words, nil
}

// hasSkinningData reports whether any vertex carries a nonzero bone weight.
//
// Returns:
//   - bool: true when at least one vertex has skinning influence data.
func (c *meshCollider) hasSkinningData() bool {
	for i := range c.vertices {
		w := &c.vertices[i].BoneWeights
		if w[0] != 0 || w[1] != 0 || w[2] != 0 || w[3] != 0 {
			return true
		}
	}
	return false
}
