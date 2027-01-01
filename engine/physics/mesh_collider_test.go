package physics

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
)

type meshColliderTest struct {
	suite.Suite
}

func TestRunMeshColliderInternalTests(t *testing.T) {
	suite.Run(t, new(meshColliderTest))
}

func (suite *meshColliderTest) SetupSubTest() {}

func (suite *meshColliderTest) TestColliderIdentityMatrix() {
	suite.Run("returns a column-major identity matrix", func() {
		m := common.Identity4()
		for i := 0; i < 16; i++ {
			if i%5 == 0 {
				suite.Equal(float32(1), m[i])
			} else {
				suite.Equal(float32(0), m[i])
			}
		}
	})
}

func (suite *meshColliderTest) TestColliderIsIdentityMatrix() {
	suite.Run("identity matrix", func() {
		m := common.Identity4()
		suite.True(colliderIsIdentityMatrix(&m))
	})

	suite.Run("translation matrix is not identity", func() {
		m := common.Identity4()
		m[12] = 5
		suite.False(colliderIsIdentityMatrix(&m))
	})

	suite.Run("zero matrix is not identity", func() {
		m := [16]float32{}
		suite.False(colliderIsIdentityMatrix(&m))
	})
}

func (suite *meshColliderTest) TestColliderTransformPoint() {
	suite.Run("identity leaves the point unchanged", func() {
		m := common.Identity4()
		suite.Equal([3]float32{1, 2, 3}, common.TransformPoint(m[:], [3]float32{1, 2, 3}))
	})

	suite.Run("translation is applied via the fourth column", func() {
		m := common.Identity4()
		m[12], m[13], m[14] = 5, 6, 7
		suite.Equal([3]float32{6, 8, 10}, common.TransformPoint(m[:], [3]float32{1, 2, 3}))
	})

	suite.Run("scale is applied to the diagonal", func() {
		m := [16]float32{2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1}
		suite.Equal([3]float32{2, 6, 12}, common.TransformPoint(m[:], [3]float32{1, 2, 3}))
	})
}

func (suite *meshColliderTest) TestHasSkinningData() {
	suite.Run("empty vertices have no skinning data", func() {
		c := &meshCollider{}
		suite.False(c.hasSkinningData())
	})

	suite.Run("zero weights have no skinning data", func() {
		c := &meshCollider{vertices: []meshColliderVertex{{Position: [3]float32{0, 0, 0}}}}
		suite.False(c.hasSkinningData())
	})

	suite.Run("a nonzero weight indicates skinning data", func() {
		c := &meshCollider{vertices: []meshColliderVertex{{Position: [3]float32{0, 0, 0}, BoneWeights: [4]float32{0, 0, 1, 0}}}}
		suite.True(c.hasSkinningData())
	})
}

func (suite *meshColliderTest) TestPackStaticCollider() {
	suite.Run("skinned collider cannot be packed as static", func() {
		c := &meshCollider{skinned: true}
		_, _, err := c.packStaticCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "not implemented")
	})

	suite.Run("nil bvh is rejected", func() {
		c := &meshCollider{}
		_, _, err := c.packStaticCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no BVH nodes")
	})

	suite.Run("empty bvh nodes are rejected", func() {
		c := &meshCollider{bvh: &meshBVH{}}
		_, _, err := c.packStaticCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no BVH nodes")
	})

	suite.Run("empty ordered triangles are rejected", func() {
		c := &meshCollider{bvh: &meshBVH{nodes: []bvhNode{{}}}}
		_, _, err := c.packStaticCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no ordered triangles")
	})

	suite.Run("order mismatch is rejected", func() {
		c := &meshCollider{
			bvh:     &meshBVH{nodes: []bvhNode{{}}, order: []uint32{0}},
			indices: []uint32{0, 1, 2, 3, 4, 5},
		}
		_, _, err := c.packStaticCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "does not match")
	})

	suite.Run("valid static collider packs descriptor and words", func() {
		c := meshColliderStaticFixture()
		desc, words, err := c.packStaticCollider(128)
		suite.NoError(err)
		suite.Equal([MeshColliderDescWords]uint32{128, 1, 136, 1, 0, MeshColliderFlagStatic, 0, 0}, desc)
		suite.Equal(20, len(words))
		suite.Equal(uint32(0), words[0])
		suite.Equal(uint32(0), words[1])
		suite.Equal(uint32(0), words[2])
		suite.Equal(uint32(0), words[3])
		suite.Equal(math.Float32bits(1), words[4])
		suite.Equal(math.Float32bits(1), words[5])
		suite.Equal(uint32(0), words[6])
		suite.Equal(bvhLeafFlag|1, words[7])
		suite.Equal(uint32(0), words[8])
		suite.Equal(uint32(0), words[9])
		suite.Equal(uint32(0), words[10])
		suite.Equal(math.Float32bits(1), words[11])
		suite.Equal(uint32(0), words[12])
		suite.Equal(uint32(0), words[13])
		suite.Equal(uint32(0), words[14])
		suite.Equal(math.Float32bits(1), words[15])
		suite.Equal(uint32(0), words[16])
		suite.Equal(uint32(0), words[17])
		suite.Equal(uint32(0), words[18])
		suite.Equal(uint32(0), words[19])
	})

	suite.Run("owner body index is packed into the flags high bits", func() {
		c := meshColliderStaticFixture()
		c.ownerBodyIndex = 3
		desc, _, err := c.packStaticCollider(128)
		suite.NoError(err)
		suite.Equal(uint32(3), desc[5]>>8)
		suite.Equal(uint32(MeshColliderFlagStatic), desc[5]&3)
	})
}

func (suite *meshColliderTest) TestPackSkinnedCollider() {
	suite.Run("static collider cannot be packed as skinned", func() {
		c := &meshCollider{skinned: false}
		_, _, err := c.packSkinnedCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "cannot be packed as skinned")
	})

	suite.Run("missing bvh is rejected", func() {
		c := &meshCollider{skinned: true}
		_, _, err := c.packSkinnedCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no BVH nodes")
	})

	suite.Run("missing ordered triangles is rejected", func() {
		c := &meshCollider{skinned: true, bvh: &meshBVH{nodes: []bvhNode{{}}}}
		_, _, err := c.packSkinnedCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no ordered triangles")
	})

	suite.Run("order mismatch is rejected", func() {
		c := &meshCollider{
			skinned: true,
			bvh:     &meshBVH{nodes: []bvhNode{{}}, order: []uint32{0}},
			indices: []uint32{0, 1, 2, 3, 4, 5},
		}
		_, _, err := c.packSkinnedCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "does not match")
	})

	suite.Run("missing vertices is rejected", func() {
		c := &meshCollider{
			skinned: true,
			bvh:     &meshBVH{nodes: []bvhNode{{}}, order: []uint32{0}},
			indices: []uint32{0, 1, 2},
		}
		_, _, err := c.packSkinnedCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no vertices")
	})

	suite.Run("missing bone weights is rejected", func() {
		c := &meshCollider{
			skinned:  true,
			bvh:      &meshBVH{nodes: []bvhNode{{}}, order: []uint32{0}},
			indices:  []uint32{0, 1, 2},
			vertices: []meshColliderVertex{{Position: [3]float32{0, 0, 0}}},
		}
		_, _, err := c.packSkinnedCollider(0)
		suite.Error(err)
		suite.Contains(err.Error(), "no bone weights")
	})

	suite.Run("valid skinned collider packs descriptor and words", func() {
		c := meshColliderSkinnedFixture()
		desc, words, err := c.packSkinnedCollider(0)
		suite.NoError(err)
		suite.Equal(uint32(0), desc[0])
		suite.Equal(uint32(1), desc[1])
		suite.Equal(uint32(8), desc[2])
		suite.Equal(uint32(1), desc[3])
		suite.Equal(uint32(0), desc[4])
		suite.Equal(uint32(MeshColliderFlagSkinned), desc[5])
		suite.Equal(uint32(32), desc[6])
		suite.Equal(uint32(3), desc[7])
		suite.Equal(71, len(words))
	})

	suite.Run("owner body index is packed into the flags high bits", func() {
		c := meshColliderSkinnedFixture()
		c.ownerBodyIndex = 3
		desc, _, err := c.packSkinnedCollider(0)
		suite.NoError(err)
		suite.Equal(uint32(3), desc[5]>>8)
		suite.Equal(uint32(MeshColliderFlagSkinned), desc[5]&3)
	})
}

func (suite *meshColliderTest) TestBuildMeshCollider() {
	suite.Run("nil model returns an error", func() {
		_, err := buildMeshCollider(nil, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "nil model")
	})

	suite.Run("model with no vertex data returns an error", func() {
		m := meshColliderTestModel(nil, false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "no vertex data")
	})

	suite.Run("model with no index data returns an error", func() {
		m := meshColliderTestModel(make([]byte, 64), false, nil, 0)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "no index data")
	})

	suite.Run("index count not divisible by three returns an error", func() {
		m := meshColliderTestModel(make([]byte, 64), false, meshColliderIndexBuffer(0, 1, 2, 3), 4)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "not divisible by 3")
	})

	suite.Run("index data shorter than the declared count returns an error", func() {
		m := meshColliderTestModel(make([]byte, 64), false, meshColliderIndexBuffer(0, 1), 3)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "shorter than the declared index count")
	})

	suite.Run("static vertex data length not a multiple of the stride returns an error", func() {
		m := meshColliderTestModel(make([]byte, 65), false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "not a multiple of the vertex stride")
	})

	suite.Run("skinned vertex data length not a multiple of the stride returns an error", func() {
		m := meshColliderTestModel(make([]byte, 97), true, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "not a multiple of the vertex stride")
	})

	suite.Run("decodes static vertices and populates the collider", func() {
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		c, err := buildMeshCollider(m, nil)
		suite.NoError(err)
		suite.False(c.skinned)
		suite.Equal(3, len(c.vertices))
		suite.Equal([3]float32{0, 0, 0}, c.vertices[0].Position)
		suite.Equal([3]float32{1, 0, 0}, c.vertices[1].Position)
		suite.Equal([3]float32{0, 1, 0}, c.vertices[2].Position)
		suite.Equal([4]uint32{0, 0, 0, 0}, c.vertices[0].BoneIndices)
		suite.Equal([4]float32{0, 0, 0, 0}, c.vertices[0].BoneWeights)
		suite.Equal([]uint32{0, 1, 2}, c.indices)
		suite.NotNil(c.bvh)
		suite.Equal(c.bvh.boundsMin, c.boundsMin)
		suite.Equal(c.bvh.boundsMax, c.boundsMax)
		suite.Equal(common.Identity4(), c.modelMatrix)
	})

	suite.Run("decodes skinned vertices including bone indices and weights", func() {
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		boneIndices := [][4]uint32{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}}
		boneWeights := [][4]float32{{0.1, 0.2, 0.3, 0.4}, {0.5, 0.6, 0.7, 0.8}, {0.9, 1.0, 1.1, 1.2}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.SkinnedVertexStride, verts, boneIndices, boneWeights), true, meshColliderIndexBuffer(0, 1, 2), 3)
		c, err := buildMeshCollider(m, nil)
		suite.NoError(err)
		suite.True(c.skinned)
		suite.Equal([4]uint32{1, 2, 3, 4}, c.vertices[0].BoneIndices)
		suite.Equal([4]uint32{5, 6, 7, 8}, c.vertices[1].BoneIndices)
		suite.Equal([4]uint32{9, 10, 11, 12}, c.vertices[2].BoneIndices)
		suite.InDelta(float64(0.1), float64(c.vertices[0].BoneWeights[0]), 1e-6)
		suite.InDelta(float64(0.2), float64(c.vertices[0].BoneWeights[1]), 1e-6)
		suite.InDelta(float64(0.3), float64(c.vertices[0].BoneWeights[2]), 1e-6)
		suite.InDelta(float64(0.4), float64(c.vertices[0].BoneWeights[3]), 1e-6)
		suite.Equal(common.Identity4(), c.modelMatrix)
	})

	suite.Run("non-identity model matrix transforms static vertices", func() {
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		matrix := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1}
		c, err := buildMeshCollider(m, &matrix)
		suite.NoError(err)
		suite.Equal([3]float32{5, 6, 7}, c.vertices[0].Position)
		suite.Equal([3]float32{6, 6, 7}, c.vertices[1].Position)
		suite.Equal([3]float32{5, 7, 7}, c.vertices[2].Position)
		suite.Equal(matrix, c.modelMatrix)
	})

	suite.Run("skinned vertices are not transformed but the matrix is retained", func() {
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		boneIndices := [][4]uint32{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
		boneWeights := [][4]float32{{1, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.SkinnedVertexStride, verts, boneIndices, boneWeights), true, meshColliderIndexBuffer(0, 1, 2), 3)
		matrix := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1}
		c, err := buildMeshCollider(m, &matrix)
		suite.NoError(err)
		suite.Equal([3]float32{0, 0, 0}, c.vertices[0].Position)
		suite.Equal(matrix, c.modelMatrix)
	})

	suite.Run("out-of-range triangle indices are skipped", func() {
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2, 3, 4, 5), 6)
		c, err := buildMeshCollider(m, nil)
		suite.NoError(err)
		suite.Equal([]uint32{0, 1, 2}, c.indices)
	})

	suite.Run("degenerate triangles are skipped and valid triangles are kept", func() {
		verts := [][3]float32{
			{0, 0, 0}, {1, 0, 0}, {2, 0, 0},
			{3, 0, 0}, {4, 0, 0}, {3, 1, 0},
		}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2, 3, 4, 5), 6)
		c, err := buildMeshCollider(m, nil)
		suite.NoError(err)
		suite.Equal([]uint32{3, 4, 5}, c.indices)
	})

	suite.Run("no valid triangles returns an error", func() {
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := buildMeshCollider(m, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "no valid triangles")
	})
}

func (suite *meshColliderTest) TestVertexStrideConstants() {
	suite.Run("StaticVertexStride matches the GPUVertex size", func() {
		suite.Equal(model.StaticVertexStride, (&model.GPUVertex{}).Size())
	})

	suite.Run("SkinnedVertexStride matches the GPUSkinnedVertex size", func() {
		suite.Equal(model.SkinnedVertexStride, (&model.GPUSkinnedVertex{}).Size())
	})
}

// meshColliderStaticFixture builds a single-triangle static collider with an
// identity model matrix and a valid BVH.
func meshColliderStaticFixture() *meshCollider {
	vertices := []meshColliderVertex{
		{Position: [3]float32{0, 0, 0}},
		{Position: [3]float32{1, 0, 0}},
		{Position: [3]float32{0, 1, 0}},
	}
	indices := []uint32{0, 1, 2}
	bvh, _ := buildMeshBVH(vertices, indices)
	return &meshCollider{
		skinned:     false,
		vertices:    vertices,
		indices:     indices,
		bvh:         bvh,
		boundsMin:   bvh.boundsMin,
		boundsMax:   bvh.boundsMax,
		modelMatrix: common.Identity4(),
	}
}

// meshColliderSkinnedFixture builds a single-triangle skinned collider whose
// vertices carry nonzero bone weights and whose model matrix is identity.
func meshColliderSkinnedFixture() *meshCollider {
	vertices := []meshColliderVertex{
		{Position: [3]float32{0, 0, 0}, BoneWeights: [4]float32{1, 0, 0, 0}},
		{Position: [3]float32{1, 0, 0}, BoneWeights: [4]float32{1, 0, 0, 0}},
		{Position: [3]float32{0, 1, 0}, BoneWeights: [4]float32{1, 0, 0, 0}},
	}
	indices := []uint32{0, 1, 2}
	bvh, _ := buildMeshBVH(vertices, indices)
	return &meshCollider{
		skinned:     true,
		vertices:    vertices,
		indices:     indices,
		bvh:         bvh,
		boundsMin:   bvh.boundsMin,
		boundsMax:   bvh.boundsMax,
		modelMatrix: common.Identity4(),
	}
}

// meshColliderIndexBuffer packs uint32 triangle indices into a little-endian
// byte slice with four bytes per index.
func meshColliderIndexBuffer(indices ...uint32) []byte {
	buf := make([]byte, len(indices)*4)
	for i, idx := range indices {
		binary.LittleEndian.PutUint32(buf[i*4:], idx)
	}
	return buf
}

// meshColliderVertexBuffer builds a packed vertex buffer at the given stride.
// Position is written to bytes 0..12. For skinned vertices boneIndices and
// boneWeights (when non-nil) are written to bytes 64..80 and 80..96.
func meshColliderVertexBuffer(stride int, positions [][3]float32, boneIndices [][4]uint32, boneWeights [][4]float32) []byte {
	buf := make([]byte, len(positions)*stride)
	for i, pos := range positions {
		off := i * stride
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(pos[0]))
		binary.LittleEndian.PutUint32(buf[off+4:], math.Float32bits(pos[1]))
		binary.LittleEndian.PutUint32(buf[off+8:], math.Float32bits(pos[2]))
		if stride == model.SkinnedVertexStride {
			for k := 0; k < 4; k++ {
				if boneIndices != nil {
					binary.LittleEndian.PutUint32(buf[off+64+k*4:], boneIndices[i][k])
				}
				if boneWeights != nil {
					binary.LittleEndian.PutUint32(buf[off+80+k*4:], math.Float32bits(boneWeights[i][k]))
				}
			}
		}
	}
	return buf
}

// meshColliderTestModel builds a model from raw vertex and index buffers.
func meshColliderTestModel(vertexData []byte, skinned bool, indexData []byte, indexCount int) model.Model {
	return model.NewModel(
		model.WithVertexData(vertexData),
		model.WithIndexData(indexData),
		model.WithIndexCount(indexCount),
		model.WithSkinned(skinned),
	)
}
