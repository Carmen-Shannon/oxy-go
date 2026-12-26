package physics

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"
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
		m := colliderIdentityMatrix()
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
		m := colliderIdentityMatrix()
		suite.True(colliderIsIdentityMatrix(&m))
	})

	suite.Run("translation matrix is not identity", func() {
		m := colliderIdentityMatrix()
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
		m := colliderIdentityMatrix()
		suite.Equal([3]float32{1, 2, 3}, colliderTransformPoint(&m, [3]float32{1, 2, 3}))
	})

	suite.Run("translation is applied via the fourth column", func() {
		m := colliderIdentityMatrix()
		m[12], m[13], m[14] = 5, 6, 7
		suite.Equal([3]float32{6, 8, 10}, colliderTransformPoint(&m, [3]float32{1, 2, 3}))
	})

	suite.Run("scale is applied to the diagonal", func() {
		m := [16]float32{2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1}
		suite.Equal([3]float32{2, 6, 12}, colliderTransformPoint(&m, [3]float32{1, 2, 3}))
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
		suite.Equal([8]uint32{128, 1, 136, 1, 0, meshColliderFlagStatic, 0, 0}, desc)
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
		suite.Equal(uint32(meshColliderFlagSkinned), desc[5])
		suite.Equal(uint32(32), desc[6])
		suite.Equal(uint32(3), desc[7])
		suite.Equal(71, len(words))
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
		modelMatrix: colliderIdentityMatrix(),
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
		modelMatrix: colliderIdentityMatrix(),
	}
}
