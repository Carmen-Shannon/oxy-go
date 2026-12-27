package physics

import (
	"testing"

	"github.com/stretchr/testify/suite"
)

type meshBVHTest struct {
	suite.Suite
}

func TestRunMeshBVHInternalTests(t *testing.T) {
	suite.Run(t, new(meshBVHTest))
}

func (suite *meshBVHTest) SetupSubTest() {}

func (suite *meshBVHTest) TestIsLeaf() {
	suite.Run("leaf node with the leaf flag set", func() {
		n := bvhNode{Child1: bvhLeafFlag | 3}
		suite.True(n.isLeaf())
	})

	suite.Run("internal node with a plain child index", func() {
		n := bvhNode{Child1: 4}
		suite.False(n.isLeaf())
	})

	suite.Run("zero node is not a leaf", func() {
		n := bvhNode{}
		suite.False(n.isLeaf())
	})
}

func (suite *meshBVHTest) TestBvhVec3Add() {
	suite.Run("adds component-wise", func() {
		suite.Equal([3]float32{5, 7, 9}, bvhVec3Add([3]float32{1, 2, 3}, [3]float32{4, 5, 6}))
	})
}

func (suite *meshBVHTest) TestBvhVec3Sub() {
	suite.Run("subtracts component-wise", func() {
		suite.Equal([3]float32{-3, -3, -3}, bvhVec3Sub([3]float32{1, 2, 3}, [3]float32{4, 5, 6}))
	})
}

func (suite *meshBVHTest) TestBvhVec3Scale() {
	suite.Run("scales component-wise", func() {
		suite.Equal([3]float32{2, 4, 6}, bvhVec3Scale([3]float32{1, 2, 3}, 2))
	})
}

func (suite *meshBVHTest) TestBvhVec3Min() {
	suite.Run("takes component-wise minimum", func() {
		suite.Equal([3]float32{1, -5, 0}, bvhVec3Min([3]float32{1, -2, 0}, [3]float32{3, -5, 0.5}))
	})
}

func (suite *meshBVHTest) TestBvhVec3Max() {
	suite.Run("takes component-wise maximum", func() {
		suite.Equal([3]float32{3, -2, 0.5}, bvhVec3Max([3]float32{1, -2, 0}, [3]float32{3, -5, 0.5}))
	})
}

func (suite *meshBVHTest) TestBvhVec3Dot() {
	suite.Run("computes the dot product", func() {
		suite.Equal(float32(32), bvhVec3Dot([3]float32{1, 2, 3}, [3]float32{4, 5, 6}))
	})
}

func (suite *meshBVHTest) TestBvhVec3Cross() {
	suite.Run("computes the cross product", func() {
		suite.Equal([3]float32{-3, 6, -3}, bvhVec3Cross([3]float32{1, 2, 3}, [3]float32{4, 5, 6}))
	})
}

func (suite *meshBVHTest) TestBvhAABBSurfaceArea() {
	suite.Run("unit cube has surface area six", func() {
		suite.Equal(float32(6), bvhAABBSurfaceArea([3]float32{0, 0, 0}, [3]float32{1, 1, 1}))
	})

	suite.Run("non-uniform box computes the full surface area", func() {
		suite.Equal(float32(52), bvhAABBSurfaceArea([3]float32{0, 0, 0}, [3]float32{2, 3, 4}))
	})
}

func (suite *meshBVHTest) TestBuildMeshBVH() {
	suite.Run("index count not divisible by three", func() {
		vertices := []meshColliderVertex{{Position: [3]float32{0, 0, 0}}}
		_, err := buildMeshBVH(vertices, []uint32{0, 1})
		suite.Error(err)
		suite.Contains(err.Error(), "divisible by 3")
	})

	suite.Run("empty indices", func() {
		vertices := []meshColliderVertex{{Position: [3]float32{0, 0, 0}}}
		_, err := buildMeshBVH(vertices, nil)
		suite.Error(err)
		suite.Contains(err.Error(), "at least one triangle")
	})

	suite.Run("empty vertices", func() {
		_, err := buildMeshBVH(nil, []uint32{0, 1, 2})
		suite.Error(err)
		suite.Contains(err.Error(), "at least one vertex")
	})

	suite.Run("out-of-range triangle vertex index", func() {
		vertices := []meshColliderVertex{{Position: [3]float32{0, 0, 0}}}
		_, err := buildMeshBVH(vertices, []uint32{0, 1, 0})
		suite.Error(err)
		suite.Contains(err.Error(), "out-of-range vertex index")
	})

	suite.Run("all degenerate triangles", func() {
		vertices := []meshColliderVertex{
			{Position: [3]float32{0, 0, 0}},
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
		}
		_, err := buildMeshBVH(vertices, []uint32{0, 1, 2})
		suite.Error(err)
		suite.Contains(err.Error(), "no valid triangles")
	})

	suite.Run("valid single triangle builds a leaf root", func() {
		vertices := []meshColliderVertex{
			{Position: [3]float32{0, 0, 0}},
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{0, 1, 0}},
		}
		bvh, err := buildMeshBVH(vertices, []uint32{0, 1, 2})
		suite.NoError(err)
		suite.NotNil(bvh)
		suite.Equal(1, len(bvh.nodes))
		suite.Equal([]uint32{0}, bvh.order)
		suite.True(bvh.nodes[0].isLeaf())
		suite.Equal(uint32(0), bvh.nodes[0].Child0)
		suite.Equal(uint32(1), bvh.nodes[0].Child1&^bvhLeafFlag)
		suite.Equal([3]float32{0, 0, 0}, bvh.boundsMin)
		suite.Equal([3]float32{1, 1, 0}, bvh.boundsMax)
	})

	suite.Run("multi-triangle mesh splits into an internal tree", func() {
		vertices, indices := meshBVHSpreadTriangles(8)
		bvh, err := buildMeshBVH(vertices, indices)
		suite.NoError(err)
		suite.Equal(8, len(bvh.order))
		suite.True(len(bvh.nodes) > 1)
		suite.False(bvh.nodes[0].isLeaf())
		suite.Equal([3]float32{0, 0, 0}, bvh.boundsMin)
		suite.Equal([3]float32{71, 1, 0}, bvh.boundsMax)
		suite.Equal(len(bvh.order), validateBVHNodes(bvh.nodes, 0, len(bvh.order)))
	})

	suite.Run("coincident centroids fall back to a median split", func() {
		vertices, indices := meshBVHCenteredTriangles(8)
		bvh, err := buildMeshBVH(vertices, indices)
		suite.NoError(err)
		suite.Equal(8, len(bvh.order))
		suite.True(len(bvh.nodes) > 1)
		suite.False(bvh.nodes[0].isLeaf())
		suite.Equal(len(bvh.order), validateBVHNodes(bvh.nodes, 0, len(bvh.order)))
	})
}

func (suite *meshBVHTest) TestPartition() {
	suite.Run("coincident centroids return the midpoint", func() {
		prims := []bvhPrimitive{
			{centroid: [3]float32{1, 1, 1}},
			{centroid: [3]float32{1, 1, 1}},
			{centroid: [3]float32{1, 1, 1}},
			{centroid: [3]float32{1, 1, 1}},
		}
		b := &bvhBuilder{prims: prims, order: []uint32{0, 1, 2, 3}}
		suite.Equal(2, b.partition(0, 4))
	})

	suite.Run("selects the widest axis when every extent is below the split threshold", func() {
		prims := []bvhPrimitive{
			{centroid: [3]float32{0, 0, 0}},
			{centroid: [3]float32{0, 5e-13, 0}},
			{centroid: [3]float32{0, 0, 0}},
			{centroid: [3]float32{0, 5e-13, 0}},
		}
		b := &bvhBuilder{prims: prims, order: []uint32{0, 1, 2, 3}}
		suite.Equal(2, b.partition(0, 4))
	})

	suite.Run("splits spread centroids with the surface-area heuristic", func() {
		prims := make([]bvhPrimitive, 6)
		order := make([]uint32, 6)
		for k := 0; k < 6; k++ {
			x := float32(k * 10)
			prims[k] = bvhPrimitive{
				aabbMin:  [3]float32{x, 0, 0},
				aabbMax:  [3]float32{x + 1, 1, 0},
				centroid: [3]float32{x, 0.5, 0},
			}
			order[k] = uint32(k)
		}
		b := &bvhBuilder{prims: prims, order: order}
		mid := b.partition(0, 6)
		suite.True(mid > 0)
		suite.True(mid < 6)
	})
}

func (suite *meshBVHTest) TestPartitionByCentroid() {
	suite.Run("swaps out-of-place elements and returns the boundary", func() {
		b := &bvhBuilder{
			prims: []bvhPrimitive{
				{centroid: [3]float32{2, 0, 0}},
				{centroid: [3]float32{1, 0, 0}},
			},
			order: []uint32{0, 1},
		}
		suite.Equal(1, b.partitionByCentroid(0, 2, 0, 1.5))
		suite.Equal([]uint32{1, 0}, b.order)
	})

	suite.Run("already partitioned order keeps the boundary", func() {
		b := &bvhBuilder{
			prims: []bvhPrimitive{
				{centroid: [3]float32{1, 0, 0}},
				{centroid: [3]float32{2, 0, 0}},
			},
			order: []uint32{0, 1},
		}
		suite.Equal(1, b.partitionByCentroid(0, 2, 0, 1.5))
		suite.Equal([]uint32{0, 1}, b.order)
	})
}

// validateBVHNodes walks the node tree rooted at idx and returns the total
// number of triangles covered by its leaves, or a negative value when the
// structure is invalid.
func validateBVHNodes(nodes []bvhNode, idx uint32, orderLen int) int {
	node := nodes[idx]
	if node.isLeaf() {
		count := int(node.Child1 &^ bvhLeafFlag)
		if count < 1 || count > bvhLeafMaxTriangles {
			return -1
		}
		if int(node.Child0)+count > orderLen {
			return -2
		}
		return count
	}
	if node.Child0 >= uint32(len(nodes)) || node.Child1 >= uint32(len(nodes)) {
		return -3
	}
	left := validateBVHNodes(nodes, node.Child0, orderLen)
	if left < 0 {
		return left
	}
	right := validateBVHNodes(nodes, node.Child1, orderLen)
	if right < 0 {
		return right
	}
	return left + right
}

// meshBVHSpreadTriangles builds n non-degenerate triangles spaced evenly along
// the x axis so their centroids are well separated for the SAH partition.
func meshBVHSpreadTriangles(n int) ([]meshColliderVertex, []uint32) {
	vertices := make([]meshColliderVertex, 0, n*3)
	indices := make([]uint32, 0, n*3)
	for k := 0; k < n; k++ {
		base := uint32(len(vertices))
		x := float32(k * 10)
		vertices = append(vertices,
			meshColliderVertex{Position: [3]float32{x, 0, 0}},
			meshColliderVertex{Position: [3]float32{x + 1, 0, 0}},
			meshColliderVertex{Position: [3]float32{x, 1, 0}},
		)
		indices = append(indices, base, base+1, base+2)
	}
	return vertices, indices
}

// meshBVHCenteredTriangles builds n non-degenerate equilateral triangles that
// all share the same centroid, forcing the median-split fallback path.
func meshBVHCenteredTriangles(n int) ([]meshColliderVertex, []uint32) {
	vertices := make([]meshColliderVertex, 0, n*3)
	indices := make([]uint32, 0, n*3)
	for k := 0; k < n; k++ {
		base := uint32(len(vertices))
		r := float32(k + 1)
		vertices = append(vertices,
			meshColliderVertex{Position: [3]float32{r, 0, 0}},
			meshColliderVertex{Position: [3]float32{-r / 2, r * 0.8660254, 0}},
			meshColliderVertex{Position: [3]float32{-r / 2, -r * 0.8660254, 0}},
		)
		indices = append(indices, base, base+1, base+2)
	}
	return vertices, indices
}
