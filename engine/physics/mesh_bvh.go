package physics

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/Carmen-Shannon/oxy-go/common"
)

const (
	bvhLeafMaxTriangles = 4
	bvhSAHBins          = 16
	bvhLeafFlag         = uint32(0x80000000)
)

// bvhNode is a GPU-ready 32-byte binary bounding volume hierarchy node.
//
// Internal node: Child0 and Child1 are child node indices.
//
// Leaf node: Child1 has bvhLeafFlag set; the low bits are the triangle count;
// Child0 is the first triangle position in the ordered triangle list.
type bvhNode struct {
	Min    [3]float32
	Max    [3]float32
	Child0 uint32
	Child1 uint32
}

// isLeaf reports whether the node is a leaf node.
//
// Returns:
//   - bool: true when the node is a leaf.
func (n *bvhNode) isLeaf() bool {
	return n.Child1&bvhLeafFlag != 0
}

// meshBVH is a bounding volume hierarchy over an indexed triangle mesh.
//
// order holds triangle indices, each referencing a triangle in the caller's
// triangle list, arranged so every leaf node covers a contiguous run of order.
// The node array is laid out with the root at index 0.
type meshBVH struct {
	nodes     []bvhNode
	order     []uint32
	boundsMin [3]float32
	boundsMax [3]float32
}

// bvhPrimitive is the precomputed geometry of a single triangle.
type bvhPrimitive struct {
	aabbMin  [3]float32
	aabbMax  [3]float32
	centroid [3]float32
}

// bvhBuilder accumulates nodes while recursively partitioning primitives.
type bvhBuilder struct {
	prims []bvhPrimitive
	order []uint32
	nodes []bvhNode
}

// buildMeshBVH builds a binned surface-area-heuristic BVH over the given
// indexed triangle list.
//
// Parameters:
//   - vertices: decoded vertex positions used for triangle geometry.
//   - indices: triangle indices where every three consecutive values form one triangle.
//
// Returns:
//   - *meshBVH: the built hierarchy.
//   - error: non-nil when the input is malformed or contains no valid triangles.
func buildMeshBVH(vertices []meshColliderVertex, indices []uint32) (*meshBVH, error) {
	if len(indices)%3 != 0 {
		return nil, errors.New("physics: mesh BVH requires an index count divisible by 3")
	}
	if len(indices) == 0 {
		return nil, errors.New("physics: mesh BVH requires at least one triangle")
	}
	if len(vertices) == 0 {
		return nil, errors.New("physics: mesh BVH requires at least one vertex")
	}

	vertexCount := uint32(len(vertices))
	triangleCount := len(indices) / 3

	prims := make([]bvhPrimitive, triangleCount)
	order := make([]uint32, 0, triangleCount)

	for t := 0; t < triangleCount; t++ {
		i0 := indices[t*3]
		i1 := indices[t*3+1]
		i2 := indices[t*3+2]
		if i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount {
			return nil, fmt.Errorf("physics: mesh BVH triangle %d references an out-of-range vertex index", t)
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

		prims[t] = bvhPrimitive{
			aabbMin: [3]float32{
				min(min(p0[0], p1[0]), p2[0]),
				min(min(p0[1], p1[1]), p2[1]),
				min(min(p0[2], p1[2]), p2[2]),
			},
			aabbMax: [3]float32{
				max(max(p0[0], p1[0]), p2[0]),
				max(max(p0[1], p1[1]), p2[1]),
				max(max(p0[2], p1[2]), p2[2]),
			},
			centroid: common.Scale3(common.Add3(common.Add3(p0, p1), p2), 1.0/3.0),
		}
		order = append(order, uint32(t))
	}

	if len(order) == 0 {
		return nil, errors.New("physics: mesh BVH contains no valid triangles")
	}

	b := &bvhBuilder{
		prims: prims,
		order: order,
		nodes: make([]bvhNode, 0, 2*len(order)),
	}
	b.build(0, len(b.order), 0)

	root := b.nodes[0]
	return &meshBVH{
		nodes:     b.nodes,
		order:     b.order,
		boundsMin: root.Min,
		boundsMax: root.Max,
	}, nil
}

// build recursively constructs the subtree covering order[start:end] and
// returns the index of the node that roots it. The root of the whole tree is
// created first, so it always resides at index 0.
//
// Parameters:
//   - start: inclusive start of the primitive range in order.
//   - end: exclusive end of the primitive range in order.
//   - depth: current recursion depth, used to bound stack growth.
//
// Returns:
//   - uint32: index of the node rooting the constructed subtree.
func (b *bvhBuilder) build(start, end, depth int) uint32 {
	b.nodes = append(b.nodes, bvhNode{})
	index := uint32(len(b.nodes) - 1)

	count := end - start
	if count <= bvhLeafMaxTriangles || depth > 64 {
		b.makeLeaf(index, start, count)
		return index
	}

	mid := b.partition(start, end)
	if mid <= start || mid >= end {
		b.makeLeaf(index, start, count)
		return index
	}

	left := b.build(start, mid, depth+1)
	right := b.build(mid, end, depth+1)

	node := &b.nodes[index]
	node.Min = [3]float32{min(b.nodes[left].Min[0], b.nodes[right].Min[0]), min(b.nodes[left].Min[1], b.nodes[right].Min[1]), min(b.nodes[left].Min[2], b.nodes[right].Min[2])}
	node.Max = [3]float32{max(b.nodes[left].Max[0], b.nodes[right].Max[0]), max(b.nodes[left].Max[1], b.nodes[right].Max[1]), max(b.nodes[left].Max[2], b.nodes[right].Max[2])}
	node.Child0 = left
	node.Child1 = right
	return index
}

// makeLeaf fills the node at index with a leaf covering order[start:start+count).
//
// Parameters:
//   - index: index of the node to fill.
//   - start: inclusive start of the primitive range in order.
//   - count: number of primitives in the leaf.
func (b *bvhBuilder) makeLeaf(index uint32, start, count int) {
	node := &b.nodes[index]
	node.Min = [3]float32{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
	node.Max = [3]float32{-math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
	for s := start; s < start+count; s++ {
		prim := &b.prims[b.order[s]]
		node.Min = [3]float32{min(node.Min[0], prim.aabbMin[0]), min(node.Min[1], prim.aabbMin[1]), min(node.Min[2], prim.aabbMin[2])}
		node.Max = [3]float32{max(node.Max[0], prim.aabbMax[0]), max(node.Max[1], prim.aabbMax[1]), max(node.Max[2], prim.aabbMax[2])}
	}
	node.Child0 = uint32(start)
	node.Child1 = bvhLeafFlag | uint32(count)
}

// partition splits the primitive range with a binned surface-area heuristic,
// falling back to a median split when no good surface-area split exists.
//
// Parameters:
//   - start: inclusive start of the primitive range in order.
//   - end: exclusive end of the primitive range in order.
//
// Returns:
//   - int: the split position such that start < result < end.
func (b *bvhBuilder) partition(start, end int) int {
	count := end - start

	cMin := b.prims[b.order[start]].centroid
	cMax := cMin
	for s := start + 1; s < end; s++ {
		centroid := b.prims[b.order[s]].centroid
		cMin = [3]float32{min(cMin[0], centroid[0]), min(cMin[1], centroid[1]), min(cMin[2], centroid[2])}
		cMax = [3]float32{max(cMax[0], centroid[0]), max(cMax[1], centroid[1]), max(cMax[2], centroid[2])}
	}

	bestAxis := -1
	bestCost := float32(math.MaxFloat32)
	bestSplit := float32(0)

	for axis := 0; axis < 3; axis++ {
		extent := cMax[axis] - cMin[axis]
		if extent <= 1e-12 {
			continue
		}

		var binCount [bvhSAHBins]int
		var binMin, binMax [bvhSAHBins][3]float32
		for i := range binMin {
			binMin[i] = [3]float32{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
			binMax[i] = [3]float32{-math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
		}

		scale := float32(bvhSAHBins) / extent
		for s := start; s < end; s++ {
			centroid := b.prims[b.order[s]].centroid
			bin := int((centroid[axis] - cMin[axis]) * scale)
			if bin < 0 {
				bin = 0
			} else if bin >= bvhSAHBins {
				bin = bvhSAHBins - 1
			}
			binCount[bin]++
			binMin[bin] = [3]float32{min(binMin[bin][0], centroid[0]), min(binMin[bin][1], centroid[1]), min(binMin[bin][2], centroid[2])}
			binMax[bin] = [3]float32{max(binMax[bin][0], centroid[0]), max(binMax[bin][1], centroid[1]), max(binMax[bin][2], centroid[2])}
		}

		var prefixCount, suffixCount [bvhSAHBins]int
		var prefixMin, prefixMax, suffixMin, suffixMax [bvhSAHBins][3]float32

		pMin := [3]float32{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
		pMax := [3]float32{-math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
		pCount := 0
		for i := 0; i < bvhSAHBins; i++ {
			pCount += binCount[i]
			prefixCount[i] = pCount
			pMin = [3]float32{min(pMin[0], binMin[i][0]), min(pMin[1], binMin[i][1]), min(pMin[2], binMin[i][2])}
			pMax = [3]float32{max(pMax[0], binMax[i][0]), max(pMax[1], binMax[i][1]), max(pMax[2], binMax[i][2])}
			prefixMin[i] = pMin
			prefixMax[i] = pMax
		}

		sMin := [3]float32{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
		sMax := [3]float32{-math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
		sCount := 0
		for i := bvhSAHBins - 1; i >= 0; i-- {
			sCount += binCount[i]
			suffixCount[i] = sCount
			sMin = [3]float32{min(sMin[0], binMin[i][0]), min(sMin[1], binMin[i][1]), min(sMin[2], binMin[i][2])}
			sMax = [3]float32{max(sMax[0], binMax[i][0]), max(sMax[1], binMax[i][1]), max(sMax[2], binMax[i][2])}
			suffixMin[i] = sMin
			suffixMax[i] = sMax
		}

		for i := 0; i < bvhSAHBins-1; i++ {
			leftCount := prefixCount[i]
			rightCount := suffixCount[i+1]
			if leftCount == 0 || rightCount == 0 {
				continue
			}
			cost := float32(leftCount)*bvhAABBSurfaceArea(prefixMin[i], prefixMax[i]) +
				float32(rightCount)*bvhAABBSurfaceArea(suffixMin[i+1], suffixMax[i+1])
			if cost < bestCost {
				bestCost = cost
				bestAxis = axis
				bestSplit = cMin[axis] + float32(i+1)/float32(bvhSAHBins)*extent
			}
		}
	}

	if bestAxis >= 0 {
		mid := b.partitionByCentroid(start, end, bestAxis, bestSplit)
		if mid > start && mid < end {
			return mid
		}
	}

	axis := 0
	extent := cMax[0] - cMin[0]
	for a := 1; a < 3; a++ {
		e := cMax[a] - cMin[a]
		if e > extent {
			axis = a
			extent = e
		}
	}
	if extent <= 1e-12 {
		return start + count/2
	}
	sort.Slice(b.order[start:end], func(i, j int) bool {
		return b.prims[b.order[start+i]].centroid[axis] < b.prims[b.order[start+j]].centroid[axis]
	})
	return start + count/2
}

// partitionByCentroid reorders order[start:end] so that primitives whose
// centroid coordinate on axis is at most split precede those whose coordinate
// is greater than split, returning the boundary between the two groups.
//
// Parameters:
//   - start: inclusive start of the primitive range in order.
//   - end: exclusive end of the primitive range in order.
//   - axis: centroid coordinate used for the comparison.
//   - split: split value on the given axis.
//
// Returns:
//   - int: the boundary index between the two partitions.
func (b *bvhBuilder) partitionByCentroid(start, end, axis int, split float32) int {
	i, j := start, end-1
	for i <= j {
		for i <= j && b.prims[b.order[i]].centroid[axis] <= split {
			i++
		}
		for i <= j && b.prims[b.order[j]].centroid[axis] > split {
			j--
		}
		if i > j {
			break
		}
		b.order[i], b.order[j] = b.order[j], b.order[i]
		i++
		j--
	}
	return i
}

// bvhAABBSurfaceArea returns the surface area of the given axis-aligned box.
//
// Parameters:
//   - min: minimum corner of the box.
//   - max: maximum corner of the box.
//
// Returns:
//   - float32: the box surface area.
func bvhAABBSurfaceArea(min, max [3]float32) float32 {
	d := common.Sub3(max, min)
	return 2 * (d[0]*d[1] + d[1]*d[2] + d[2]*d[0])
}
