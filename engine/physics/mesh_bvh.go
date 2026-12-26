package physics

import (
	"errors"
	"fmt"
	"math"
	"sort"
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

		e1 := bvhVec3Sub(p1, p0)
		e2 := bvhVec3Sub(p2, p0)
		cross := bvhVec3Cross(e1, e2)
		if bvhVec3Dot(cross, cross) <= 1e-12 {
			continue
		}

		prims[t] = bvhPrimitive{
			aabbMin:  bvhVec3Min(bvhVec3Min(p0, p1), p2),
			aabbMax:  bvhVec3Max(bvhVec3Max(p0, p1), p2),
			centroid: bvhVec3Scale(bvhVec3Add(bvhVec3Add(p0, p1), p2), 1.0/3.0),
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
	node.Min = bvhVec3Min(b.nodes[left].Min, b.nodes[right].Min)
	node.Max = bvhVec3Max(b.nodes[left].Max, b.nodes[right].Max)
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
		node.Min = bvhVec3Min(node.Min, prim.aabbMin)
		node.Max = bvhVec3Max(node.Max, prim.aabbMax)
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
		cMin = bvhVec3Min(cMin, centroid)
		cMax = bvhVec3Max(cMax, centroid)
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
			binMin[bin] = bvhVec3Min(binMin[bin], centroid)
			binMax[bin] = bvhVec3Max(binMax[bin], centroid)
		}

		var prefixCount, suffixCount [bvhSAHBins]int
		var prefixMin, prefixMax, suffixMin, suffixMax [bvhSAHBins][3]float32

		pMin := [3]float32{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
		pMax := [3]float32{-math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
		pCount := 0
		for i := 0; i < bvhSAHBins; i++ {
			pCount += binCount[i]
			prefixCount[i] = pCount
			pMin = bvhVec3Min(pMin, binMin[i])
			pMax = bvhVec3Max(pMax, binMax[i])
			prefixMin[i] = pMin
			prefixMax[i] = pMax
		}

		sMin := [3]float32{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32}
		sMax := [3]float32{-math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
		sCount := 0
		for i := bvhSAHBins - 1; i >= 0; i-- {
			sCount += binCount[i]
			suffixCount[i] = sCount
			sMin = bvhVec3Min(sMin, binMin[i])
			sMax = bvhVec3Max(sMax, binMax[i])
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
	d := bvhVec3Sub(max, min)
	return 2 * (d[0]*d[1] + d[1]*d[2] + d[2]*d[0])
}

// bvhVec3Add returns the component-wise sum of two vectors.
//
// Parameters:
//   - a: first vector.
//   - b: second vector.
//
// Returns:
//   - [3]float32: the component-wise sum.
func bvhVec3Add(a, b [3]float32) [3]float32 {
	return [3]float32{a[0] + b[0], a[1] + b[1], a[2] + b[2]}
}

// bvhVec3Sub returns the component-wise difference of two vectors.
//
// Parameters:
//   - a: first vector.
//   - b: second vector.
//
// Returns:
//   - [3]float32: the component-wise difference.
func bvhVec3Sub(a, b [3]float32) [3]float32 {
	return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

// bvhVec3Scale returns a vector scaled by a scalar.
//
// Parameters:
//   - a: vector to scale.
//   - s: scalar factor.
//
// Returns:
//   - [3]float32: the scaled vector.
func bvhVec3Scale(a [3]float32, s float32) [3]float32 {
	return [3]float32{a[0] * s, a[1] * s, a[2] * s}
}

// bvhVec3Min returns the component-wise minimum of two vectors.
//
// Parameters:
//   - a: first vector.
//   - b: second vector.
//
// Returns:
//   - [3]float32: the component-wise minimum.
func bvhVec3Min(a, b [3]float32) [3]float32 {
	return [3]float32{
		float32(math.Min(float64(a[0]), float64(b[0]))),
		float32(math.Min(float64(a[1]), float64(b[1]))),
		float32(math.Min(float64(a[2]), float64(b[2]))),
	}
}

// bvhVec3Max returns the component-wise maximum of two vectors.
//
// Parameters:
//   - a: first vector.
//   - b: second vector.
//
// Returns:
//   - [3]float32: the component-wise maximum.
func bvhVec3Max(a, b [3]float32) [3]float32 {
	return [3]float32{
		float32(math.Max(float64(a[0]), float64(b[0]))),
		float32(math.Max(float64(a[1]), float64(b[1]))),
		float32(math.Max(float64(a[2]), float64(b[2]))),
	}
}

// bvhVec3Dot returns the dot product of two vectors.
//
// Parameters:
//   - a: first vector.
//   - b: second vector.
//
// Returns:
//   - float32: the dot product.
func bvhVec3Dot(a, b [3]float32) float32 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

// bvhVec3Cross returns the cross product of two vectors.
//
// Parameters:
//   - a: first vector.
//   - b: second vector.
//
// Returns:
//   - [3]float32: the cross product.
func bvhVec3Cross(a, b [3]float32) [3]float32 {
	return [3]float32{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}
