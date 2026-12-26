package fluid

import (
	"encoding/binary"
	"errors"
	"math"
	"sort"

	"github.com/Carmen-Shannon/oxy-go/engine/model"
)

const (
	fluidStaticVertexStride  = 64
	fluidSkinnedVertexStride = 96
)

// Heightmap is a CPU-side height field used as an optional fluid boundary.
// Heights are stored row-major as Heights[z*Width + x] over the grid vertices
// anchored at (OriginX, OriginZ) with the given CellSize.
type Heightmap struct {
	OriginX  float32
	OriginZ  float32
	CellSize float32
	Width    int
	Height   int
	Heights  []float32
}

// valid reports whether the heightmap configuration is complete enough to
// produce boundary samples.
//
// Returns:
//   - bool: true when the heightmap has a positive cell size, at least 2x2
//     grid vertices, and exactly Width*Height samples.
func (h Heightmap) valid() bool {
	if h.CellSize <= 0 || h.Width < 2 || h.Height < 2 {
		return false
	}
	return len(h.Heights) == h.Width*h.Height
}

// Sample bilinearly interpolates the heightmap at the given world-space x/z
// coordinate.
//
// Parameters:
//   - x: the world-space x coordinate.
//   - z: the world-space z coordinate.
//
// Returns:
//   - float32: the interpolated height.
//   - bool: true when the point lies within the heightmap bounds.
func (h Heightmap) Sample(x, z float32) (float32, bool) {
	if !h.valid() {
		return 0, false
	}
	if x < h.OriginX || z < h.OriginZ {
		return 0, false
	}
	maxX := h.OriginX + float32(h.Width-1)*h.CellSize
	maxZ := h.OriginZ + float32(h.Height-1)*h.CellSize
	if x > maxX || z > maxZ {
		return 0, false
	}

	fx := (x - h.OriginX) / h.CellSize
	fz := (z - h.OriginZ) / h.CellSize
	return h.sampleGrid(fx, fz), true
}

// Normal computes the terrain normal at the given world-space x/z coordinate
// via central finite differences of clamped bilinear samples.
//
// Parameters:
//   - x: the world-space x coordinate.
//   - z: the world-space z coordinate.
//
// Returns:
//   - [3]float32: the normalized surface normal.
//   - bool: true when the point lies within the heightmap bounds.
func (h Heightmap) Normal(x, z float32) ([3]float32, bool) {
	if !h.valid() {
		return [3]float32{}, false
	}
	if x < h.OriginX || z < h.OriginZ {
		return [3]float32{}, false
	}
	maxX := h.OriginX + float32(h.Width-1)*h.CellSize
	maxZ := h.OriginZ + float32(h.Height-1)*h.CellSize
	if x > maxX || z > maxZ {
		return [3]float32{}, false
	}

	fx := (x - h.OriginX) / h.CellSize
	fz := (z - h.OriginZ) / h.CellSize
	dhdx := (h.sampleGrid(fx+1, fz) - h.sampleGrid(fx-1, fz)) / (2 * h.CellSize)
	dhdz := (h.sampleGrid(fx, fz+1) - h.sampleGrid(fx, fz-1)) / (2 * h.CellSize)

	n := [3]float32{-dhdx, 1, -dhdz}
	l := float32(math.Sqrt(float64(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])))
	if l <= 1e-8 {
		return [3]float32{0, 1, 0}, true
	}
	return [3]float32{n[0] / l, n[1] / l, n[2] / l}, true
}

// sampleGrid bilinearly interpolates the heightmap at fractional grid
// coordinates, clamping the coordinates to the valid vertex range so that
// out-of-grid samples return the nearest boundary height.
//
// Parameters:
//   - fx: the fractional x grid coordinate.
//   - fz: the fractional z grid coordinate.
//
// Returns:
//   - float32: the interpolated height.
func (h Heightmap) sampleGrid(fx, fz float32) float32 {
	if fx < 0 {
		fx = 0
	}
	if fx > float32(h.Width-1) {
		fx = float32(h.Width - 1)
	}
	if fz < 0 {
		fz = 0
	}
	if fz > float32(h.Height-1) {
		fz = float32(h.Height - 1)
	}

	floorX := float32(math.Floor(float64(fx)))
	floorZ := float32(math.Floor(float64(fz)))

	x0 := int(floorX)
	z0 := int(floorZ)
	if x0 < 0 {
		x0 = 0
	}
	if x0 > h.Width-1 {
		x0 = h.Width - 1
	}
	if z0 < 0 {
		z0 = 0
	}
	if z0 > h.Height-1 {
		z0 = h.Height - 1
	}

	x1 := x0 + 1
	if x1 > h.Width-1 {
		x1 = h.Width - 1
	}
	z1 := z0 + 1
	if z1 > h.Height-1 {
		z1 = h.Height - 1
	}

	tx := fx - floorX
	tz := fz - floorZ

	h00 := h.Heights[z0*h.Width+x0]
	h10 := h.Heights[z0*h.Width+x1]
	h01 := h.Heights[z1*h.Width+x0]
	h11 := h.Heights[z1*h.Width+x1]

	h0 := h00 + (h10-h00)*tx
	h1 := h01 + (h11-h01)*tx
	return h0 + (h1-h0)*tz
}

// bounds returns the world-space AABB enclosing the heightmap's grid vertices.
//
// Returns:
//   - [3]float32: the minimum corner.
//   - [3]float32: the maximum corner.
func (h Heightmap) bounds() (min, max [3]float32) {
	minH := h.Heights[0]
	maxH := h.Heights[0]
	for _, v := range h.Heights {
		if v < minH {
			minH = v
		}
		if v > maxH {
			maxH = v
		}
	}

	min = [3]float32{h.OriginX, minH, h.OriginZ}
	max = [3]float32{
		h.OriginX + float32(h.Width-1)*h.CellSize,
		maxH,
		h.OriginZ + float32(h.Height-1)*h.CellSize,
	}
	return min, max
}

// staticCollider pairs a model with the column-major world transform applied
// when its triangles are baked into the static SDF.
type staticCollider struct {
	mdl         model.Model
	modelMatrix [16]float32
}

// fluidTriangle is a world-space triangle used during static SDF baking.
type fluidTriangle struct {
	a, b, c [3]float32
}

// fluidBounds is an axis-aligned bounding box.
type fluidBounds struct {
	min, max [3]float32
}

// fluidIdentityMatrix returns a column-major 4x4 identity matrix.
//
// Returns:
//   - [16]float32: the identity matrix.
func fluidIdentityMatrix() [16]float32 {
	return [16]float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}
}

// fluidTransformPoint transforms a point by a column-major 4x4 matrix.
//
// Parameters:
//   - m: the column-major transform matrix.
//   - p: the point to transform.
//
// Returns:
//   - [3]float32: the transformed point.
func fluidTransformPoint(m *[16]float32, p [3]float32) [3]float32 {
	return [3]float32{
		m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12],
		m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13],
		m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14],
	}
}

// fluidSub returns the component-wise difference of two vec3 values.
//
// Parameters:
//   - a: the minuend.
//   - b: the subtrahend.
//
// Returns:
//   - [3]float32: a - b.
func fluidSub(a, b [3]float32) [3]float32 {
	return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

// fluidCross returns the cross product of two vec3 values.
//
// Parameters:
//   - a: the first vector.
//   - b: the second vector.
//
// Returns:
//   - [3]float32: a × b.
func fluidCross(a, b [3]float32) [3]float32 {
	return [3]float32{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

// fluidDot returns the dot product of two vec3 values.
//
// Parameters:
//   - a: the first vector.
//   - b: the second vector.
//
// Returns:
//   - float32: a · b.
func fluidDot(a, b [3]float32) float32 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

// fluidTriangleSolidAngle returns the signed solid angle subtended by triangle
// t at point p, computed with the generalized winding solid-angle formula
// (van Oosterom & Strackee). The result lies in the range (-2π, 2π).
//
// Parameters:
//   - p: the observation point.
//   - t: the triangle.
//
// Returns:
//   - float32: the signed solid angle in radians.
func fluidTriangleSolidAngle(p [3]float32, t fluidTriangle) float32 {
	a := fluidSub(t.a, p)
	b := fluidSub(t.b, p)
	c := fluidSub(t.c, p)
	la := float32(math.Sqrt(float64(fluidDot(a, a))))
	lb := float32(math.Sqrt(float64(fluidDot(b, b))))
	lc := float32(math.Sqrt(float64(fluidDot(c, c))))
	num := fluidDot(a, fluidCross(b, c))
	den := la*lb*lc + fluidDot(a, b)*lc + fluidDot(b, c)*la + fluidDot(c, a)*lb
	return 2 * float32(math.Atan2(float64(num), float64(den)))
}

// fluidWindingNumber returns the generalized winding number of point p with
// respect to the given triangle soup, computed as the sum of per-triangle
// solid angles divided by 4π. The result is approximately 1 inside a
// consistently wound watertight mesh, 0 outside, and fractional near open or
// ambiguous surfaces.
//
// Parameters:
//   - p: the point to test.
//   - triangles: the triangle soup.
//
// Returns:
//   - float32: the winding number.
func fluidWindingNumber(p [3]float32, triangles []fluidTriangle) float32 {
	var omega float32
	for _, t := range triangles {
		omega += fluidTriangleSolidAngle(p, t)
	}
	return omega / float32(4*math.Pi)
}

// fluidTriangleBounds returns the AABB of a triangle.
//
// Parameters:
//   - t: the triangle.
//
// Returns:
//   - [3]float32: the minimum bounds corner.
//   - [3]float32: the maximum bounds corner.
func fluidTriangleBounds(t fluidTriangle) (min, max [3]float32) {
	min = t.a
	max = t.a
	for _, p := range [3][3]float32{t.b, t.c} {
		for k := 0; k < 3; k++ {
			if p[k] < min[k] {
				min[k] = p[k]
			}
			if p[k] > max[k] {
				max[k] = p[k]
			}
		}
	}
	return min, max
}

// decodeStaticCollider extracts world-space triangles and their AABB from a
// model's raw vertex and index data. Out-of-range and degenerate triangles are
// skipped, and an error is returned when the model yields no valid triangles.
//
// Parameters:
//   - c: the static collider to decode.
//
// Returns:
//   - []fluidTriangle: the world-space triangles.
//   - [3]float32: the minimum bounds corner.
//   - [3]float32: the maximum bounds corner.
//   - error: non-nil when the model data is malformed or empty.
func decodeStaticCollider(c staticCollider) ([]fluidTriangle, [3]float32, [3]float32, error) {
	var zero [3]float32
	if c.mdl == nil {
		return nil, zero, zero, errors.New("fluid: cannot bake a nil static collider model")
	}

	vertexData := c.mdl.VertexData()
	indexData := c.mdl.IndexData()
	indexCount := c.mdl.IndexCount()
	if len(vertexData) == 0 {
		return nil, zero, zero, errors.New("fluid: static collider model has no vertex data")
	}
	if len(indexData) == 0 {
		return nil, zero, zero, errors.New("fluid: static collider model has no index data")
	}

	stride := fluidStaticVertexStride
	if c.mdl.Skinned() {
		stride = fluidSkinnedVertexStride
	}
	vertexCount := len(vertexData) / stride
	if vertexCount == 0 {
		return nil, zero, zero, errors.New("fluid: static collider model has no vertices")
	}

	positions := make([][3]float32, vertexCount)
	for i := 0; i < vertexCount; i++ {
		base := i * stride
		positions[i] = fluidTransformPoint(&c.modelMatrix, [3]float32{
			math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base : base+4])),
			math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+4 : base+8])),
			math.Float32frombits(binary.LittleEndian.Uint32(vertexData[base+8 : base+12])),
		})
	}

	vertexCountU32 := uint32(vertexCount)
	triangles := make([]fluidTriangle, 0, indexCount/3)
	min, max := zero, zero
	first := true
	for t := 0; t < indexCount/3; t++ {
		base := t * 12
		if base+12 > len(indexData) {
			break
		}
		i0 := binary.LittleEndian.Uint32(indexData[base : base+4])
		i1 := binary.LittleEndian.Uint32(indexData[base+4 : base+8])
		i2 := binary.LittleEndian.Uint32(indexData[base+8 : base+12])
		if i0 >= vertexCountU32 || i1 >= vertexCountU32 || i2 >= vertexCountU32 {
			continue
		}

		p0 := positions[i0]
		p1 := positions[i1]
		p2 := positions[i2]
		e1 := fluidSub(p1, p0)
		e2 := fluidSub(p2, p0)
		cross := fluidCross(e1, e2)
		if fluidDot(cross, cross) <= 1e-12 {
			continue
		}

		triangles = append(triangles, fluidTriangle{a: p0, b: p1, c: p2})
		for _, p := range [3][3]float32{p0, p1, p2} {
			if first {
				min, max = p, p
				first = false
				continue
			}
			for k := 0; k < 3; k++ {
				if p[k] < min[k] {
					min[k] = p[k]
				}
				if p[k] > max[k] {
					max[k] = p[k]
				}
			}
		}
	}

	if len(triangles) == 0 {
		return nil, zero, zero, errors.New("fluid: static collider model contains no valid triangles")
	}
	return triangles, min, max, nil
}

// bakeStaticSDF samples the world-space triangles of the given static colliders
// into a signed distance field on a regular grid.
//
// The grid is derived from the collider union AABB expanded by one cell margin
// on every side, with per-axis dimensions of ceil(extent/cellSize) clamped to a
// minimum of one. Each cell center queries the closest point on the triangle
// soup through a small bounding volume hierarchy for the distance magnitude.
// The sign comes from the generalized winding number (per-triangle solid
// angles summed over 4π), which avoids misclassifying solid cells at internal
// touching faces such as box floor–wall and wall–wall seams as empty; the
// closest triangle's unit face normal is retained as a fallback for ambiguous
// open or fractional winding values.
//
// Parameters:
//   - colliders: the static colliders to bake.
//   - cellSize: the SDF grid cell size in world units.
//   - maxSamples: the maximum total sample count; zero falls back to 4<<20.
//
// Returns:
//   - []float32: row-major SDF samples indexed x + y*nx + z*nx*ny.
//   - GPUFluidSDFParams: the grid parameters describing the samples.
//   - [3]float32: the unexpanded collider union minimum bounds corner.
//   - [3]float32: the unexpanded collider union maximum bounds corner.
//   - error: non-nil when baking fails.
func bakeStaticSDF(colliders []staticCollider, cellSize float32, maxSamples int) ([]float32, GPUFluidSDFParams, [3]float32, [3]float32, error) {
	var zero [3]float32
	params := GPUFluidSDFParams{}
	if len(colliders) == 0 {
		return nil, params, zero, zero, errors.New("fluid: no static colliders to bake")
	}
	if cellSize <= 0 {
		return nil, params, zero, zero, errors.New("fluid: static SDF cell size must be positive")
	}
	if maxSamples <= 0 {
		maxSamples = 4 << 20
	}

	var triangles []fluidTriangle
	aabbMin, aabbMax := zero, zero
	haveBounds := false
	for _, c := range colliders {
		tris, cmin, cmax, err := decodeStaticCollider(c)
		if err != nil {
			return nil, params, zero, zero, err
		}
		triangles = append(triangles, tris...)
		if !haveBounds {
			aabbMin, aabbMax = cmin, cmax
			haveBounds = true
			continue
		}
		for k := 0; k < 3; k++ {
			if cmin[k] < aabbMin[k] {
				aabbMin[k] = cmin[k]
			}
			if cmax[k] > aabbMax[k] {
				aabbMax[k] = cmax[k]
			}
		}
	}

	gridMin := [3]float32{
		aabbMin[0] - cellSize,
		aabbMin[1] - cellSize,
		aabbMin[2] - cellSize,
	}
	gridMax := [3]float32{
		aabbMax[0] + cellSize,
		aabbMax[1] + cellSize,
		aabbMax[2] + cellSize,
	}

	var dims [3]int
	for k := 0; k < 3; k++ {
		d := int(math.Ceil(float64((gridMax[k] - gridMin[k]) / cellSize)))
		if d < 1 {
			d = 1
		}
		dims[k] = d
	}

	nx, ny, nz := dims[0], dims[1], dims[2]
	total64 := uint64(nx) * uint64(ny) * uint64(nz)
	if total64 > uint64(maxSamples) {
		return nil, params, zero, zero, errors.New("fluid: static SDF sample count exceeds maxStaticSDFSamples")
	}
	total := int(total64)

	bvh := buildFluidBVH(triangles)

	samples := make([]float32, total)
	for z := 0; z < nz; z++ {
		for y := 0; y < ny; y++ {
			for x := 0; x < nx; x++ {
				p := [3]float32{
					gridMin[0] + (float32(x)+0.5)*cellSize,
					gridMin[1] + (float32(y)+0.5)*cellSize,
					gridMin[2] + (float32(z)+0.5)*cellSize,
				}
				dist2, q, n := bvh.closestTriangleDistance(p)
				d := float32(math.Sqrt(float64(dist2)))
				// Points outside the collider AABB cannot be inside the mesh,
				// so force the unsigned distance positive there. The winding
				// number sign below avoids misclassifying solid cells at box
				// seams, where the nearest triangle is an internal touching
				// face whose normal points into the adjacent solid.
				outside := p[0] < aabbMin[0] || p[0] > aabbMax[0] ||
					p[1] < aabbMin[1] || p[1] > aabbMax[1] ||
					p[2] < aabbMin[2] || p[2] > aabbMax[2]
				if !outside {
					w := fluidWindingNumber(p, triangles)
					aw := w
					if aw < 0 {
						aw = -aw
					}
					var inside bool
					switch {
					case aw > 0.5:
						inside = true
					case aw < 0.25:
						inside = false
					default:
						inside = fluidDot(fluidSub(p, q), n) < 0
					}
					if inside {
						d = -d
					}
				}
				samples[x+nx*(y+ny*z)] = d
			}
		}
	}

	params = GPUFluidSDFParams{
		GridOrigin: [4]float32{gridMin[0], gridMin[1], gridMin[2], cellSize},
		GridDims:   [4]uint32{uint32(nx), uint32(ny), uint32(nz), uint32(total)},
	}

	return samples, params, aabbMin, aabbMax, nil
}

const (
	fluidBVHLeafSize = 4
	fluidBVHMaxDepth = 64
)

// fluidBVHNode is a node in the fluid triangle bounding volume hierarchy.
// Leaves store a contiguous run of triangle indices into the BVH order slice;
// internal nodes store left and right child node indices (leaf sentinel is -1).
type fluidBVHNode struct {
	min, max [3]float32
	triStart int
	triCount int
	left     int
	right    int
}

// fluidBVH is a bounding volume hierarchy over a static triangle soup used to
// accelerate closest-point signed distance queries during SDF baking.
type fluidBVH struct {
	tris      []fluidTriangle
	normals   [][3]float32
	centroids [][3]float32
	triBounds []fluidBounds
	order     []int
	nodes     []fluidBVHNode
}

// buildFluidBVH constructs a balanced median-split BVH over the given
// triangles, precomputing each triangle's AABB, centroid, and unit face normal.
// Leaves are capped at fluidBVHLeafSize triangles and recursion at
// fluidBVHMaxDepth.
//
// Parameters:
//   - tris: the world-space triangles to index.
//
// Returns:
//   - *fluidBVH: the constructed hierarchy.
func buildFluidBVH(tris []fluidTriangle) *fluidBVH {
	b := &fluidBVH{
		tris:      tris,
		normals:   make([][3]float32, len(tris)),
		centroids: make([][3]float32, len(tris)),
		triBounds: make([]fluidBounds, len(tris)),
		order:     make([]int, len(tris)),
	}
	for i, t := range tris {
		min, max := fluidTriangleBounds(t)
		b.triBounds[i] = fluidBounds{min: min, max: max}
		b.centroids[i] = [3]float32{
			(min[0] + max[0]) * 0.5,
			(min[1] + max[1]) * 0.5,
			(min[2] + max[2]) * 0.5,
		}
		n := fluidCross(fluidSub(t.b, t.a), fluidSub(t.c, t.a))
		l := float32(math.Sqrt(float64(fluidDot(n, n))))
		if l > 1e-8 {
			b.normals[i] = [3]float32{n[0] / l, n[1] / l, n[2] / l}
		}
		b.order[i] = i
	}
	b.nodes = make([]fluidBVHNode, 0, len(tris)*2)
	b.buildNode(0, len(tris), 0)
	return b
}

// buildNode recursively constructs one BVH node covering the triangle range
// [start, end) in the order slice. The range is split at its median on the
// largest centroid-extent axis, falling back to a leaf when the range is small
// or the recursion depth cap is reached. It appends the node and returns its
// index.
func (b *fluidBVH) buildNode(start, end, depth int) int {
	idx := len(b.nodes)
	b.nodes = append(b.nodes, fluidBVHNode{left: -1, right: -1})

	min := b.triBounds[b.order[start]].min
	max := b.triBounds[b.order[start]].max
	cmin := b.centroids[b.order[start]]
	cmax := cmin
	for i := start + 1; i < end; i++ {
		tb := b.triBounds[b.order[i]]
		c := b.centroids[b.order[i]]
		for k := 0; k < 3; k++ {
			if tb.min[k] < min[k] {
				min[k] = tb.min[k]
			}
			if tb.max[k] > max[k] {
				max[k] = tb.max[k]
			}
			if c[k] < cmin[k] {
				cmin[k] = c[k]
			}
			if c[k] > cmax[k] {
				cmax[k] = c[k]
			}
		}
	}
	b.nodes[idx].min = min
	b.nodes[idx].max = max

	if end-start <= fluidBVHLeafSize || depth >= fluidBVHMaxDepth {
		b.nodes[idx].triStart = start
		b.nodes[idx].triCount = end - start
		return idx
	}

	axis := 0
	extent := cmax[0] - cmin[0]
	if cmax[1]-cmin[1] > extent {
		axis = 1
		extent = cmax[1] - cmin[1]
	}
	if cmax[2]-cmin[2] > extent {
		axis = 2
	}

	sort.Slice(b.order[start:end], func(i, j int) bool {
		return b.centroids[b.order[start+i]][axis] < b.centroids[b.order[start+j]][axis]
	})

	mid := (start + end) / 2
	b.nodes[idx].left = b.buildNode(start, mid, depth+1)
	b.nodes[idx].right = b.buildNode(mid, end, depth+1)
	return idx
}

// closestTriangleDistance finds the closest point on any triangle to p by
// traversing the BVH with AABB distance-squared pruning.
//
// Parameters:
//   - p: the query point.
//
// Returns:
//   - float32: the minimum squared distance to the triangle soup.
//   - [3]float32: the closest point on the nearest triangle.
//   - [3]float32: the unit face normal of the nearest triangle.
func (b *fluidBVH) closestTriangleDistance(p [3]float32) (float32, [3]float32, [3]float32) {
	best := float32(math.MaxFloat32)
	var bestQ, bestN [3]float32

	stack := make([]int, 0, fluidBVHMaxDepth*2)
	stack = append(stack, 0)
	for len(stack) > 0 {
		ni := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		node := b.nodes[ni]

		var d2 float32
		for k := 0; k < 3; k++ {
			var dk float32
			if p[k] < node.min[k] {
				dk = node.min[k] - p[k]
			} else if p[k] > node.max[k] {
				dk = p[k] - node.max[k]
			}
			d2 += dk * dk
		}
		if d2 > best {
			continue
		}

		if node.left >= 0 {
			stack = append(stack, node.left, node.right)
			continue
		}

		for i := node.triStart; i < node.triStart+node.triCount; i++ {
			ti := b.order[i]
			cq := closestPointOnTriangle(p, b.tris[ti])
			delta := fluidSub(cq, p)
			dd := fluidDot(delta, delta)
			if dd < best {
				best = dd
				bestQ = cq
				bestN = b.normals[ti]
			}
		}
	}
	return best, bestQ, bestN
}

// closestPointOnTriangle returns the point on triangle t closest to p using the
// Ericson barycentric region algorithm ("Real-Time Collision Detection").
//
// Parameters:
//   - p: the query point.
//   - t: the triangle.
//
// Returns:
//   - [3]float32: the closest point on the triangle.
func closestPointOnTriangle(p [3]float32, t fluidTriangle) [3]float32 {
	a, b, c := t.a, t.b, t.c
	ab := fluidSub(b, a)
	ac := fluidSub(c, a)
	ap := fluidSub(p, a)

	d1 := fluidDot(ab, ap)
	d2 := fluidDot(ac, ap)
	if d1 <= 0 && d2 <= 0 {
		return a
	}

	bp := fluidSub(p, b)
	d3 := fluidDot(ab, bp)
	d4 := fluidDot(ac, bp)
	if d3 >= 0 && d4 <= d3 {
		return b
	}

	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		v := d1 / (d1 - d3)
		return [3]float32{
			a[0] + v*ab[0],
			a[1] + v*ab[1],
			a[2] + v*ab[2],
		}
	}

	cp := fluidSub(p, c)
	d5 := fluidDot(ab, cp)
	d6 := fluidDot(ac, cp)
	if d6 >= 0 && d5 <= d6 {
		return c
	}

	vb := d5*d2 - d1*d6
	if vb <= 0 && d2 >= 0 && d6 <= 0 {
		w := d2 / (d2 - d6)
		return [3]float32{
			a[0] + w*ac[0],
			a[1] + w*ac[1],
			a[2] + w*ac[2],
		}
	}

	va := d3*d6 - d5*d4
	if va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0 {
		w := (d4 - d3) / ((d4 - d3) + (d5 - d6))
		return [3]float32{
			b[0] + w*(c[0]-b[0]),
			b[1] + w*(c[1]-b[1]),
			b[2] + w*(c[2]-b[2]),
		}
	}

	denom := 1 / (va + vb + vc)
	v := vb * denom
	w := vc * denom
	return [3]float32{
		a[0] + ab[0]*v + ac[0]*w,
		a[1] + ab[1]*v + ac[1]*w,
		a[2] + ab[2]*v + ac[2]*w,
	}
}
