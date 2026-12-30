package collision

import (
	"math"
	"sync"

	"github.com/Carmen-Shannon/oxy-go/common"
)

const (
	// overlapEpsilon is the tolerance used to detect degenerate contact
	// directions (zero-length separation vectors and zero-length SAT axes).
	overlapEpsilon = 1e-6

	// overlapEpsilonSq is the squared tolerance used before normalizing an axis.
	overlapEpsilonSq = overlapEpsilon * overlapEpsilon
)

// collisionImpl is the implementation of the Collision interface.
type collisionImpl struct {
	mu             sync.RWMutex
	boundingShapes []*boundingShapeState
	nextID         uint64
	pending        []OverlapEvent

	// scratch is a reusable buffer holding a snapshot copy of the registered
	// shapes while Prepare resolves world transforms and computes overlaps.
	scratch []boundingShapeState
}

// boundingShapeState is a registered bounding shape plus the per-frame world-space
// cache rebuilt by Prepare. The embedded BoundingShape keeps the authored
// snapshot fields; the remaining fields hold the resolved world-space data.
type boundingShapeState struct {
	BoundingShape

	centre    [3]float32    // world-space centre of the resolved shape
	basis     [3][3]float32 // world-space images of the local X, Y and Z axes
	extents   [3]float32    // world-scaled half extents (box shapes only)
	radius    float32       // world-scaled radius (sphere shapes only)
	worldAABB [6]float32    // minX, minY, minZ, maxX, maxY, maxZ
}

// worldAABB computes the world-space axis-aligned bounding box of a resolved shape.
//
// Parameters:
//   - v: the resolved shape
//
// Returns:
//   - [6]float32: minX, minY, minZ, maxX, maxY, maxZ
func worldAABB(v *boundingShapeState) [6]float32 {
	if v.Shape == ShapeTypeSphere {
		r := v.radius
		return [6]float32{
			v.centre[0] - r, v.centre[1] - r, v.centre[2] - r,
			v.centre[0] + r, v.centre[1] + r, v.centre[2] + r,
		}
	}
	var e [3]float32
	for axis := 0; axis < 3; axis++ {
		e[axis] = float32(math.Abs(float64(v.basis[0][axis])))*v.extents[0] +
			float32(math.Abs(float64(v.basis[1][axis])))*v.extents[1] +
			float32(math.Abs(float64(v.basis[2][axis])))*v.extents[2]
	}
	return [6]float32{
		v.centre[0] - e[0], v.centre[1] - e[1], v.centre[2] - e[2],
		v.centre[0] + e[0], v.centre[1] + e[1], v.centre[2] + e[2],
	}
}

// aabbOverlaps reports whether two world-space AABBs intersect.
//
// Parameters:
//   - a: the first AABB as minX, minY, minZ, maxX, maxY, maxZ
//   - b: the second AABB as minX, minY, minZ, maxX, maxY, maxZ
//
// Returns:
//   - bool: true when the AABBs overlap
func aabbOverlaps(a, b [6]float32) bool {
	return a[0] <= b[3] && a[3] >= b[0] &&
		a[1] <= b[4] && a[4] >= b[1] &&
		a[2] <= b[5] && a[5] >= b[2]
}

// validBoundingShape reports whether a shape has a usable shape type and positive size.
//
// Parameters:
//   - v: the shape to validate
//
// Returns:
//   - bool: true when the shape can participate in overlap detection
func validBoundingShape(v *boundingShapeState) bool {
	switch v.Shape {
	case ShapeTypeSphere:
		return v.Radius > 0
	case ShapeTypeBox:
		return v.HalfExtents[0] > 0 && v.HalfExtents[1] > 0 && v.HalfExtents[2] > 0
	default:
		return false
	}
}

// overlapPair tests a resolved shape pair for overlap, dispatching on shape
// type. The returned event's normal points from a toward b.
//
// Parameters:
//   - a: the first resolved shape
//   - b: the second resolved shape
//
// Returns:
//   - OverlapEvent: the overlap event when the pair overlaps
//   - bool: true when the pair overlaps
func overlapPair(a, b *boundingShapeState) (OverlapEvent, bool) {
	switch {
	case a.Shape == ShapeTypeSphere && b.Shape == ShapeTypeSphere:
		return sphereSphereOverlap(a, b)
	case a.Shape == ShapeTypeSphere && b.Shape == ShapeTypeBox:
		return sphereBoxOverlap(a, b)
	case a.Shape == ShapeTypeBox && b.Shape == ShapeTypeSphere:
		ev, ok := sphereBoxOverlap(b, a)
		if ok {
			ev.BoundingShapeA, ev.BoundingShapeB = ev.BoundingShapeB, ev.BoundingShapeA
			ev.Normal = common.Negate3(ev.Normal)
		}
		return ev, ok
	case a.Shape == ShapeTypeBox && b.Shape == ShapeTypeBox:
		return boxBoxOverlap(a, b)
	default:
		return OverlapEvent{}, false
	}
}

// sphereSphereOverlap tests two sphere shapes. The returned normal points from
// a toward b.
//
// Parameters:
//   - a: the first sphere shape
//   - b: the second sphere shape
//
// Returns:
//   - OverlapEvent: the overlap event when the spheres overlap
//   - bool: true when the spheres overlap
func sphereSphereOverlap(a, b *boundingShapeState) (OverlapEvent, bool) {
	delta := common.Sub3(b.centre, a.centre)
	distSq := common.Dot3(delta, delta)
	rSum := a.radius + b.radius
	if distSq >= rSum*rSum {
		return OverlapEvent{}, false
	}
	dist := float32(math.Sqrt(float64(distSq)))
	ev := OverlapEvent{BoundingShapeA: a.ID, BoundingShapeB: b.ID, Depth: rSum - dist}
	if dist < overlapEpsilon {
		ev.Normal = [3]float32{1, 0, 0}
		ev.Point = a.centre
	} else {
		ev.Normal = common.Normalize3(delta)
		ev.Point = common.Add3(a.centre, common.Scale3(ev.Normal, a.radius-ev.Depth*0.5))
	}
	return ev, true
}

// sphereBoxOverlap tests a sphere shape a against a box shape b by transforming
// the sphere centre into the box frame and clamping it to the box extents. The
// returned normal points from a toward b.
//
// Parameters:
//   - a: the sphere shape
//   - b: the box shape
//
// Returns:
//   - OverlapEvent: the overlap event when the sphere and box overlap
//   - bool: true when the sphere and box overlap
func sphereBoxOverlap(a, b *boundingShapeState) (OverlapEvent, bool) {
	delta := common.Sub3(a.centre, b.centre)
	local := [3]float32{common.Dot3(b.basis[0], delta), common.Dot3(b.basis[1], delta), common.Dot3(b.basis[2], delta)}

	clamped := local
	for i := range 3 {
		if clamped[i] > b.extents[i] {
			clamped[i] = b.extents[i]
		}
		if clamped[i] < -b.extents[i] {
			clamped[i] = -b.extents[i]
		}
	}

	closest := common.Add3(b.centre, common.Add3(
		common.Scale3(b.basis[0], clamped[0]),
		common.Add3(common.Scale3(b.basis[1], clamped[1]), common.Scale3(b.basis[2], clamped[2])),
	))
	dir := common.Sub3(a.centre, closest) // from box (b) toward sphere (a)
	distSq := common.Dot3(dir, dir)
	if distSq >= a.radius*a.radius {
		return OverlapEvent{}, false
	}

	ev := OverlapEvent{BoundingShapeA: a.ID, BoundingShapeB: b.ID}
	dist := float32(math.Sqrt(float64(distSq)))
	if dist < overlapEpsilon {
		// Sphere centre lies on or inside the box: push out along the shallowest
		// axis. The normal points from the sphere toward the box interior (a
		// toward b), so -Normal is the direction the sphere moves to exit.
		axis := 0
		pen := b.extents[0] - float32(math.Abs(float64(local[0])))
		for i := 1; i < 3; i++ {
			if p := b.extents[i] - float32(math.Abs(float64(local[i]))); p < pen {
				pen = p
				axis = i
			}
		}
		ev.Depth = a.radius + pen
		ev.Normal = common.Negate3(b.basis[axis])
		if local[axis] < 0 {
			ev.Normal = common.Negate3(ev.Normal)
		}
		ev.Point = closest
		return ev, true
	}

	ev.Depth = a.radius - dist
	ev.Normal = common.Negate3(common.Normalize3(dir)) // points from sphere (a) toward box (b)
	ev.Point = common.Add3(a.centre, common.Scale3(ev.Normal, a.radius-ev.Depth*0.5))
	return ev, true
}

// boxBoxOverlap tests two box shapes using the separating-axis theorem over 15
// axes (the face normals of each box and their cross products). The minimum
// penetration axis yields the Depth and Normal, which points from a toward b.
//
// Parameters:
//   - a: the first box shape
//   - b: the second box shape
//
// Returns:
//   - OverlapEvent: the overlap event when the boxes overlap
//   - bool: true when the boxes overlap
func boxBoxOverlap(a, b *boundingShapeState) (OverlapEvent, bool) {
	delta := common.Sub3(b.centre, a.centre)

	axes := [15][3]float32{}
	n := 0
	for i := range 3 {
		axes[n] = a.basis[i]
		n++
	}
	for i := range 3 {
		axes[n] = b.basis[i]
		n++
	}
	for i := range 3 {
		for j := range 3 {
			axes[n] = common.Cross3(a.basis[i], b.basis[j])
			n++
		}
	}

	bestAxis := [3]float32{}
	bestOverlap := float32(math.MaxFloat32)
	found := false
	for k := 0; k < n; k++ {
		ax := axes[k]
		lenSq := common.Dot3(ax, ax)
		if lenSq < overlapEpsilonSq {
			continue
		}
		ax = common.Normalize3(ax)

		ra := boxProjection(a, ax)
		rb := boxProjection(b, ax)
		separation := float32(math.Abs(float64(common.Dot3(delta, ax))))
		overlap := ra + rb - separation
		if overlap < 0 {
			return OverlapEvent{}, false
		}
		if overlap < bestOverlap {
			bestOverlap = overlap
			if common.Dot3(delta, ax) < 0 {
				ax = common.Negate3(ax)
			}
			bestAxis = ax
			found = true
		}
	}
	if !found {
		return OverlapEvent{}, false
	}

	ev := OverlapEvent{BoundingShapeA: a.ID, BoundingShapeB: b.ID, Depth: bestOverlap, Normal: bestAxis}

	// Best-effort contact point: the midpoint of the overlap interval along the
	// penetration axis.
	ra := boxProjection(a, bestAxis)
	rb := boxProjection(b, bestAxis)
	ca := common.Dot3(a.centre, bestAxis)
	cb := common.Dot3(b.centre, bestAxis)
	lo := max(ca-ra, cb-rb)
	hi := min(ca+ra, cb+rb)
	mid := (lo + hi) * 0.5
	ev.Point = common.Add3(a.centre, common.Scale3(bestAxis, mid-ca))
	return ev, true
}

// boxProjection computes the half-extent of a box shape's projection onto ax.
//
// Parameters:
//   - v: the box shape
//   - ax: the projection axis
//
// Returns:
//   - float32: the projected half-extent
func boxProjection(v *boundingShapeState, ax [3]float32) float32 {
	return float32(math.Abs(float64(common.Dot3(v.basis[0], ax))))*v.extents[0] +
		float32(math.Abs(float64(common.Dot3(v.basis[1], ax))))*v.extents[1] +
		float32(math.Abs(float64(common.Dot3(v.basis[2], ax))))*v.extents[2]
}
