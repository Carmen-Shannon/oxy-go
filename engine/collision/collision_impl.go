package collision

import (
	"math"
	"sort"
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

	// overlapHandlers are the edge-triggered overlap notification subscribers.
	overlapHandlers []*overlapHandler

	// prevPairs tracks the previous Prepare call's overlapping pairs keyed by the
	// normalized (min, max) bounding-shape ID pair, holding the event data used
	// for exit notifications.
	prevPairs map[[2]uint64]OverlapEvent

	// scratch is a reusable buffer holding a snapshot copy of the registered
	// shapes while Prepare resolves world transforms and computes overlaps.
	scratch []boundingShapeState

	// resolved holds the previous Prepare call's resolved scratch buffer, swapped
	// in for debug readers to sample without aliasing the in-flight scratch.
	resolved []boundingShapeState
}

// boundingShapeState is a registered bounding shape plus the per-frame world-space
// cache rebuilt by Prepare. The embedded BoundingShape keeps the authored
// snapshot fields; the remaining fields hold the resolved world-space data.
type boundingShapeState struct {
	BoundingShape

	center    [3]float32    // world-space center of the resolved shape
	basis     [3][3]float32 // world-space images of the local X, Y and Z axes
	extents   [3]float32    // world-scaled half extents (box shapes only)
	radius    float32       // world-scaled radius (sphere shapes only)
	worldAABB [6]float32    // minX, minY, minZ, maxX, maxY, maxZ
}

// overlapHandler wraps a subscribed edge-triggered overlap callback so that
// subscribers can be removed by pointer identity.
type overlapHandler struct {
	fn func(OverlapNotification)
}

// composeLocalMatrix builds the shape's local T*R matrix from its Position and
// Rotation (unit scale).
func composeLocalMatrix(v *boundingShapeState) [16]float32 {
	var m [16]float32
	common.BuildModelMatrix(m[:], v.Position[0], v.Position[1], v.Position[2], v.Rotation[0], v.Rotation[1], v.Rotation[2], 1, 1, 1)
	return m
}

// normalizedBasis extracts the normalized world-space axes (basis[i] = world
// direction of local axis i) and per-axis scale lengths from a column-major
// matrix. Returns false when any column is degenerate (< overlapEpsilon long).
func normalizedBasis(m [16]float32) (basis [3][3]float32, scale [3]float32, ok bool) {
	for i := 0; i < 3; i++ {
		col := [3]float32{m[i*4], m[i*4+1], m[i*4+2]}
		length := float32(math.Sqrt(float64(col[0]*col[0] + col[1]*col[1] + col[2]*col[2])))
		if length < overlapEpsilon {
			return basis, scale, false
		}
		scale[i] = length
		basis[i] = [3]float32{col[0] / length, col[1] / length, col[2] / length}
	}
	return basis, scale, true
}

// resolveFromWorldMatrix writes the resolved world center, basis, extents
// (HalfExtents scaled per axis) and radius (Radius scaled by the largest axis
// scale) from a column-major world matrix. Returns false for a degenerate matrix.
func resolveFromWorldMatrix(v *boundingShapeState, m [16]float32) bool {
	basis, scale, ok := normalizedBasis(m)
	if !ok {
		return false
	}
	v.center = [3]float32{m[12], m[13], m[14]}
	v.basis = basis
	v.extents[0] = v.HalfExtents[0] * scale[0]
	v.extents[1] = v.HalfExtents[1] * scale[1]
	v.extents[2] = v.HalfExtents[2] * scale[2]
	v.radius = v.Radius * max(scale[0], max(scale[1], scale[2]))
	return true
}

// buildEdgeNotifications builds the sorted edge-triggered overlap notification
// list from the previous and current pair maps. Exits come first, then enters,
// each group sorted ascending by the normalized (min, max) pair key.
//
// Parameters:
//   - prev: the previous frame's overlapping pairs
//   - current: the current frame's overlapping pairs
//
// Returns:
//   - []OverlapNotification: the edge notifications in exit-then-enter order
func buildEdgeNotifications(prev, current map[[2]uint64]OverlapEvent) []OverlapNotification {
	notifications := make([]OverlapNotification, 0, len(prev)+len(current))

	exits := make([][2]uint64, 0, len(prev))
	for key := range prev {
		if _, ok := current[key]; !ok {
			exits = append(exits, key)
		}
	}
	sort.Slice(exits, func(i, j int) bool {
		if exits[i][0] != exits[j][0] {
			return exits[i][0] < exits[j][0]
		}
		return exits[i][1] < exits[j][1]
	})
	for _, key := range exits {
		notifications = append(notifications, OverlapNotification{Event: prev[key], Phase: EventPhaseExit})
	}

	enters := make([][2]uint64, 0, len(current))
	for key := range current {
		if _, ok := prev[key]; !ok {
			enters = append(enters, key)
		}
	}
	sort.Slice(enters, func(i, j int) bool {
		if enters[i][0] != enters[j][0] {
			return enters[i][0] < enters[j][0]
		}
		return enters[i][1] < enters[j][1]
	})
	for _, key := range enters {
		notifications = append(notifications, OverlapNotification{Event: current[key], Phase: EventPhaseEnter})
	}

	return notifications
}

// dispatchOverlapNotifications snapshots the registered overlap handler
// pointers per notification under the read lock, then invokes each handler
// without holding the collision lock.
//
// Parameters:
//   - notifications: the edge notifications to deliver
func (c *collisionImpl) dispatchOverlapNotifications(notifications []OverlapNotification) {
	for _, notification := range notifications {
		c.mu.RLock()
		handlers := make([]*overlapHandler, len(c.overlapHandlers))
		copy(handlers, c.overlapHandlers)
		c.mu.RUnlock()
		for _, h := range handlers {
			h.fn(notification)
		}
	}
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
			v.center[0] - r, v.center[1] - r, v.center[2] - r,
			v.center[0] + r, v.center[1] + r, v.center[2] + r,
		}
	}
	var e [3]float32
	for axis := 0; axis < 3; axis++ {
		e[axis] = float32(math.Abs(float64(v.basis[0][axis])))*v.extents[0] +
			float32(math.Abs(float64(v.basis[1][axis])))*v.extents[1] +
			float32(math.Abs(float64(v.basis[2][axis])))*v.extents[2]
	}
	return [6]float32{
		v.center[0] - e[0], v.center[1] - e[1], v.center[2] - e[2],
		v.center[0] + e[0], v.center[1] + e[1], v.center[2] + e[2],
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
	delta := common.Sub3(b.center, a.center)
	distSq := common.Dot3(delta, delta)
	rSum := a.radius + b.radius
	if distSq >= rSum*rSum {
		return OverlapEvent{}, false
	}
	dist := float32(math.Sqrt(float64(distSq)))
	ev := OverlapEvent{BoundingShapeA: a.ID, BoundingShapeB: b.ID, Depth: rSum - dist}
	if dist < overlapEpsilon {
		ev.Normal = [3]float32{1, 0, 0}
		ev.Point = a.center
	} else {
		ev.Normal = common.Normalize3(delta)
		ev.Point = common.Add3(a.center, common.Scale3(ev.Normal, a.radius-ev.Depth*0.5))
	}
	return ev, true
}

// sphereBoxOverlap tests a sphere shape a against a box shape b by transforming
// the sphere center into the box frame and clamping it to the box extents. The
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
	delta := common.Sub3(a.center, b.center)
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

	closest := common.Add3(b.center, common.Add3(
		common.Scale3(b.basis[0], clamped[0]),
		common.Add3(common.Scale3(b.basis[1], clamped[1]), common.Scale3(b.basis[2], clamped[2])),
	))
	dir := common.Sub3(a.center, closest) // from box (b) toward sphere (a)
	distSq := common.Dot3(dir, dir)
	if distSq >= a.radius*a.radius {
		return OverlapEvent{}, false
	}

	ev := OverlapEvent{BoundingShapeA: a.ID, BoundingShapeB: b.ID}
	dist := float32(math.Sqrt(float64(distSq)))
	if dist < overlapEpsilon {
		// Sphere center lies on or inside the box: push out along the shallowest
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
	ev.Point = common.Add3(a.center, common.Scale3(ev.Normal, a.radius-ev.Depth*0.5))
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
	delta := common.Sub3(b.center, a.center)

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
	ca := common.Dot3(a.center, bestAxis)
	cb := common.Dot3(b.center, bestAxis)
	lo := max(ca-ra, cb-rb)
	hi := min(ca+ra, cb+rb)
	mid := (lo + hi) * 0.5
	ev.Point = common.Add3(a.center, common.Scale3(bestAxis, mid-ca))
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
