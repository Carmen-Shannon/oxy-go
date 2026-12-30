// Package collision provides a CPU-side bounding-shape ("hitbox") system for
// overlap detection between scene objects.
//
// The [Collision] interface owns a set of registered bounding shapes — spheres
// and boxes — and computes per-frame overlap pairs on the CPU, resolving bound
// shapes against their objects' transforms via a transform lookup. It is wired
// into a Scene as an opt-in handler via scene.WithCollisionHandler and produces
// [OverlapEvent] values drained each frame with [Collision.TakeOverlapEvents].
// Instances are created with [NewCollision]; shapes are configured through
// [Collision.AddBoundingShape] and [Collision.UpdateBoundingShape] using
// [BoundingShapeOption] values.
package collision

import (
	"math"
	"sort"

	"github.com/Carmen-Shannon/oxy-go/common"
)

// Collision defines the interface for the CPU-side bounding-shape system.
// It manages registered hitbox shapes and computes per-frame overlap pairs
// between them.
type Collision interface {
	// AddBoundingShape registers a new bounding shape and returns its unique ID. IDs
	// start at 1 and are never reused. Enabled defaults to true unless
	// overridden by a WithEnabled option.
	//
	// Parameters:
	//   - options: variadic list of BoundingShapeOption functions to configure the shape
	//
	// Returns:
	//   - uint64: the unique ID assigned to the new shape
	AddBoundingShape(options ...BoundingShapeOption) uint64

	// RemoveBoundingShape unregisters the shape with the given ID. Unknown IDs are ignored.
	//
	// Parameters:
	//   - id: the ID of the shape to remove
	RemoveBoundingShape(id uint64)

	// BoundingShape returns an immutable snapshot of the shape with the given ID.
	//
	// Parameters:
	//   - id: the ID of the shape to retrieve
	//
	// Returns:
	//   - BoundingShape: the shape snapshot (zero value when not found)
	//   - bool: true when the shape exists, false otherwise
	BoundingShape(id uint64) (BoundingShape, bool)

	// UpdateBoundingShape applies the given options to the shape with the given ID.
	// Unknown IDs are ignored.
	//
	// Parameters:
	//   - id: the ID of the shape to update
	//   - options: variadic list of BoundingShapeOption functions to apply
	UpdateBoundingShape(id uint64, options ...BoundingShapeOption)

	// BoundingShapes returns copies of all registered shapes sorted by ascending ID.
	//
	// Returns:
	//   - []BoundingShape: a sorted copy of all registered shapes
	BoundingShapes() []BoundingShape

	// Prepare resolves bound transforms and computes this frame's overlap pairs.
	// Shapes bound to an object resolve that object's current transform via
	// lookup; unbound shapes use their stored fields. Shapes whose lookup
	// reports false are skipped. The computed events replace any events pending
	// from the previous frame. When Prepare is called while the scene's object
	// registry lock is already held, lookup must not acquire that lock again;
	// pass a lock-free accessor to avoid a recursive read-lock deadlock.
	//
	// Parameters:
	//   - lookup: resolves an object ID to its current Transform, or false
	Prepare(lookup func(uint64) (Transform, bool))

	// TakeOverlapEvents returns this frame's pending overlap events and clears
	// the queue. Returns nil when no events are pending.
	//
	// Returns:
	//   - []OverlapEvent: the pending overlap events, or nil
	TakeOverlapEvents() []OverlapEvent

	// Snapshot returns a JSON-serializable editor view of this collision system.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the collision configuration
	Snapshot() map[string]any
}

var _ Collision = &collisionImpl{}

func (c *collisionImpl) AddBoundingShape(options ...BoundingShapeOption) uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()

	id := c.nextID
	c.nextID++
	vs := &boundingShapeState{BoundingShape: BoundingShape{ID: id, Enabled: true}}
	for _, opt := range options {
		opt(vs)
	}
	c.boundingShapes = append(c.boundingShapes, vs)
	return id
}

func (c *collisionImpl) RemoveBoundingShape(id uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()

	for i, v := range c.boundingShapes {
		if v.ID == id {
			c.boundingShapes = append(c.boundingShapes[:i], c.boundingShapes[i+1:]...)
			return
		}
	}
}

func (c *collisionImpl) BoundingShape(id uint64) (BoundingShape, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	for _, v := range c.boundingShapes {
		if v.ID == id {
			return v.BoundingShape, true
		}
	}
	return BoundingShape{}, false
}

func (c *collisionImpl) UpdateBoundingShape(id uint64, options ...BoundingShapeOption) {
	c.mu.Lock()
	defer c.mu.Unlock()

	for _, v := range c.boundingShapes {
		if v.ID == id {
			for _, opt := range options {
				opt(v)
			}
			return
		}
	}
}

func (c *collisionImpl) BoundingShapes() []BoundingShape {
	c.mu.RLock()
	out := make([]BoundingShape, 0, len(c.boundingShapes))
	for _, v := range c.boundingShapes {
		out = append(out, v.BoundingShape)
	}
	c.mu.RUnlock()

	sort.Slice(out, func(i, j int) bool {
		return out[i].ID < out[j].ID
	})
	return out
}

func (c *collisionImpl) Prepare(lookup func(uint64) (Transform, bool)) {
	c.mu.RLock()
	n := len(c.boundingShapes)
	if cap(c.scratch) < n {
		c.scratch = make([]boundingShapeState, n)
	}
	c.scratch = c.scratch[:n]
	for i, v := range c.boundingShapes {
		c.scratch[i] = *v
	}
	c.mu.RUnlock()

	events := make([]OverlapEvent, 0, n/2)
	for i := range c.scratch {
		vs := &c.scratch[i]
		if !vs.Enabled {
			continue
		}
		if vs.GameObjectID != 0 {
			tf, ok := lookup(vs.GameObjectID)
			if !ok {
				vs.Enabled = false
				continue
			}
			sx := float32(math.Abs(float64(tf.Scale[0])))
			sy := float32(math.Abs(float64(tf.Scale[1])))
			sz := float32(math.Abs(float64(tf.Scale[2])))
			vs.centre = tf.Position
			vs.basis = common.RotationBasis(tf.Rotation[0], tf.Rotation[1], tf.Rotation[2])
			vs.extents[0] = vs.HalfExtents[0] * sx
			vs.extents[1] = vs.HalfExtents[1] * sy
			vs.extents[2] = vs.HalfExtents[2] * sz
			vs.radius = vs.Radius * max(sx, max(sy, sz))
		} else {
			vs.centre = vs.Position
			vs.basis = common.RotationBasis(vs.Rotation[0], vs.Rotation[1], vs.Rotation[2])
			vs.extents = vs.HalfExtents
			vs.radius = vs.Radius
		}
		vs.worldAABB = worldAABB(vs)
	}

	for i := 0; i < n-1; i++ {
		a := &c.scratch[i]
		if !a.Enabled || !validBoundingShape(a) {
			continue
		}
		for j := i + 1; j < n; j++ {
			b := &c.scratch[j]
			if !b.Enabled || !validBoundingShape(b) {
				continue
			}
			if !aabbOverlaps(a.worldAABB, b.worldAABB) {
				continue
			}
			if ev, ok := overlapPair(a, b); ok {
				events = append(events, ev)
			}
		}
	}

	sort.Slice(events, func(i, j int) bool {
		if events[i].BoundingShapeA != events[j].BoundingShapeA {
			return events[i].BoundingShapeA < events[j].BoundingShapeA
		}
		return events[i].BoundingShapeB < events[j].BoundingShapeB
	})
	for i := range events {
		if events[i].BoundingShapeA > events[i].BoundingShapeB {
			events[i].BoundingShapeA, events[i].BoundingShapeB = events[i].BoundingShapeB, events[i].BoundingShapeA
			events[i].Normal = common.Negate3(events[i].Normal)
		}
	}

	c.mu.Lock()
	if len(events) == 0 {
		c.pending = nil
	} else {
		c.pending = events
	}
	c.mu.Unlock()
}

func (c *collisionImpl) TakeOverlapEvents() []OverlapEvent {
	c.mu.Lock()
	events := c.pending
	c.pending = nil
	c.mu.Unlock()
	return events
}

func (c *collisionImpl) Snapshot() map[string]any {
	c.mu.RLock()
	defer c.mu.RUnlock()

	return map[string]any{
		"boundingShapeCount": len(c.boundingShapes),
		"pendingEventCount":  len(c.pending),
	}
}
