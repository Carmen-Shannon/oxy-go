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
	"sort"
	"sync"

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
	// Shapes bound to an object resolve that object's transform via lookup and
	// compose the shape's local Position/Rotation; shapes bound to a bone resolve
	// the bone's world matrix via boneLookup and compose the shape's local
	// Position/Rotation in the bone frame. Shapes whose lookup reports false are
	// skipped. The computed events replace any events pending from the previous
	// frame. When Prepare is called while the scene's object registry lock is
	// already held, neither lookup may acquire that lock again; pass lock-free
	// accessors to avoid a recursive read-lock deadlock.
	//
	// Parameters:
	//   - lookup: resolves an object ID to its current Transform, or false
	//   - boneLookup: optional resolver for bone-bound shapes; nil skips bone-attached shapes
	Prepare(lookup func(uint64) (Transform, bool), boneLookup BoneLookup)

	// OnOverlapEvent subscribes a handler to edge-triggered overlap
	// notifications. The handler runs synchronously on the calling goroutine and
	// is invoked only for Enter/Exit transitions detected during Prepare. No
	// internal collision lock is held while the handler runs, and the returned
	// cleanup is idempotent and safe to call from inside a handler.
	//
	// Parameters:
	//   - handler: the callback invoked for each OverlapNotification
	//
	// Returns:
	//   - func(): a cleanup that unsubscribes the handler exactly once
	OnOverlapEvent(handler func(OverlapNotification)) (unsubscribe func())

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
	vs := &boundingShapeState{BoundingShape: BoundingShape{ID: id, Enabled: true, BoneIndex: -1}}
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

func (c *collisionImpl) Prepare(lookup func(uint64) (Transform, bool), boneLookup BoneLookup) {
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
		switch {
		case vs.GameObjectID != 0 && vs.BoneIndex >= 0:
			if lookup == nil || boneLookup == nil {
				vs.Enabled = false
				continue
			}
			if _, ok := lookup(vs.GameObjectID); !ok {
				vs.Enabled = false
				continue
			}
			bm, ok := boneLookup(vs.GameObjectID, vs.BoneIndex)
			if !ok {
				vs.Enabled = false
				continue
			}
			local := composeLocalMatrix(vs)
			var combined [16]float32
			common.Mul4(combined[:], bm[:], local[:])
			if !resolveFromWorldMatrix(vs, combined) {
				vs.Enabled = false
				continue
			}
		case vs.GameObjectID != 0:
			tf, ok := lookup(vs.GameObjectID)
			if !ok {
				vs.Enabled = false
				continue
			}
			var parent [16]float32
			common.BuildModelMatrix(parent[:], tf.Position[0], tf.Position[1], tf.Position[2], tf.Rotation[0], tf.Rotation[1], tf.Rotation[2], tf.Scale[0], tf.Scale[1], tf.Scale[2])
			local := composeLocalMatrix(vs)
			var combined [16]float32
			common.Mul4(combined[:], parent[:], local[:])
			if !resolveFromWorldMatrix(vs, combined) {
				vs.Enabled = false
				continue
			}
		default:
			if vs.BoneIndex >= 0 {
				vs.Enabled = false
				continue
			}
			vs.center = vs.Position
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

	current := make(map[[2]uint64]OverlapEvent, len(events))
	for _, ev := range events {
		a, b := ev.BoundingShapeA, ev.BoundingShapeB
		if a > b {
			a, b = b, a
		}
		current[[2]uint64{a, b}] = ev
	}

	c.mu.Lock()
	prev := c.prevPairs
	c.prevPairs = current
	c.resolved, c.scratch = c.scratch, c.resolved
	hasHandlers := len(c.overlapHandlers) > 0
	if len(events) == 0 {
		c.pending = nil
	} else {
		c.pending = events
	}
	c.mu.Unlock()

	if hasHandlers {
		notifications := buildEdgeNotifications(prev, current)
		c.dispatchOverlapNotifications(notifications)
	}
}

func (c *collisionImpl) OnOverlapEvent(handler func(OverlapNotification)) func() {
	c.mu.Lock()
	h := &overlapHandler{fn: handler}
	c.overlapHandlers = append(c.overlapHandlers, h)
	c.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			c.mu.Lock()
			for i, registered := range c.overlapHandlers {
				if registered == h {
					c.overlapHandlers = append(c.overlapHandlers[:i], c.overlapHandlers[i+1:]...)
					break
				}
			}
			c.mu.Unlock()
		})
	}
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
