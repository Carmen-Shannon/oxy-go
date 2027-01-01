package collision

// ResolvedBoundingShape is an immutable world-space snapshot of one bounding
// shape as resolved by the most recent Collision.Prepare call.
type ResolvedBoundingShape struct {
	ID        uint64
	Shape     ShapeType
	Tag       string
	Center    [3]float32    // world-space center of the resolved shape
	Basis     [3][3]float32 // world-space images of the local X, Y and Z axes
	Extents   [3]float32    // world-scaled half extents (box shapes only)
	Radius    float32       // world-scaled radius (sphere shapes only)
	WorldAABB [6]float32    // minX, minY, minZ, maxX, maxY, maxZ
}

// CollisionDebug is an optional debug-scoped capability exposing the resolved
// world-space bounding shapes for visualization. Consumers obtain it by type
// asserting a Collision value; it is not part of the Collision interface.
type CollisionDebug interface {
	// ResolvedBoundingShapes returns this frame's resolved shapes, sorted by the
	// registration order of the internal shape list (ascending ID). Shapes that
	// are authored-disabled or whose transform failed to resolve during Prepare
	// are omitted. The returned slice is a copy owned by the caller.
	ResolvedBoundingShapes() []ResolvedBoundingShape
}

var _ CollisionDebug = (*collisionImpl)(nil)

func (c *collisionImpl) ResolvedBoundingShapes() []ResolvedBoundingShape {
	c.mu.RLock()
	defer c.mu.RUnlock()

	out := make([]ResolvedBoundingShape, 0, len(c.resolved))
	for i := range c.resolved {
		vs := &c.resolved[i]
		if !vs.Enabled {
			continue
		}
		out = append(out, ResolvedBoundingShape{
			ID:        vs.ID,
			Shape:     vs.Shape,
			Tag:       vs.Tag,
			Center:    vs.center,
			Basis:     vs.basis,
			Extents:   vs.extents,
			Radius:    vs.radius,
			WorldAABB: vs.worldAABB,
		})
	}
	return out
}
