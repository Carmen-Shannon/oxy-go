package collision

// ShapeType identifies the geometric primitive backing a bounding shape.
type ShapeType int

const (
	// ShapeTypeSphere marks a sphere shape, whose Radius field is active.
	ShapeTypeSphere ShapeType = iota + 1

	// ShapeTypeBox marks a box shape, whose HalfExtents field is active.
	ShapeTypeBox
)

// BoundingShape is an immutable snapshot of a registered bounding shape.
type BoundingShape struct {
	ID           uint64
	Shape        ShapeType
	Position     [3]float32
	Rotation     [3]float32 // Euler radians, same Y*X*Z convention as common.BuildModelMatrix
	Radius       float32    // sphere only
	HalfExtents  [3]float32 // box only (half-size per axis)
	Tag          string
	GameObjectID uint64 // 0 = unbound; otherwise the shape follows that object's transform
	Enabled      bool
}

// OverlapEvent describes a single overlapping bounding-shape pair for one frame.
type OverlapEvent struct {
	BoundingShapeA uint64
	BoundingShapeB uint64
	Depth          float32
	Point          [3]float32
	Normal         [3]float32 // points from BoundingShapeA toward BoundingShapeB
}

// Transform is the world placement of an object bound to a bounding shape.
// Rotation is Euler radians in the Y*X*Z convention used by common.BuildModelMatrix.
type Transform struct {
	Position [3]float32
	Rotation [3]float32
	Scale    [3]float32
}

// CollisionEvent describes a single colliding pair of physics bodies, emitted by the
// GPU physics collision event source. ObjectA/ObjectB are GameObject IDs.
type CollisionEvent struct {
	ObjectA uint64
	ObjectB uint64
	Depth   float32
	Point   [3]float32
	Normal  [3]float32
}
