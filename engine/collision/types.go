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
	Position     [3]float32 // local offset from the bound object (or bone) transform; world-space when unbound
	Rotation     [3]float32 // local Euler rotation in the bound object (or bone) frame; world-space when unbound. Same Y*X*Z convention as common.BuildModelMatrix
	Radius       float32    // sphere only
	HalfExtents  [3]float32 // box only (half-size per axis)
	Tag          string
	GameObjectID uint64 // 0 = unbound; otherwise the shape follows that object's transform
	BoneIndex    int32  // -1 = object-space attachment (default); >= 0 = bone index on the bound object's skinned model
	Enabled      bool
}

// BoneLookup resolves a bone index on a bound object to its world-space bone
// matrix. The matrix is column-major and includes the bound object's model
// transform, i.e. world = modelMatrix * boneModelMatrix.
//
// Returns:
//   - [16]float32: the column-major world matrix
//   - bool: false when the object or bone cannot be resolved
type BoneLookup func(objectID uint64, boneIndex int32) ([16]float32, bool)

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

// EventPhase identifies an edge transition delivered to an event-driven overlap handler.
type EventPhase int

const (
	// EventPhaseEnter marks a pair that newly became overlapping.
	EventPhaseEnter EventPhase = iota + 1

	// EventPhaseExit marks a pair that was overlapping and no longer is.
	EventPhaseExit
)

// OverlapNotification is an edge-triggered CPU overlap event carrying the
// transition phase and the overlap data from the frame the pair changed.
type OverlapNotification struct {
	Event OverlapEvent
	Phase EventPhase
}

// CollisionNotification is an edge-triggered physics contact event carrying the
// transition phase and the contact data from the frame the pair changed.
type CollisionNotification struct {
	Event CollisionEvent
	Phase EventPhase
}
