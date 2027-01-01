package collision

// BoundingShapeOption is a functional option for configuring a single bounding shape.
type BoundingShapeOption func(*boundingShapeState)

// NewCollision creates a new Collision instance. Bounding shapes are registered
// with AddBoundingShape using BoundingShapeOption values; shape IDs start at 1
// and are never reused.
//
// Returns:
//   - Collision: a new configured Collision instance
func NewCollision() Collision {
	return &collisionImpl{
		nextID: 1,
	}
}

// WithShapeType sets the bounding shape's geometric shape (sphere or box).
//
// Parameters:
//   - shape: the shape to assign to the bounding shape
//
// Returns:
//   - BoundingShapeOption: a function that applies the shape option to a boundingShapeState
func WithShapeType(shape ShapeType) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.Shape = shape
	}
}

// WithPosition sets the bounding shape's local position. For unbound shapes
// this is the world-space position. For shapes bound to an object via
// WithGameObject it is a local offset composed with the bound object's
// transform, and with the bone frame when WithBone is set.
//
// Parameters:
//   - x: the position X component
//   - y: the position Y component
//   - z: the position Z component
//
// Returns:
//   - BoundingShapeOption: a function that applies the position option to a boundingShapeState
func WithPosition(x, y, z float32) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.Position = [3]float32{x, y, z}
	}
}

// WithRotation sets the bounding shape's local Euler rotation in radians, using
// the same Y*X*Z convention as common.BuildModelMatrix. For unbound shapes
// this is the world-space rotation. For shapes bound to an object via
// WithGameObject it is a local rotation composed with the bound object's
// transform, and with the bone frame when WithBone is set.
//
// Parameters:
//   - rx: the rotation X component in radians
//   - ry: the rotation Y component in radians
//   - rz: the rotation Z component in radians
//
// Returns:
//   - BoundingShapeOption: a function that applies the rotation option to a boundingShapeState
func WithRotation(rx, ry, rz float32) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.Rotation = [3]float32{rx, ry, rz}
	}
}

// WithRadius sets the sphere shape's radius. Ignored for box shapes.
//
// Parameters:
//   - radius: the sphere radius
//
// Returns:
//   - BoundingShapeOption: a function that applies the radius option to a boundingShapeState
func WithRadius(radius float32) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.Radius = radius
	}
}

// WithHalfExtents sets the box shape's half-size per axis. Ignored for sphere
// shapes.
//
// Parameters:
//   - x: the half extent along the local X axis
//   - y: the half extent along the local Y axis
//   - z: the half extent along the local Z axis
//
// Returns:
//   - BoundingShapeOption: a function that applies the half-extents option to a boundingShapeState
func WithHalfExtents(x, y, z float32) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.HalfExtents = [3]float32{x, y, z}
	}
}

// WithTag attaches an arbitrary string tag to the bounding shape.
//
// Parameters:
//   - tag: the tag to assign to the bounding shape
//
// Returns:
//   - BoundingShapeOption: a function that applies the tag option to a boundingShapeState
func WithTag(tag string) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.Tag = tag
	}
}

// WithGameObject binds the bounding shape to an object, making the shape follow
// that object's transform each frame. A value of 0 leaves the shape unbound.
// When bound, Position and Rotation are a local offset/rotation composed with
// the bound object's transform; with WithBone they compose in the bone frame.
//
// Parameters:
//   - id: the object ID to bind the shape to
//
// Returns:
//   - BoundingShapeOption: a function that applies the object binding to a boundingShapeState
func WithGameObject(id uint64) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.GameObjectID = id
	}
}

// WithBone attaches the bounding shape to a bone index on the bound object's
// skinned model. Position and Rotation become local to the bone frame.
// Requires WithGameObject. A negative value clears bone attachment.
//
// Parameters:
//   - boneIndex: the bone index on the object's skinned model
//
// Returns:
//   - BoundingShapeOption: a function that applies the bone option to a boundingShapeState
func WithBone(boneIndex int32) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.BoneIndex = boneIndex
	}
}

// WithEnabled sets whether the bounding shape participates in overlap detection.
//
// Parameters:
//   - enabled: true to enable the shape, false to disable it
//
// Returns:
//   - BoundingShapeOption: a function that applies the enabled option to a boundingShapeState
func WithEnabled(enabled bool) BoundingShapeOption {
	return func(v *boundingShapeState) {
		v.Enabled = enabled
	}
}
