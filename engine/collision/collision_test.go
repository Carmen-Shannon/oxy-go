package collision_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/collision"
)

type collisionTest struct {
	suite.Suite
}

func TestCollision(t *testing.T) {
	suite.Run(t, new(collisionTest))
}

func (suite *collisionTest) TestSphereSphere() {
	suite.Run("overlapping spheres report depth normal and point with normal from a to b", func() {
		c := collision.NewCollision()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		b := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(1, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.Equal(a, events[0].BoundingShapeA)
		suite.Equal(b, events[0].BoundingShapeB)
		suite.InDelta(float32(1), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{1, 0, 0}, events[0].Normal)
		suite.assertVec3([3]float32{0.5, 0, 0}, events[0].Point)
	})

	suite.Run("concentric spheres resolve a deterministic normal and point", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.InDelta(float32(2), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{1, 0, 0}, events[0].Normal)
		suite.assertVec3([3]float32{0, 0, 0}, events[0].Point)
	})

	suite.Run("tangent spheres produce no overlap event", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(2, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})

	suite.Run("separated spheres produce no overlap event", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(3, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})
}

func (suite *collisionTest) TestSphereBox() {
	suite.Run("sphere outside the box reports normal pointing from sphere to box", func() {
		c := collision.NewCollision()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(1.4, 0, 0),
			collision.WithRadius(0.5),
		)
		b := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.Equal(a, events[0].BoundingShapeA)
		suite.Equal(b, events[0].BoundingShapeB)
		suite.InDelta(float32(0.1), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{-1, 0, 0}, events[0].Normal)
		suite.assertVec3([3]float32{0.95, 0, 0}, events[0].Point)
	})

	suite.Run("sphere centre inside the box resolves the shallowest axis and sign", func() {
		c := collision.NewCollision()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(0.5),
		)
		b := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.Equal(a, events[0].BoundingShapeA)
		suite.Equal(b, events[0].BoundingShapeB)
		suite.InDelta(float32(1.0), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{-1, 0, 0}, events[0].Normal)

		// The centre at (0.5, 0, 0) sits closer to the +X face than any other,
		// so the shallowest axis and its sign are unique: a wrong normal sign
		// would keep A inside the box after the exit move below.
		moved := [3]float32{
			0.5 - events[0].Normal[0]*events[0].Depth,
			-events[0].Normal[1] * events[0].Depth,
			-events[0].Normal[2] * events[0].Depth,
		}
		suite.InDelta(float32(1.5), moved[0], 1e-6)
		suite.InDelta(float32(0), moved[1], 1e-6)
		suite.InDelta(float32(0), moved[2], 1e-6)

		// Moving A by -Normal*Depth must place its centre beyond the nearest
		// face so no overlap remains.
		c.UpdateBoundingShape(a, collision.WithPosition(moved[0], moved[1], moved[2]))
		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})

	suite.Run("sphere inside box resolves shallowest axis and flips sign on the negative side", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, -0.75, 0),
			collision.WithRadius(0.5),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.InDelta(float32(0.75), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{0, 1, 0}, events[0].Normal)
	})

	suite.Run("sphere inside box resolves shallowest axis on the positive z side", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0.75),
			collision.WithRadius(0.5),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.InDelta(float32(0.75), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{0, 0, -1}, events[0].Normal)
	})

	suite.Run("separated sphere and box produce no overlap event", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(3, 0, 0),
			collision.WithRadius(0.5),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})
}

func (suite *collisionTest) TestBoxBox() {
	suite.Run("axis aligned overlapping boxes report depth normal and point", func() {
		c := collision.NewCollision()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)
		b := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(1, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.Equal(a, events[0].BoundingShapeA)
		suite.Equal(b, events[0].BoundingShapeB)
		suite.InDelta(float32(1), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{1, 0, 0}, events[0].Normal)
		suite.assertVec3([3]float32{0.5, 0, 0}, events[0].Point)
	})

	suite.Run("aabbs overlap but obb sat rejects rotated box", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(3, 0, 0),
			collision.WithRotation(0, 0, math.Pi/4),
			collision.WithHalfExtents(3, 0.5, 0.5),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})

	suite.Run("overlap on the negative side negates the axis", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(-1, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.InDelta(float32(1), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{-1, 0, 0}, events[0].Normal)
		suite.assertVec3([3]float32{-0.5, 0, 0}, events[0].Point)
	})

	suite.Run("rotated box against axis aligned box produces an overlap event", func() {
		c := collision.NewCollision()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)
		b := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRotation(0, 0, math.Pi/4),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.Equal(a, events[0].BoundingShapeA)
		suite.Equal(b, events[0].BoundingShapeB)
		suite.InDelta(float32(1.9142), events[0].Depth, 1e-3)
		suite.assertVec3([3]float32{1, 0, 0}, events[0].Normal)
	})

	suite.Run("separated rotated boxes produce no overlap event", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(4, 4, 4),
			collision.WithRotation(0, 0, math.Pi/4),
			collision.WithHalfExtents(1, 1, 1),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})
}

func (suite *collisionTest) TestOverlapEventSemantics() {
	suite.Run("multiple overlapping pairs sorted by shape ids", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(1, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		events := c.TakeOverlapEvents()

		suite.Len(events, 3)
		suite.Equal(uint64(1), events[0].BoundingShapeA)
		suite.Equal(uint64(2), events[0].BoundingShapeB)
		suite.Equal(uint64(1), events[1].BoundingShapeA)
		suite.Equal(uint64(3), events[1].BoundingShapeB)
		suite.Equal(uint64(2), events[2].BoundingShapeA)
		suite.Equal(uint64(3), events[2].BoundingShapeB)
		for _, ev := range events {
			suite.Less(ev.BoundingShapeA, ev.BoundingShapeB)
		}
	})

	suite.Run("take returns events once then nil", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		suite.Len(c.TakeOverlapEvents(), 1)
		suite.Nil(c.TakeOverlapEvents())
	})

	suite.Run("second prepare replaces the pending set without accumulation", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		c.Prepare(nil)
		suite.Len(c.TakeOverlapEvents(), 1)
	})

	suite.Run("prepare with no overlaps clears previously pending events", func() {
		c := collision.NewCollision()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)

		// Leave the first frame's event pending so the second Prepare must
		// clear it: a regression that only replaces a non-empty pending set
		// would fail the nil assertion below.
		c.UpdateBoundingShape(a, collision.WithPosition(10, 0, 0))
		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
	})
}

func (suite *collisionTest) TestLifecycle() {
	suite.Run("ids start at one and are never reused", func() {
		c := collision.NewCollision()
		id1 := c.AddBoundingShape()
		id2 := c.AddBoundingShape()
		c.RemoveBoundingShape(id2)
		id3 := c.AddBoundingShape()
		suite.Equal(uint64(1), id1)
		suite.Equal(uint64(2), id2)
		suite.Equal(uint64(3), id3)
	})

	suite.Run("remove unknown id is ignored", func() {
		c := collision.NewCollision()
		suite.NotPanics(func() { c.RemoveBoundingShape(999) })
	})

	suite.Run("bounding shape returns zero value and false for unknown id", func() {
		c := collision.NewCollision()
		v, ok := c.BoundingShape(999)
		suite.False(ok)
		suite.Equal(collision.BoundingShape{}, v)
	})

	suite.Run("bounding shapes returns copies sorted by id", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(collision.WithTag("first"))
		c.AddBoundingShape(collision.WithTag("second"))
		c.AddBoundingShape(collision.WithTag("third"))

		shapes := c.BoundingShapes()
		suite.Len(shapes, 3)
		suite.Equal(uint64(1), shapes[0].ID)
		suite.Equal(uint64(2), shapes[1].ID)
		suite.Equal(uint64(3), shapes[2].ID)

		shapes[0].Tag = "mutated"
		fresh := c.BoundingShapes()
		suite.Equal("first", fresh[0].Tag)
	})

	suite.Run("bounding shape snapshot is a copy", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(collision.WithTag("first"))
		v, ok := c.BoundingShape(1)
		suite.True(ok)
		v.Tag = "mutated"
		v2, ok2 := c.BoundingShape(1)
		suite.True(ok2)
		suite.Equal("first", v2.Tag)
	})

	suite.Run("update bounding shape applies options in place", func() {
		c := collision.NewCollision()
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithRadius(1),
		)
		c.UpdateBoundingShape(id,
			collision.WithPosition(5, 6, 7),
			collision.WithRadius(2),
		)
		v, ok := c.BoundingShape(id)
		suite.True(ok)
		suite.Equal(collision.ShapeTypeSphere, v.Shape)
		suite.assertVec3([3]float32{5, 6, 7}, v.Position)
		suite.InDelta(float32(2), v.Radius, 1e-6)
	})

	suite.Run("update unknown id is ignored", func() {
		c := collision.NewCollision()
		suite.NotPanics(func() {
			c.UpdateBoundingShape(999, collision.WithRadius(5))
		})
	})

	suite.Run("disabled bounding shape is excluded from overlap detection", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(1),
			collision.WithEnabled(false),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())

		v, ok := c.BoundingShape(2)
		suite.True(ok)
		suite.False(v.Enabled)
	})

	suite.Run("invalid shape and zero sized bounding shapes are ignored safely", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(collision.WithPosition(0, 0, 0))
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(0),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(0, 0, 0),
			collision.WithHalfExtents(0, 1, 1),
		)

		c.Prepare(nil)
		suite.Nil(c.TakeOverlapEvents())
		suite.Len(c.BoundingShapes(), 3)
	})
}

func (suite *collisionTest) TestGameObjectBinding() {
	suite.Run("bound shape follows the bound transform position", func() {
		c := collision.NewCollision()
		tf := collision.Transform{
			Position: [3]float32{5, 0, 0},
			Scale:    [3]float32{1, 1, 1},
		}
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return tf, true
			}
			return collision.Transform{}, false
		}
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(10),
			collision.WithRadius(0.5),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(0.5),
		)

		c.Prepare(lookup)
		suite.Nil(c.TakeOverlapEvents())

		tf.Position = [3]float32{0.5, 0, 0}
		c.Prepare(lookup)
		events := c.TakeOverlapEvents()
		suite.Len(events, 1)
		suite.InDelta(float32(0.5), events[0].Depth, 1e-6)
	})

	suite.Run("bound box half extents scale with the bound transform scale", func() {
		c := collision.NewCollision()
		tf := collision.Transform{
			Position: [3]float32{0, 0, 0},
			Scale:    [3]float32{2, 2, 2},
		}
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return tf, true
			}
			return collision.Transform{}, false
		}
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithGameObject(10),
			collision.WithHalfExtents(1, 1, 1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(2.4, 0, 0),
			collision.WithRadius(0.5),
		)

		c.Prepare(lookup)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.InDelta(float32(0.1), events[0].Depth, 1e-6)
		suite.assertVec3([3]float32{1, 0, 0}, events[0].Normal)
	})

	suite.Run("bound box follows the bound transform rotation", func() {
		c := collision.NewCollision()
		tf := collision.Transform{
			Position: [3]float32{0, 0, 0},
			Rotation: [3]float32{0, 0, math.Pi / 2},
			Scale:    [3]float32{1, 1, 1},
		}
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return tf, true
			}
			return collision.Transform{}, false
		}
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithGameObject(10),
			collision.WithHalfExtents(2, 1, 1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(1.4, 0, 0),
			collision.WithRadius(0.5),
		)

		c.Prepare(lookup)
		events := c.TakeOverlapEvents()

		suite.Len(events, 1)
		suite.InDelta(float32(0.1), events[0].Depth, 1e-4)
	})

	suite.Run("bound shape with missing bound transform is skipped", func() {
		c := collision.NewCollision()
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(10),
			collision.WithRadius(0.5),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(0.5),
		)

		c.Prepare(func(uint64) (collision.Transform, bool) { return collision.Transform{}, false })
		suite.Nil(c.TakeOverlapEvents())

		v, ok := c.BoundingShape(id)
		suite.True(ok)
		suite.True(v.Enabled)
	})
}

func (suite *collisionTest) TestSnapshot() {
	suite.Run("snapshot reports the registered bounding shape count", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(collision.WithShapeType(collision.ShapeTypeSphere), collision.WithRadius(1))
		c.AddBoundingShape(collision.WithShapeType(collision.ShapeTypeBox), collision.WithHalfExtents(1, 1, 1))
		c.AddBoundingShape(collision.WithShapeType(collision.ShapeTypeSphere), collision.WithRadius(2))

		snap := c.Snapshot()
		suite.Equal(3, snap["boundingShapeCount"])
		_, ok := snap["pendingEventCount"]
		suite.True(ok)
	})

	suite.Run("snapshot reports pending event count after prepare", func() {
		c := collision.NewCollision()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0.5, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil)
		snap := c.Snapshot()
		suite.Equal(1, snap["pendingEventCount"])
	})
}

// assertVec3 asserts that actual matches expected component-wise within the
// default single-precision epsilon.
func (suite *collisionTest) assertVec3(expected, actual [3]float32) {
	for i := range expected {
		suite.InDelta(expected[i], actual[i], 1e-6)
	}
}
