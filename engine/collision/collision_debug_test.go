package collision_test

import (
	"math"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
)

type collisionDebugTest struct {
	suite.Suite
}

func TestCollisionDebug(t *testing.T) {
	suite.Run(t, new(collisionDebugTest))
}

// newDebug returns a fresh collision system and its CollisionDebug facade.
func (suite *collisionDebugTest) newDebug() (collision.Collision, collision.CollisionDebug) {
	c := collision.NewCollision()
	d, ok := c.(collision.CollisionDebug)
	suite.True(ok)
	return c, d
}

func (suite *collisionDebugTest) TestResolvedBoundingShapes() {
	suite.Run("returns an empty non-nil slice before the first prepare", func() {
		_, d := suite.newDebug()

		shapes := d.ResolvedBoundingShapes()

		suite.NotNil(shapes)
		suite.Empty(shapes)
	})

	suite.Run("object-bound box resolves world center basis extents and aabb", func() {
		c, d := suite.newDebug()
		tf := collision.Transform{
			Position: [3]float32{3, -2, 5},
			Rotation: [3]float32{0.2, -0.3, 0.5},
			Scale:    [3]float32{2, 3, 4},
		}
		half := [3]float32{0.5, 1, 1.5}
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return tf, true
			}
			return collision.Transform{}, false
		}
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithGameObject(10),
			collision.WithHalfExtents(half[0], half[1], half[2]),
		)

		var parent [16]float32
		common.BuildModelMatrix(parent[:], tf.Position[0], tf.Position[1], tf.Position[2], tf.Rotation[0], tf.Rotation[1], tf.Rotation[2], tf.Scale[0], tf.Scale[1], tf.Scale[2])
		combined := composeWorldMatrix(parent, [3]float32{}, [3]float32{})
		expBasis, expScale := matrixBasisScale(combined)
		expCenter := [3]float32{combined[12], combined[13], combined[14]}
		expExtents := [3]float32{half[0] * expScale[0], half[1] * expScale[1], half[2] * expScale[2]}

		c.Prepare(lookup, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		got := shapes[0]
		suite.Equal(id, got.ID)
		suite.Equal(collision.ShapeTypeBox, got.Shape)
		suite.assertVec3(expCenter, got.Center)
		suite.assertMat3(expBasis, got.Basis)
		suite.assertVec3(expExtents, got.Extents)
		suite.assertAABB(boxWorldAABB(expCenter, expBasis, expExtents), got.WorldAABB)
	})

	suite.Run("bone-bound shape composes the bone world matrix with the local offset", func() {
		c, d := suite.newDebug()
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return collision.Transform{}, true
			}
			return collision.Transform{}, false
		}
		bm := boneMatrix([3]float32{4, -1, 2}, [3]float32{0.3, -0.2, 0.1}, [3]float32{2, 3, 4})
		boneLookup := func(objectID uint64, boneIndex int32) ([16]float32, bool) {
			if objectID == 10 && boneIndex == 0 {
				return bm, true
			}
			return [16]float32{}, false
		}
		localPos := [3]float32{1, 2, 3}
		half := [3]float32{0.5, 1, 1.5}
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithGameObject(10),
			collision.WithBone(0),
			collision.WithPosition(localPos[0], localPos[1], localPos[2]),
			collision.WithHalfExtents(half[0], half[1], half[2]),
		)

		combined := composeWorldMatrix(bm, localPos, [3]float32{})
		expBasis, expScale := matrixBasisScale(combined)
		expCenter := [3]float32{combined[12], combined[13], combined[14]}
		expExtents := [3]float32{half[0] * expScale[0], half[1] * expScale[1], half[2] * expScale[2]}

		c.Prepare(lookup, boneLookup)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		got := shapes[0]
		suite.Equal(id, got.ID)
		suite.assertVec3(expCenter, got.Center)
		suite.assertMat3(expBasis, got.Basis)
		suite.assertVec3(expExtents, got.Extents)
		suite.assertAABB(boxWorldAABB(expCenter, expBasis, expExtents), got.WorldAABB)
	})

	suite.Run("unbound box uses position rotation basis and half extents directly", func() {
		c, d := suite.newDebug()
		pos := [3]float32{1, -2, 3}
		rot := [3]float32{0.1, 0.2, 0.3}
		half := [3]float32{1, 2, 3}
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(pos[0], pos[1], pos[2]),
			collision.WithRotation(rot[0], rot[1], rot[2]),
			collision.WithHalfExtents(half[0], half[1], half[2]),
		)

		c.Prepare(nil, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		got := shapes[0]
		suite.Equal(id, got.ID)
		suite.Equal(collision.ShapeTypeBox, got.Shape)
		suite.assertVec3(pos, got.Center)
		expBasis := common.RotationBasis(rot[0], rot[1], rot[2])
		suite.assertMat3(expBasis, got.Basis)
		suite.assertVec3(half, got.Extents)
		suite.assertAABB(boxWorldAABB(pos, expBasis, half), got.WorldAABB)
	})

	suite.Run("unbound sphere uses position rotation basis and radius directly", func() {
		c, d := suite.newDebug()
		pos := [3]float32{-4, 2, 1}
		rot := [3]float32{-0.2, 0.4, 0.7}
		radius := float32(1.5)
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(pos[0], pos[1], pos[2]),
			collision.WithRotation(rot[0], rot[1], rot[2]),
			collision.WithRadius(radius),
		)

		c.Prepare(nil, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		got := shapes[0]
		suite.Equal(id, got.ID)
		suite.Equal(collision.ShapeTypeSphere, got.Shape)
		suite.assertVec3(pos, got.Center)
		suite.assertMat3(common.RotationBasis(rot[0], rot[1], rot[2]), got.Basis)
		suite.InDelta(radius, got.Radius, 1e-6)
		suite.assertAABB(sphereWorldAABB(pos, radius), got.WorldAABB)
	})

	suite.Run("object-bound sphere radius is scaled by the largest world axis scale", func() {
		c, d := suite.newDebug()
		tf := collision.Transform{
			Position: [3]float32{1, 2, 3},
			Scale:    [3]float32{2, 3, 4},
		}
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return tf, true
			}
			return collision.Transform{}, false
		}
		radius := float32(0.5)
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(10),
			collision.WithRadius(radius),
		)

		c.Prepare(lookup, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		got := shapes[0]
		suite.Equal(id, got.ID)
		suite.assertVec3([3]float32{1, 2, 3}, got.Center)
		suite.InDelta(float32(2), got.Radius, 1e-6)
		suite.assertAABB(sphereWorldAABB([3]float32{1, 2, 3}, 2), got.WorldAABB)
	})

	suite.Run("authored-disabled shape is omitted while enabled shapes are returned", func() {
		c, d := suite.newDebug()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
			collision.WithEnabled(false),
		)
		enabled := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(5, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(nil, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		suite.Equal(enabled, shapes[0].ID)
	})

	suite.Run("shape whose object lookup returns false is omitted", func() {
		c, d := suite.newDebug()
		lookup := func(id uint64) (collision.Transform, bool) {
			return collision.Transform{}, false
		}
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(99),
			collision.WithRadius(1),
		)
		valid := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(lookup, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		suite.Equal(valid, shapes[0].ID)
	})

	suite.Run("shape whose bone lookup returns false is omitted", func() {
		c, d := suite.newDebug()
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return collision.Transform{}, true
			}
			return collision.Transform{}, false
		}
		boneLookup := func(objectID uint64, boneIndex int32) ([16]float32, bool) {
			return [16]float32{}, false
		}
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(10),
			collision.WithBone(0),
			collision.WithRadius(1),
		)
		valid := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(lookup, boneLookup)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		suite.Equal(valid, shapes[0].ID)
	})

	suite.Run("shape with a degenerate object scale is omitted", func() {
		c, d := suite.newDebug()
		lookup := func(id uint64) (collision.Transform, bool) {
			if id == 10 {
				return collision.Transform{Scale: [3]float32{0, 0, 0}}, true
			}
			return collision.Transform{}, false
		}
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithGameObject(10),
			collision.WithHalfExtents(1, 1, 1),
		)
		valid := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)

		c.Prepare(lookup, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		suite.Equal(valid, shapes[0].ID)
	})

	suite.Run("mutating a returned slice does not affect later calls", func() {
		c, d := suite.newDebug()
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(1, 2, 3),
			collision.WithRadius(1),
		)
		c.Prepare(nil, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 1)
		shapes[0].ID = 999
		shapes[0].Center = [3]float32{99, 99, 99}

		again := d.ResolvedBoundingShapes()
		suite.Len(again, 1)
		suite.Equal(id, again[0].ID)
		suite.assertVec3([3]float32{1, 2, 3}, again[0].Center)
	})

	suite.Run("values returned before a second prepare are not mutated by it", func() {
		c, d := suite.newDebug()
		id := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(10),
			collision.WithRadius(1),
		)
		lookupA := func(objectID uint64) (collision.Transform, bool) {
			return collision.Transform{Position: [3]float32{1, 0, 0}, Scale: [3]float32{1, 1, 1}}, true
		}
		lookupB := func(objectID uint64) (collision.Transform, bool) {
			return collision.Transform{Position: [3]float32{50, 0, 0}, Scale: [3]float32{1, 1, 1}}, true
		}

		c.Prepare(lookupA, nil)
		before := d.ResolvedBoundingShapes()
		suite.Len(before, 1)
		suite.assertVec3([3]float32{1, 0, 0}, before[0].Center)

		c.Prepare(lookupB, nil)

		after := d.ResolvedBoundingShapes()
		suite.assertVec3([3]float32{1, 0, 0}, before[0].Center)
		suite.Len(after, 1)
		suite.Equal(id, after[0].ID)
		suite.assertVec3([3]float32{50, 0, 0}, after[0].Center)
	})

	suite.Run("shapes are returned in registration order", func() {
		c, d := suite.newDebug()
		a := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(0, 0, 0),
			collision.WithRadius(1),
		)
		b := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithPosition(10, 0, 0),
			collision.WithHalfExtents(1, 1, 1),
		)
		third := c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithPosition(-10, 0, 0),
			collision.WithRadius(2),
		)

		c.Prepare(nil, nil)

		shapes := d.ResolvedBoundingShapes()
		suite.Len(shapes, 3)
		suite.Equal(a, shapes[0].ID)
		suite.Equal(b, shapes[1].ID)
		suite.Equal(third, shapes[2].ID)
	})
}

func (suite *collisionDebugTest) TestResolvedBoundingShapesConcurrent() {
	suite.Run("concurrent prepare and resolved reads do not race", func() {
		c, d := suite.newDebug()
		c.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeSphere),
			collision.WithGameObject(10),
			collision.WithRadius(1),
		)
		lookup := func(id uint64) (collision.Transform, bool) {
			return collision.Transform{Position: [3]float32{1, 0, 0}, Scale: [3]float32{1, 1, 1}}, true
		}

		stop := make(chan struct{})
		var wg sync.WaitGroup

		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					c.Prepare(lookup, nil)
				}
			}
		}()

		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_ = d.ResolvedBoundingShapes()
				}
			}
		}()

		time.Sleep(50 * time.Millisecond)
		close(stop)
		wg.Wait()
	})
}

// composeWorldMatrix mirrors the collision system's Prepare composition: it
// multiplies the column-major parent matrix (object or bone world matrix) by the
// shape's local T*R matrix built with unit scale.
func composeWorldMatrix(parent [16]float32, localPos, localRot [3]float32) [16]float32 {
	var local [16]float32
	common.BuildModelMatrix(local[:], localPos[0], localPos[1], localPos[2], localRot[0], localRot[1], localRot[2], 1, 1, 1)
	var out [16]float32
	common.Mul4(out[:], parent[:], local[:])
	return out
}

// matrixBasisScale mirrors the collision system's normalizedBasis extraction:
// basis[i] is the normalized world image of local axis i and scale[i] is the
// length of that matrix column.
func matrixBasisScale(m [16]float32) (basis [3][3]float32, scale [3]float32) {
	for i := 0; i < 3; i++ {
		col := [3]float32{m[i*4], m[i*4+1], m[i*4+2]}
		length := float32(math.Sqrt(float64(col[0]*col[0] + col[1]*col[1] + col[2]*col[2])))
		scale[i] = length
		basis[i] = [3]float32{col[0] / length, col[1] / length, col[2] / length}
	}
	return basis, scale
}

// boxWorldAABB mirrors the collision system's world-space AABB projection for a
// box: for each world axis the projected half-extent is the sum of
// |basis[i][axis]|*extents[i] over the three local axes.
func boxWorldAABB(center [3]float32, basis [3][3]float32, extents [3]float32) [6]float32 {
	var e [3]float32
	for axis := 0; axis < 3; axis++ {
		e[axis] = abs32(basis[0][axis])*extents[0] +
			abs32(basis[1][axis])*extents[1] +
			abs32(basis[2][axis])*extents[2]
	}
	return [6]float32{
		center[0] - e[0], center[1] - e[1], center[2] - e[2],
		center[0] + e[0], center[1] + e[1], center[2] + e[2],
	}
}

// sphereWorldAABB mirrors the collision system's world-space AABB for a sphere.
func sphereWorldAABB(center [3]float32, radius float32) [6]float32 {
	return [6]float32{
		center[0] - radius, center[1] - radius, center[2] - radius,
		center[0] + radius, center[1] + radius, center[2] + radius,
	}
}

// abs32 returns the absolute value of a float32.
func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// assertVec3 asserts that actual matches expected component-wise within the
// default single-precision epsilon.
func (suite *collisionDebugTest) assertVec3(expected, actual [3]float32) {
	for i := range expected {
		suite.InDelta(expected[i], actual[i], 1e-6)
	}
}

// assertMat3 asserts that actual matches expected component-wise within the
// default single-precision epsilon.
func (suite *collisionDebugTest) assertMat3(expected, actual [3][3]float32) {
	for i := range expected {
		suite.assertVec3(expected[i], actual[i])
	}
}

// assertAABB asserts that actual matches expected component-wise within the
// default single-precision epsilon.
func (suite *collisionDebugTest) assertAABB(expected, actual [6]float32) {
	for i := range expected {
		suite.InDelta(expected[i], actual[i], 1e-6)
	}
}
