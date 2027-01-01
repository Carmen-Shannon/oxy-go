package collision

import (
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
)

type collisionImplTest struct {
	suite.Suite
}

func TestCollisionImpl(t *testing.T) {
	suite.Run(t, new(collisionImplTest))
}

func (suite *collisionImplTest) TestOverlapPair() {
	suite.Run("unknown shape type yields a zero event and false", func() {
		a := &boundingShapeState{BoundingShape: BoundingShape{ID: 1}}
		b := &boundingShapeState{BoundingShape: BoundingShape{ID: 2}}

		ev, ok := overlapPair(a, b)

		suite.False(ok)
		suite.Equal(OverlapEvent{}, ev)
	})
}

func (suite *collisionImplTest) TestBoxBoxOverlap() {
	suite.Run("zero basis boxes yield a zero event and false", func() {
		a := &boundingShapeState{
			BoundingShape: BoundingShape{ID: 1, Shape: ShapeTypeBox},
			extents:       [3]float32{1, 1, 1},
		}
		b := &boundingShapeState{
			BoundingShape: BoundingShape{ID: 2, Shape: ShapeTypeBox},
			extents:       [3]float32{1, 1, 1},
		}

		ev, ok := boxBoxOverlap(a, b)

		suite.False(ok)
		suite.Equal(OverlapEvent{}, ev)
	})
}

func (suite *collisionImplTest) TestNormalizedBasis() {
	suite.Run("identity matrix yields the axis basis and unit scale", func() {
		basis, scale, ok := normalizedBasis(common.Identity4())

		suite.True(ok)
		suite.Equal([3]float32{1, 0, 0}, basis[0])
		suite.Equal([3]float32{0, 1, 0}, basis[1])
		suite.Equal([3]float32{0, 0, 1}, basis[2])
		suite.Equal([3]float32{1, 1, 1}, scale)
	})

	suite.Run("scaled matrix yields extracted scale and a normalized basis", func() {
		m := common.Identity4()
		m[0] = 2
		m[5] = 3
		m[10] = 4

		basis, scale, ok := normalizedBasis(m)

		suite.True(ok)
		suite.Equal([3]float32{1, 0, 0}, basis[0])
		suite.Equal([3]float32{0, 1, 0}, basis[1])
		suite.Equal([3]float32{0, 0, 1}, basis[2])
		suite.Equal([3]float32{2, 3, 4}, scale)
	})

	suite.Run("all zero matrix returns false", func() {
		_, _, ok := normalizedBasis([16]float32{})

		suite.False(ok)
	})

	suite.Run("a single degenerate column returns false", func() {
		m := common.Identity4()
		m[0], m[1], m[2] = 0, 0, 0

		_, _, ok := normalizedBasis(m)

		suite.False(ok)
	})

	suite.Run("negative scale flips the basis and reports a positive scale", func() {
		m := common.Identity4()
		m[0] = -2

		basis, scale, ok := normalizedBasis(m)

		suite.True(ok)
		suite.Equal([3]float32{-1, 0, 0}, basis[0])
		suite.Equal([3]float32{2, 1, 1}, scale)
	})
}

func (suite *collisionImplTest) TestResolveFromWorldMatrix() {
	suite.Run("center extents and radius are extracted from the world matrix", func() {
		v := &boundingShapeState{BoundingShape: BoundingShape{
			Shape:       ShapeTypeBox,
			HalfExtents: [3]float32{1, 2, 3},
			Radius:      5,
		}}
		m := common.Identity4()
		m[0] = 2
		m[5] = 2
		m[10] = 2
		m[12], m[13], m[14] = 7, 8, 9

		ok := resolveFromWorldMatrix(v, m)

		suite.True(ok)
		suite.Equal([3]float32{7, 8, 9}, v.center)
		suite.Equal([3]float32{2, 4, 6}, v.extents)
		suite.InDelta(float32(10), v.radius, 1e-6)
	})

	suite.Run("radius uses the largest column scale", func() {
		v := &boundingShapeState{BoundingShape: BoundingShape{
			Shape:       ShapeTypeSphere,
			HalfExtents: [3]float32{1, 1, 1},
			Radius:      5,
		}}
		m := common.Identity4()
		m[0] = 1
		m[5] = 2
		m[10] = 4

		ok := resolveFromWorldMatrix(v, m)

		suite.True(ok)
		suite.InDelta(float32(20), v.radius, 1e-6)
	})

	suite.Run("degenerate matrix returns false and leaves the shape untouched", func() {
		v := &boundingShapeState{BoundingShape: BoundingShape{Shape: ShapeTypeSphere, Radius: 5}}
		v.center = [3]float32{1, 2, 3}

		ok := resolveFromWorldMatrix(v, [16]float32{})

		suite.False(ok)
		suite.Equal([3]float32{1, 2, 3}, v.center)
	})
}

func (suite *collisionImplTest) TestComposeLocalMatrix() {
	suite.Run("composed matrix matches build model matrix with unit scale", func() {
		v := &boundingShapeState{BoundingShape: BoundingShape{
			Position: [3]float32{1, 2, 3},
			Rotation: [3]float32{0.1, 0.2, 0.3},
		}}
		var expected [16]float32
		common.BuildModelMatrix(expected[:], 1, 2, 3, 0.1, 0.2, 0.3, 1, 1, 1)

		got := composeLocalMatrix(v)

		suite.Equal(expected, got)
	})
}

func (suite *collisionImplTest) TestBuildEdgeNotifications() {
	ev12 := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2, Depth: 0.5}
	ev34 := OverlapEvent{BoundingShapeA: 3, BoundingShapeB: 4, Depth: 0.6}

	suite.Run("enters fire for pairs only in the current map", func() {
		notifications := buildEdgeNotifications(nil, map[[2]uint64]OverlapEvent{{1, 2}: ev12})

		suite.Len(notifications, 1)
		suite.Equal(EventPhaseEnter, notifications[0].Phase)
		suite.Equal(ev12, notifications[0].Event)
	})

	suite.Run("exits fire for pairs only in the previous map", func() {
		notifications := buildEdgeNotifications(map[[2]uint64]OverlapEvent{{1, 2}: ev12}, nil)

		suite.Len(notifications, 1)
		suite.Equal(EventPhaseExit, notifications[0].Phase)
		suite.Equal(ev12, notifications[0].Event)
	})

	suite.Run("persistent pairs emit nothing", func() {
		notifications := buildEdgeNotifications(
			map[[2]uint64]OverlapEvent{{1, 2}: ev12},
			map[[2]uint64]OverlapEvent{{1, 2}: ev12},
		)

		suite.Empty(notifications)
	})

	suite.Run("nil maps behave as empty", func() {
		suite.Empty(buildEdgeNotifications(nil, nil))
	})

	suite.Run("exits fire before enters and each group is sorted by the normalized key", func() {
		ev14 := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 4}
		ev23 := OverlapEvent{BoundingShapeA: 2, BoundingShapeB: 3}
		notifications := buildEdgeNotifications(
			map[[2]uint64]OverlapEvent{{1, 2}: ev12, {3, 4}: ev34},
			map[[2]uint64]OverlapEvent{{1, 4}: ev14, {2, 3}: ev23},
		)

		suite.Len(notifications, 4)
		suite.Equal(EventPhaseExit, notifications[0].Phase)
		suite.Equal(ev12, notifications[0].Event)
		suite.Equal(EventPhaseExit, notifications[1].Phase)
		suite.Equal(ev34, notifications[1].Event)
		suite.Equal(EventPhaseEnter, notifications[2].Phase)
		suite.Equal(ev14, notifications[2].Event)
		suite.Equal(EventPhaseEnter, notifications[3].Phase)
		suite.Equal(ev23, notifications[3].Event)
	})

	suite.Run("exit payload comes from the previous map and enter payload from the current map", func() {
		prevEv := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2, Depth: 1}
		currEv := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2, Depth: 2}
		notifications := buildEdgeNotifications(
			map[[2]uint64]OverlapEvent{{1, 2}: prevEv},
			map[[2]uint64]OverlapEvent{{3, 4}: currEv},
		)

		suite.Len(notifications, 2)
		suite.Equal(EventPhaseExit, notifications[0].Phase)
		suite.Equal(prevEv, notifications[0].Event)
		suite.Equal(EventPhaseEnter, notifications[1].Phase)
		suite.Equal(currEv, notifications[1].Event)
	})

	suite.Run("exit and enter groups tie-break on the second key element", func() {
		ev12 := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}
		ev13 := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 3}
		ev14 := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 4}
		ev15 := OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 5}
		notifications := buildEdgeNotifications(
			map[[2]uint64]OverlapEvent{{1, 2}: ev12, {1, 3}: ev13},
			map[[2]uint64]OverlapEvent{{1, 4}: ev14, {1, 5}: ev15},
		)

		suite.Len(notifications, 4)
		suite.Equal(EventPhaseExit, notifications[0].Phase)
		suite.Equal(ev12, notifications[0].Event)
		suite.Equal(EventPhaseExit, notifications[1].Phase)
		suite.Equal(ev13, notifications[1].Event)
		suite.Equal(EventPhaseEnter, notifications[2].Phase)
		suite.Equal(ev14, notifications[2].Event)
		suite.Equal(EventPhaseEnter, notifications[3].Phase)
		suite.Equal(ev15, notifications[3].Event)
	})
}

func (suite *collisionImplTest) TestOverlapHandlerRegistry() {
	suite.Run("registering appends and unsubscribing removes by identity", func() {
		c := NewCollision().(*collisionImpl)
		unsub1 := c.OnOverlapEvent(func(OverlapNotification) {})
		unsub2 := c.OnOverlapEvent(func(OverlapNotification) {})

		suite.Equal(2, c.overlapHandlers.Len())

		unsub1()
		suite.Equal(1, c.overlapHandlers.Len())

		unsub2()
		suite.Equal(0, c.overlapHandlers.Len())
	})

	suite.Run("unsubscribe is idempotent", func() {
		c := NewCollision().(*collisionImpl)
		unsub := c.OnOverlapEvent(func(OverlapNotification) {})

		suite.Equal(1, c.overlapHandlers.Len())

		unsub()
		unsub()
		unsub()

		suite.Equal(0, c.overlapHandlers.Len())
	})
}
