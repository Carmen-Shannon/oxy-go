package collision

import (
	"testing"

	"github.com/stretchr/testify/suite"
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
