package light

import (
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
)

func TestRunLightImplTests(t *testing.T) {
	suite.Run(t, new(lightImplTest))
}

type lightImplTest struct {
	suite.Suite
}

func (suite *lightImplTest) TestNormalize3() {
	suite.Run("should return a zero vector when the input length is zero", func() {
		result := common.Normalize3([3]float32{0, 0, 0})
		suite.Equal([3]float32{0, 0, 0}, result)
	})

	suite.Run("should return a unit vector for a non-zero input", func() {
		result := common.Normalize3([3]float32{3, 4, 0})
		suite.InDelta(float64(float32(3.0/5.0)), float64(result[0]), 1e-6)
		suite.InDelta(float64(float32(4.0/5.0)), float64(result[1]), 1e-6)
		suite.InDelta(0.0, float64(result[2]), 1e-6)
	})

	suite.Run("should return a unit vector for a negative input", func() {
		result := common.Normalize3([3]float32{-1, 0, 0})
		suite.Equal([3]float32{-1, 0, 0}, result)
	})
}

func (suite *lightImplTest) TestDegFromCos() {
	suite.Run("should clamp cosines below negative one to 180 degrees", func() {
		result := degFromCos(-2)
		suite.InDelta(180.0, float64(result), 1e-6)
	})

	suite.Run("should clamp cosines above one to 0 degrees", func() {
		result := degFromCos(2)
		suite.InDelta(0.0, float64(result), 1e-6)
	})

	suite.Run("should convert an in-range cosine to degrees", func() {
		result := degFromCos(0.5)
		suite.InDelta(60.0, float64(result), 1e-6)
	})
}
