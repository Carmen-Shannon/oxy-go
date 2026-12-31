package common

func (suite *commonTest) TestEulerToQuaternionMatchesRotationBasis() {
	suite.Run("multi-axis euler angles match the rotation basis", func() {
		assertQuatMatchesRotationBasis(suite, [3]float32{0.3, -0.7, 1.1})
	})

	suite.Run("another multi-axis euler combination matches the rotation basis", func() {
		assertQuatMatchesRotationBasis(suite, [3]float32{-1.2, 0.8, 2.5})
	})

	suite.Run("identity euler angles match the rotation basis", func() {
		assertQuatMatchesRotationBasis(suite, [3]float32{0, 0, 0})
	})
}

// assertQuatMatchesRotationBasis converts euler angles to a quaternion, builds
// its column-major 4x4 matrix, and verifies the upper-left 3x3 matches
// RotationBasis within the default floating-point tolerance.
func assertQuatMatchesRotationBasis(suite *commonTest, euler [3]float32) {
	q := EulerToQuaternion(euler)
	m := QuatToMat4(q)
	basis := RotationBasis(euler[0], euler[1], euler[2])
	for c := 0; c < 3; c++ {
		for r := 0; r < 3; r++ {
			suite.InDelta(float64(basis[c][r]), float64(m[c*4+r]), 1e-6)
		}
	}
}
