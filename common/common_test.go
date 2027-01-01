package common

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/suite"
)

func TestRunCommonTests(t *testing.T) {
	suite.Run(t, new(commonTest))
}

type commonTest struct {
	suite.Suite
}

func (suite *commonTest) TestDelegate() {
	suite.Run("should set delegate", func() {
		type dummyInterface interface {
			Delegate[dummyInterface]
		}
		type dummyImpl struct {
			DelegateImpl[dummyInterface]
		}
		d := &dummyImpl{}
		d.Delegate = d
		d.SetDelegate(d)
		suite.NotNil(d.Delegate)
	})
}

func (suite *commonTest) TestFrustum() {
	suite.Run("should return a Frustum from a view projection matrix", func() {
		viewProj := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}
		frustum := ExtractFrustumFromMatrix(viewProj)
		suite.NotEmpty(frustum)
	})

	suite.Run("IntersectSphere returns true for a sphere inside the frustum", func() {
		view := make([]float32, 16)
		proj := make([]float32, 16)
		vp := make([]float32, 16)
		LookAt(view, 0, 0, 5, 0, 0, 0, 0, 1, 0)
		Perspective(proj, float32(math.Pi/2), 1.0, 0.1, 100.0)
		Mul4(vp, proj, view)
		f := ExtractFrustumFromMatrix(vp)
		suite.True(f.IntersectSphere([3]float32{0, 0, 0}, 1.0))
	})

	suite.Run("IntersectSphere returns false for a sphere behind the camera", func() {
		view := make([]float32, 16)
		proj := make([]float32, 16)
		vp := make([]float32, 16)
		LookAt(view, 0, 0, 5, 0, 0, 0, 0, 1, 0)
		Perspective(proj, float32(math.Pi/2), 1.0, 0.1, 100.0)
		Mul4(vp, proj, view)
		f := ExtractFrustumFromMatrix(vp)
		suite.False(f.IntersectSphere([3]float32{0, 0, 1000}, 0.1))
	})

	suite.Run("IntersectAABB returns true for an AABB inside the frustum", func() {
		view := make([]float32, 16)
		proj := make([]float32, 16)
		vp := make([]float32, 16)
		LookAt(view, 0, 0, 5, 0, 0, 0, 0, 1, 0)
		Perspective(proj, float32(math.Pi/2), 1.0, 0.1, 100.0)
		Mul4(vp, proj, view)
		f := ExtractFrustumFromMatrix(vp)
		suite.True(f.IntersectAABB([3]float32{-1, -1, -1}, [3]float32{1, 1, 1}))
	})

	suite.Run("IntersectAABB returns false for an AABB entirely behind the camera", func() {
		view := make([]float32, 16)
		proj := make([]float32, 16)
		vp := make([]float32, 16)
		LookAt(view, 0, 0, 5, 0, 0, 0, 0, 1, 0)
		Perspective(proj, float32(math.Pi/2), 1.0, 0.1, 100.0)
		Mul4(vp, proj, view)
		f := ExtractFrustumFromMatrix(vp)
		suite.False(f.IntersectAABB([3]float32{0, 0, 1000}, [3]float32{1, 1, 1001}))
	})
}

func (suite *commonTest) TestMath() {
	type testStruct struct {
		A int
		B float32
	}

	suite.Run("should reset a 4x4 matrix to the identity matrix with column-major order", func() {
		m := make([]float32, 16)
		Identity(m)
		expected := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}
		suite.Equal(expected, m)
	})

	suite.Run("should convert a slice of any type to a byte slice", func() {
		data := []testStruct{
			{A: 1, B: 2.5},
			{A: 3, B: 4.5},
		}
		bytes := SliceToBytes(data)
		suite.NotNil(bytes)
		suite.Equal(len(data)*int(unsafe.Sizeof(testStruct{})), len(bytes))
	})

	suite.Run("should return nil when converting an empty slice to bytes", func() {
		var data []testStruct
		bytes := SliceToBytes(data)
		suite.Nil(bytes)
	})

	suite.Run("should convert a struct of any type to a byte slice", func() {
		v := testStruct{A: 1, B: 2.5}
		bytes := StructToBytes(&v)
		suite.NotNil(bytes)
		suite.Equal(int(unsafe.Sizeof(testStruct{})), len(bytes))
	})

	suite.Run("should multiply two 4x4 matrices in column-major order", func() {
		a := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}
		b := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			1, 2, 3, 1,
		}
		out := make([]float32, 16)
		Mul4(out, a, b)
		expected := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			1, 2, 3, 1,
		}
		suite.Equal(expected, out)
	})

	suite.Run("should produce a perspective projection matrix", func() {
		fovY := float32(math.Pi / 2)
		aspect := float32(1.0)
		near := float32(1.0)
		far := float32(10.0)
		out := make([]float32, 16)
		Perspective(out, fovY, aspect, near, far)
		expected := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, float32(-10.0 / 9.0), -1,
			0, 0, float32(-10.0 / 9.0), 0,
		}
		for i := range expected {
			suite.InDelta(expected[i], out[i], 1e-5)
		}
	})

	suite.Run("should produce a model matrix with translation and no rotation", func() {
		out := make([]float32, 16)
		BuildModelMatrix(out, 2, 3, 4, 0, 0, 0, 1, 1, 1)
		expected := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			2, 3, 4, 1,
		}
		for i := range expected {
			suite.InDelta(expected[i], out[i], 1e-5)
		}
	})

	suite.Run("should invert the identity matrix to itself", func() {
		m := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}
		out := make([]float32, 16)
		ok := Invert4(out, m)
		suite.Equal(true, ok)
		expected := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}
		for i := range expected {
			suite.InDelta(expected[i], out[i], 1e-5)
		}
	})

	suite.Run("should return false for a singular matrix", func() {
		m := make([]float32, 16)
		out := make([]float32, 16)
		ok := Invert4(out, m)
		suite.Equal(false, ok)
		expected := make([]float32, 16)
		for i := range expected {
			suite.InDelta(expected[i], out[i], 1e-5)
		}
	})

	suite.Run("should produce a view matrix looking along the negative Z axis", func() {
		out := make([]float32, 16)
		LookAt(out, 0, 0, 5, 0, 0, 0, 0, 1, 0)
		expected := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, -5, 1,
		}
		for i := range expected {
			suite.InDelta(expected[i], out[i], 1e-5)
		}
	})

	suite.Run("should not panic when eye equals center (zero-length z vector)", func() {
		out := make([]float32, 16)
		suite.NotPanics(func() {
			LookAt(out, 0, 0, 0, 0, 0, 0, 0, 1, 0)
		})
		suite.Equal(float32(1), out[15])
	})

	suite.Run("should invert the 3x3 identity matrix to itself", func() {
		m := [9]float32{1, 0, 0, 0, 1, 0, 0, 0, 1}
		result, ok := Invert3x3(m)
		suite.True(ok)
		expected := [9]float32{1, 0, 0, 0, 1, 0, 0, 0, 1}
		for i := range expected {
			suite.InDelta(expected[i], result[i], 1e-5)
		}
	})

	suite.Run("should return false for a singular 3x3 matrix", func() {
		m := [9]float32{}
		_, ok := Invert3x3(m)
		suite.False(ok)
	})
}

func (suite *commonTest) TestIdentity4() {
	suite.Run("should produce ones on the diagonal and zeros elsewhere", func() {
		m := Identity4()
		for i := 0; i < 16; i++ {
			if i%5 == 0 {
				suite.Equal(float32(1), m[i])
			} else {
				suite.Equal(float32(0), m[i])
			}
		}
	})
}

func (suite *commonTest) TestTransformPoint() {
	suite.Run("should leave the point unchanged for an identity matrix", func() {
		m := Identity4()
		result := TransformPoint(m[:], [3]float32{1, 2, 3})
		suite.Equal([3]float32{1, 2, 3}, result)
	})

	suite.Run("should apply translation from the fourth column", func() {
		m := Identity4()
		m[12], m[13], m[14] = 10, 20, 30
		result := TransformPoint(m[:], [3]float32{1, 2, 3})
		suite.Equal([3]float32{11, 22, 33}, result)
	})

	suite.Run("should apply rotation from the column vectors", func() {
		m := []float32{
			0, 1, 0, 0,
			-1, 0, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		}
		result := TransformPoint(m, [3]float32{1, 0, 0})
		suite.InDelta(float32(0), result[0], 1e-6)
		suite.InDelta(float32(1), result[1], 1e-6)
		suite.InDelta(float32(0), result[2], 1e-6)
	})

	suite.Run("should apply scale along the diagonal", func() {
		m := [16]float32{2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1}
		result := TransformPoint(m[:], [3]float32{1, 2, 3})
		suite.Equal([3]float32{2, 6, 12}, result)
	})
}

func (suite *commonTest) TestOrtho() {
	suite.Run("should produce the expected diagonal and depth terms for a symmetric frustum", func() {
		out := make([]float32, 16)
		Ortho(out, -1, 1, -1, 1, 0.1, 100.0)
		suite.InDelta(float32(1), out[0], 1e-6)
		suite.InDelta(float32(1), out[5], 1e-6)
		suite.InDelta(float32(-1.0/99.9), out[10], 1e-6)
		suite.InDelta(float32(0), out[12], 1e-6)
		suite.InDelta(float32(0), out[13], 1e-6)
		suite.InDelta(float32(-0.1/99.9), out[14], 1e-6)
		suite.InDelta(float32(1), out[15], 1e-6)
	})

	suite.Run("should map near to zero and far to one in clip space", func() {
		out := make([]float32, 16)
		Ortho(out, -1, 1, -1, 1, 0.1, 100.0)
		nearZ := out[10]*-0.1 + out[14]
		farZ := out[10]*-100.0 + out[14]
		suite.InDelta(float32(0), nearZ, 1e-6)
		suite.InDelta(float32(1), farZ, 1e-6)
	})

	suite.Run("should produce non-zero translation terms for an asymmetric frustum", func() {
		out := make([]float32, 16)
		Ortho(out, 0, 10, 0, 5, 1, 50)
		suite.InDelta(float32(-1), out[12], 1e-6)
		suite.InDelta(float32(-1), out[13], 1e-6)
	})
}

func (suite *commonTest) TestNormalize3() {
	suite.Run("should return a zero vector for a zero-length input", func() {
		result := Normalize3([3]float32{0, 0, 0})
		suite.Equal([3]float32{0, 0, 0}, result)
	})

	suite.Run("should return a unit vector for a non-zero input", func() {
		result := Normalize3([3]float32{3, 4, 0})
		suite.InDelta(float32(3.0/5.0), result[0], 1e-6)
		suite.InDelta(float32(4.0/5.0), result[1], 1e-6)
		suite.InDelta(float32(0), result[2], 1e-6)
	})

	suite.Run("should return a unit vector for a negative axis input", func() {
		result := Normalize3([3]float32{-1, 0, 0})
		suite.Equal([3]float32{-1, 0, 0}, result)
	})
}

func (suite *commonTest) TestAdd3() {
	suite.Run("should add component-wise", func() {
		result := Add3([3]float32{1, 2, 3}, [3]float32{4, 5, 6})
		suite.Equal([3]float32{5, 7, 9}, result)
	})
}

func (suite *commonTest) TestSub3() {
	suite.Run("should subtract component-wise", func() {
		result := Sub3([3]float32{1, 2, 3}, [3]float32{4, 5, 6})
		suite.Equal([3]float32{-3, -3, -3}, result)
	})
}

func (suite *commonTest) TestScale3() {
	suite.Run("should scale component-wise", func() {
		result := Scale3([3]float32{1, 2, 3}, 2)
		suite.Equal([3]float32{2, 4, 6}, result)
	})
}

func (suite *commonTest) TestNegate3() {
	suite.Run("should negate each component", func() {
		result := Negate3([3]float32{1, -2, 3})
		suite.Equal([3]float32{-1, 2, -3}, result)
	})
}

func (suite *commonTest) TestDot3() {
	suite.Run("should compute the dot product", func() {
		result := Dot3([3]float32{1, 2, 3}, [3]float32{4, 5, 6})
		suite.Equal(float32(32), result)
	})
}

func (suite *commonTest) TestCross3() {
	suite.Run("should compute the cross product", func() {
		result := Cross3([3]float32{1, 2, 3}, [3]float32{4, 5, 6})
		suite.Equal([3]float32{-3, 6, -3}, result)
	})
}

func (suite *commonTest) TestLength3() {
	suite.Run("should return zero for the zero vector", func() {
		result := Length3([3]float32{0, 0, 0})
		suite.Equal(float32(0), result)
	})

	suite.Run("should return the euclidean length of a known vector", func() {
		result := Length3([3]float32{3, 4, 0})
		suite.InDelta(float32(5), result, 1e-6)
	})
}

func (suite *commonTest) TestQuatToMat4() {
	suite.Run("should map the identity quaternion to the identity matrix", func() {
		m := QuatToMat4([4]float32{0, 0, 0, 1})
		for i := 0; i < 16; i++ {
			if i%5 == 0 {
				suite.InDelta(float32(1), m[i], 1e-6)
			} else {
				suite.InDelta(float32(0), m[i], 1e-6)
			}
		}
	})

	suite.Run("should map a 90 degree rotation around Z to the expected matrix", func() {
		m := QuatToMat4([4]float32{0, 0, 0.70710678, 0.70710678})
		suite.InDelta(float32(0), m[0], 1e-6)
		suite.InDelta(float32(1), m[1], 1e-6)
		suite.InDelta(float32(0), m[2], 1e-6)
		suite.InDelta(float32(-1), m[4], 1e-6)
		suite.InDelta(float32(0), m[5], 1e-6)
		suite.InDelta(float32(0), m[6], 1e-6)
		suite.InDelta(float32(0), m[8], 1e-6)
		suite.InDelta(float32(0), m[9], 1e-6)
		suite.InDelta(float32(1), m[10], 1e-6)
		suite.InDelta(float32(1), m[15], 1e-6)
	})

	suite.Run("should map a 90 degree rotation around Y to the expected matrix", func() {
		m := QuatToMat4([4]float32{0, 0.70710678, 0, 0.70710678})
		suite.InDelta(float32(0), m[0], 1e-6)
		suite.InDelta(float32(0), m[1], 1e-6)
		suite.InDelta(float32(-1), m[2], 1e-6)
		suite.InDelta(float32(0), m[4], 1e-6)
		suite.InDelta(float32(1), m[5], 1e-6)
		suite.InDelta(float32(0), m[6], 1e-6)
		suite.InDelta(float32(1), m[8], 1e-6)
		suite.InDelta(float32(0), m[9], 1e-6)
		suite.InDelta(float32(0), m[10], 1e-6)
		suite.InDelta(float32(1), m[15], 1e-6)
	})

	suite.Run("should map a 180 degree rotation around Y to the expected matrix", func() {
		m := QuatToMat4([4]float32{0, 1, 0, 0})
		suite.InDelta(float32(-1), m[0], 1e-6)
		suite.InDelta(float32(1), m[5], 1e-6)
		suite.InDelta(float32(-1), m[10], 1e-6)
		suite.InDelta(float32(1), m[15], 1e-6)
	})
}

func (suite *commonTest) TestMat3ToQuat() {
	suite.Run("should map the identity matrix to the identity quaternion", func() {
		q := Mat3ToQuat([9]float32{1, 0, 0, 0, 1, 0, 0, 0, 1})
		suite.InDelta(float32(0), q[0], 1e-6)
		suite.InDelta(float32(0), q[1], 1e-6)
		suite.InDelta(float32(0), q[2], 1e-6)
		suite.InDelta(float32(1), q[3], 1e-6)
	})

	suite.Run("should map a 90 degree rotation around Z to the expected quaternion", func() {
		q := Mat3ToQuat([9]float32{0, -1, 0, 1, 0, 0, 0, 0, 1})
		suite.InDelta(float32(0), q[0], 1e-6)
		suite.InDelta(float32(0), q[1], 1e-6)
		suite.InDelta(float32(0.70710678), q[2], 1e-6)
		suite.InDelta(float32(0.70710678), q[3], 1e-6)
	})

	suite.Run("should map a 90 degree rotation around X to the expected quaternion", func() {
		q := Mat3ToQuat([9]float32{1, 0, 0, 0, 0, -1, 0, 1, 0})
		suite.InDelta(float32(0.70710678), q[0], 1e-6)
		suite.InDelta(float32(0), q[1], 1e-6)
		suite.InDelta(float32(0), q[2], 1e-6)
		suite.InDelta(float32(0.70710678), q[3], 1e-6)
	})

	suite.Run("should map a 180 degree rotation around Y to the expected quaternion", func() {
		q := Mat3ToQuat([9]float32{-1, 0, 0, 0, 1, 0, 0, 0, -1})
		suite.InDelta(float32(0), q[0], 1e-6)
		suite.InDelta(float32(1), q[1], 1e-6)
		suite.InDelta(float32(0), q[2], 1e-6)
		suite.InDelta(float32(0), q[3], 1e-6)
	})

	suite.Run("should map a 180 degree rotation around X to the expected quaternion", func() {
		q := Mat3ToQuat([9]float32{1, 0, 0, 0, -1, 0, 0, 0, -1})
		suite.InDelta(float32(1), q[0], 1e-6)
		suite.InDelta(float32(0), q[1], 1e-6)
		suite.InDelta(float32(0), q[2], 1e-6)
		suite.InDelta(float32(0), q[3], 1e-6)
	})

	suite.Run("should map a 180 degree rotation around Z to the expected quaternion", func() {
		q := Mat3ToQuat([9]float32{-1, 0, 0, 0, -1, 0, 0, 0, 1})
		suite.InDelta(float32(0), q[0], 1e-6)
		suite.InDelta(float32(0), q[1], 1e-6)
		suite.InDelta(float32(1), q[2], 1e-6)
		suite.InDelta(float32(0), q[3], 1e-6)
	})
}

func (suite *commonTest) TestEulerToQuaternion() {
	suite.Run("zero angles returns identity quaternion", func() {
		got := EulerToQuaternion([3]float32{0, 0, 0})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(1.0, got[3], 1e-6)
	})

	suite.Run("90 degrees around X", func() {
		got := EulerToQuaternion([3]float32{math.Pi / 2, 0, 0})
		suite.InDelta(math.Sqrt2/2, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})

	suite.Run("90 degrees around Y", func() {
		got := EulerToQuaternion([3]float32{0, math.Pi / 2, 0})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})

	suite.Run("90 degrees around Z", func() {
		got := EulerToQuaternion([3]float32{0, 0, math.Pi / 2})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})
}

func (suite *commonTest) TestTransformAABB() {
	suite.Run("should translate without swapping for positive scale", func() {
		mn, mx := TransformAABB([3]float32{-1, -1, -1}, [3]float32{1, 1, 1}, [3]float32{2, 3, 4}, [3]float32{2, 2, 2})
		suite.InDelta(float32(0), mn[0], 1e-6)
		suite.InDelta(float32(4), mx[0], 1e-6)
		suite.InDelta(float32(1), mn[1], 1e-6)
		suite.InDelta(float32(5), mx[1], 1e-6)
		suite.InDelta(float32(2), mn[2], 1e-6)
		suite.InDelta(float32(6), mx[2], 1e-6)
	})

	suite.Run("should swap min and max for negative scale", func() {
		mn, mx := TransformAABB([3]float32{-1, -1, -1}, [3]float32{1, 1, 1}, [3]float32{0, 0, 0}, [3]float32{-2, -2, -2})
		suite.InDelta(float32(-2), mn[0], 1e-6)
		suite.InDelta(float32(2), mx[0], 1e-6)
		suite.InDelta(float32(-2), mn[1], 1e-6)
		suite.InDelta(float32(2), mx[1], 1e-6)
		suite.InDelta(float32(-2), mn[2], 1e-6)
		suite.InDelta(float32(2), mx[2], 1e-6)
	})
}

func (suite *commonTest) TestTypes() {
	img := image.NewRGBA(image.Rect(0, 0, 1, 1))
	img.SetRGBA(0, 0, color.RGBA{R: 255, G: 0, B: 128, A: 255})
	var buf bytes.Buffer
	err := png.Encode(&buf, img)
	suite.NoError(err)

	suite.Run("should decode an ImportedTexture into it's raw rgba pixel data with width and height", func() {
		tex := &ImportedTexture{
			Name: "test-texture",
			Data: buf.Bytes(),
		}

		pixels, width, height, err := tex.Decode()
		suite.NoError(err)
		suite.Equal(uint32(1), width)
		suite.Equal(uint32(1), height)
		suite.Equal(4, len(pixels))
		suite.Equal([]byte{255, 0, 128, 255}, pixels)
	})

	suite.Run("should decode an ImportedTexture from a file path into raw rgba pixel data with width and height", func() {
		tmpDir := suite.T().TempDir()
		path := filepath.Join(tmpDir, "test.png")
		err := os.WriteFile(path, buf.Bytes(), 0644)
		suite.NoError(err)

		tex := &ImportedTexture{
			Name: "test-texture",
			Path: path,
		}

		pixels, width, height, err := tex.Decode()
		suite.NoError(err)
		suite.Equal(uint32(1), width)
		suite.Equal(uint32(1), height)
		suite.Equal(4, len(pixels))
		suite.Equal([]byte{255, 0, 128, 255}, pixels)
	})

	suite.Run("should return an error when called with a nil ImportedTexture", func() {
		var tex *ImportedTexture
		_, _, _, err := tex.Decode()
		suite.ErrorContains(err, "texture is nil")
	})

	suite.Run("should return an error when the ImportedTexture data is invalid", func() {
		tex := &ImportedTexture{
			Name: "test-texture",
			Data: []byte{1, 2, 3, 4},
		}
		_, _, _, err := tex.Decode()
		suite.ErrorContains(err, "failed to decode embedded image")
	})

	suite.Run("should return an error when the ImportedTexture file path is invalid", func() {
		tex := &ImportedTexture{
			Name: "test-texture",
			Path: "nonexistent.png",
		}
		_, _, _, err := tex.Decode()
		suite.ErrorContains(err, "failed to read texture file")
	})

	suite.Run("should return an error when the ImportedTexture path is an invalid image", func() {
		tmpDir := suite.T().TempDir()
		path := filepath.Join(tmpDir, "invalid.png")
		err := os.WriteFile(path, []byte{1, 2, 3, 4}, 0644)
		suite.NoError(err)

		tex := &ImportedTexture{
			Name: "test-texture",
			Path: path,
		}
		_, _, _, err = tex.Decode()
		suite.ErrorContains(err, "failed to decode texture file")
	})

	suite.Run("should return an error when the ImportedTexture has neither data nor path", func() {
		tex := &ImportedTexture{
			Name: "test-texture",
		}
		_, _, _, err := tex.Decode()
		suite.ErrorContains(err, "texture has neither data nor path")
	})
}

func (suite *commonTest) TestClampInt() {
	suite.Run("clamps to lo when v is below range", func() {
		suite.Equal(0, ClampInt(-1, 0, 5))
	})
	suite.Run("clamps to hi when v is above range", func() {
		suite.Equal(5, ClampInt(6, 0, 5))
	})
	suite.Run("returns v unchanged when within range", func() {
		suite.Equal(3, ClampInt(3, 0, 5))
	})
}

func (suite *commonTest) TestNormalizeF64() {
	suite.Run("returns zero vector for near-zero length input", func() {
		result := NormalizeF64([3]float64{0, 0, 0})
		suite.Equal([3]float32{}, result)
	})
	suite.Run("returns unit-length vector for non-zero input", func() {
		result := NormalizeF64([3]float64{0, 3, 4})
		suite.InDelta(float32(0.0), result[0], 1e-6)
		suite.InDelta(float32(0.6), result[1], 1e-6)
		suite.InDelta(float32(0.8), result[2], 1e-6)
	})
}

func (suite *commonTest) TestCellKey() {
	suite.Run("computes correct flattened index for origin cell", func() {
		pos := [3]float32{0.05, 0.05, 0.05}
		vMin := [3]float32{0, 0, 0}
		delta := [3]float32{0.5, 0.5, 0.5}
		gridRes := 4
		// cx=0, cy=0, cz=0 → key = 0
		suite.Equal(0, CellKey(pos, vMin, delta, gridRes))
	})
	suite.Run("computes correct flattened index for non-origin cell", func() {
		pos := [3]float32{1.5, 0.5, 0.5}
		vMin := [3]float32{0, 0, 0}
		delta := [3]float32{0.5, 0.5, 0.5}
		gridRes := 4
		// cx=3, cy=1, cz=1 → key = 1*16 + 1*4 + 3 = 23
		suite.Equal(23, CellKey(pos, vMin, delta, gridRes))
	})
	suite.Run("clamps out-of-range positions to grid boundary", func() {
		pos := [3]float32{100, 100, 100}
		vMin := [3]float32{0, 0, 0}
		delta := [3]float32{0.5, 0.5, 0.5}
		gridRes := 4
		// all clamped to gridRes-1=3 → key = 3*16 + 3*4 + 3 = 63
		suite.Equal(63, CellKey(pos, vMin, delta, gridRes))
	})
}

func (suite *commonTest) TestUtils() {
	suite.Run("should return the first non-zero value from a list of values", func() {
		result := Coalesce(0, 0, 5, 0, 10)
		suite.Equal(5, result)
	})

	suite.Run("should return the zero value if all values are zero", func() {
		result := Coalesce(0, 0, 0)
		suite.Equal(0, result)
	})

	suite.Run("should return a pointer to an int value", func() {
		p := ToPtr(42)
		suite.NotNil(p)
		suite.Equal(42, *p)
	})

	suite.Run("should return a pointer to a string value", func() {
		p := ToPtr("hello")
		suite.NotNil(p)
		suite.Equal("hello", *p)
	})
}
