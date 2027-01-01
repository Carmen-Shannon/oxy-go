package common

import (
	"math"
	"unsafe"
)

// Identity resets a 4x4 matrix (flat slice) to the identity matrix.
// The matrix is stored in column-major order.
//
// Parameters:
//   - m: destination slice (must be at least 16 elements)
func Identity(m []float32) {
	for i := range m {
		m[i] = 0
	}
	m[0], m[5], m[10], m[15] = 1, 1, 1, 1
}

// Identity4 returns a column-major 4x4 identity matrix.
//
// Returns:
//   - [16]float32: the identity matrix.
func Identity4() [16]float32 {
	var m [16]float32
	Identity(m[:])
	return m
}

// SliceToBytes converts any slice to a byte slice for GPU buffer uploads.
// Uses unsafe pointer operations to create a view into the original data.
// WARNING: The returned slice shares memory with the input - do not modify.
//
// Parameters:
//   - data: source slice of any type
//
// Returns:
//   - []byte: byte slice view of the input data, or nil if input is empty
func SliceToBytes[T any](data []T) []byte {
	if len(data) == 0 {
		return nil
	}
	var zero T
	size := unsafe.Sizeof(zero)
	totalBytes := int(size) * len(data)
	return unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), totalBytes)
}

// StructToBytes reinterprets a pointer to a struct as a raw byte slice using unsafe.
// The returned slice has length equal to the struct's size in memory.
//
// Parameters:
//   - v: pointer to the struct to reinterpret
//
// Returns:
//   - []byte: byte slice view of the struct's memory
func StructToBytes[T any](v *T) []byte {
	size := unsafe.Sizeof(*v)
	return unsafe.Slice((*byte)(unsafe.Pointer(v)), int(size))
}

// Mul4 multiplies two 4x4 matrices and stores the result in out.
// All matrices are stored in column-major order (OpenGL/WebGPU convention).
// Result: out = a * b
//
// Parameters:
//   - out: destination slice (must be at least 16 elements)
//   - a: left-hand matrix (16 elements)
//   - b: right-hand matrix (16 elements)
func Mul4(out, a, b []float32) {
	var buf [16]float32
	for i := range 4 { // column of B
		for j := range 4 { // row of A
			sum := float32(0)
			for k := range 4 {
				sum += a[k*4+j] * b[i*4+k]
			}
			buf[i*4+j] = sum
		}
	}
	copy(out, buf[:])
}

// TransformPoint multiplies a column-major 4x4 matrix by a 3D point using a
// homogeneous w coordinate of 1 and returns the transformed xyz components.
//
// Parameters:
//   - m: the column-major 4x4 transform matrix (at least 16 elements)
//   - p: the point to transform
//
// Returns:
//   - [3]float32: the transformed point
func TransformPoint(m []float32, p [3]float32) [3]float32 {
	x := m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12]
	y := m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13]
	z := m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14]
	return [3]float32{x, y, z}
}

// Perspective creates a perspective projection matrix.
// Uses infinite far plane convention compatible with WebGPU clip space [0, 1].
//
// Parameters:
//   - out: destination slice (must be at least 16 elements)
//   - fovY: vertical field of view in radians
//   - aspect: viewport aspect ratio (width/height)
//   - near: near clipping plane distance (must be > 0)
//   - far: far clipping plane distance (must be > near)
func Perspective(out []float32, fovY, aspect, near, far float32) {
	f := 1.0 / float32(math.Tan(float64(fovY)/2.0))
	Identity(out)

	out[0] = f / aspect
	out[5] = f
	out[10] = far / (near - far)
	out[11] = -1.0
	out[14] = (near * far) / (near - far)
	out[15] = 0.0
}

// Ortho creates an orthographic projection matrix compatible with WebGPU's
// clip-space convention: X/Y in [-1, 1], Z in [0, 1]. The matrix is column-major.
//
// Parameters:
//   - out: destination slice (must be at least 16 elements)
//   - left: left clipping plane
//   - right: right clipping plane
//   - bottom: bottom clipping plane
//   - top: top clipping plane
//   - near: near clipping plane
//   - far: far clipping plane
func Ortho(out []float32, left, right, bottom, top, near, far float32) {
	Identity(out)
	rl := right - left
	tb := top - bottom
	fn := far - near

	out[0] = 2.0 / rl
	out[5] = 2.0 / tb
	out[10] = -1.0 / fn // WebGPU Z: [0, 1]
	out[12] = -(right + left) / rl
	out[13] = -(top + bottom) / tb
	out[14] = -near / fn
}

// BuildModelMatrix constructs a 4x4 model matrix from position, Euler rotation, and scale.
// The rotation order is Y * X * Z (yaw-pitch-roll). All matrices are column-major.
//
// Parameters:
//   - out: destination slice (must be at least 16 elements)
//   - posX, posY, posZ: translation in world space
//   - rotX, rotY, rotZ: rotation angles in radians around each axis
//   - scaleX, scaleY, scaleZ: scale factors along each axis
func BuildModelMatrix(out []float32, posX, posY, posZ, rotX, rotY, rotZ, scaleX, scaleY, scaleZ float32) {
	cx := float32(math.Cos(float64(rotX)))
	sx := float32(math.Sin(float64(rotX)))
	cy := float32(math.Cos(float64(rotY)))
	sy := float32(math.Sin(float64(rotY)))
	cz := float32(math.Cos(float64(rotZ)))
	sz := float32(math.Sin(float64(rotZ)))

	// R = Ry * Rx * Rz, column-major
	out[0] = (cy*cz + sy*sx*sz) * scaleX
	out[1] = (cx * sz) * scaleX
	out[2] = (-sy*cz + cy*sx*sz) * scaleX
	out[3] = 0

	out[4] = (cy*-sz + sy*sx*cz) * scaleY
	out[5] = (cx * cz) * scaleY
	out[6] = (sy*sz + cy*sx*cz) * scaleY
	out[7] = 0

	out[8] = (sy * cx) * scaleZ
	out[9] = (-sx) * scaleZ
	out[10] = (cy * cx) * scaleZ
	out[11] = 0

	out[12] = posX
	out[13] = posY
	out[14] = posZ
	out[15] = 1
}

// Invert4 computes the inverse of a 4x4 column-major matrix using the Laplace
// expansion (cofactor) method. If the matrix is singular (determinant ≈ 0) the
// output is left unchanged and the function returns false.
//
// Parameters:
//   - out: destination slice (must be at least 16 elements)
//   - m: source matrix (16 elements, column-major)
//
// Returns:
//   - bool: true if the matrix was successfully inverted, false if singular
func Invert4(out, m []float32) bool {
	// 2x2 sub-determinants of the upper-left and lower-right quadrants.
	s0 := m[0]*m[5] - m[4]*m[1]
	s1 := m[0]*m[6] - m[4]*m[2]
	s2 := m[0]*m[7] - m[4]*m[3]
	s3 := m[1]*m[6] - m[5]*m[2]
	s4 := m[1]*m[7] - m[5]*m[3]
	s5 := m[2]*m[7] - m[6]*m[3]

	c5 := m[10]*m[15] - m[14]*m[11]
	c4 := m[9]*m[15] - m[13]*m[11]
	c3 := m[9]*m[14] - m[13]*m[10]
	c2 := m[8]*m[15] - m[12]*m[11]
	c1 := m[8]*m[14] - m[12]*m[10]
	c0 := m[8]*m[13] - m[12]*m[9]

	det := s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0
	if det == 0 {
		return false
	}

	invDet := 1.0 / det

	out[0] = (m[5]*c5 - m[6]*c4 + m[7]*c3) * invDet
	out[1] = (-m[1]*c5 + m[2]*c4 - m[3]*c3) * invDet
	out[2] = (m[13]*s5 - m[14]*s4 + m[15]*s3) * invDet
	out[3] = (-m[9]*s5 + m[10]*s4 - m[11]*s3) * invDet

	out[4] = (-m[4]*c5 + m[6]*c2 - m[7]*c1) * invDet
	out[5] = (m[0]*c5 - m[2]*c2 + m[3]*c1) * invDet
	out[6] = (-m[12]*s5 + m[14]*s2 - m[15]*s1) * invDet
	out[7] = (m[8]*s5 - m[10]*s2 + m[11]*s1) * invDet

	out[8] = (m[4]*c4 - m[5]*c2 + m[7]*c0) * invDet
	out[9] = (-m[0]*c4 + m[1]*c2 - m[3]*c0) * invDet
	out[10] = (m[12]*s4 - m[13]*s2 + m[15]*s0) * invDet
	out[11] = (-m[8]*s4 + m[9]*s2 - m[11]*s0) * invDet

	out[12] = (-m[4]*c3 + m[5]*c1 - m[6]*c0) * invDet
	out[13] = (m[0]*c3 - m[1]*c1 + m[2]*c0) * invDet
	out[14] = (-m[12]*s3 + m[13]*s1 - m[14]*s0) * invDet
	out[15] = (m[8]*s3 - m[9]*s1 + m[10]*s0) * invDet

	return true
}

// LookAt creates a view matrix that positions and orients the camera.
// The resulting matrix transforms world coordinates to view/camera space.
//
// Parameters:
//   - out: destination slice (must be at least 16 elements)
//   - eyeX, eyeY, eyeZ: camera position in world space
//   - centerX, centerY, centerZ: target point the camera looks at
//   - upX, upY, upZ: up vector defining camera orientation (typically 0,1,0)
func LookAt(out []float32, eyeX, eyeY, eyeZ, centerX, centerY, centerZ, upX, upY, upZ float32) {
	z0 := eyeX - centerX
	z1 := eyeY - centerY
	z2 := eyeZ - centerZ
	val := float64(z0*z0 + z1*z1 + z2*z2)
	if val == 0 {
		val = 1
	}
	invLen := 1.0 / float32(math.Sqrt(val))
	z0 *= invLen
	z1 *= invLen
	z2 *= invLen

	x0 := upY*z2 - upZ*z1
	x1 := upZ*z0 - upX*z2
	x2 := upX*z1 - upY*z0
	val = float64(x0*x0 + x1*x1 + x2*x2)
	if val == 0 {
		val = 1
	}
	invLen = 1.0 / float32(math.Sqrt(val))
	x0 *= invLen
	x1 *= invLen
	x2 *= invLen

	y0 := z1*x2 - z2*x1
	y1 := z2*x0 - z0*x2
	y2 := z0*x1 - z1*x0

	out[0], out[4], out[8], out[12] = x0, x1, x2, -(x0*eyeX + x1*eyeY + x2*eyeZ)
	out[1], out[5], out[9], out[13] = y0, y1, y2, -(y0*eyeX + y1*eyeY + y2*eyeZ)
	out[2], out[6], out[10], out[14] = z0, z1, z2, -(z0*eyeX + z1*eyeY + z2*eyeZ)
	out[3], out[7], out[11], out[15] = 0, 0, 0, 1
}

// Invert3x3 computes the inverse of a 3x3 matrix stored as a [9]float32 in
// row-major order. Returns the inverted matrix and true if the matrix is
// invertible, or a zero matrix and false if the determinant is near zero.
//
// Parameters:
//   - m: the 3x3 matrix to invert, in row-major order [row0col0, row0col1, row0col2, row1col0, ...]
//
// Returns:
//   - [9]float32: the inverted matrix, or zero if not invertible
//   - bool: true if the matrix was successfully inverted
func Invert3x3(m [9]float32) ([9]float32, bool) {
	// Cofactor matrix (transposed for adjugate)
	c0 := m[4]*m[8] - m[5]*m[7]
	c1 := m[5]*m[6] - m[3]*m[8]
	c2 := m[3]*m[7] - m[4]*m[6]

	det := m[0]*c0 + m[1]*c1 + m[2]*c2
	if det > -1e-12 && det < 1e-12 {
		return [9]float32{}, false
	}

	invDet := 1.0 / det
	return [9]float32{
		c0 * invDet,
		(m[2]*m[7] - m[1]*m[8]) * invDet,
		(m[1]*m[5] - m[2]*m[4]) * invDet,
		c1 * invDet,
		(m[0]*m[8] - m[2]*m[6]) * invDet,
		(m[2]*m[3] - m[0]*m[5]) * invDet,
		c2 * invDet,
		(m[1]*m[6] - m[0]*m[7]) * invDet,
		(m[0]*m[4] - m[1]*m[3]) * invDet,
	}, true
}

// ClampInt constrains v to the range [lo, hi].
//
// Parameters:
//   - v: value to clamp
//   - lo: lower bound
//   - hi: upper bound
//
// Returns:
//   - int: clamped value
func ClampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// NormalizeF64 normalizes a 3-component float64 vector and returns it as float32.
// Returns a zero vector if the input length is effectively zero.
//
// Parameters:
//   - v: input vector (accumulated sum, not yet normalized)
//
// Returns:
//   - [3]float32: unit-length vector
func NormalizeF64(v [3]float64) [3]float32 {
	l := math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
	if l < 1e-12 {
		return [3]float32{}
	}
	return [3]float32{
		float32(v[0] / l),
		float32(v[1] / l),
		float32(v[2] / l),
	}
}

// CellKey computes the flattened grid cell index for a 3D position within a uniform grid.
//
// Parameters:
//   - pos: the 3D position to quantize
//   - vMin: bounding box minimum
//   - delta: cell size per axis
//   - gridRes: grid resolution per axis
//
// Returns:
//   - int: flattened cell index
func CellKey(pos [3]float32, vMin [3]float32, delta [3]float32, gridRes int) int {
	cx := ClampInt(int(math.Floor(float64((pos[0]-vMin[0])/delta[0]))), 0, gridRes-1)
	cy := ClampInt(int(math.Floor(float64((pos[1]-vMin[1])/delta[1]))), 0, gridRes-1)
	cz := ClampInt(int(math.Floor(float64((pos[2]-vMin[2])/delta[2]))), 0, gridRes-1)
	return cz*gridRes*gridRes + cy*gridRes + cx
}

// RotationBasis builds the orthonormal world-space basis for an Euler rotation
// using the same Y*X*Z (Ry*Rx*Rz) convention as [BuildModelMatrix]. The
// returned [3][3]float32 holds the world-space images of the rotated frame's
// local X, Y and Z axes: basis[i] is the world direction of local axis i.
//
// Parameters:
//   - rx: rotation around the X axis in radians
//   - ry: rotation around the Y axis in radians
//   - rz: rotation around the Z axis in radians
//
// Returns:
//   - [3][3]float32: the orthonormal rotation basis
func RotationBasis(rx, ry, rz float32) [3][3]float32 {
	var m [16]float32
	BuildModelMatrix(m[:], 0, 0, 0, rx, ry, rz, 1, 1, 1)
	return [3][3]float32{
		{m[0], m[1], m[2]},
		{m[4], m[5], m[6]},
		{m[8], m[9], m[10]},
	}
}

// EulerToQuaternion converts XYZ Euler angles (in radians) to a unit quaternion
// stored as [x, y, z, w].
//
// This function composes Ry·Rx·Rz (rotations applied around Y, then X, then Z),
// matching the convention used by [RotationBasis] and [BuildModelMatrix]. It
// corrects the previous composition order, which changes spawn orientation for
// physics bodies registered with Euler rotation.
//
// Parameters:
//   - euler: rotation angles as [3]float32 in XYZ order (radians)
//
// Returns:
//   - [4]float32: unit quaternion as [x, y, z, w]
func EulerToQuaternion(euler [3]float32) [4]float32 {
	cx := float32(math.Cos(float64(euler[0] * 0.5)))
	sx := float32(math.Sin(float64(euler[0] * 0.5)))
	cy := float32(math.Cos(float64(euler[1] * 0.5)))
	sy := float32(math.Sin(float64(euler[1] * 0.5)))
	cz := float32(math.Cos(float64(euler[2] * 0.5)))
	sz := float32(math.Sin(float64(euler[2] * 0.5)))

	return [4]float32{
		cy*sx*cz + sy*cx*sz,
		sy*cx*cz - cy*sx*sz,
		cy*cx*sz - sy*sx*cz,
		cy*cx*cz + sy*sx*sz,
	}
}

// QuatToMat4 converts a unit quaternion stored as [x, y, z, w] (xyzw/GLTF
// convention) to a column-major 4x4 rotation matrix.
//
// Parameters:
//   - q: the quaternion as [x, y, z, w]
//
// Returns:
//   - [16]float32: the column-major 4x4 rotation matrix
func QuatToMat4(q [4]float32) [16]float32 {
	x, y, z, w := q[0], q[1], q[2], q[3]
	var m [16]float32
	m[0] = 1 - 2*(y*y+z*z)
	m[1] = 2 * (x*y + w*z)
	m[2] = 2 * (x*z - w*y)
	m[3] = 0
	m[4] = 2 * (x*y - w*z)
	m[5] = 1 - 2*(x*x+z*z)
	m[6] = 2 * (y*z + w*x)
	m[7] = 0
	m[8] = 2 * (x*z + w*y)
	m[9] = 2 * (y*z - w*x)
	m[10] = 1 - 2*(x*x+y*y)
	m[11] = 0
	m[12], m[13], m[14], m[15] = 0, 0, 0, 1
	return m
}

// Mat3ToQuat converts a 3x3 rotation matrix in row-major order to a unit
// quaternion stored as [x, y, z, w].
//
// Parameters:
//   - m: the 3x3 rotation matrix in row-major order
//
// Returns:
//   - [4]float32: the unit quaternion as [x, y, z, w]
func Mat3ToQuat(m [9]float32) [4]float32 {
	r00, r01, r02 := m[0], m[1], m[2]
	r10, r11, r12 := m[3], m[4], m[5]
	r20, r21, r22 := m[6], m[7], m[8]

	trace := r00 + r11 + r22

	var x, y, z, w float32

	if trace > 0 {
		s := float32(math.Sqrt(float64(trace+1.0))) * 2
		w = 0.25 * s
		x = (r21 - r12) / s
		y = (r02 - r20) / s
		z = (r10 - r01) / s
	} else if r00 > r11 && r00 > r22 {
		s := float32(math.Sqrt(float64(1.0+r00-r11-r22))) * 2
		w = (r21 - r12) / s
		x = 0.25 * s
		y = (r01 + r10) / s
		z = (r02 + r20) / s
	} else if r11 > r22 {
		s := float32(math.Sqrt(float64(1.0+r11-r00-r22))) * 2
		w = (r02 - r20) / s
		x = (r01 + r10) / s
		y = 0.25 * s
		z = (r12 + r21) / s
	} else {
		s := float32(math.Sqrt(float64(1.0+r22-r00-r11))) * 2
		w = (r10 - r01) / s
		x = (r02 + r20) / s
		y = (r12 + r21) / s
		z = 0.25 * s
	}

	length := float32(math.Sqrt(float64(x*x + y*y + z*z + w*w)))
	if length > 0.0001 {
		x /= length
		y /= length
		z /= length
		w /= length
	}

	return [4]float32{x, y, z, w}
}

// Add3 returns the component-wise sum of two [3]float32 vectors.
//
// Parameters:
//   - a: the first vector
//   - b: the second vector
//
// Returns:
//   - [3]float32: a + b
func Add3(a, b [3]float32) [3]float32 {
	return [3]float32{a[0] + b[0], a[1] + b[1], a[2] + b[2]}
}

// Sub3 returns the component-wise difference of two [3]float32 vectors.
//
// Parameters:
//   - a: the first vector
//   - b: the second vector
//
// Returns:
//   - [3]float32: a - b
func Sub3(a, b [3]float32) [3]float32 {
	return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

// Scale3 returns a [3]float32 vector scaled by s.
//
// Parameters:
//   - a: the vector to scale
//   - s: the scalar factor
//
// Returns:
//   - [3]float32: a * s
func Scale3(a [3]float32, s float32) [3]float32 {
	return [3]float32{a[0] * s, a[1] * s, a[2] * s}
}

// Negate3 returns the negation of a [3]float32 vector.
//
// Parameters:
//   - a: the vector to negate
//
// Returns:
//   - [3]float32: -a
func Negate3(a [3]float32) [3]float32 {
	return [3]float32{-a[0], -a[1], -a[2]}
}

// Dot3 returns the dot product of two [3]float32 vectors.
//
// Parameters:
//   - a: the first vector
//   - b: the second vector
//
// Returns:
//   - float32: a · b
func Dot3(a, b [3]float32) float32 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

// Cross3 returns the cross product of two [3]float32 vectors.
//
// Parameters:
//   - a: the first vector
//   - b: the second vector
//
// Returns:
//   - [3]float32: a × b
func Cross3(a, b [3]float32) [3]float32 {
	return [3]float32{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

// Length3 returns the Euclidean length of a [3]float32 vector.
//
// Parameters:
//   - v: the vector to measure
//
// Returns:
//   - float32: the vector length
func Length3(v [3]float32) float32 {
	return float32(math.Sqrt(float64(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])))
}

// Normalize3 returns the unit-length version of a [3]float32 vector.
// Returns a zero vector when the input length is effectively zero.
//
// Parameters:
//   - v: the vector to normalize
//
// Returns:
//   - [3]float32: the unit-length vector
func Normalize3(v [3]float32) [3]float32 {
	lenSq := v[0]*v[0] + v[1]*v[1] + v[2]*v[2]
	if lenSq < 1e-12 {
		return [3]float32{}
	}
	inv := 1 / float32(math.Sqrt(float64(lenSq)))
	return [3]float32{v[0] * inv, v[1] * inv, v[2] * inv}
}

// TransformAABB transforms a model-space axis-aligned bounding box to world
// space using an instance position and scale. Per-axis min/max swapping handles
// negative scale correctly.
//
// Parameters:
//   - min: the model-space minimum corner
//   - max: the model-space maximum corner
//   - pos: the world-space instance position
//   - scale: the instance scale factors
//
// Returns:
//   - [3]float32: the transformed minimum corner
//   - [3]float32: the transformed maximum corner
func TransformAABB(min, max, pos, scale [3]float32) (mn, mx [3]float32) {
	for i := range 3 {
		lo := scale[i] * min[i]
		hi := scale[i] * max[i]
		if lo > hi {
			lo, hi = hi, lo
		}
		mn[i] = pos[i] + lo
		mx[i] = pos[i] + hi
	}
	return
}
