package animator

import (
	"math"

	"github.com/Carmen-Shannon/oxy-go/common"
)

func (s *skeletalAnimatorBackendImpl) BoneWorldMatrix(instanceIndex uint32, boneIndex int32) ([16]float32, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.needsRebuild {
		return [16]float32{}, false
	}
	if boneIndex < 0 {
		return [16]float32{}, false
	}
	if uint32(boneIndex) >= s.boneCount {
		return [16]float32{}, false
	}
	if instanceIndex >= s.instanceCount {
		return [16]float32{}, false
	}
	if int(instanceIndex) >= len(s.instanceData) {
		return [16]float32{}, false
	}
	start := int(instanceIndex) * 16
	if start+16 > len(s.instanceModelData) {
		return [16]float32{}, false
	}

	anim := s.instanceData[instanceIndex]

	world, ok := s.computeBoneWorldMatrices(anim.AnimationIndex, anim.AnimationTime, boneIndex)
	if !ok {
		return [16]float32{}, false
	}

	if anim.BlendWeight > 0 && anim.BlendWeight < 1 {
		secondary, ok := s.computeBoneWorldMatrices(anim.SecondaryAnimIndex, anim.SecondaryAnimTime, boneIndex)
		if !ok {
			return [16]float32{}, false
		}
		world = blendBoneMatrices(world, secondary, anim.BlendWeight)
	}

	var out [16]float32
	common.Mul4(out[:], s.instanceModelData[start:start+16], world[:])
	return out, true
}

// computeBoneWorldMatrices evaluates the forward-kinematics world-space matrix of a
// single target bone for the given clip and time. It mirrors the compute shader's
// compute_bone_world_matrices: each bone's local TRS matrix is composed with its parent's
// accumulated matrix. Only matrices up to and including the target bone are computed,
// avoiding a full-skeleton evaluation.
//
// Parameters:
//   - clipIdx: the animation clip index
//   - time: the playback time in seconds
//   - targetBone: the bone index whose world matrix is requested
//
// Returns:
//   - [16]float32: the column-major world-space bone matrix
//   - bool: true when the matrix could be resolved
func (s *skeletalAnimatorBackendImpl) computeBoneWorldMatrices(clipIdx uint32, time float32, targetBone int32) ([16]float32, bool) {
	matrices := make([][16]float32, int(targetBone)+1)
	for b := int32(0); b <= targetBone; b++ {
		local, ok := s.sampleBoneLocalMatrix(clipIdx, b, time)
		if !ok {
			return [16]float32{}, false
		}
		parent := s.bones[b].ParentIndex
		if parent < 0 {
			matrices[b] = local
		} else if int(parent) >= int(b) {
			return [16]float32{}, false
		} else {
			common.Mul4(matrices[b][:], matrices[parent][:], local[:])
		}
	}
	return matrices[targetBone], true
}

// sampleBoneLocalMatrix samples the local (bind-pose plus animated) TRS matrix of a single
// bone for the given clip and time. It mirrors the shader's sample_bone_transform: starting
// from the bone's bind pose, the matching channel (if any) overrides the translation,
// rotation, and scale from the clip's keyframes. Out-of-range clip indices fall back to the
// bind pose with no keyframe sampling.
//
// Parameters:
//   - clipIdx: the animation clip index
//   - boneIdx: the bone index
//   - time: the playback time in seconds
//
// Returns:
//   - [16]float32: the column-major local TRS matrix
//   - bool: true when the matrix could be resolved
func (s *skeletalAnimatorBackendImpl) sampleBoneLocalMatrix(clipIdx uint32, boneIdx int32, time float32) ([16]float32, bool) {
	if int(boneIdx) >= len(s.bones) {
		return [16]float32{}, false
	}

	bone := s.bones[boneIdx]
	translation := bone.LocalTranslation
	rotation := bone.LocalRotation
	scale := bone.LocalScale

	currentTime := time
	if int(clipIdx) < len(s.clipHeaders) {
		clip := s.clipHeaders[clipIdx]
		if time > clip.Duration && clip.Duration > 0 {
			currentTime = float32(math.Mod(float64(time), float64(clip.Duration)))
		}
		for ch := clip.ChannelOffset; ch < clip.ChannelOffset+clip.ChannelCount; ch++ {
			if int(ch) >= len(s.channelHeaders) {
				break
			}
			channel := s.channelHeaders[ch]
			if channel.BoneIndex == uint32(boneIdx) {
				if channel.PositionKeyCount > 0 {
					translation = s.sampleVec3Keyframes(currentTime, channel.PositionKeyOffset, channel.PositionKeyCount, false)
				}
				if channel.RotationKeyCount > 0 {
					rotation = s.sampleQuatKeyframes(currentTime, channel.RotationKeyOffset, channel.RotationKeyCount)
				}
				if channel.ScaleKeyCount > 0 {
					scale = s.sampleVec3Keyframes(currentTime, channel.ScaleKeyOffset, channel.ScaleKeyCount, true)
				}
				break
			}
		}
	}

	return buildTRSMatrix(translation, rotation, scale), true
}

// sampleVec3Keyframes samples a vec3 keyframe track (translation or scale) at the given
// time, mirroring the shader's sample_vec3_keyframes. A count of zero returns the identity
// for scale and zero for translation; a count of one returns the single keyframe; otherwise
// the surrounding keyframes are linearly interpolated.
//
// Parameters:
//   - time: the sampling time in seconds
//   - offset: the first keyframe index of the track
//   - count: the number of keyframes in the track
//   - isScale: true to sample the Scale component, false for Translation
//
// Returns:
//   - [3]float32: the sampled translation or scale
func (s *skeletalAnimatorBackendImpl) sampleVec3Keyframes(time float32, offset, count uint32, isScale bool) [3]float32 {
	if count == 0 {
		return defaultVec3Keyframe(isScale)
	}
	if count == 1 {
		if int(offset) >= len(s.keyFrames) {
			return defaultVec3Keyframe(isScale)
		}
		if isScale {
			return s.keyFrames[offset].Scale
		}
		return s.keyFrames[offset].Translation
	}

	key0 := offset
	key1 := offset
	for i := uint32(0); i < count-1; i++ {
		next := offset + i + 1
		if int(next) >= len(s.keyFrames) {
			return defaultVec3Keyframe(isScale)
		}
		if s.keyFrames[next].Time > time {
			key0 = offset + i
			key1 = next
			break
		}
		key0 = offset + count - 1
		key1 = key0
	}

	if key0 == key1 {
		if int(key0) >= len(s.keyFrames) {
			return defaultVec3Keyframe(isScale)
		}
		if isScale {
			return s.keyFrames[key0].Scale
		}
		return s.keyFrames[key0].Translation
	}
	if int(key0) >= len(s.keyFrames) || int(key1) >= len(s.keyFrames) {
		return defaultVec3Keyframe(isScale)
	}

	t0 := s.keyFrames[key0].Time
	t1 := s.keyFrames[key1].Time
	t := (time - t0) / (t1 - t0)
	if isScale {
		return mixVec3(s.keyFrames[key0].Scale, s.keyFrames[key1].Scale, t)
	}
	return mixVec3(s.keyFrames[key0].Translation, s.keyFrames[key1].Translation, t)
}

// sampleQuatKeyframes samples a rotation keyframe track at the given time, mirroring the
// shader's sample_quat_keyframes. A count of zero returns the identity quaternion; a count
// of one returns the single keyframe; otherwise the surrounding keyframes are spherically
// interpolated with slerpQuat.
//
// Parameters:
//   - time: the sampling time in seconds
//   - offset: the first keyframe index of the track
//   - count: the number of keyframes in the track
//
// Returns:
//   - [4]float32: the sampled rotation quaternion as [x, y, z, w]
func (s *skeletalAnimatorBackendImpl) sampleQuatKeyframes(time float32, offset, count uint32) [4]float32 {
	if count == 0 {
		return [4]float32{0, 0, 0, 1}
	}
	if count == 1 {
		if int(offset) >= len(s.keyFrames) {
			return [4]float32{0, 0, 0, 1}
		}
		return s.keyFrames[offset].Rotation
	}

	key0 := offset
	key1 := offset
	for i := uint32(0); i < count-1; i++ {
		next := offset + i + 1
		if int(next) >= len(s.keyFrames) {
			return [4]float32{0, 0, 0, 1}
		}
		if s.keyFrames[next].Time > time {
			key0 = offset + i
			key1 = next
			break
		}
		key0 = offset + count - 1
		key1 = key0
	}

	if key0 == key1 {
		if int(key0) >= len(s.keyFrames) {
			return [4]float32{0, 0, 0, 1}
		}
		return s.keyFrames[key0].Rotation
	}
	if int(key0) >= len(s.keyFrames) || int(key1) >= len(s.keyFrames) {
		return [4]float32{0, 0, 0, 1}
	}

	t0 := s.keyFrames[key0].Time
	t1 := s.keyFrames[key1].Time
	t := (time - t0) / (t1 - t0)
	return slerpQuat(s.keyFrames[key0].Rotation, s.keyFrames[key1].Rotation, t)
}

// buildTRSMatrix composes a column-major TRS matrix from a translation, rotation quaternion,
// and scale, mirroring the shader's build_trs. The rotation matrix columns are scaled in
// place and the translation is written into the fourth column.
//
// Parameters:
//   - translation: the translation as [x, y, z]
//   - rotation: the rotation quaternion as [x, y, z, w]
//   - scale: the scale as [x, y, z]
//
// Returns:
//   - [16]float32: the column-major TRS matrix
func buildTRSMatrix(translation [3]float32, rotation [4]float32, scale [3]float32) [16]float32 {
	m := common.QuatToMat4(rotation)
	m[0], m[1], m[2] = m[0]*scale[0], m[1]*scale[0], m[2]*scale[0]
	m[4], m[5], m[6] = m[4]*scale[1], m[5]*scale[1], m[6]*scale[1]
	m[8], m[9], m[10] = m[8]*scale[2], m[9]*scale[2], m[10]*scale[2]
	m[12], m[13], m[14] = translation[0], translation[1], translation[2]
	return m
}

// slerpQuat spherically interpolates between two quaternions, mirroring the shader's slerp.
// The shorter arc is chosen when the dot product is negative, and near-parallel quaternions
// fall back to normalized linear interpolation.
//
// Parameters:
//   - a: the start quaternion as [x, y, z, w]
//   - b: the end quaternion as [x, y, z, w]
//   - t: the interpolation factor in [0, 1]
//
// Returns:
//   - [4]float32: the interpolated quaternion as [x, y, z, w]
func slerpQuat(a, b [4]float32, t float32) [4]float32 {
	bAdj := b
	dotVal := a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
	if dotVal < 0 {
		bAdj = [4]float32{-b[0], -b[1], -b[2], -b[3]}
		dotVal = -dotVal
	}
	if dotVal > 0.9995 {
		return normalizeQuat(mixQuat(a, bAdj, t))
	}

	theta0 := float32(math.Acos(float64(dotVal)))
	theta := theta0 * t
	sinTheta := float32(math.Sin(float64(theta)))
	sinTheta0 := float32(math.Sin(float64(theta0)))
	s0 := float32(math.Cos(float64(theta))) - dotVal*sinTheta/sinTheta0
	s1 := sinTheta / sinTheta0
	return normalizeQuat([4]float32{
		s0*a[0] + s1*bAdj[0],
		s0*a[1] + s1*bAdj[1],
		s0*a[2] + s1*bAdj[2],
		s0*a[3] + s1*bAdj[3],
	})
}

// blendBoneMatrices blends two bone matrices, mirroring the shader's blend_matrices.
// Translation and scale are linearly interpolated while the rotation columns are normalized,
// nlerped, and recomposed with the blended scale so the result remains a valid TRS matrix.
//
// Parameters:
//   - a: the primary column-major bone matrix
//   - b: the secondary column-major bone matrix
//   - weight: the blend weight in [0, 1]
//
// Returns:
//   - [16]float32: the blended column-major bone matrix
func blendBoneMatrices(a, b [16]float32, weight float32) [16]float32 {
	trans := mixVec3([3]float32{a[12], a[13], a[14]}, [3]float32{b[12], b[13], b[14]}, weight)

	var out [16]float32
	for i := 0; i < 3; i++ {
		base := i * 4
		colA := [3]float32{a[base], a[base+1], a[base+2]}
		colB := [3]float32{b[base], b[base+1], b[base+2]}
		rotA := common.Normalize3(colA)
		rotB := common.Normalize3(colB)
		blendedRot := common.Normalize3(mixVec3(rotA, rotB, weight))
		scaleA := common.Length3(colA)
		scaleB := common.Length3(colB)
		blendedScale := scaleA + (scaleB-scaleA)*weight
		out[base] = blendedRot[0] * blendedScale
		out[base+1] = blendedRot[1] * blendedScale
		out[base+2] = blendedRot[2] * blendedScale
		out[base+3] = 0
	}
	out[12], out[13], out[14] = trans[0], trans[1], trans[2]
	out[15] = 1
	return out
}

// defaultVec3Keyframe returns the default vec3 keyframe value used when a track has no
// keyframes or when a keyframe access falls out of range: identity for scale, zero for
// translation. This mirrors sample_vec3_keyframes' count == 0 branch.
//
// Parameters:
//   - isScale: true to return the scale identity, false for the translation zero
//
// Returns:
//   - [3]float32: the default translation or scale value
func defaultVec3Keyframe(isScale bool) [3]float32 {
	if isScale {
		return [3]float32{1, 1, 1}
	}
	return [3]float32{}
}

// mixVec3 linearly interpolates between two vec3 values.
//
// Parameters:
//   - a: the start value
//   - b: the end value
//   - t: the interpolation factor in [0, 1]
//
// Returns:
//   - [3]float32: the interpolated value
func mixVec3(a, b [3]float32, t float32) [3]float32 {
	return [3]float32{
		a[0] + (b[0]-a[0])*t,
		a[1] + (b[1]-a[1])*t,
		a[2] + (b[2]-a[2])*t,
	}
}

// mixQuat linearly interpolates between two quaternions.
//
// Parameters:
//   - a: the start quaternion as [x, y, z, w]
//   - b: the end quaternion as [x, y, z, w]
//   - t: the interpolation factor in [0, 1]
//
// Returns:
//   - [4]float32: the interpolated quaternion as [x, y, z, w]
func mixQuat(a, b [4]float32, t float32) [4]float32 {
	return [4]float32{
		a[0] + (b[0]-a[0])*t,
		a[1] + (b[1]-a[1])*t,
		a[2] + (b[2]-a[2])*t,
		a[3] + (b[3]-a[3])*t,
	}
}

// normalizeQuat returns the unit-length form of a quaternion, or the identity quaternion if
// the length is negligible.
//
// Parameters:
//   - v: the quaternion to normalize as [x, y, z, w]
//
// Returns:
//   - [4]float32: the normalized quaternion as [x, y, z, w]
func normalizeQuat(v [4]float32) [4]float32 {
	l := float32(math.Sqrt(float64(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3])))
	if l < 1e-8 {
		return [4]float32{0, 0, 0, 1}
	}
	return [4]float32{v[0] / l, v[1] / l, v[2] / l, v[3] / l}
}
