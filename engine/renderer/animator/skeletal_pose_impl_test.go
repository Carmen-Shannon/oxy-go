package animator

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"
)

type skeletalPoseTest struct {
	suite.Suite
	backend *skeletalAnimatorBackendImpl
}

func TestRunSkeletalPoseTests(t *testing.T) {
	suite.Run(t, new(skeletalPoseTest))
}

func (suite *skeletalPoseTest) SetupSubTest() {
	suite.backend = newSkeletalAnimatorBackend().(*skeletalAnimatorBackendImpl)
	suite.backend.AddInstance()
	suite.backend.SetBoneCount(2)
	identity := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	suite.backend.SetBone(0, identity, [3]float32{}, [4]float32{0, 0, 0, 1}, [3]float32{1, 1, 1}, -1, 0)
	suite.backend.SetBone(1, identity, [3]float32{1, 0, 0}, [4]float32{0, 0, 0, 1}, [3]float32{1, 1, 1}, 0, 0)
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixSimpleBackend() {
	suite.Run("simple backend returns false", func() {
		a := NewAnimator(BackendTypeSimple)
		m, ok := a.BoneWorldMatrix(0, 0)

		suite.False(ok)
		suite.Equal([16]float32{}, m)
	})

	suite.Run("skeletal backend delegates through the animator wrapper", func() {
		a := NewAnimator(BackendTypeSkeletal)
		a.AddInstance()
		a.SetBoneCount(1)
		identity := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
		a.SetBone(0, identity, [3]float32{}, [4]float32{0, 0, 0, 1}, [3]float32{1, 1, 1}, -1, 0)

		m, ok := a.BoneWorldMatrix(0, 0)

		suite.True(ok)
		suite.Equal([16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, m)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixSkeletalAccumulation() {
	suite.Run("root bone returns the bind pose", func() {
		m, ok := suite.backend.BoneWorldMatrix(0, 0)

		suite.True(ok)
		suite.Equal([16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, m)
	})

	suite.Run("child bone accumulates parent times local", func() {
		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(1), m[12], 1e-6)
		suite.InDelta(float32(0), m[13], 1e-6)
		suite.InDelta(float32(0), m[14], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixTranslationTrack() {
	suite.Run("translation track interpolates between keys", func() {
		clip := addTranslationClip(suite.backend, 1, 0, 10)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(5), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixSingleKey() {
	suite.Run("single key track holds that key", func() {
		channels := []uint32{1, 0, 1, 0, 0, 0, 0}
		clip := suite.backend.AddClip(1.0, 24.0, channels,
			[]float32{0},
			[][3]float32{{10, 0, 0}},
			[][4]float32{{}},
			[][3]float32{{1, 1, 1}},
			0,
		)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.3}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(10), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixTimeWrap() {
	suite.Run("time beyond duration wraps when duration is positive", func() {
		clip := addTranslationClip(suite.backend, 1, 0, 10)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 1.5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(5), m[12], 1e-6)
	})

	suite.Run("time equal to duration does not wrap", func() {
		clip := addTranslationClip(suite.backend, 1, 0, 10)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 1.0}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(10), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixRotationSlerp() {
	suite.Run("slerp midpoint of a quarter turn is an eighth turn", func() {
		clip := addRotationClip(suite.backend, 1, [4]float32{0, 0, 0, 1}, [4]float32{0, 0, 0.70710678, 0.70710678})
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(0.70710678), m[0], 1e-4)
		suite.InDelta(float32(0.70710678), m[1], 1e-4)
		suite.InDelta(float32(-0.70710678), m[4], 1e-4)
		suite.InDelta(float32(0.70710678), m[5], 1e-4)
	})

	suite.Run("negative dot flips to the shortest path", func() {
		clip := addRotationClip(suite.backend, 1, [4]float32{0, 0, 0, 1}, [4]float32{0, 0, 0.70710678, -0.70710678})
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(0.70710678), m[0], 1e-4)
		suite.InDelta(float32(-0.70710678), m[1], 1e-4)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixScaleInterpolation() {
	suite.Run("scale track interpolates and scales the columns", func() {
		clip := addScaleClip(suite.backend, 1, [3]float32{1, 1, 1}, [3]float32{2, 2, 2})
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(1.5), m[0], 1e-6)
		suite.InDelta(float32(1.5), m[5], 1e-6)
		suite.InDelta(float32(1.5), m[10], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixMissingChannel() {
	suite.Run("missing channel falls back to the bind pose", func() {
		clip := addTranslationClip(suite.backend, 0, 0, 0)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(1), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixBlend() {
	suite.Run("mid blend mixes primary and secondary translations", func() {
		primary := addTranslationClip(suite.backend, 1, 0, 10)
		secondary := addTranslationClip(suite.backend, 1, 0, 20)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{
			AnimationIndex:     primary,
			AnimationTime:      0.5,
			BlendWeight:        0.5,
			SecondaryAnimIndex: secondary,
			SecondaryAnimTime:  0.5,
		}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(7.5), m[12], 1e-6)
	})

	suite.Run("zero blend weight uses the primary clip only", func() {
		primary := addTranslationClip(suite.backend, 1, 0, 10)
		secondary := addTranslationClip(suite.backend, 1, 0, 20)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{
			AnimationIndex:     primary,
			AnimationTime:      0.5,
			BlendWeight:        0,
			SecondaryAnimIndex: secondary,
			SecondaryAnimTime:  0.5,
		}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(5), m[12], 1e-6)
	})

	suite.Run("full blend weight uses the primary clip only", func() {
		primary := addTranslationClip(suite.backend, 1, 0, 10)
		secondary := addTranslationClip(suite.backend, 1, 0, 20)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{
			AnimationIndex:     primary,
			AnimationTime:      0.5,
			BlendWeight:        1,
			SecondaryAnimIndex: secondary,
			SecondaryAnimTime:  0.5,
		}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(5), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixInvalid() {
	suite.Run("invalid bone index returns false", func() {
		_, ok := suite.backend.BoneWorldMatrix(0, 2)

		suite.False(ok)
	})

	suite.Run("negative bone index returns false", func() {
		_, ok := suite.backend.BoneWorldMatrix(0, -1)

		suite.False(ok)
	})

	suite.Run("invalid instance index returns false", func() {
		_, ok := suite.backend.BoneWorldMatrix(1, 0)

		suite.False(ok)
	})

	suite.Run("needs rebuild returns false", func() {
		suite.backend.needsRebuild = true

		_, ok := suite.backend.BoneWorldMatrix(0, 0)

		suite.False(ok)
	})

	suite.Run("release nils instanceData and the post-release guard returns false", func() {
		suite.backend.Release()

		_, ok := suite.backend.BoneWorldMatrix(0, 0)

		suite.False(ok)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixModelTransform() {
	suite.Run("model position and scale apply on top of the bone world", func() {
		suite.backend.SetInstanceTransform(0, [3]float32{10, 0, 0}, [3]float32{2, 2, 2})

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(12), m[12], 1e-6)
		suite.InDelta(float32(2), m[0], 1e-6)
	})

	suite.Run("model rotation applies on top of the bone world", func() {
		suite.backend.SetInstanceData(0, [3]float32{}, [3]float32{1, 1, 1}, [3]float32{}, [3]float32{0, 0, math.Pi / 2})

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(0), m[12], 1e-6)
		suite.InDelta(float32(1), m[13], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixSingleKeyRotation() {
	suite.Run("single key rotation track holds that key", func() {
		channels := []uint32{1, 0, 0, 0, 1, 0, 0}
		clip := suite.backend.AddClip(1.0, 24.0, channels,
			[]float32{0},
			[][3]float32{{}},
			[][4]float32{{0, 0, 0.70710678, 0.70710678}},
			[][3]float32{{1, 1, 1}},
			0,
		)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.3}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(0), m[0], 1e-6)
		suite.InDelta(float32(1), m[1], 1e-6)
		suite.InDelta(float32(-1), m[4], 1e-6)
		suite.InDelta(float32(0), m[5], 1e-6)
		suite.InDelta(float32(1), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestSlerpQuatNearParallel() {
	suite.Run("near-parallel quaternions take the nlerp fallback", func() {
		r := slerpQuat([4]float32{0, 0, 0, 1}, [4]float32{0, 0, 0.001, 1}, 0.5)

		suite.InDelta(float32(0), r[0], 1e-6)
		suite.InDelta(float32(0), r[1], 1e-6)
		suite.InDelta(float32(0.0005), r[2], 1e-6)
		suite.InDelta(float32(1), r[3], 1e-6)
	})

	suite.Run("zero-length quaternion normalizes to the identity", func() {
		r := normalizeQuat([4]float32{})

		suite.Equal([4]float32{0, 0, 0, 1}, r)
	})

	suite.Run("slerp between two zero quaternions returns the identity", func() {
		r := slerpQuat([4]float32{}, [4]float32{}, 0.5)

		suite.Equal([4]float32{0, 0, 0, 1}, r)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixRotationBindPoseFallback() {
	suite.Run("zero-key rotation channel keeps the bind-pose rotation", func() {
		identity := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
		quarterTurn := [4]float32{0, 0, 0.70710678, 0.70710678}
		suite.backend.SetBone(1, identity, [3]float32{1, 0, 0}, quarterTurn, [3]float32{1, 1, 1}, 0, 0)

		channels := []uint32{1, 0, 0, 0, 0, 0, 0}
		clip := suite.backend.AddClip(1.0, 24.0, channels,
			[]float32{},
			[][3]float32{},
			[][4]float32{},
			[][3]float32{},
			0,
		)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 0.3}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(0), m[0], 1e-6)
		suite.InDelta(float32(1), m[1], 1e-6)
		suite.InDelta(float32(-1), m[4], 1e-6)
		suite.InDelta(float32(0), m[5], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixInvalidHierarchy() {
	suite.Run("bone with parent index at or beyond its own index returns false", func() {
		identity := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
		suite.backend.SetBone(1, identity, [3]float32{1, 0, 0}, [4]float32{0, 0, 0, 1}, [3]float32{1, 1, 1}, 1, 0)

		_, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.False(ok)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixBoneCountMismatch() {
	suite.Run("boneCount larger than the bones slice returns false", func() {
		suite.backend.boneCount = 5

		_, ok := suite.backend.BoneWorldMatrix(0, 2)

		suite.False(ok)
	})
}

func (suite *skeletalPoseTest) TestSampleKeyframesOutOfRange() {
	suite.Run("out-of-range translation keyframe offset returns zero translation", func() {
		r := suite.backend.sampleVec3Keyframes(0.3, 100, 1, false)

		suite.Equal([3]float32{}, r)
	})

	suite.Run("out-of-range scale keyframe offset returns identity scale", func() {
		r := suite.backend.sampleVec3Keyframes(0.3, 100, 1, true)

		suite.Equal([3]float32{1, 1, 1}, r)
	})

	suite.Run("out-of-range rotation keyframe offset returns identity quaternion", func() {
		r := suite.backend.sampleQuatKeyframes(0.3, 100, 1)

		suite.Equal([4]float32{0, 0, 0, 1}, r)
	})
}

func (suite *skeletalPoseTest) TestSampleBoneLocalMatrixBranches() {
	suite.Run("zero duration clip does not wrap playback time", func() {
		channels := []uint32{1, 0, 2, 0, 0, 0, 0}
		clip := suite.backend.AddClip(0, 24.0, channels,
			[]float32{0, 1},
			[][3]float32{{0, 0, 0}, {10, 0, 0}},
			[][4]float32{{}, {}},
			[][3]float32{{1, 1, 1}, {1, 1, 1}},
			0,
		)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{AnimationIndex: clip, AnimationTime: 5}

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(10), m[12], 1e-6)
	})

	suite.Run("missing channel header breaks out of the channel loop", func() {
		suite.backend.clipHeaders = []GPUClipHeader{{ChannelOffset: 0, ChannelCount: 4}}
		suite.backend.channelHeaders = nil

		m, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.True(ok)
		suite.InDelta(float32(1), m[12], 1e-6)
	})
}

func (suite *skeletalPoseTest) TestSampleKeyframesBranches() {
	suite.Run("zero keyframe count returns identity scale and zero translation", func() {
		suite.Equal([3]float32{}, suite.backend.sampleVec3Keyframes(0.3, 0, 0, false))
		suite.Equal([3]float32{1, 1, 1}, suite.backend.sampleVec3Keyframes(0.3, 0, 0, true))
	})

	suite.Run("zero keyframe count returns the identity quaternion", func() {
		suite.Equal([4]float32{0, 0, 0, 1}, suite.backend.sampleQuatKeyframes(0.3, 0, 0))
	})

	suite.Run("single in-range scale keyframe returns that scale", func() {
		suite.backend.keyFrames = []GPUKeyFrame{{Scale: [3]float32{2, 3, 4}}}

		r := suite.backend.sampleVec3Keyframes(0.3, 0, 1, true)

		suite.Equal([3]float32{2, 3, 4}, r)
	})

	suite.Run("multi-key track whose next keyframe is out of range returns defaults", func() {
		suite.backend.keyFrames = []GPUKeyFrame{{Time: 0, Translation: [3]float32{1, 1, 1}, Scale: [3]float32{2, 2, 2}}}

		suite.Equal([3]float32{}, suite.backend.sampleVec3Keyframes(0.3, 0, 2, false))
		suite.Equal([4]float32{0, 0, 0, 1}, suite.backend.sampleQuatKeyframes(0.3, 0, 2))
	})

	suite.Run("scale track sampled past its last key returns the last scale keyframe", func() {
		suite.backend.keyFrames = []GPUKeyFrame{
			{Time: 0, Scale: [3]float32{1, 1, 1}},
			{Time: 1, Scale: [3]float32{2, 2, 2}},
		}

		r := suite.backend.sampleVec3Keyframes(2.0, 0, 2, true)

		suite.Equal([3]float32{2, 2, 2}, r)
	})

	suite.Run("rotation track sampled past its last key returns the last rotation keyframe", func() {
		suite.backend.keyFrames = []GPUKeyFrame{
			{Time: 0, Rotation: [4]float32{0, 0, 0, 1}},
			{Time: 1, Rotation: [4]float32{0, 0, 1, 0}},
		}

		r := suite.backend.sampleQuatKeyframes(2.0, 0, 2)

		suite.Equal([4]float32{0, 0, 1, 0}, r)
	})
}

func (suite *skeletalPoseTest) TestBoneWorldMatrixBlendComputeFailure() {
	suite.Run("primary clip compute failure during blending returns false", func() {
		identity := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
		suite.backend.SetBone(1, identity, [3]float32{1, 0, 0}, [4]float32{0, 0, 0, 1}, [3]float32{1, 1, 1}, 1, 0)
		suite.backend.instanceData[0] = GPUSkeletalAnimationData{
			AnimationIndex:     0,
			AnimationTime:      0.3,
			BlendWeight:        0.5,
			SecondaryAnimIndex: 0,
			SecondaryAnimTime:  0.3,
		}

		_, ok := suite.backend.BoneWorldMatrix(0, 1)

		suite.False(ok)
	})
}

// addTranslationClip registers a two-key translation clip for the given bone,
// interpolating from (from,0,0) at time 0 to (to,0,0) at time 1.
func addTranslationClip(b *skeletalAnimatorBackendImpl, bone uint32, from, to float32) uint32 {
	channels := []uint32{bone, 0, 2, 0, 0, 0, 0}
	return b.AddClip(1.0, 24.0, channels,
		[]float32{0, 1},
		[][3]float32{{from, 0, 0}, {to, 0, 0}},
		[][4]float32{{}, {}},
		[][3]float32{{1, 1, 1}, {1, 1, 1}},
		0,
	)
}

// addRotationClip registers a two-key rotation clip for the given bone.
func addRotationClip(b *skeletalAnimatorBackendImpl, bone uint32, rot0, rot1 [4]float32) uint32 {
	channels := []uint32{bone, 0, 0, 0, 2, 0, 0}
	return b.AddClip(1.0, 24.0, channels,
		[]float32{0, 1},
		[][3]float32{{}, {}},
		[][4]float32{rot0, rot1},
		[][3]float32{{1, 1, 1}, {1, 1, 1}},
		0,
	)
}

// addScaleClip registers a two-key scale clip for the given bone.
func addScaleClip(b *skeletalAnimatorBackendImpl, bone uint32, from, to [3]float32) uint32 {
	channels := []uint32{bone, 0, 0, 0, 0, 0, 2}
	return b.AddClip(1.0, 24.0, channels,
		[]float32{0, 1},
		[][3]float32{{}, {}},
		[][4]float32{{}, {}},
		[][3]float32{from, to},
		0,
	)
}
