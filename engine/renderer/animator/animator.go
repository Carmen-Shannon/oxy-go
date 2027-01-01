// Package animator provides animation orchestration for instance data used by the renderer.
//
// [Animator] is the primary interface in this package, bridging simple instance animation and
// skeletal animation backends behind a shared API. The package is also responsible for per-frame
// GPU staging and flush preparation for animation compute and output buffers.
package animator

import (
	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// Animator defines the public interface for the animation system.
//
// The Animator manages per-instance animation state and stages GPU buffer writes each frame
// for processing by a compute shader. It delegates to an AnimatorBackend which provides
// the actual implementation for either simple instanced animation or skeletal bone animation.
//
// Methods specific to a particular backend type will no-op when called on an Animator
// using a different backend. The transform methods (SetInstanceTransform, SetInstanceRotation,
// and SetInstanceData) are implemented by both backends, while the skeletal-only methods
// (SetBoneCount, SetBone, AddClip, PlayAnimation, BlendToAnimation, SetAnimationTime,
// SetAnimationSpeed, IsBlending, BlendProgress, CancelBlend) no-op on simple backends.
type Animator interface {
	common.Delegate[Animator]

	// MaxInstances returns the maximum number of instances this animator can manage.
	//
	// Returns:
	//   - uint32: the maximum number of instances supported
	MaxInstances() uint32

	// ComputeBindGroupProvider returns the BindGroupProvider for the compute shader.
	// The provider holds layout info and GPU resources needed for the animation compute pass.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the compute shader BindGroupProvider
	ComputeBindGroupProvider() bind_group_provider.BindGroupProvider

	// OutputBindGroupProvider returns the BindGroupProvider for the vertex shader.
	// The provider holds the output buffer that the compute shader writes and the vertex shader reads.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the output BindGroupProvider
	OutputBindGroupProvider() bind_group_provider.BindGroupProvider

	// AddInstance registers a new instance with this animator.
	// If the current capacity is exceeded, the backend will automatically grow.
	//
	// Returns:
	//   - uint32: the index of the newly registered instance
	//   - error: an error if the instance could not be added
	AddInstance() (uint32, error)

	// TODO: experimental method for managing the Animator's instance size.
	// Grow increases the maximum instance capacity to newMax, preserving all existing
	// instance data. The CPU-side instance slice is reallocated and copied, and the
	// needsRebuild flag is set. The scene's PrepareCompute pre-pass then rebuilds
	// the GPU buffers using the buffer size overrides from InitBindGroup and calls
	// ClearNeedsRebuild. No-op if newMax is less than or equal to the current capacity.
	//
	// Parameters:
	//   - newMax: the new maximum number of instances to support
	Grow(newMax uint32)

	// TODO: experimental method for managing the Animator's instance size.
	// RemoveInstance removes the instance at the given index using a swap-remove strategy.
	// The last instance's data (animation data, playback state, and model matrix for the
	// skeletal backend) is copied into the removed slot and instanceCount is decremented.
	// When a swap occurs the caller must update the swapped GameObject's stored instance
	// index to `index`. Returns false when no swap occurred (the removed index was the
	// last instance, or it was out of range).
	//
	// Parameters:
	//   - index: the instance index to remove
	//
	// Returns:
	//   - uint32: the old last index that was swapped into the removed slot (only meaningful when bool is true)
	//   - bool: true if the last instance was swapped into the removed slot
	RemoveInstance(index uint32) (uint32, bool)

	// TODO: experimental method for managing the Animator's instance size.
	// NeedsRebuild reports whether a Grow has occurred that requires the scene's
	// PrepareCompute pre-pass to recreate the GPU buffers.
	//
	// Returns:
	//   - bool: true if a rebuild is pending
	NeedsRebuild() bool

	// TODO: experimental method for managing the Animator's instance size.
	// ClearNeedsRebuild resets the needsRebuild flag. The scene calls this after its
	// PrepareCompute pre-pass has rebuilt the GPU buffers via scene.rebuildAnimatorGPU.
	ClearNeedsRebuild()

	// InstanceCount returns the current number of registered instances.
	//
	// Returns:
	//   - uint32: the number of active instances
	InstanceCount() uint32

	// StagedWriteData returns and clears the pending GPU buffer writes.
	// The Renderer should call this to drain staged writes and submit them via WriteBuffers.
	//
	// Returns:
	//   - []bind_group_provider.BufferWrite: the slice of pending buffer writes
	StagedWriteData() []bind_group_provider.BufferWrite

	// Flush stages the dirty instance data as GPU buffer writes.
	// Call this after modifying instance transforms, rotations, or animation state.
	//
	// Parameters:
	//   - instanceBinding: the bind group binding index for the compute shader's instance buffer, used for staging GPU writes
	//   - boneBinding: the bind group binding index for the compute shader's bone buffer, used for staging GPU writes
	//   - modelBinding: the bind group binding index for the compute shader's model buffer, used for staging GPU writes
	//
	// Returns:
	//   - uint32: the number of instances that were flushed
	Flush(instanceBinding, boneBinding, modelBinding int) uint32

	// PrepareFrame advances animation state by deltaTime and stages per-frame uniform data.
	// For skeletal backends this also advances playback time, handles looping, and resolves blends.
	// The binding parameter specifies which bind group index the per-frame data should be written to.
	//
	// Parameters:
	//   - deltaTime: elapsed time since the last frame in seconds
	//   - binding: the bind group index for per-frame uniform data in the compute shader, used for staging GPU writes
	PrepareFrame(deltaTime float32, binding int)

	// Release frees all GPU resources held by this animator and its providers.
	Release()

	// BackendType returns the type of backend this animator is using.
	//
	// Returns:
	//   - AnimatorBackendType: the backend type (BackendTypeSimple or BackendTypeSkeletal)
	BackendType() AnimatorBackendType

	// SetInstanceTransform sets the position and scale for a specific instance.
	// Simple backends store posXYZ and scaleXYZ in the instance data. Skeletal backends
	// rebuild the instance model matrix from the position and scale (with zero rotation)
	// and mark the model data dirty.
	//
	// Parameters:
	//   - index: the instance index to update
	//   - posXYZ: the position as [3]float32 (x, y, z)
	//   - scaleXYZ: the scale as [3]float32 (x, y, z)
	SetInstanceTransform(index uint32, posXYZ, scaleXYZ [3]float32)

	// SetInstanceRotation sets the rotation speed and current rotation for a specific instance.
	// Simple backends store both rotSpeedXYZ and rotXYZ in the instance data. Skeletal backends
	// apply rotXYZ as an Euler rotation to the instance model matrix and ignore rotSpeedXYZ.
	//
	// Parameters:
	//   - index: the instance index to update
	//   - rotSpeedXYZ: rotation speed in radians per frame around each axis as [3]float32
	//   - rotXYZ: current rotation angles around each axis as [3]float32
	SetInstanceRotation(index uint32, rotSpeedXYZ, rotXYZ [3]float32)

	// SetInstanceData sets all transform data for a specific instance in a single call,
	// combining SetInstanceTransform and SetInstanceRotation to reduce mutex overhead.
	// Simple backends store posXYZ, scaleXYZ, rotSpeedXYZ, and rotXYZ in the instance data.
	// Skeletal backends store rotSpeedXYZ and rotXYZ for later retrieval via InstanceRotation
	// and build the instance model matrix from position, scale, and rotation.
	//
	// Parameters:
	//   - index: the instance index to update
	//   - posXYZ: the position as [3]float32 (x, y, z)
	//   - scaleXYZ: the scale as [3]float32 (x, y, z)
	//   - rotSpeedXYZ: rotation speed in radians per frame around each axis as [3]float32
	//   - rotXYZ: current rotation angles around each axis as [3]float32
	SetInstanceData(index uint32, posXYZ, scaleXYZ, rotSpeedXYZ, rotXYZ [3]float32)

	// SetInstanceFlags sets renderer-visible per-instance flags for a specific instance.
	//
	// Parameters:
	//   - index: the instance index to update
	//   - flags: the per-instance flag bitmask to upload
	SetInstanceFlags(index uint32, flags uint32)

	// SetInstanceGPUOwnedTransform marks whether an instance's model matrix is
	// owned by an external GPU writer (such as the physics sync shader). CPU
	// model matrix uploads are skipped for GPU-owned instances. No-op on simple
	// backends.
	//
	// Parameters:
	//   - index: the instance index to update
	//   - owned: true when an external GPU writer owns the instance transform
	SetInstanceGPUOwnedTransform(index uint32, owned bool)

	// SetBoneCount allocates the bone slice for the skeleton.
	// Must be called before SetBone. No-op on simple backends.
	//
	// Parameters:
	//   - count: the number of bones in the skeleton
	SetBoneCount(count uint32)

	// SetBone sets bone data at the given index in the skeleton.
	// No-op on simple backends.
	//
	// Parameters:
	//   - index: the bone index
	//   - inverseBindMatrix: the 4x4 inverse bind matrix as 16 floats (column-major)
	//   - localTranslation: the bone's local translation as [3]float32
	//   - localRotation: the bone's local rotation quaternion as [4]float32 (x, y, z, w)
	//   - localScale: the bone's local scale as [3]float32
	//   - parentIndex: the parent bone index, or -1 for root bones
	//   - binding: retained for interface compatibility; the full bone buffer write is staged by Flush
	SetBone(index uint32, inverseBindMatrix [16]float32, localTranslation [3]float32, localRotation [4]float32, localScale [3]float32, parentIndex int32, binding int)

	// AddClip adds an animation clip from pre-flattened channel and keyframe data.
	// No-op on simple backends (returns 0).
	//
	// Parameters:
	//   - duration: the total clip duration in seconds
	//   - ticksPerSecond: the playback tick rate
	//   - channels: flat slice of channel data, 7 uint32 values per channel: [boneIndex, posKeyOffset, posKeyCount, rotKeyOffset, rotKeyCount, scaleKeyOffset, scaleKeyCount, ...]
	//   - keyframeTimes: time value for each keyframe
	//   - keyframeTranslations: translation per keyframe as [][3]float32
	//   - keyframeRotations: rotation per keyframe as [][4]float32
	//   - keyframeScales: scale per keyframe as [][3]float32
	//   - binding: the bind group index for clip data uniforms in the compute shader, used for staging GPU writes
	//
	// Returns:
	//   - uint32: the index of the added clip
	AddClip(duration, ticksPerSecond float32, channels []uint32, keyframeTimes []float32, keyframeTranslations [][3]float32, keyframeRotations [][4]float32, keyframeScales [][3]float32, binding int) uint32

	// PlayAnimation starts playback of an animation clip on a specific instance.
	// No-op on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to animate
	//   - clipIndex: the animation clip to play
	//   - loop: whether the animation should loop
	PlayAnimation(instanceIndex, clipIndex uint32, loop bool)

	// BlendToAnimation smoothly transitions an instance from its current animation to a new clip.
	// A blendDuration of zero or less switches to the target clip immediately (no blending).
	// No-op on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to blend
	//   - targetClipIndex: the clip to blend to
	//   - blendDuration: the transition time in seconds; zero or negative switches instantly
	BlendToAnimation(instanceIndex, targetClipIndex uint32, blendDuration float32)

	// SetAnimationTime sets the playback position for an instance.
	// No-op on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to update
	//   - time: the playback time in seconds
	SetAnimationTime(instanceIndex uint32, time float32)

	// BoneWorldMatrix computes the world-space matrix of the given bone for the
	// given instance from the current CPU animation state without GPU readback.
	// The matrix is column-major and includes the instance's model transform.
	// Returns false for non-skeletal backends, invalid indices, or unavailable poses.
	//
	// Parameters:
	//   - instanceIndex: the instance index within the animator
	//   - boneIndex: the bone index within the skeleton
	//
	// Returns:
	//   - [16]float32: the column-major world-space bone matrix
	//   - bool: true when the matrix could be resolved
	BoneWorldMatrix(instanceIndex uint32, boneIndex int32) ([16]float32, bool)

	// SetAnimationSpeed sets the playback speed multiplier for an instance.
	// No-op on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to update
	//   - speed: the speed multiplier (1.0 = normal, 0.5 = half speed)
	SetAnimationSpeed(instanceIndex uint32, speed float32)

	// IsBlending returns whether an instance is currently blending between animations.
	// Returns false on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to check
	//
	// Returns:
	//   - bool: true if the instance is blending
	IsBlending(instanceIndex uint32) bool

	// BlendProgress returns the current blend progress for an instance.
	// Returns 0 on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to check
	//
	// Returns:
	//   - float32: blend progress from 0.0 (start) to 1.0 (complete)
	BlendProgress(instanceIndex uint32) float32

	// CancelBlend stops an in-progress blend and keeps the current primary animation.
	// No-op on simple backends.
	//
	// Parameters:
	//   - instanceIndex: the instance to cancel blending for
	CancelBlend(instanceIndex uint32)

	// Model retrieves the Model associated with this animator, or nil if not set.
	//
	// Returns:
	//   - model.Model: the associated model or nil
	Model() model.Model

	// SetModel assigns a Model and internalizes its skeleton and animation data into the backend.
	// For skinned models this calls SetBoneCount and SetBone for each bone, then AddClip for each
	// animation clip. For non-skinned models only the reference is stored.
	//
	// Parameters:
	//   - m: the Model to associate with this animator
	//   - boneBinding: retained for interface compatibility; the bone binding used for staging is supplied to Flush
	//   - packedBinding: the binding index for the packed animation data buffer in the compute shader
	SetModel(m model.Model, boneBinding, packedBinding int)

	// SetFrustumPlanes updates the six frustum planes used for GPU frustum culling.
	// Calling this enables culling for the animator. Planes should be extracted from
	// the current view-projection matrix each frame.
	//
	// Parameters:
	//   - planes: the six frustum planes in GPU-aligned format
	SetFrustumPlanes(planes [6]GPUFrustumPlane)

	// SetBoundingRadius sets the object-space bounding sphere radius used for frustum culling.
	//
	// Parameters:
	//   - radius: the bounding sphere radius
	SetBoundingRadius(radius float32)

	// SetBoundingBox sets the model-space AABB corners uploaded to the GPU for Hi-Z
	// occlusion culling. Should be called once at creation with mdl.BoundingMin()/BoundingMax().
	//
	// Parameters:
	//   - min: model-space minimum AABB corner
	//   - max: model-space maximum AABB corner
	SetBoundingBox(min, max [3]float32)

	// BoundingRadius returns the current bounding sphere radius used for frustum culling.
	//
	// Returns:
	//   - float32: the bounding sphere radius
	BoundingRadius() float32

	// SetScreenSize sets the screen dimensions used for Hi-Z screen-space projection.
	//
	// Parameters:
	//   - width: the screen width in pixels
	//   - height: the screen height in pixels
	SetScreenSize(width, height int)

	// SetProjectionX sets the projection matrix X component (column 0, row 0) used for
	// converting world-space bounding spheres to screen space for Hi-Z occlusion.
	//
	// Parameters:
	//   - projX: the [0][0] element of the projection matrix
	SetProjectionX(projX float32)

	// SetHiZMipCount sets the number of mip levels in the Hi-Z depth pyramid.
	//
	// Parameters:
	//   - count: the number of mip levels
	SetHiZMipCount(count int)

	// SetViewProj sets the current view-projection matrix for Hi-Z world-space projection.
	//
	// Parameters:
	//   - vp: the view-projection matrix as a column-major [16]float32
	SetViewProj(vp [16]float32)

	// HiZBindGroupProvider returns the BindGroupProvider for the Hi-Z occlusion texture
	// at @group(1) in the compute shader.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the Hi-Z bind group provider, or nil
	HiZBindGroupProvider() bind_group_provider.BindGroupProvider

	// IndirectBuffer returns the GPU buffer used for DrawIndexedIndirect arguments.
	// Returns nil when culling is not enabled or GPU resources are not initialized.
	//
	// Parameters:
	//   - binding: the bind group index for the indirect buffer
	//
	// Returns:
	//   - *wgpu.Buffer: the indirect draw arguments buffer, or nil
	IndirectBuffer(binding int) *wgpu.Buffer

	// CullingEnabled returns whether GPU frustum culling is active for this animator.
	//
	// Returns:
	//   - bool: true if frustum planes have been set and culling is active
	CullingEnabled() bool

	// ResetIndirectArgs stages a buffer write that zeros the indirect args instance count
	// before each compute dispatch, so the shader can atomically count visible instances.
	//
	// Parameters:
	//   - indexCount: the number of indices in the mesh's index buffer
	//  - binding: the bind group index for the indirect args buffer
	ResetIndirectArgs(indexCount uint32, binding int)

	// InstanceTransform returns the position and scale for a specific instance.
	// On skeletal backends the values are extracted from the instance's model matrix.
	//
	// Parameters:
	//   - index: the instance index to query
	//
	// Returns:
	//   - pos: the position as [3]float32 (x, y, z)
	//   - scale: the scale as [3]float32 (x, y, z)
	InstanceTransform(index uint32) (pos, scale [3]float32)

	// InstanceRotation returns the rotation speed and current rotation for a specific instance.
	// Simple backends return the stored RotSpeed and Rot fields. Skeletal backends return the
	// per-instance rotation speed and Euler rotation values stored by SetInstanceData and
	// SetInstanceRotation.
	//
	// Parameters:
	//   - index: the instance index to query
	//
	// Returns:
	//   - rotSpeed: the rotation speed as [3]float32
	//   - rot: the current rotation as [3]float32
	InstanceRotation(index uint32) (rotSpeed, rot [3]float32)

	// Lifecycle returns the Lifecycle object for this Animator, allowing external code to manage its lifecycle.
	//
	// Returns:
	//   - lifecycle.Lifecycle: the Lifecycle object for this Animator
	Lifecycle() lifecycle.Lifecycle
}

var _ Animator = &animator{}

func (a *animator) MaxInstances() uint32                       { return a.backend.MaxInstances() }
func (a *animator) Release()                                   { a.backend.Release() }
func (a *animator) BackendType() AnimatorBackendType           { return a.backendType }
func (a *animator) Model() model.Model                         { return a.model }
func (a *animator) SetFrustumPlanes(planes [6]GPUFrustumPlane) { a.backend.SetFrustumPlanes(planes) }
func (a *animator) SetBoundingRadius(radius float32)           { a.backend.SetBoundingRadius(radius) }
func (a *animator) SetBoundingBox(min, max [3]float32)         { a.backend.SetBoundingBox(min, max) }
func (a *animator) BoundingRadius() float32                    { return a.backend.BoundingRadius() }
func (a *animator) IndirectBuffer(binding int) *wgpu.Buffer    { return a.backend.IndirectBuffer(binding) }
func (a *animator) CullingEnabled() bool                       { return a.backend.CullingEnabled() }
func (a *animator) NeedsRebuild() bool                         { return a.backend.NeedsRebuild() }
func (a *animator) ClearNeedsRebuild()                         { a.backend.ClearNeedsRebuild() }
func (a *animator) InstanceCount() uint32                      { return a.backend.InstanceCount() }
func (a *animator) AddInstance() (uint32, error)               { return a.backend.AddInstance() }
func (a *animator) Grow(newMax uint32)                         { a.backend.Grow(newMax) }
func (a *animator) Lifecycle() lifecycle.Lifecycle             { return a.lc }

func (a *animator) IsBlending(instanceIndex uint32) bool {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		return sk.IsBlending(instanceIndex)
	}
	return false
}

func (a *animator) SetBoneCount(count uint32) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.SetBoneCount(count)
	}
}
func (a *animator) CancelBlend(instanceIndex uint32) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.CancelBlend(instanceIndex)
	}
}

func (a *animator) ComputeBindGroupProvider() bind_group_provider.BindGroupProvider {
	return a.backend.ComputeBindGroupProvider()
}

func (a *animator) OutputBindGroupProvider() bind_group_provider.BindGroupProvider {
	return a.backend.OutputBindGroupProvider()
}

func (a *animator) RemoveInstance(index uint32) (uint32, bool) {
	return a.backend.RemoveInstance(index)
}

func (a *animator) StagedWriteData() []bind_group_provider.BufferWrite {
	return a.backend.StagedWriteData()
}

func (a *animator) SetInstanceTransform(index uint32, posXYZ, scaleXYZ [3]float32) {
	a.backend.SetInstanceTransform(index, posXYZ, scaleXYZ)
}

func (a *animator) SetInstanceRotation(index uint32, rotSpeedXYZ, rotXYZ [3]float32) {
	a.backend.SetInstanceRotation(index, rotSpeedXYZ, rotXYZ)
}

func (a *animator) SetInstanceData(index uint32, posXYZ, scaleXYZ, rotSpeedXYZ, rotXYZ [3]float32) {
	a.backend.SetInstanceData(index, posXYZ, scaleXYZ, rotSpeedXYZ, rotXYZ)
}

func (a *animator) SetInstanceFlags(index uint32, flags uint32) {
	a.backend.SetInstanceFlags(index, flags)
}

func (a *animator) SetInstanceGPUOwnedTransform(index uint32, owned bool) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.SetInstanceGPUOwnedTransform(index, owned)
	}
}

func (a *animator) Flush(instanceBinding, boneBinding, modelBinding int) uint32 {
	return a.backend.Flush(instanceBinding, boneBinding, modelBinding)
}

func (a *animator) PrepareFrame(deltaTime float32, binding int) {
	a.backend.PrepareFrame(deltaTime, binding)
}

func (a *animator) SetBone(index uint32, inverseBindMatrix [16]float32, localTranslation [3]float32, localRotation [4]float32, localScale [3]float32, parentIndex int32, binding int) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.SetBone(index, inverseBindMatrix, localTranslation, localRotation, localScale, parentIndex, binding)
	}
}

func (a *animator) AddClip(duration, ticksPerSecond float32, channels []uint32, keyframeTimes []float32, keyframeTranslations [][3]float32, keyframeRotations [][4]float32, keyframeScales [][3]float32, binding int) uint32 {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		return sk.AddClip(duration, ticksPerSecond, channels, keyframeTimes, keyframeTranslations, keyframeRotations, keyframeScales, binding)
	}
	return 0
}

func (a *animator) PlayAnimation(instanceIndex, clipIndex uint32, loop bool) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.PlayAnimation(instanceIndex, clipIndex, loop)
	}
}

func (a *animator) BlendToAnimation(instanceIndex, targetClipIndex uint32, blendDuration float32) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.BlendToAnimation(instanceIndex, targetClipIndex, blendDuration)
	}
}

func (a *animator) SetAnimationTime(instanceIndex uint32, time float32) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.SetAnimationTime(instanceIndex, time)
	}
}

func (a *animator) BoneWorldMatrix(instanceIndex uint32, boneIndex int32) ([16]float32, bool) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		return sk.BoneWorldMatrix(instanceIndex, boneIndex)
	}
	return [16]float32{}, false
}

func (a *animator) SetAnimationSpeed(instanceIndex uint32, speed float32) {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		sk.SetAnimationSpeed(instanceIndex, speed)
	}
}

func (a *animator) BlendProgress(instanceIndex uint32) float32 {
	if sk, ok := a.backend.(skeletalAnimatorBackend); ok {
		return sk.BlendProgress(instanceIndex)
	}
	return 0
}

func (a *animator) ResetIndirectArgs(indexCount uint32, binding int) {
	a.backend.ResetIndirectArgs(indexCount, binding)
}

func (a *animator) InstanceTransform(index uint32) (pos, scale [3]float32) {
	return a.backend.InstanceTransform(index)
}

func (a *animator) InstanceRotation(index uint32) (rotSpeed, rot [3]float32) {
	return a.backend.InstanceRotation(index)
}

func (a *animator) SetScreenSize(width, height int) {
	a.backend.SetScreenSize(width, height)
}

func (a *animator) SetProjectionX(projX float32) {
	a.backend.SetProjectionX(projX)
}

func (a *animator) SetHiZMipCount(count int) {
	a.backend.SetHiZMipCount(count)
}

func (a *animator) SetViewProj(vp [16]float32) {
	a.backend.SetViewProj(vp)
}

func (a *animator) HiZBindGroupProvider() bind_group_provider.BindGroupProvider {
	return a.backend.HiZBindGroupProvider()
}

func (a *animator) SetModel(m model.Model, boneBinding, packedBinding int) {
	a.model = m

	if !m.Skinned() || m.Skeleton() == nil {
		return
	}

	// Flatten skeleton into backend bone data
	skel := m.Skeleton()
	a.SetBoneCount(uint32(len(skel.Bones)))
	for i, bone := range skel.Bones {
		a.SetBone(
			uint32(i),
			bone.InverseBindMatrix,
			bone.LocalTransform.Translation,
			bone.LocalTransform.Rotation,
			bone.LocalTransform.Scale,
			bone.ParentIndex,
			boneBinding,
		)
	}

	// Flatten each animation clip into the backend's flat format
	for _, clip := range m.Animations() {
		var channels []uint32
		var times []float32
		var translations [][3]float32
		var rotations [][4]float32
		var scales [][3]float32

		for _, ch := range clip.Channels {
			posOff := uint32(len(times))
			posCnt := uint32(len(ch.PositionKeys))
			for _, k := range ch.PositionKeys {
				times = append(times, k.Time)
				translations = append(translations, k.Value)
				rotations = append(rotations, [4]float32{})
				scales = append(scales, [3]float32{1, 1, 1})
			}

			rotOff := uint32(len(times))
			rotCnt := uint32(len(ch.RotationKeys))
			for _, k := range ch.RotationKeys {
				times = append(times, k.Time)
				translations = append(translations, [3]float32{})
				rotations = append(rotations, k.Value)
				scales = append(scales, [3]float32{1, 1, 1})
			}

			scaleOff := uint32(len(times))
			scaleCnt := uint32(len(ch.ScaleKeys))
			for _, k := range ch.ScaleKeys {
				times = append(times, k.Time)
				translations = append(translations, [3]float32{})
				rotations = append(rotations, [4]float32{})
				scales = append(scales, k.Value)
			}

			channels = append(channels,
				uint32(ch.BoneIndex),
				posOff, posCnt,
				rotOff, rotCnt,
				scaleOff, scaleCnt,
			)
		}

		a.AddClip(clip.Duration, clip.TicksPerSecond, channels, times, translations, rotations, scales, packedBinding)
	}
}
