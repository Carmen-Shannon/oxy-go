# Animator System

The `engine/renderer/animator` package implements the GPU compute animation system. It provides two pluggable backends — **simple** (per-instance position/rotation/scale) and **skeletal** (bone-based animation with clip blending) — behind a single `Animator` interface. Each frame, the animator stages dirty instance data into GPU buffer writes that are dispatched via a compute shader to produce final transforms for the vertex shader.

**Package path:** `github.com/Carmen-Shannon/oxy-go/engine/renderer/animator`

**Parent package:** [`engine/renderer`](README_RENDERER.md)

---

## Architecture

```
Animator (public interface)
 ├─ common.Delegate[Animator]   ← mock / test delegation
 └─ animator (unexported struct)
      ├─ common.DelegateImpl[Animator]
      ├── backendType   — BackendTypeSimple or BackendTypeSkeletal
      ├── backend       — AnimatorBackend (embeds simpleAnimatorBackend)
      │    ├── simpleAnimatorBackendImpl
      │    └── skeletalAnimatorBackendImpl
      └── model         — associated Model (skeleton + animations)
```

`AnimatorBackend` embeds `simpleAnimatorBackend` only; it covers the common per-instance transform, culling, and lifecycle operations. `skeletalAnimatorBackend` is a separate interface, reached via type assertion in the animator delegation layer.

---

## Backend Types

| Constant              | Value | Description                                                                                                                                    |
| --------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `BackendTypeSimple`   | `0`   | Per-instance position, rotation, and scale driven by a compute shader. Uses sparse dirty tracking with a bitset for efficient partial uploads. |
| `BackendTypeSkeletal` | `1`   | Bone-based animation with per-instance playback state, clip blending, and packed animation data. Uses contiguous dirty range tracking.         |

---

## Constructor

```go
func NewAnimator(
    backendType AnimatorBackendType,
    options ...AnimatorBuilderOption,
) Animator
```

Creates a new Animator with the specified backend. The backend is instantiated first, then builder options are applied.

---

## Builder Options

| Option                                     | Description                                                                |
| ------------------------------------------ | -------------------------------------------------------------------------- |
| `WithMaxInstances(maxInstances)`           | Sets the maximum number of instances the animator can manage.              |
| `WithModel(m, boneBinding, packedBinding)` | Assigns a Model and flattens its skeleton/animation data into the backend. |

---

## Animator Interface

### Instance Management

| Method                                 | Description                                                                                       |
| -------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `AddInstance() (uint32, error)`        | Registers a new instance. Auto-grows capacity if full (sets `needsRebuild`; the rebuild takes effect on the scene's next `PrepareCompute`). Returns the instance index. |
| `RemoveInstance(index) (uint32, bool)` | Swap-removes an instance. Returns the swapped index and whether a swap occurred. _(Experimental)_ |
| `InstanceCount() uint32`               | Number of active instances.                                                                       |
| `MaxInstances() uint32`                | Current capacity.                                                                                 |
| `Grow(newMax)`                         | Increases capacity, preserving existing data. Sets `needsRebuild`; the grow takes effect on the scene's next `PrepareCompute` pre-pass, not immediately. _(Experimental)_ |
| `NeedsRebuild() bool`                  | Whether `Grow` (or `AddInstance` auto-grow) set the flag that makes the scene's `PrepareCompute` pre-pass rebuild GPU bind groups. _(Experimental)_ |
| `ClearNeedsRebuild()`                  | Resets the rebuild flag after the scene's `PrepareCompute` pre-pass has rebuilt GPU bind groups (`scene.rebuildAnimatorGPU`). _(Experimental)_ |

`Grow` and `AddInstance` auto-grow take effect at runtime on the next `PrepareCompute`, not immediately: when `needsRebuild` is set, the scene's `PrepareCompute` pre-pass calls `WaitIdle()`, rebuilds the animator's GPU bind groups via `scene.rebuildAnimatorGPU` (reallocating only the capacity-scaled buffers and refreshing the derived physics-sync, bone-particle, and mesh-collider bind groups), then calls `ClearNeedsRebuild()`.

### Transform (Simple Backend)

These methods are primarily designed for the simple backend. On skeletal backends, they build/extract model matrices from position, rotation, and scale rather than using per-component GPU data:

| Method                                                          | Description                                                        |
| --------------------------------------------------------------- | ------------------------------------------------------------------ |
| `SetInstanceTransform(index, posXYZ, scaleXYZ)`                 | Sets position and scale for an instance.                           |
| `SetInstanceRotation(index, rotSpeedXYZ, rotXYZ)`               | Sets rotation speed and current rotation.                          |
| `SetInstanceData(index, posXYZ, scaleXYZ, rotSpeedXYZ, rotXYZ)` | Sets all transform data in a single call (reduced mutex overhead). |
| `InstanceTransform(index) (pos, scale)`                         | Returns position and scale.                                        |
| `InstanceRotation(index) (rotSpeed, rot)`                       | Returns rotation speed and current rotation.                       |

### Skeletal Animation

These methods no-op on simple backends (`BoneWorldMatrix` returns `false` instead):

| Method                                                                                                                                | Description                                                 |
| ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `SetBoneCount(count)`                                                                                                                 | Allocates the bone slice. Must be called before `SetBone`.  |
| `SetBone(index, inverseBindMatrix, localTranslation, localRotation, localScale, parentIndex, binding)`                                | Sets bone data at the given skeleton index. The `binding` parameter is retained for interface compatibility and ignored; the full bone buffer write is staged by `Flush`. |
| `AddClip(duration, ticksPerSecond, channels, keyframeTimes, keyframeTranslations, keyframeRotations, keyframeScales, binding) uint32` | Adds a flattened animation clip. Returns the clip index.    |
| `PlayAnimation(instanceIndex, clipIndex, loop)`                                                                                       | Starts playback of a clip on an instance.                   |
| `BlendToAnimation(instanceIndex, targetClipIndex, blendDuration)`                                                                     | Smoothly transitions to a new clip over `blendDuration`; a duration ≤ 0 switches to the target clip immediately (no blending). |
| `SetAnimationTime(instanceIndex, time)`                                                                                               | Sets the playback position.                                 |
| `SetAnimationSpeed(instanceIndex, speed)`                                                                                             | Sets the speed multiplier (1.0 = normal).                   |
| `IsBlending(instanceIndex) bool`                                                                                                      | Whether an instance is currently blending.                  |
| `BlendProgress(instanceIndex) float32`                                                                                                | Blend progress from 0.0 to 1.0.                             |
| `CancelBlend(instanceIndex)`                                                                                                          | Stops an in-progress blend.                                 |
| `BoneWorldMatrix(instanceIndex uint32, boneIndex int32)`                                                                               | Returns `([16]float32, bool)` — the column-major world bone matrix for the given instance/bone, or `false` (see below). |

`BoneWorldMatrix(instanceIndex uint32, boneIndex int32) ([16]float32, bool)` evaluates the CPU-side skeletal pose for a single bone, mirroring the skeletal compute shader: keyframe search, translation/rotation/scale interpolation (with quaternion slerp), clip blending, and parent×local matrix accumulation, with the instance model transform applied. It returns `false` for the simple backend, for invalid indices, or when the backend needs a rebuild; the returned matrix is column-major.

### GPU-Owned Transform Methods

| Method                                                   | Description                                                                                                                                                             |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SetInstanceGPUOwnedTransform(index uint32, owned bool)` | Marks the instance's model matrix as owned by an external GPU writer (the physics sync shader) instead of the animator. No-op on the simple backend. See [GPU-Owned Model Transforms](#gpu-owned-model-transforms-skeletal). |

### Bind Group Providers

| Method                                                             | Description                                                |
| ------------------------------------------------------------------ | ---------------------------------------------------------- |
| `ComputeBindGroupProvider() bind_group_provider.BindGroupProvider` | Returns the bind group provider for the compute dispatch   |
| `OutputBindGroupProvider() bind_group_provider.BindGroupProvider`  | Returns the bind group provider for the output/result data |

### Model

| Method                                    | Description                                                                                        |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `Model() model.Model`                     | Returns the associated Model, or `nil`.                                                            |
| `SetModel(m, boneBinding, packedBinding)` | Assigns a Model. For skinned models, flattens skeleton bones and animation clips into the backend. |

### Frustum Culling

| Method                                   | Description                                                                    |
| ---------------------------------------- | ------------------------------------------------------------------------------ |
| `SetFrustumPlanes(planes)`               | Updates the six frustum planes for GPU culling. Enables culling on first call. |
| `SetBoundingRadius(radius)`              | Sets the object-space bounding sphere radius.                                  |
| `BoundingRadius() float32`               | Returns the current bounding radius.                                           |
| `CullingEnabled() bool`                  | Whether culling is active.                                                     |
| `IndirectBuffer(binding) *wgpu.Buffer`   | Returns the GPU indirect draw arguments buffer, or `nil`.                      |
| `ResetIndirectArgs(indexCount, binding)` | Zeros the indirect args instance count before each compute dispatch.           |

### Frame Lifecycle

| Method                                                     | Description                                                                                                                                   |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `PrepareFrame(deltaTime, binding)`                         | Advances animation state, stages per-frame uniform data. For skeletal backends, advances playback time, handles looping and blend resolution. |
| `Flush(instanceBinding, boneBinding, modelBinding) uint32` | Stages dirty instance data as GPU buffer writes (the skeletal backend skips GPU-owned model matrices). Returns the number of instances flushed.                                                     |
| `StagedWriteData() []bind_group_provider.BufferWrite`      | Returns and clears pending GPU buffer writes for the Renderer to submit.                                                                      |
| `Release()`                                                | Frees all GPU resources held by this animator.                                                                                                |

### Metadata

| Method                              | Description               |
| ----------------------------------- | ------------------------- |
| `BackendType() AnimatorBackendType` | Returns the backend type. |

---

## GPU Types

All GPU structs are std430-aligned. Most have embedded WGSL source files loaded via `//go:embed`; `GPUKeyFrame`, `GPUChannelHeader`, and `GPUClipHeader` are packed data types with no embedded WGSL. Each type implements `Size() int` and `Marshal() []byte`.

| Go Type                    | WGSL Type               | Size  | Backend  | Description                                                                                                   |
| -------------------------- | ----------------------- | ----- | -------- | ------------------------------------------------------------------------------------------------------------- |
| `GPUInstanceData`          | `InstanceData`          | 80 B  | Output   | Per-instance 4×4 model matrix (compute output).                                                               |
| `GPUAnimationData`         | `AnimationData`         | 64 B  | Simple   | Per-instance rotation, position, scale (compute input).                                                       |
| `GPUSkeletalAnimationData` | `SkeletalAnimationData` | 32 B  | Skeletal | Per-instance primary clip index, animation time, blend weight, secondary clip index, secondary clip time, and renderer-visible per-instance flags. |
| `GPUAnimationGlobals`      | `AnimationGlobals`      | 240 B | Skeletal | Per-frame uniform: counts, offsets, frustum planes.                                                           |
| `GPUGlobalData`            | `GlobalData`            | 224 B | Simple   | Per-frame uniform: instance count, delta time, frustum planes.                                                |
| `GPUFrustumPlane`          | `FrustumPlane`          | 16 B  | Both     | Single frustum plane (normal + distance).                                                                     |
| `GPUIndirectArgs`          | `IndirectArgs`          | 20 B  | Both     | DrawIndexedIndirect arguments written by compute shader.                                                      |
| `GPUBoneInfo`              | `BoneInfo`              | 112 B | Skeletal | Inverse bind matrix, local transform, parent index.                                                           |
| `GPUKeyFrame`              | —                       | 64 B  | Skeletal | Time, translation, rotation, scale per keyframe.                                                              |
| `GPUChannelHeader`         | —                       | 32 B  | Skeletal | Bone index + keyframe offsets/counts per channel.                                                             |
| `GPUClipHeader`            | —                       | 16 B  | Skeletal | Duration, ticks/sec, channel offset/count per clip.                                                           |

---

## Dirty Tracking

### Simple Backend

Uses **sparse bitset tracking**. Each mutated instance index is enqueued into `dirtyIndices` with O(1) dedup via a `uint64` bitset. On `Flush`, indices are sorted (insertion sort) and coalesced into contiguous GPU buffer writes to minimize write commands.

### Skeletal Backend

Uses **contiguous dirty range tracking** (`dirtyStart`/`dirtyEnd`). Instance data and bone data are uploaded as a single contiguous range per write, while model matrices are uploaded as contiguous sub-ranges of the dirty window excluding `gpuModelOwned` entries (see [GPU-Owned Model Transforms](#gpu-owned-model-transforms-skeletal)). Separate dirty flags exist for instance data, bone data, and model matrices.

---

## GPU-Owned Model Transforms (Skeletal)

`SetInstanceGPUOwnedTransform(index, owned)` marks an instance's model matrix as owned by an external GPU writer — the physics sync shader (`physics-sync-skeletal.wgsl`) — instead of the animator. It is a no-op on the simple backend.

The skeletal backend tracks ownership in a per-instance tri-state `gpuOwnedModel []uint8`:

| Value                  | Meaning                                                      |
| ---------------------- | ------------------------------------------------------------ |
| `gpuModelCPUOwned`     | `0` — CPU-owned; `Flush` uploads the instance normally       |
| `gpuModelOwnedInitial` | `1` — initial CPU seed pending; upload once per frame slot   |
| `gpuModelOwned`        | `2` — GPU-owned; CPU uploads are skipped                     |

`Flush` uploads only contiguous sub-ranges of the dirty window whose entries are not `gpuModelOwned` (the staging slice is offset to the destination byte offset). `gpuModelOwnedInitial` entries are uploaded once per frame slot to seed the destination slot. Promotion from `gpuModelOwnedInitial` → `gpuModelOwned` happens only on the final flush pass (`modelFlushRemaining <= 1`): `model_data` is double-buffered per frame slot and the sync shader preserves scale from the destination slot's matrix, so both slots must receive the CPU seed first.

`Grow` demotes `gpuModelOwned` entries back to `gpuModelOwnedInitial` so rebuilt buffers are re-seeded. `RemoveInstance` maps a swapped-in entry that is not CPU-owned to `gpuModelOwnedInitial` at the destination and clears the vacated slot to `gpuModelCPUOwned`.

---

## Packed Animation Buffer (Skeletal)

The skeletal backend packs all animation data into a single `array<u32>` GPU buffer:

```
[ clip headers (4 u32 each) ][ channel headers (8 u32 each) ][ keyframes (16 u32 each) ]
```

Offsets (`channelDataOffset`, `keyframeDataOffset`) are stored in the per-frame `AnimationGlobals` uniform so the compute shader can index into each section.

---

## WGSL Assets

| Asset File                     | Embedded Variable                | WGSL Struct               |
| ------------------------------ | -------------------------------- | ------------------------- |
| `animation-data.wgsl`          | `GPUAnimationDataSource`         | `AnimationData`           |
| `animation-globals.wgsl`       | `GPUAnimationGlobalsSource`      | `AnimationGlobals`        |
| `bone-info.wgsl`               | `GPUBoneInfoSource`              | `BoneInfo`                |
| `frustum-plane.wgsl`           | `GPUFrustumPlaneSource`          | `FrustumPlane`            |
| `indirect-args.wgsl`           | `GPUIndirectArgsSource`          | `IndirectArgs`            |
| `instance-data.wgsl`           | `GPUInstanceDataSource`          | `InstanceData`            |
| `simple-globals.wgsl`          | `GPUGlobalDataSource`            | `GlobalData`              |
| `skeletal-animation-data.wgsl` | `GPUSkeletalAnimationDataSource` | `SkeletalAnimationData`   |
| `simple-compute.wgsl`          | —                                | Compute shader (simple)   |
| `skeletal-compute.wgsl`        | —                                | Compute shader (skeletal) |

---

## Files

| File                           | Purpose                                                                                                                             |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `animator.go`                  | `Animator` interface definition, all delegation method implementations forwarding to `AnimatorBackend`                              |
| `animator_backend.go`          | `AnimatorBackendType` enum, `AnimatorBackend` interface (embeds `simpleAnimatorBackend`)                                                                       |
| `animator_builder.go`          | `AnimatorBuilderOption` type, `WithMaxInstances` and `WithModel` builder functions, `NewAnimator` constructor                       |
| `animator_impl.go`             | `animator` unexported struct definition (fields: `backendType AnimatorBackendType`, `backend AnimatorBackend`, `model model.Model`, `lc lifecycle.Lifecycle`) |
| `gpu_types.go`                 | All GPU-aligned structs with `Size()`, `Marshal()`, and embedded WGSL sources                                                       |
| `simple_animator_backend.go`   | `simpleAnimatorBackend` interface + `simpleAnimatorBackendImpl` (sparse dirty tracking, transform staging)                          |
| `skeletal_animator_backend.go` | `skeletalAnimatorBackend` interface + `skeletalAnimatorBackendImpl` (bone data, clip storage, blend transitions, packed buffer)     |
| `assets/`                      | 8 embedded `.wgsl` struct definition files + 2 compute shader files                                                                 |
