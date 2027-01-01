# Oxy Physics System

The `physics` package implements a GPU-accelerated rigid body physics simulation built on the Discrete Element Method (DEM) described in [GPU Gems 3, Chapter 29](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-29-real-time-rigid-body-simulation-gpus). Rigid bodies are decomposed into spherical particles, and all collision detection, force computation, and integration run entirely on the GPU via WebGPU compute shaders. A fixed-timestep accumulator on the CPU drives per-frame dispatches while asynchronous readback keeps CPU-side state in sync.

The `physics` package also contains the `fluid` sub-package, a GPU position-based fluid (PBF) solver with GPU surface extraction and an optional 2D wave overlay. See [Fluid Simulation](#fluid-simulation).

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Simulation Pipeline](#simulation-pipeline)
- [RigidBody](#rigidbody)
  - [Creating a RigidBody](#creating-a-rigidbody)
  - [RigidBody Builder Options](#rigidbody-builder-options)
  - [RigidBody Interface](#rigidbody-interface)
- [Particle](#particle)
  - [VoxelizeMesh](#voxelizemesh)
  - [AssignBoneIndices](#assignboneindices)
- [Constants](#constants)
- [Physics Controller](#physics-controller)
  - [Creating a Physics Controller](#creating-a-physics-controller)
  - [Physics Builder Options](#physics-builder-options)
  - [Physics Interface](#physics-interface)
  - [Collision Events](#collision-events)
- [GPU Types](#gpu-types)
  - [GPUBody](#gpubody)
  - [GPUParticle](#gpuparticle)
  - [GPUGridCell](#gpugridcell)
  - [GPUPhysicsGlobals](#gpuphysicsglobals)
  - [GPUGridParams](#gpugridparams)
  - [GPUContact](#gpucontact)
- [WGSL Assets](#wgsl-assets)
- [Usage Example](#usage-example)
- [Fluid Simulation](#fluid-simulation)
  - [Fluid Overview](#fluid-overview)
  - [Data Model, Sources, and Particles](#data-model-sources-and-particles)
  - [GPU PBF Solver Pipeline](#gpu-pbf-solver-pipeline)
  - [Surface Extraction Pipeline](#surface-extraction-pipeline)
  - [Fluid Builder Options](#fluid-builder-options)
  - [Canonical Bindings and GPU Types](#canonical-bindings-and-gpu-types)
  - [Fluid WGSL Assets](#fluid-wgsl-assets)
  - [Fluid Usage Example](#fluid-usage-example)
  - [Far-Field Fluid Field](#far-field-fluid-field)

---

## Overview

The physics system is built around three core concepts:

1. **RigidBody** — A physical object defined by mass, restitution, friction, rolling resistance, and a set of spherical collision particles. Rigid bodies can be dynamic, static (immovable), or kinematic (script/animation-driven).
2. **Particle** — A spherical collision element composing a rigid body. Particles are generated from mesh geometry via ray-cast voxelization and carry body-local position offsets and surface normals.
3. **Physics** — The controller that owns GPU buffers, manages body registration/removal, drives the fixed-timestep accumulator, stages buffer writes, and processes asynchronous readback of simulation results.

The entire collision and integration pipeline executes on the GPU. The CPU is responsible only for body registration, force/torque application, timestep control, and readback processing.

---

## Architecture

```
physics/
├── physics.go              Physics controller interface
├── physics_impl.go         Unexported physicsImpl struct and helpers
├── physics_builder.go      PhysicsBuilderOption functional options
├── rigid_body.go           RigidBody interface
├── rigid_body_impl.go      Unexported rigidBody struct and helpers
├── rigid_body_builder.go   RigidBodyOption functional options
├── particle.go             Particle struct, VoxelizeMesh, AssignBoneIndices
├── gpu_types.go            GPU-aligned structs (GPUBody, GPUParticle, etc.)
├── fluid/                  GPU position-based fluid (PBF) sub-package
│   ├── fluid.go               Fluid interface and canonical binding indices
│   ├── fluid_impl.go          Unexported fluidImpl struct and helpers
│   ├── fluid_builder.go       FluidBuilderOption functional options
│   ├── gpu_types.go           GPU-aligned fluid structs
│   ├── bounds.go              Heightmap type and static SDF baking (BVH + winding number)
│   ├── surface.go             Surface extraction (marching tetrahedra) pipeline
│   ├── wave.go                Surface-wave overlay configuration
│   └── assets/                WGSL compute shader sources
│       ├── fluid-particle.wgsl           FluidParticle struct definition
│       ├── fluid-globals.wgsl            FluidGlobals uniform definition
│       ├── fluid-tuning-params.wgsl      FluidTuningParams uniform definition
│       ├── fluid-grid-params.wgsl        GridParams struct definition
│       ├── fluid-sdf-params.wgsl         SDFParams struct definition
│       ├── fluid-heightmap-params.wgsl   HeightmapParams struct definition
│       ├── fluid-source.wgsl             Source struct definition
│       ├── fluid-body-sdf-header.wgsl    BodySDFHeader struct definition
│       ├── fluid-surface-params.wgsl     SurfaceParams struct definition
│       ├── fluid-spawn.wgsl              Source emission + free-list/frontier allocation
│       ├── fluid-dispatch-args.wgsl      Indirect workgroup counts
│       ├── fluid-predict.wgsl            Gravity and velocity integration
│       ├── fluid-boundary.wgsl           Static SDF projection + ghost density
│       ├── fluid-grid-clear.wgsl         Grid cell reset
│       ├── fluid-grid-count.wgsl         Per-cell particle count
│       ├── fluid-grid-scan.wgsl          Per-block prefix sums
│       ├── fluid-grid-block-offsets.wgsl Block offset computation
│       ├── fluid-grid-finalize.wgsl      Cell start-offset finalization
│       ├── fluid-grid-scatter.wgsl       Particle-to-cell scatter
│       ├── fluid-neighbor-build.wgsl     27-cell neighbor-list build
│       ├── fluid-density.wgsl            Poly6 density constraint
│       ├── fluid-correct.wgsl            Pairwise PBF correction
│       ├── fluid-apply-correct.wgsl      Apply accumulated corrections
│       ├── fluid-velocity.wgsl           Velocity recovery + XSPH/cohesion
│       ├── fluid-despawn.wgsl            Source-depth despawn
│       ├── fluid-coupling.wgsl           Fluid→rigid coupling
│       ├── fluid-wave-inject.wgsl        Wave impulse injection
│       ├── fluid-wave-step.wgsl          Damped 2D wave equation
│       ├── fluid-surface-bounds-reset.wgsl  Active-AABB reset
│       ├── fluid-surface-bounds-reduce.wgsl Active-AABB reduction
│       ├── fluid-surface-density.wgsl    Surface density sampling
│       ├── fluid-surface-smooth-x.wgsl   X-axis 5-tap binomial smoothing
│       ├── fluid-surface-smooth.wgsl     YZ smoothing + static-SDF wall mask
│       ├── fluid-surface-gradient.wgsl   Density gradients
│       └── fluid-surface-mesh.wgsl       Marching-tetrahedra mesh extraction
└── assets/                 WGSL compute shader sources
    ├── body.wgsl               Body struct definition
    ├── particle.wgsl           Particle struct definition
    ├── physics-globals.wgsl    PhysicsGlobals uniform definition
    ├── grid-params.wgsl        GridParams struct definition
    ├── grid-cell.wgsl          GridCell struct definition
    ├── particle-values.wgsl    Particle world-position and velocity update
    ├── aabb-reduce.wgsl        AABB reduction for spatial grid bounds
    ├── grid-build-params.wgsl  Grid dimension computation from AABB
    ├── grid-clear.wgsl         Grid cell reset
    ├── grid-insert.wgsl        Particle-to-cell insertion
    ├── collision-reaction.wgsl DEM collision force computation
    ├── compute-momenta.wgsl    Force → momentum accumulation per body
    ├── rigid-body-integrate.wgsl Rigid-body semi-implicit Euler integration (damping, velocity/CFL clamp, position/quaternion update, boundary-plane correction)
    ├── bone-particle-update.wgsl Kinematic bone-driven particle update
    ├── physics-sync.wgsl       Body position/quaternion → Animator sync (simple backend)
    └── physics-sync-skeletal.wgsl Body position/quaternion → Animator `model_data` sync (skeletal backend)
```

---

## Simulation Pipeline

Each frame the physics system runs a fixed-timestep loop. `PrepareStep(dt)` advances the accumulator and returns the number of substeps to dispatch (capped at `maxSubsteps` to avoid the spiral-of-death). Stages 1–8 below are dispatched once per substep, in order; stages 9 and 10 run outside the substep loop:

| Stage | Shader                 | Description                                                                                  |
| ----- | ---------------------- | -------------------------------------------------------------------------------------------- |
| 1     | `particle-values`      | Update each particle's world position and velocity from its parent body's state              |
| 2     | `aabb-reduce`          | Compute the global AABB of all active particles                                              |
| 3     | `grid-build-params`    | Derive grid origin and cell dimensions from the AABB and particle diameter                   |
| 4     | `grid-clear`           | Zero all grid cells                                                                          |
| 5     | `grid-insert`          | Insert each particle into its spatial grid cell                                              |
| 6     | `collision-reaction`   | Contact-active normal damping with bounce→damping-ratio mapping, per-body Coulomb/static friction and rolling resistance, bounded normal/tangential contact impulses, plus boundary plane collisions; emits one deduped contact record per particle pair plus mesh-collider contact records from the BVH branch to canonical buffers 9/10 for CPU-side collision events |
| 7     | `compute-momenta`      | Accumulate per-particle forces into per-body linear and angular momentum                     |
| 8     | `integrate`            | Semi-implicit Euler integration of position, quaternion, and momenta                            |
| 9     | `bone-particle-update` | (Kinematic bodies only) Transform bone-local particles to world space using bone matrices — dispatched once per frame in `PrepareCompute`, after skeletal animator compute and before the substep loop    |
| 10    | `physics-sync`         | Write body positions and quaternions back to the simple Animator instance buffer (simple-animator groups only; skeletal sync runs pre-animator as `sync_skeletal`) — dispatched once per frame after the substep loop                    |

After the substep loop completes, the Scene optionally initiates an asynchronous GPU readback of the body buffer so CPU-side `RigidBody` state (position, quaternion) stays in sync. Each substep frame the Scene also performs a collision contact readback (16-byte header + contact records) when collision events are enabled via `scene.WithCollisionEvents()` (disabled by default); see [Collision Events](#collision-events).

### Physics → Animator Sync

Two sync shaders copy body transforms back to animators, one per backend:

- `physics-sync.wgsl` (`sync`) writes the simple backend's `AnimationData` layout and is dispatched after the substep loop — the stage-10 entry above.
- `physics-sync-skeletal.wgsl` (`sync_skeletal`) writes the skeletal backend's `model_data` buffer at binding 6 and is registered in `initPhysics` as a separate pipeline key, outside the `stages` table.

`initPhysicsSyncGroup` branches on `anim.BackendType() == animator.BackendTypeSkeletal`: skeletal groups bind the animator's `model_data` buffer at binding 6 (`skeletalModelDataBinding`), while simple groups bind `s.physicsAnimBinding`. The per-group pipeline key is recorded in `physicsSyncPipeline`, and `refreshPhysicsSyncGroup(bgp, animCompute, groupID, slot)` re-binds the same key/binding after an animator rebuild.

**Ordering.** The skeletal sync is dispatched **before** the skeletal animator compute each frame, after `PrepareCompute` commits the pending physics writes (`ph.StagedWriteData()` plus `s.physicsSyncWrites`) in the frame's `WriteBuffers` call. It therefore consumes the body transforms from the *previous* frame's physics step — one-frame latency for skeletal instances. The post-substep sync (in both the Running and Paused branches) now dispatches simple-animator groups only. Dispatch goes through `scene.physDispatchGroups(pipeKey, itemCount)` / `scene.dispatchPhysicsSyncGroups(bodyCount, skeletal)`.

The skeletal shader runs with a workgroup size of 64. Bindings: `0` bodies, `1` `sync_map` (manual), `2` `model_data` (`storage_read_write`), `3` globals. Per instance it guards `FLAG_ACTIVE` / `FLAG_KINEMATIC` and the `0xFFFFFFFF` instance sentinel, then rebuilds `model_data[instance].model` from `quat_to_mat(body.quaternion)`, preserving per-axis scale from the existing matrix's column lengths (`length(current[i].xyz)`) and taking translation from `body.position.xyz`.

---

## RigidBody

### Creating a RigidBody

```go
rb := physics.NewRigidBody(
    physics.WithMass(5.0),
    physics.WithBounce(0.4),
    physics.WithFriction(0.6),
    physics.WithRollingResistance(0.05),
    physics.WithParticleRadius(0.05),
    physics.WithParticles(particles), // from VoxelizeMesh
)
```

Defaults applied before options:

| Parameter   | Default |
| ----------- | ------- |
| Mass        | `1.0`   |
| Bounce      | `0.5`   |
| Friction    | `0.5`   |
| RollingResistance | `0.05` |
| SurfaceOnly | `true`  |
| Active      | `false` |
| Static      | `false` |
| Kinematic   | `false` |

If `mass` is zero and the body is not kinematic it is automatically marked static. The inverse inertia tensor is computed from the particle layout when particles are provided. Single-particle bodies fall back to the analytical inertia of a solid sphere ($I = \frac{2}{5} m r^2$).

### RigidBody Builder Options

| Option                | Type         | Description                          |
| --------------------- | ------------ | ------------------------------------ |
| `WithMass`            | `float32`    | Body mass                            |
| `WithInverseMass`     | `float32`    | Explicit inverse mass override       |
| `WithBounce`          | `float32`    | Coefficient of restitution           |
| `WithFriction`        | `float32`    | Friction coefficient                 |
| `WithRollingResistance` | `float32`  | Rolling-resistance coefficient (opposes rolling at contact) |
| `WithVelocity`        | `[3]float32` | Initial linear velocity              |
| `WithAngularVelocity` | `[3]float32` | Initial angular velocity             |
| `WithActive`          | `bool`       | Whether the body is active           |
| `WithStatic`          | `bool`       | Whether the body is immovable        |
| `WithKinematic`       | `bool`       | Whether the body is animation-driven |
| `WithParticles`       | `[]Particle` | Collision particle set               |
| `WithParticleRadius`  | `float32`    | Radius of each spherical particle    |

### RigidBody Interface

The `RigidBody` interface embeds `common.Delegate[RigidBody]` and exposes the following methods:

**Properties**

| Method                       | Returns      | Description                                             |
| ---------------------------- | ------------ | ------------------------------------------------------- |
| `Position()`                 | `[3]float32` | World-space position (updated from GPU readback)        |
| `Quaternion()`               | `[4]float32` | Orientation quaternion XYZW (updated from GPU readback) |
| `Velocity()`                 | `[3]float32` | Linear velocity                                         |
| `AngularVelocity()`          | `[3]float32` | Angular velocity                                        |
| `Mass()`                     | `float32`    | Body mass                                               |
| `InverseMass()`              | `float32`    | Inverse of mass                                         |
| `Bounce()`                   | `float32`    | Coefficient of restitution                              |
| `Friction()`                 | `float32`    | Friction coefficient                                    |
| `RollingResistance()`        | `float32`    | Rolling-resistance coefficient                          |
| `InverseInertiaTensorBody()` | `[9]float32` | Body-space inverse inertia tensor (3×3 flattened)       |
| `Active()`                   | `bool`       | Whether the body is active                              |
| `Static()`                   | `bool`       | Whether the body is immovable                           |
| `Kinematic()`                | `bool`       | Whether the body is animation-driven                    |
| `Particles()`                | `[]Particle` | Collision particle set                                  |
| `ParticleRadius()`           | `float32`    | Radius of each particle                                 |
| `SurfaceOnly()`              | `bool`       | Whether only surface particles are generated            |

**Setters**

All property getters have corresponding `Set*` methods (e.g. `SetRollingResistance`). Additionally:

| Method                | Parameters   | Description                                 |
| --------------------- | ------------ | ------------------------------------------- |
| `ApplyForce(force)`   | `[3]float32` | Accumulate a force vector (goroutine-safe)  |
| `ApplyTorque(torque)` | `[3]float32` | Accumulate a torque vector (goroutine-safe) |

`ApplyForce` and `ApplyTorque` are safe to call from any goroutine (e.g. the engine tick callback). Accumulated forces and torques are drained by the physics controller each frame and uploaded as `GPUBody.ExternalForce` and `GPUBody.ExternalTorque`.

---

## Particle

```go
type Particle struct {
    LocalPosition [3]float32  // Body-local position offset
    SurfaceNormal [3]float32  // Outward-facing surface normal (surface-only particles)
    BodyIndex     uint32      // Owning body index (assigned during registration)
    BoneIndex     uint32      // Bone index for kinematic skeletal bodies
}
```

### VoxelizeMesh

```go
func VoxelizeMesh(src model.Model, particleRadius float32, surfaceOnly bool) []Particle
```

Converts a Model's mesh geometry into spherical particles via ray-cast voxelization following the method described in [GPU Gems 3, §29.1.3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-29-real-time-rigid-body-simulation-gpus).

The algorithm:

1. Extracts vertex positions and triangle indices from the Model's retained byte data
2. Computes the axis-aligned bounding box (AABB) of the mesh
3. Subdivides the AABB into a uniform 3D grid with cell size equal to the particle diameter
4. For each (Y, Z) column, casts a ray along +X and collects triangle intersections using the Möller–Trumbore algorithm
5. Parity of crossings determines inside/outside status for each voxel
6. When `surfaceOnly` is true, an additional filter removes interior voxels, keeping only those adjacent to at least one empty neighbor

The column ray-casting phase is parallelized across CPU cores. Surface normals are computed as the average direction toward empty neighbors, enabling the collision shader to prevent reversed spring forces.

### AssignBoneIndices

```go
func AssignBoneIndices(particles []Particle, src model.Model)
```

Associates each voxel particle with its nearest bone from a skinned model. For each particle, the nearest vertex is found by squared distance, and that vertex's primary bone (highest blend weight) is assigned. The particle's position is then transformed from model space to bone-local space using the bone's inverse bind matrix, enabling per-frame bone-driven updates in the `bone-particle-update` compute shader.

---

## Constants

### PhysicsState

The `PhysicsState` type is a bitmask used to classify a rigid body's simulation mode.

```go
type PhysicsState int

const (
    PhysicsStateActive    PhysicsState = 1 // Body participates in full simulation
    PhysicsStateStatic    PhysicsState = 2 // Body is immovable (collides but never moves)
    PhysicsStateKinematic PhysicsState = 4 // Body is animation-driven (not gravity-affected)
)
```

---

## Physics Controller

### Creating a Physics Controller

```go
phys := physics.NewPhysics(
    physics.WithFixedDt(1.0 / 60.0),
    physics.WithMaxSubsteps(4),
    physics.WithMaxBodies(256),
    physics.WithMaxParticles(2048),
    physics.WithMaxGridCells(128 * 128 * 128),
    physics.WithGravity([3]float32{0, -9.81, 0}),
    physics.WithSpringCoeff(1.0),
    physics.WithDampingCoeff(0.1),
    physics.WithShearCoeff(0.5),
    physics.WithBoundaryPlanes([][6]float32{
        {0, 1, 0, 0, -100, 100},  // ground plane
    }),
)
```

Defaults applied before options:

| Parameter     | Default           |
| ------------- | ----------------- |
| FixedDt       | `1/60` (60 Hz)    |
| MaxSubsteps   | `4`               |
| MaxBodies     | `256`             |
| MaxParticles  | `2048`            |
| MaxGridCells  | `128 × 128 × 128` |
| SpringCoeff   | `1.0`             |
| DampingCoeff  | `0.1`             |
| ShearCoeff    | `0.5`             |
| Gravity       | `{0, 0, 0}`       |
| BoundaryCount | `0`               |
| CollisionRecordCapacity | `65536` |
| MaxMeshColliderWords | `1 << 20` (1048576) |
| MaxMeshColliders | `16` |
| MeshColliderDescWords | `8` |
| BVHNodeWords | `8` |
| MeshTriangleWords | `12` |
| MeshVertexSkinWords | `12` |
| MeshColliderFlagStatic | `1` |
| MeshColliderFlagSkinned | `2` |

> **Contact law note:** the per-body contact law is driven by each `RigidBody`'s `Bounce`, `Friction`, and `RollingResistance` properties. The `DampingCoeff` and `ShearCoeff` fields remain in `GPUPhysicsGlobals` for API compatibility only. Bodies come to rest purely through the contact mechanics — there is no sleep/deactivation state.

There is no enabled/disabled state: the system owns a `lifecycle.Lifecycle` that the Scene promotes from `Registered` to `Starting` to `Running` after the first `RegisterBody` call.

### Physics Builder Options

| Option               | Type           | Description                                                     |
| -------------------- | -------------- | --------------------------------------------------------------- |
| `WithFixedDt`        | `float32`      | Fixed timestep in seconds                                       |
| `WithMaxSubsteps`    | `int`          | Max substeps per frame (spiral-of-death cap)                    |
| `WithMaxBodies`      | `int`          | Maximum rigid body count (GPU buffer size)                      |
| `WithMaxParticles`   | `int`          | Maximum particle count (GPU buffer size)                        |
| `WithMaxGridCells`   | `int`          | Maximum spatial grid cells (x×y×z cap)                          |
| `WithSpringCoeff`    | `float32`      | DEM spring coefficient $k$                                      |
| `WithDampingCoeff`   | `float32`      | DEM damping coefficient $\eta$                                  |
| `WithShearCoeff`     | `float32`      | DEM tangential friction coefficient $\mu_t$                     |
| `WithGravity`        | `[3]float32`   | Gravitational acceleration vector (m/s²)                        |
| `WithBoundaryPlanes` | `[][6]float32` | Up to 6 containment half-planes `[nx, ny, nz, d, y_min, y_max]` |
| `WithCollisionRecordCapacity` | `int` | Maximum contact records emitted per frame (GPU contact buffer + staging size); values ≤ 0 ignored |
| `WithMaxMeshColliderWords` | `int` | Mesh collider storage buffer capacity in uint32 words (default `1 << 20`); values ≤ 0 ignored, and values below the derived header minimum are clamped up |
| `WithMaxMeshColliders` | `int` | Maximum registered mesh colliders (default 16; values ≤ 0 ignored); the storage header is `maxMeshColliders × 8` words, so raising this also grows the minimum collider-word buffer |

The mesh collider storage buffer begins with a descriptor header sized `maxMeshColliders × MeshColliderDescWords` words — one 8-word descriptor per collider, derived from the configured maximum rather than a fixed count. The per-record strides and collider flag bits are exported Go constants in `engine/physics/mesh_collider.go` and are the single source of truth, injected into the collision WGSL shaders as `@oxy:inject` constants rather than hard-coded literals: `MeshColliderDescWords` (descriptor, `8` words), `BVHNodeWords` (BVH node, `8` words), `MeshTriangleWords` (triangle, `12` words), `MeshVertexSkinWords` (skinned-vertex skin record, `12` words), `MeshColliderFlagStatic` (`1`), and `MeshColliderFlagSkinned` (`2`). Intra-record word offsets — the BVH child slots at `+3` and `+7`, the triangle pad words at `+9..+11`, the leaf bit `0x80000000`, and the child-index mask `0x7FFFFFFF` — remain shader-side literals.

### Physics Interface

**State Queries**

| Method            | Returns  | Description                                                                 |
| ----------------- | -------- | --------------------------------------------------------------------------- |
| `Lifecycle()`     | `lifecycle.Lifecycle` | Current lifecycle state of the physics system (promoted by the Scene after registration) |
| `Snapshot()`      | `map[string]any`      | JSON-ready editor view of authored physics configuration (settings, gravity, boundary planes) |
| `FixedDt()`       | `float32` | Read-only fixed timestep in seconds (substep cadence is scene-owned via PrepareStep) |
| `BodiesCount()`   | `int`    | Number of allocated body slots                                              |
| `ParticleCount()` | `int`    | Total particles across all bodies                                           |
| `MaxBodies()`     | `int`    | Maximum body capacity                                                       |
| `MaxParticles()`  | `int`    | Maximum particle capacity                                                   |
| `MaxGridCells()`  | `int`    | Maximum grid cell count                                                     |
| `MaxMeshColliderWords()` | `int` | Configured mesh collider storage buffer capacity in uint32 words            |
| `MaxMeshColliders()`     | `int` | Maximum registered mesh collider count                                      |
| `SlotsPerCell()`  | `uint32` | Returns the number of particle slots per grid cell                          |
| `BodyIdxMask()`   | `uint32` | Returns the bitmask used to extract body indices from packed grid cell data |

**Buffer Management**

| Method                      | Returns                        | Description                             |
| --------------------------- | ------------------------------ | --------------------------------------- |
| `Buffers()`                 | `BindGroupProvider`            | Primary physics storage buffer provider |
| `Bgp(key)`                  | `BindGroupProvider`            | Stage-specific bind group provider      |
| `Bgps()`                    | `map[string]BindGroupProvider` | All compute-stage providers             |
| `PipelineKey(key)`          | `string`                       | Compute pipeline cache key for a stage  |
| `SetPipelineKey(name, key)` | —                              | Associate a pipeline key with a stage   |

**Body Registration**

| Method             | Parameters                                  | Returns        | Description                                            |
| ------------------ | ------------------------------------------- | -------------- | ------------------------------------------------------ |
| `RegisterBody`     | `objID, position, rotation, rb, instanceID` | `int`          | Register a body, upload GPU data, return slot index    |
| `RegisterMeshCollider` | `mdl, modelMatrix, ownerBodyIndex`       | `int, error`   | Register a mesh collider from a model. `ownerBodyIndex` must be ≥ 0 (errors when negative); it packs the owning body slot into the collider descriptor flags high bits (`MeshColliderOwnerShift = 8`, injected into `collision-reaction.wgsl` as `MESH_COLLIDER_OWNER_SHIFT`) so contact records are attributed to the owning body |
| `RemoveBody`       | `objID`                                     | —              | Deactivate a body: deactivates its mesh colliders (zeroes their descriptor flags word) and marks their owner entries removed, then returns its slot to the free list |
| `BodyIndex`        | `objID`                                     | `int, bool`    | Look up the slot index for an object ID                |
| `BodyParticleInfo` | `bodyIndex`                                 | `start, count` | Particle range for a body slot                         |

`RegisterBody` takes Euler rotation angles in radians (XYZ) and converts them to a quaternion via `common.EulerToQuaternion`. That function composes `Ry · Rx · Rz` (rotations applied around Y, then X, then Z), matching `common.BuildModelMatrix` and `common.RotationBasis`. This corrects the previous composition order, so it changes the spawn orientation of bodies registered with Euler rotation.

**Simulation Loop**

| Method            | Parameters | Returns                 | Description                                        |
| ----------------- | ---------- | ----------------------- | -------------------------------------------------- |
| `PrepareStep`     | `dt`       | `substeps, globalsData` | Advance accumulator, drain forces, build globals   |
| `StagedWriteData` | —          | `[]BufferWrite`         | Drain pending GPU buffer writes                    |
| `ProcessReadback` | `data`     | —                       | Unmarshal body positions/quaternions from readback |

**Readback Control**

| Method                     | Description                                      |
| -------------------------- | ------------------------------------------------ |
| `RequestReadback()`        | Flag that a GPU→CPU readback should be initiated |
| `ConsumeReadbackRequest()` | Check and clear the readback request flag        |
| `ReadbackPending()`        | Whether a readback copy is in-flight             |
| `ClearReadbackPending()`   | Reset the pending flag after mapping completes   |
| `StagingBuffer()`          | Get the GPU staging buffer for readback          |
| `SetStagingBuffer(buf)`    | Set the GPU staging buffer                       |

**Collision Events**

| Method                            | Returns            | Description                                                                  |
| --------------------------------- | ------------------ | ---------------------------------------------------------------------------- |
| `CollisionRecordCapacity()`       | `int`              | Maximum contact records per frame (GPU contact buffer + staging size)        |
| `CollisionStagingBuffer()`        | `*wgpu.Buffer`     | Get the collision staging buffer, or nil if not yet created                  |
| `SetCollisionStagingBuffer(buf)`  | —                  | Set the collision staging buffer                                             |
| `ProcessCollisionReadback(data)`  | —                  | Decode a staging readback into deduped `collision.CollisionEvent`s (see below)         |
| `TakeCollisionEvents()`           | `[]collision.CollisionEvent` | Drain and clear the pending collision events (nil if none are pending)       |
| `OnCollisionEvent(handler func(collision.CollisionNotification)) (unsubscribe func())` | `func()` | Register an edge-triggered Enter/Exit callback (see below); the returned unsubscribe is idempotent |

### Collision Events

The collision shader emits contact records so CPU-side scripts can react to collisions: one deduped record per unordered particle pair from the particle-particle collision loop, plus mesh-collider contact records from the BVH branch of `collision-reaction.wgsl` (same-body guarded; self-pairs are dropped in `ProcessCollisionReadback`). Each record matches the 48-byte `GPUContact` layout (see [GPUContact](#gpucontact)). `CollisionEvent` is defined in the `engine/collision` package (see `README_COLLISION.md`); the physics handler produces and drains them via `ProcessCollisionReadback` / `TakeCollisionEvents`:

```go
type collision.CollisionEvent struct {
    ObjectA uint64     // object ID of the first body (normalised to the lower of the pair)
    ObjectB uint64     // object ID of the second body (normalised to the higher of the pair)
    Depth   float32    // penetration depth (diameter - distance)
    Point   [3]float32 // contact midpoint in world space
    Normal  [3]float32 // shader contact normal (points from the higher body index toward the lower)
}
```

Emission happens inside the collision pair loop after `penetration` is computed. The pair is visited from both sides, so only the `body_i < body_j` direction writes a record — each unordered pair is emitted exactly once. The contact point is the midpoint `(pos_i + pos_j) * 0.5` and the normal is the shader contact normal `n`. Records are written via `atomicAdd` on the contact counter, so pairs beyond the capacity in a single frame are silently dropped.

Mesh-collider contacts emit one `physics_contact` record per (particle, mesh collider) per dispatch from the BVH branch of `collision-reaction.wgsl`, guarded against same-body pairs. Contact records are attributed to the owning body via the owning body slot packed into the collider descriptor flags high bits (`MeshColliderOwnerShift = 8`, injected into `collision-reaction.wgsl` as `MESH_COLLIDER_OWNER_SHIFT`) by `RegisterMeshCollider`; self-pairs are dropped in `ProcessCollisionReadback`.

Collision-event readback is opt-in: pass `scene.WithCollisionEvents()` to `NewScene` to enable it. The collision staging buffer is only allocated when this option is enabled. When disabled (the default), the Scene allocates no collision staging buffer, performs no collision contact copy, and no readback map. When enabled, the Scene copies the canonical buffer 9 counter (16-byte header) and the **full** canonical buffer 10 record array (`capacity × 48` bytes) into the collision staging buffer at the end of the substep block, then maps only the header plus the emitted records (`count × 48` bytes) at the start of the next frame's `PrepareCompute`. This makes collision events visible one frame after the collision — a script polling from the tick callback sees them on its next tick. `ProcessCollisionReadback` decodes the staging data: `data[0:4]` is the record count (u32 LE), records start at byte offset 16 with 48-byte stride. It skips body slots that are nil or removed (object ID 0), normalises each pair to `(minID, maxID)`, dedupes by unordered pair keeping the record with the maximum `Depth` (retaining that record's `Point`/`Normal`), sorts by `(ObjectA, ObjectB)`, and appends to the pending queue. The pending queue is bounded at 1024 events (`defaultCollisionEventBufferSize`); once full, the oldest events are dropped to keep memory bounded. `TakeCollisionEvents` drains the accumulated events (nil when none are pending).

`ProcessCollisionReadback` also drives edge-triggered Enter/Exit notifications. Register a callback with `Physics.OnCollisionEvent(handler func(collision.CollisionNotification)) (unsubscribe func())` — each notification carries a `collision.CollisionEvent` and a `collision.EventPhase` (`collision.EventPhaseEnter` or `collision.EventPhaseExit`):

- **Enter** fires once when a pair starts overlapping; **Exit** fires with the previous frame's event data when it stops overlapping.
- Exits are emitted before enters, each group sorted by `(ObjectA, ObjectB)`.
- A valid zero-contact readback frame emits exits for every previously overlapping pair.
- A readback shorter than 16 bytes leaves the previous state untouched (no exits are emitted).
- Handlers run on the calling goroutine without the physics lock held; the returned unsubscribe is idempotent.

Polling via `TakeCollisionEvents()` is unchanged.

The body-readback flags (`readbackRequested` / `readbackPending`) are `atomic.Bool`, so `RequestReadback` / `ConsumeReadbackRequest` / `ReadbackPending` / `ClearReadbackPending` are goroutine-safe.

---

## GPU Types

All GPU types match their corresponding WGSL struct definitions exactly and provide `Size()` and `Marshal()` methods for GPU upload. WGSL source strings are embedded via `//go:embed` directives.

### GPUBody

**Size:** 160 bytes (std430 aligned)

| Field           | Type          | Offset | Description                                       |
| --------------- | ------------- | ------ | ------------------------------------------------- |
| Position        | `vec4<f32>`   | 0      | World-space center of mass                        |
| Quaternion      | `vec4<f32>`   | 16     | Orientation quaternion (xyzw)                     |
| LinearMomentum  | `vec4<f32>`   | 32     | Linear momentum                                   |
| AngularMomentum | `vec4<f32>`   | 48     | Angular momentum                                  |
| InvInertiaTBody | `mat3x3<f32>` | 64     | Body-space inverse inertia tensor                 |
| InverseMass     | `f32`         | 112    | 1/mass (0 for static)                             |
| ParticleStart   | `u32`         | 116    | Start index into particle buffer                  |
| ParticleCount   | `u32`         | 120    | Number of particles                               |
| Flags           | `u32`         | 124    | Bit-packed: active (0), static (1), kinematic (2) |
| ExternalForce   | `vec4<f32>`   | 128    | CPU-uploaded per-frame force                      |
| ExternalTorque  | `vec4<f32>`   | 144    | CPU-uploaded per-frame torque                     |

### GPUParticle

**Size:** 112 bytes (std430 aligned)

| Field         | Type        | Offset | Description                                       |
| ------------- | ----------- | ------ | ------------------------------------------------- |
| WorldPosition | `vec4<f32>` | 0      | Current world-space position                      |
| Velocity      | `vec4<f32>` | 16     | Current velocity                                  |
| RelPosition   | `vec4<f32>` | 32     | Relative position to body center                  |
| Force         | `vec4<f32>` | 48     | Accumulated collision force                       |
| LocalPosition | `vec4<f32>` | 64     | Body-local rest position (w = bitcast body index) |
| SurfaceNormal | `vec4<f32>` | 80     | Outward surface normal (w = 1.0 if valid static)  |
| NextIndex     | `u32`       | 96     | Next particle index in this cell's linked list (0xFFFFFFFF = end) |
| NormalX       | `f32`       | 100    | World-space kinematic surface normal X (0 = invalid) |
| NormalY       | `f32`       | 104    | World-space kinematic surface normal Y (0 = invalid) |
| NormalZ       | `f32`       | 108    | World-space kinematic surface normal Z (0 = invalid) |

### GPUGridCell

**Size:** 4 bytes (std430 aligned)

| Field    | Type        | Offset | Description                                     |
| -------- | ----------- | ------ | ----------------------------------------------- |
| Head  | `u32` | 0      | Head particle index for this cell's linked list (0xFFFFFFFF = empty) |

### GPUPhysicsGlobals

**Size:** 256 bytes (std140 / WGSL uniform aligned)

| Field            | Type            | Offset | Description                            |
| ---------------- | --------------- | ------ | -------------------------------------- |
| DeltaTime        | `f32`           | 0      | Simulation timestep (seconds)          |
| ParticleDiameter | `f32`           | 4      | Diameter of all particles              |
| SpringCoeff      | `f32`           | 8      | DEM spring coefficient $k$             |
| DampingCoeff     | `f32`           | 12     | DEM damping coefficient $\eta$         |
| ShearCoeff       | `f32`           | 16     | DEM tangential friction $\mu_t$        |
| BodyCount        | `u32`           | 20     | Number of active rigid bodies          |
| ParticleCount    | `u32`           | 24     | Total particle count                   |
| MaxGridCells     | `u32`           | 28     | Maximum grid cells (x×y×z cap)         |
| BoundaryCount    | `u32`           | 32     | Number of active boundary planes (0–6) |
| GravityX/Y/Z     | `f32`           | 36–44  | Gravitational acceleration components  |
| BoundaryPlanes   | `6 × vec4<f32>` | 48     | Half-plane definitions (normal.xyz, d) |
| BoundaryYRanges  | `6 × vec4<f32>` | 144    | Per-plane Y activation range           |
| MeshColliderCount | `u32` | 240    | Number of registered static mesh BVH colliders |
| MeshColliderAlpha | `f32` | 244    | Per-substep skinned pose interpolation alpha (0..1) |
| MeshColliderFrameDt | `f32` | 248    | Per-substep frame delta time for triangle velocity |
| Pad2              | `u32` | 252    | Padding (to 256 bytes) |

### GPUGridParams

**Size:** 32 bytes (std430 aligned)

Written by the GPU AABB reduction shader rather than uploaded from the CPU.

| Field      | Type        | Offset | Description                      |
| ---------- | ----------- | ------ | -------------------------------- |
| GridOrigin | `vec4<f32>` | 0      | World-space grid origin          |
| GridDims   | `vec4<u32>` | 16     | Grid dimensions (x, y, z, total) |

### GPUContact

**Size:** 48 bytes (std430 / WGSL aligned)

Matches the WGSL `physics_contact` struct emitted by the collision shader for CPU-side collision events.

| Field  | Type        | Offset | Description                                     |
| ------ | ----------- | ------ | ----------------------------------------------- |
| BodyA  | `u32`       | 0      | Lower body index of the contacting pair         |
| BodyB  | `u32`       | 4      | Higher body index of the contacting pair        |
| Depth  | `f32`       | 8      | Penetration depth (diameter - distance)         |
| Pad    | `u32`       | 12     | Padding (std430 alignment)                      |
| Point  | `vec3<f32>` | 16     | Contact midpoint in world space                 |
| Pad2   | `f32`       | 28     | Padding (vec3 → vec4 stride)                    |
| Normal | `vec3<f32>` | 32     | Contact normal (points from BodyB toward BodyA) |
| Pad3   | `f32`       | 44     | Padding (vec3 → vec4 stride)                    |

---

## WGSL Assets

The `assets/` directory contains all WGSL compute shader sources and struct definitions used by the physics system. These are embedded into Go variables via `//go:embed` directives.

**Struct Definitions**

| File                   | Embedded Variable         | Description                   |
| ---------------------- | ------------------------- | ----------------------------- |
| `body.wgsl`            | `GPUBodySource`           | Body struct layout            |
| `particle.wgsl`        | `GPUParticleSource`       | Particle struct layout        |
| `physics-globals.wgsl` | `GPUPhysicsGlobalsSource` | PhysicsGlobals uniform layout |
| `grid-params.wgsl`     | `GPUGridParamsSource`     | GridParams struct layout      |
| `grid-cell.wgsl`       | `GPUGridCellSource`       | GridCell struct layout        |

**Compute Shaders**

| File                        | Pipeline Stage    | Description                                           |
| --------------------------- | ----------------- | ----------------------------------------------------- |
| `particle-values.wgsl`      | particle_values   | Derive world positions and velocities from body state |
| `aabb-reduce.wgsl`          | aabb_reduce       | Parallel AABB reduction across all particles          |
| `grid-build-params.wgsl`    | grid_build_params | Compute grid origin and dimensions                    |
| `grid-clear.wgsl`           | grid_clear        | Reset all grid cell slots to empty sentinel           |
| `grid-insert.wgsl`          | grid_insert       | Hash particles into grid cells                        |
| `collision-reaction.wgsl`   | collision         | Contact reactions (normal damping, friction, rolling resistance) + boundary planes; emits contact records (bindings 7/8 → canonical buffers 9/10) |
| `compute-momenta.wgsl`      | momenta           | Sum particle forces into body momentum changes        |
| `rigid-body-integrate.wgsl` | integrate         | Semi-implicit Euler position/quaternion/momentum update  |
| `bone-particle-update.wgsl` | bone_update     | Update kinematic bone-driven particles                |
| `physics-sync.wgsl`         | sync              | Copy body transforms to the simple Animator instance buffer  |
| `physics-sync-skeletal.wgsl` | sync_skeletal     | Copy body position/quaternion into the skeletal animator `model_data` model matrices (per-axis scale preserved from the destination slot's matrix) |

---

## Usage Example

```go
package main

import (
    "github.com/Carmen-Shannon/oxy-go/engine"
    "github.com/Carmen-Shannon/oxy-go/engine/game_object"
    "github.com/Carmen-Shannon/oxy-go/engine/physics"
    "github.com/Carmen-Shannon/oxy-go/engine/window"
)

func main() {
    eng := engine.NewEngine(
        engine.WithWindow(window.NewWindow(
            window.WithTitle("Physics Demo"),
            window.WithWidth(1280),
            window.WithHeight(720),
        )),
    )

    // Create a physics system with gravity and a ground plane. The
    // DampingCoeff/ShearCoeff globals remain for API compatibility; the
    // contact law is driven by per-body Bounce/Friction/RollingResistance.
    phys := physics.NewPhysics(
        physics.WithGravity([3]float32{0, -9.81, 0}),
        physics.WithBoundaryPlanes([][6]float32{
            {0, 1, 0, 0, -100, 100}, // ground at y=0
        }),
        physics.WithSpringCoeff(2000.0),
        physics.WithDampingCoeff(5.0),
    )

    // After loading a model, voxelize it into particles
    // particles := physics.VoxelizeMesh(model, 0.05, true)

    // Create the rigid body with the voxelized particles
    // rb := physics.NewRigidBody(
    //     physics.WithMass(5.0),
    //     physics.WithBounce(0.4),
    //     physics.WithFriction(0.6),
    //     physics.WithRollingResistance(0.05),
    //     physics.WithParticleRadius(0.05),
    //     physics.WithParticles(particles),
    // )

    // Attach to a game object and register with the scene
    // obj := game_object.NewGameObject(
    //     game_object.WithRigidBody(rb),
    // )

    // Apply forces during the tick callback
    eng.SetTickCallback(func(dt float32) {
        // rb.ApplyForce([3]float32{0, 50, 0}) // upward impulse
    })

    eng.Run()
}
```

See [examples/scene_physics.go](examples/scene_physics.go) for a complete runnable physics demo with rigid bodies, lighting, and boundary planes.

---

## Fluid Simulation

The `fluid` sub-package (`engine/physics/fluid`) implements a GPU-accelerated Position-Based Fluids (PBF) solver with GPU surface extraction and an optional 2D wave overlay.

### Fluid Overview

The solver runs entirely in compute shaders; the owning `Scene` drives the dispatch cadence through `Fluid.Step(fixedDt, substeps)`. The solver resists compression only (no tensile constraint) and layers on the following optional effects:

- **XSPH viscosity** — kinematic velocity smoothing, in `FluidTuningParams.viscosity` (binding 34)
- **Akinci-style pairwise cohesion / surface tension** — in `FluidTuningParams.surface_tension` (binding 34)
- **Boundary restitution** — in `FluidTuningParams.boundary_restitution` (binding 34)
- **Ghost-boundary density** — analytic SDFs contribute a ghost density and gradient so free-surface particles near walls resolve correctly

Particles are added dynamically on each burst through a fresh frontier / free list, and despawn once they sink below the source depth. Rigid coupling (fluid→rigid reaction) runs through `fluid-coupling.wgsl` when a physics handler is present.

**Adaptive solver iterations.** The configured `WithSolverIterations` count is reduced automatically while the fluid is calm. The concrete fluid implementation (not the `Fluid` interface) exposes `CurrentSolverIterations()`, `SetSolverIterations(int)`, and `SetAdaptiveSolver(bool)` for runtime introspection and control. When adaptive solving is enabled and a fluid has burst sources but no continuous source, each burst boost keeps the configured count for a 1.5 s hold window (`adaptiveBurstHoldSeconds`); once every burst source has been idle past that window the count drops to a calm count of `configured - max(1, configured/3)` (7→5, 5→4, 3→2). Continuous active sources and no-source fluids always use the configured count. Burst timers advance by `fixedDt * substeps` when `substeps > 0`.

### Data Model, Sources, and Particles

```go
// Particle is the CPU-side seed written directly into the particle buffer.
type Particle struct {
    Position    [3]float32 // world-space seed position
    Velocity    [3]float32 // initial velocity
    SourceIndex uint32     // emitting source index (packed into vorticity.w)
}

const (
    SourceKindContinuous uint32 = 0 // rate-limited flat-XZ-disk emitter
    SourceKindBurst      uint32 = 1 // periodic compact sphere burst
)

// Source is a CPU-side emitter description. Field semantics depend on Kind.
type Source struct {
    Origin       [3]float32 // emission origin
    Radius       float32    // continuous: flat XZ disk radius; burst: sphere radius
    Rate         float32    // continuous: particles/sec; burst: max count per burst
    Velocity     float32    // downward launch speed along -Y
    Jitter       float32    // continuous: spatial widening/height; burst: interval seconds
    DespawnDepth float32    // despawn plane below Origin.y
    Kind         uint32     // SourceKindContinuous or SourceKindBurst
}

// SurfaceWaveConfig configures the optional 2D surface-wave overlay.
type SurfaceWaveConfig struct {
    Min            [2]float32 // wave grid min XZ
    Max            [2]float32 // wave grid max XZ
    Level          float32    // pool surface Y (<= 0 disables the overlay)
    Speed          float32    // wave speed (default 5.0)
    Damping        float32    // wave damping (default 0.0015)
    CellSize       float32    // wave grid cell size (default 0.15625)
    Injection      float32    // impact impulse scale (default 0.0005)
    MinImpactSpeed float32    // minimum crossing speed to inject (default 1.0)
}
```

`AddParticles` writes directly into particle buffer slots before stepping and updates the lifecycle frontier. The `SourceIndex` is packed into `vorticity.w` as a `bitcast<f32>` so the despawn stage can recover the emitting source. `AddParticles` must be called before the first `Step` when GPU sources are active.

**Source kinds**

| Field | `SourceKindContinuous` (0) | `SourceKindBurst` (1) |
| ----- | -------------------------- | --------------------- |
| `Rate` | Particles per second | Maximum particles per burst |
| `Radius` | Flat XZ disk radius | Sphere radius |
| `Velocity` | Downward emission speed | Downward launch speed |
| `Jitter` | Spatial widening / height spread | Interval in seconds between bursts (`<= 0` emits one burst, then latches off) |

The continuous emitter uses a per-dispatch accumulator capped at 64 particles. The burst emitter fills a rest-density cubic lattice at spacing `kernelRadius * 0.5` with a half-cell offset, clipped to the sphere and capped by `Rate` (it can emit slightly fewer particles). Burst periodicity is maintained by a timer/latch in the GPU source metadata.

Particles despawn when `particle.y < source.origin.y - DespawnDepth`; dead slots are pushed to the free list, and spawning prioritizes the free list before the fresh frontier.

**Surface wave defaults**

| Field | Default | Description |
| ----- | ------- | ----------- |
| `Speed` | `5.0` | Wave propagation speed |
| `Damping` | `0.0015` | Wave damping coefficient |
| `CellSize` | `0.15625` | Wave grid cell size |
| `Injection` | `0.0005` | Impact impulse scale |
| `MinImpactSpeed` | `1.0` | Minimum crossing speed to inject |

`Level <= 0` disables the overlay. Grid dimensions are derived from `Min`/`Max`/`CellSize`, and the cell size is grown as needed to keep `nx * nz` within `MaxSurfaceWaveCells` (65536). The three ping-pong wave slices rotate only when `Step(fixedDt, substeps)` receives `substeps > 0`.

### GPU PBF Solver Pipeline

Each substep dispatches the following compute stages in order (per-particle mass = `restDensity * spacing³` with `spacing = kernelRadius * 0.5`):

1. **`spawn`** — GPU source emission: free-list / fresh-frontier allocation, burst lattice or continuous disk + hash jitter.
2. **`dispatch_args`** — Indirect workgroup counts derived from the lifecycle frontier.
3. **`predict`** — Gravity and velocity integration, `prev_position` save, displacement capped at `0.25 * kernelRadius`.
4. **`boundary`** — Static SDF projection plus ghost density/gradient, heightmap, and dynamic body SDF.
5. **Spatial grid build** — `grid_clear`, `grid_count`, `grid_scan`, `grid_block_offsets`, `grid_finalize`, `grid_scatter`; cell size = `kernelRadius`. `grid_clear` zeroes only the per-cell counts and no longer clears `grid_cursor` (initialized by `grid_finalize` before scatter).
6. **`neighbor_build`** — 27-cell scan with the 3×3×3 loop bounds clamped once outside the loops and buffer lengths/strides hoisted; fixed `NeighborListCapacity` of 64; self at slot 0.
7. **Solver iterations** (× resolved count — see [Fluid Overview](#fluid-overview)):
   - **`density`** — Poly6 density with a spiky gradient denominator; Poly6/spiky kernel coefficients precomputed once per invocation; compression-only constraint clamped to `max(density/rho0 - 1 + ghost, 0)`; writes `position.w = density` and `velocity.w = lambda`.
   - **`correct`** — Pairwise PBF correction with `s_corr`; Poly6/spiky kernel coefficients precomputed once per invocation; accumulates `delta_pos`; correction capped at `0.1 * kernelRadius`.
   - **`apply_correct`** — Apply accumulated corrections.
8. **`boundary`** (final) — Re-run after the last iteration.
9. **`velocity`** — Finite-difference velocity recovery; XSPH viscosity from `tuning.viscosity`; Akinci cohesion/surface tension from `tuning.surface_tension`; static-SDF contact normal restitution from `tuning.boundary_restitution` (binding 34) plus tangential friction `CONTACT_FRICTION = 0.003`.
10. **`despawn`** — Reclaim particles below the source depth plane.
11. **`wave_inject`** — Post-velocity particle crossing detection through the wave `Level` with downward speed `> MinImpactSpeed` → Gaussian fixed-point atomic impulse into the wave grid.
12. **`coupling`** — Fluid→rigid reaction for dynamic rigid particles, when a physics handler is present.

The particle pool is dispatched indirectly via the `dispatch_args` frontier unless `sourceCount == 0`.

### Surface Extraction Pipeline

After the solver step, the surface is reconstructed from the final particle positions:

1. **Spatial grid rebuild** — `grid_clear`, `grid_count`, `grid_scan`, `grid_block_offsets`, `grid_finalize`, `grid_scatter` from final positions.
2. **`surface_bounds_reset`** + **`surface_bounds_reduce`** — GPU active AABB: order-preserving `f32→u32` keys, workgroup shared-memory tree reduction plus 6 global `atomicMin`/`atomicMax` per workgroup; `binding 33`, 32 bytes.
3. **`wave_step`** — If a wave is configured: consumes/clears the impulse, advances the damped 2D wave equation on the 3-slice ping-pong height state; absorbing zero border with a 3-cell sponge layer so waves decay at the pool edges instead of reflecting into wall/standing modes; low damping; new slice = `3 - cur - prev`.
4. **`surface_density`** — One invocation per surface node. Free-surface culling first classifies the 3×3×3 spatial-grid cell neighborhood and writes the result to `surface_mask` (binding 35): total particle count 0 → mask 2 and zero density; every cell at or above 75% of rest occupancy → mask 1 and a rest-density sentinel (interior); otherwise mask 0 and an exact gather. The exact gather scans 27 spatial-grid cells, Poly6 density, writes raw density to `surface_density` and a raw copy to `smoothed_density`; active-bounds early-out by `kernelRadius + cell`.
5. **`surface_smooth_x`** — X-axis 5-tap binomial `[1,4,6,4,1]`, ping-ponging raw copy → X-blurred density; short-circuits `surface_mask` 1/2 (copying the rest-density sentinel or zero), skipping blur work for interior/empty nodes; active-bounds early-out margin of 3 cells.
6. **`surface_smooth`** — YZ-axis 5-tap binomial completing the 5×5×5 separable smoothing, then applies the static-SDF wall mask; also short-circuits `surface_mask` 1/2; margin 5 cells; must retain bindings 9, 10, 20, 21, 29 for the shader test.
7. **`surface_gradient`** — Direct central differences of the smoothed density; active-bounds margin 6 cells; applies wave slope tilt (`dx -= dy*wx`, `dz -= dy*wz`) near the wave `Level` and within wave bounds so mesh normals and lit per-pixel normals include ripple slope, using edge-tapered wave sampling so displacement and slope fade to zero at the wave-grid bounds (pool walls).
8. **`surface_mesh`** — Marching tetrahedra over smoothed density only; root-solved trilinear edge crossings; normals from per-node gradients; fluid wall rejection; vertex emission into the indirect vertex buffer; active-bounds margin 6 cells; top-pool vertex Y displacement by edge-tapered, bilinearly sampled wave height (fading to zero at the wave-grid bounds / pool walls) when active/inside bounds/near `Level`/upward-facing. With the wave overlay active, each displaced triangle is classified by displaced Y against `SurfaceWaveLevel + 0.5` into pool bucket 0 (growing forward from vertex 0) and air bucket 1 (growing backward from `maxVertices - 1`), duplicating only triangles that straddle the split. `surface_indirect` (binding 23) doubles as atomic counter storage during this stage: `[0]` pool vertex count, `[1]` air vertex count, `[2]` total reserved, `[3]` maxVertices (written by the scene reset before the mesh dispatch).
9. **`surface_mesh_finalize`** — Converts the mesh-stage counters into indirect draw args: binding 23 becomes the pool args and binding 36 becomes the air args (`FirstIndex = maxVertices - airCount`). The scene then issues the pool and air ranges separately in the forward, GBuffer, and shadow draws, so each vertex is processed once per pass instead of twice. The split stays active based on the configured wave level even when the wave overlay is toggled off at runtime.

Active-bounds culling writes zeros or clears outputs on early-out to avoid stale data. Surface smoothing supports ±2 cells, which equals the kernel radius when `cell = kernel/2`. Surface mesh vertices are drawn via indirect draw args. Fluid lit normals get per-pixel Catmull-Rom tricubic reconstruction from `surface_gradients` in `lit-frag-csm.wgsl`, gated by the `FluidSurface` material flag (offset 20 of `GPUMaterialParams`) rather than the `SSRExcluded` sentinel. The fluid forward lit pipeline uses alpha blending with depth writes disabled and depth compare `Equal` (drawn last in the forward HDR pass, depth-tested against the opaque scene) for translucent water. Before each blended color range, a dedicated `fluid_surface_depth_prepass` pipeline renders the same mesh range with a minimal depth-only vertex/fragment shader (`fluid-depth-prepass-vert.wgsl` / `fluid-depth-prepass-frag.wgsl`), `ColorWriteMaskNone`, depth compare `Less`, depth writes enabled, back-face culling (`wgpu.CullModeBack`), and the same pool/air material clip bounds (via a lightweight prepass material bind group sharing the binding 6 material params). The prepass now carries vertex color alpha and discards fragments with alpha <= 0.001, so dry/transparent far-water triangles do not write phantom depth. Draw order is pool depth prepass → pool blended color → air depth prepass → air blended color, preserving pool-before-air layering while ensuring only the nearest fragment within each bucket blends — eliminating streaking when the pool or airborne surface folds over itself during a splash and triangles arrive in arbitrary order. Back-face culling on the closed fluid mesh, whose triangles are wound so their geometric normal matches the outward density-gradient normal, keeps only the front fluid surface blending so back/bottom faces do not double-blend into the HDR color. When the wave overlay is configured, the translucent fluid forward draw is split into two layered passes at `SurfaceWaveLevel + 0.5` so overlapping front-facing surfaces inside the same transparent fluid mesh composite deterministically: the body/pool pass renders fragments below the split (pool and submerged fluid) first, then the air/droplet pass renders fragments at/above the split (falling droplet and airborne splashes) blended over the already-rendered pool and depth-tested against the air prepass depth. The split is driven by the `FluidClipMin`/`FluidClipMax` material params (offsets 24/28 of `GPUMaterialParams`) with fragment discard in `lit-frag-csm.wgsl`, which keeps the falling droplet from interleaving in the same unordered transparent mesh draw and eliminates the patch-to-patch back/behind-layer compositing streaks. When no wave level is configured the split is disabled and the fluid renders a single bucket (pool depth prepass → pool blended color) with unbounded clip bounds. The fluid shadow pipeline keeps `CullModeNone` so shadow casting is unchanged. The earlier forward double-vertex-processing optimization — issuing the pool and air ranges separately so each vertex is processed once per pass — remains in effect for the G-Buffer and shadow indirect ranges, while the forward pass now intentionally adds the lightweight prepass on top of it for order correctness. `SurfaceColor.a` is the base opacity, and Fresnel (`F0 = 0.02`) raises it toward opaque at grazing angles. A mild view-angle Beer-Lambert absorption tint (`FLUID_ABSORPTION`) darkens the lit color along the view path. Shadow reception/specular and SSR/contact-shadow exclusion are unchanged, and the fluid caster uses a dedicated shadow-bias pipeline. Fluid specular anti-aliasing in `lit-frag-csm.wgsl` folds the wave-perturbed geometric normal variance into the roughness variance, softening jagged sun glints, and the scene uses a 2-texel PCF radius (`light.WithPCFRadius(2.0)`) for softer shadow edges. Screen-space refraction composites both the pool and the airborne/droplet layers against a pre-fluid snapshot of the scene: `FluidSurface` is `>=0.5` for fluid, `1.0` marks the pool layer and `2.0` marks the airborne/droplet layer, and both use the refraction composite branch. At the start of the opaque forward HDR pass, the optional concrete-renderer capability `SnapshotGBufferDepth` (no `Renderer` interface change) ends the G-buffer pass after opaque geometry, copies the single-sample opaque G-buffer depth into a resolution-sized Depth24Plus snapshot texture, and resumes the G-buffer pass with `LoadOpLoad`; the fluid G-buffer draw still runs afterward so SSR/SSAO keep fluid inputs while the refraction depth snapshot holds only opaque background depth. Before the fluid forward draws, `SnapshotHDRTextures` ends the HDR pass (resolving MSAA if active), copies the opaque HDR color into the snapshot color texture, then resumes the HDR pass with `LoadOpLoad`/`StoreOpStore` and the MSAA resolve target; the scene refreshes the HDR color snapshot again after the pool color pass and before the air prepass, so the air layer's destination snapshot includes the rendered pool color and the splash/pool opacity transition stays consistent. Both snapshot textures are created via `CreateCompositionTextures(w,h,1)` and recreated on resize. In `lit-frag-csm.wgsl`, group 6 bindings 4 (`fluid_scene_color`), 5 (`fluid_scene_depth`), and 6 (`fluid_refraction_params`, the 96-byte `GPUFluidRefractionParams` in the shared `ssao_lit` bind group) carry the snapshots and parameters, with lazy 1×1 color/depth fallback views when the real snapshots are unavailable; the params hold inverse view-projection, screen size, refraction strength, absorption strength, soft intersection distance, max thickness, min thickness, and an enabled flag (no padding field — `MinThickness` replaced `_pad` at offset 92). Both layers reconstruct the background world position from `fluid_scene_depth` + inverse view-projection to get water thickness, clamped between `MinThickness` (the scene sets 3.75) and `MaxThickness` (the scene sets 4.0) for near-constant optical thickness across the fluid, and a soft-intersection factor (`smoothstep` over `soft_distance`, which the scene sets to 0.05) that scales only the refraction probe/offset (`intersection`), not the water opacity; each refracts the incident view ray through the fluid smooth normal with IOR 1.333, probes a point along the refracted ray, projects with `camera.view_proj` to a screen-space UV offset (clamped to 0.03) using `RefractionStrength` 0.8, samples `fluid_scene_color` with the existing SSAO linear sampler, luma-flattens and water-tints the sampled background as `fluid_surface_params.color.rgb * (0.50 + 0.20 * bg_luma)` before depth absorption, and applies depth-based absorption `exp(-FLUID_REFRACTION_ABSORPTION * absorption_strength * thickness)`. The refracted background's composite weight is reduced to `(1 - fluid_alpha) * 0.6` (the fluid-color weight is `1 - background_weight`) so bright walls/floor cannot wash the fluid lighter near edges/splashes, and the returned source color is solved for the existing `SrcAlpha/OneMinusSrcAlpha` blend against the snapshot destination color so the refracted background replaces the unrefracted destination; pool rendering order/depth prepass and pool→air layering are preserved, and the airborne layer (>1.5) uses the same refraction composite branch instead of the previous Fresnel/Beer-Lambert alpha blend. Refraction is disabled and falls back when composition is not active or snapshot textures are unavailable. Caveats: the refracted color samples the opaque HDR snapshot taken before SSR (so SSR reflections are not inside the refracted color), and thickness is the single-layer distance to the opaque G-buffer depth snapshot, not accumulated thickness through multiple fluid surfaces.

### Fluid Builder Options

```go
fl := fluid.NewFluid(
    fluid.WithMaxParticles(200000),
    fluid.WithKernelRadius(0.5),
    // ...
)
```

| Option | Type | Description |
| ------ | ---- | ----------- |
| `WithMaxParticles` | `int` | Particle pool capacity (GPU buffer size) |
| `WithKernelRadius` | `float32` | Smoothing kernel radius `h` (also grid cell size) |
| `WithRestDensity` | `float32` | Reference density (kg/m³) |
| `WithSolverIterations` | `int` | Density-constraint solver iterations per substep |
| `WithGravity` | `[3]float32` | Gravitational acceleration (m/s²) |
| `WithViscosity` | `float32` | XSPH kinematic viscosity coefficient |
| `WithSurfaceTension` | `float32` | Akinci pairwise cohesion / surface tension |
| `WithSCorrK` | `float32` | `s_corr` surface-tension constant |
| `WithRelaxationEpsilon` | `float32` | Constraint-denominator epsilon |
| `WithBoundaryRestitution` | `float32` | Boundary restitution coefficient `[0,1]` |
| `WithDomain` | `min, max [3]float32` | Analytical domain AABB bounding the spatial grid |
| `WithMaxGridCells` | `int` | Spatial grid cell capacity |
| `WithMaxSources` | `int` | Particle source table capacity |
| `WithDespawnDepth` | `float32` | Default despawn depth for sources without one |
| `WithSource` | `Source` | Queue a particle source |
| `WithHeightmap` | `Heightmap` | Optional heightmap boundary (deep copy) |
| `WithStaticCollider` | `model.Model` | Bake a model as a static SDF boundary |
| `WithStaticSDFCellSize` | `float32` | Static SDF grid cell size |
| `WithMaxStaticSDFSamples` | `int` | Maximum static SDF sample count |
| `WithMaxFluidBodies` | `int` | Maximum dynamic bodies coupled to the fluid |
| `WithSurfaceCellSize` | `float32` | Surface extraction grid cell size |
| `WithSurfaceThreshold` | `float32` | Density threshold for surface classification |
| `WithSurfaceColor` | `[4]float32` | RGBA color applied to surface vertices (alpha = base fluid opacity) |
| `WithMaxSurfaceVertices` | `int` | Maximum surface mesh vertex count |
| `WithSurfaceWave` | `SurfaceWaveConfig` | Optional 2D surface-wave overlay |

**Defaults** (applied before options):

| Parameter | Default |
| --------- | ------- |
| MaxParticles | `200000` |
| KernelRadius | `0.6` |
| RestDensity | `1000` |
| SolverIterations | `3` |
| Gravity | `[0, -9.81, 0]` |
| Viscosity | `0` |
| SurfaceTension | `0` |
| SCorrK | `0.0001` |
| RelaxationEpsilon | `1e-6` |
| BoundaryRestitution | `0` |
| Domain | `[-10, 10]³` (recomputed unless `WithDomain` is explicit) |
| MaxGridCells | `1 << 20` |
| MaxSources | `16` |
| DespawnDepth | `10` |
| MaxFluidBodies | `32` |
| SurfaceCellSize | `0` → `kernelRadius * 0.5` |
| SurfaceThreshold | `0.5` |
| SurfaceColor | `[0.12, 0.45, 0.85, 1]` |
| MaxSurfaceVertices | `250000` |

The default domain is recomputed from registered colliders, heightmap, and sources unless an explicit `WithDomain` is supplied: source bounds use only the burst sphere radius for burst sources and `radius + jitter` for continuous sources, then expand by `kernelRadius`; the despawn depth extends the minimum Y. Non-positive values for the sizing options are ignored, with `WithSurfaceCellSize` falling back to `kernelRadius * 0.5` when not positive.

### Canonical Bindings and GPU Types

Every fluid compute shader uses `@group(0)` with canonical binding slots, so Go-side buffer wiring and the WGSL shaders agree on layout.

| Binding | Name | Description |
| ------- | ---- | ----------- |
| 0 | `BindingParticles` | Fluid particle pool (`array<FluidParticle>`, 64 bytes each) |
| 1 | `BindingGlobals` | `GPUFluidGlobals` solver uniforms (96 bytes) |
| 2 | `BindingGridParams` | `GPUFluidGridParams` (32 bytes) |
| 3 | `BindingGridCounts` | Per-cell particle counts |
| 4 | `BindingGridStart` | Per-cell start offsets |
| 5 | `BindingGridCursor` | Scatter cursor buffer |
| 6 | `BindingSortedIndices` | Sorted particle index buffer |
| 7 | `BindingDeltaPos` | Position-correction scratch buffer |
| 8 | `BindingGridBlockSums` | Per-block prefix sums |
| 9 | `BindingStaticSDF` | Baked static SDF samples |
| 10 | `BindingStaticSDFParams` | `GPUFluidSDFParams` (32 bytes) |
| 11 | `BindingHeightmap` | Heightmap height samples |
| 12 | `BindingHeightmapParams` | `GPUFluidHeightmapParams` (32 bytes) |
| 13 | `BindingSources` | `array<FluidSource>` (48 bytes each) |
| 14 | `BindingFreeList` | Despawn free-list slot indices |
| 15 | `BindingLifecycleCounters` | Lifecycle counters |
| 16 | `BindingBodySDFHeaders` | `array<FluidBodySDFHeader>` (48 bytes each) |
| 17 | `BindingBodySDFAtlas` | Baked per-body SDF atlas |
| 18 | `BindingRigidBodies` | External rigid-body buffer (not owned by `fluid.Buffers`) |
| 19 | `BindingRigidParticles` | External rigid particle buffer (not owned by `fluid.Buffers`) |
| 20 | `BindingSurfaceParams` | `GPUFluidSurfaceParams` (48 bytes) |
| 21 | `BindingSurfaceDensity` | Surface density field |
| 22 | `BindingSurfaceVertices` | Surface vertex output |
| 23 | `BindingSurfaceIndirect` | Surface mesh pool indirect args (atomic counter storage during `surface_mesh`) |
| 24 | `BindingGhostFraction` | Per-particle ghost boundary density fraction |
| 25 | `BindingDispatchArgs` | Indirect compute dispatch args |
| 26 | `BindingNeighborList` | Per-particle neighbor list |
| 27 | `BindingNeighborCounts` | Per-particle neighbor counts |
| 28 | `BindingSurfaceGradients` | Per-node density gradients (`vec4`) |
| 29 | `BindingSurfaceSmoothedDensity` | Smoothed per-node density |
| 30 | `BindingSurfaceWaveState` | 3-slice wave heightfield |
| 31 | `BindingSurfaceWaveParams` | `GPUFluidWaveParams` (64 bytes) |
| 32 | `BindingSurfaceWaveImpulse` | Wave impulse buffer (`atomic<i32>`) |
| 33 | `BindingSurfaceBounds` | Active surface bounds (6 u32 keys) |
| 34 | `BindingFluidTuningParams` | `GPUFluidTuningParams` tuning uniform (16 bytes) |
| 35 | `BindingSurfaceMask` | Per-node surface culling mask (`array<u32>`): 0 = surface band, 1 = interior sentinel, 2 = empty |
| 36 | `BindingSurfaceIndirectAir` | Airborne-mesh `DrawIndexedIndirect` args (20 bytes) |

**GPU Types**

| Type | Size | Description |
| ---- | ---- | ----------- |
| `GPUFluidParticle` | 64 | Fluid particle (`Position.w` = density, `Velocity.w` = lambda, `PrevPosition.w` = live flag, `Vorticity.xyz` = ghost gradient / `Vorticity.w` = source index) |
| `GPUFluidGlobals` | 96 | Solver uniforms shared by every stage |
| `GPUFluidTuningParams` | 16 | XSPH viscosity, boundary restitution, surface tension (binding 34) |
| `GPUFluidGridParams` | 32 | Spatial grid origin and dimensions |
| `GPUFluidSDFParams` | 32 | Static SDF grid parameters |
| `GPUFluidHeightmapParams` | 32 | Heightmap parameters |
| `GPUFluidSource` | 48 | Per-source emission metadata |
| `GPUFluidBodySDFHeader` | 48 | Per-body SDF atlas header |
| `GPUFluidSurfaceParams` | 48 | Surface extraction grid parameters |
| `GPUFluidWaveParams` | 64 | Surface-wave overlay parameters |
| `GPUFluidRefractionParams` | 96 | Screen-space refraction params: inverse view-projection, screen size, refraction strength, absorption strength, soft intersection distance, max thickness, min thickness, enabled flag (no padding field; `MinThickness` replaced `_pad` at offset 92) |

`GPUFluidGlobals` remains 96 bytes; its three vector `w` lanes (`Gravity.w`, `DomainMin.w`, `DomainMax.w`) are reserved padding. XSPH viscosity, boundary restitution, and surface tension live in the separate 16-byte `GPUFluidTuningParams` uniform bound at canonical binding 34.

`GPUFluidWaveParams` is 64 bytes: `Origin(minX, minZ, cellSize, levelY)`, `Dims(nx, nz, curSlice, prevSlice)`, `Params(speed, damping, dt, active)`, and `Inject(injectionHeight, minImpactSpeed, sigmaCells, unused)`.

### Fluid WGSL Assets

The `assets/` directory contains all WGSL sources for the fluid solver. Struct and parameter definitions are declared once and included into the compute stages via `@oxy:include`; `WaveParams` is declared inline in the wave shaders.

The fluid surface render shaders are scene render shaders under `engine/light/assets/` rather than fluid compute assets:

| File | Pipeline Stage | Description |
| ---- | -------------- | ----------- |
| `fluid-depth-prepass-vert.wgsl` | `fluid_surface_depth_prepass` | Minimal depth-only vertex shader for the per-bucket fluid depth prepass |
| `fluid-depth-prepass-frag.wgsl` | `fluid_surface_depth_prepass` | Minimal depth-only fragment shader (clip bounds via binding 6 material params) |

**Struct / Parameter Definitions**

| File | WGSL Struct | Description |
| ---- | ----------- | ----------- |
| `fluid-particle.wgsl` | `FluidParticle` | Particle layout |
| `fluid-globals.wgsl` | `FluidGlobals` | Solver uniform layout |
| `fluid-tuning-params.wgsl` | `FluidTuningParams` | Viscosity, boundary restitution, surface tension |
| `fluid-grid-params.wgsl` | `GridParams` | Spatial grid origin/dims |
| `fluid-sdf-params.wgsl` | `SDFParams` | Static SDF grid parameters |
| `fluid-heightmap-params.wgsl` | `HeightmapParams` | Heightmap parameters |
| `fluid-source.wgsl` | `Source` | Per-source metadata |
| `fluid-body-sdf-header.wgsl` | `BodySDFHeader` | Dynamic body SDF header |
| `fluid-surface-params.wgsl` | `SurfaceParams` | Surface extraction parameters |

**Compute Shaders**

| File | Pipeline Stage | Description |
| ---- | -------------- | ----------- |
| `fluid-spawn.wgsl` | spawn | Source emission + free-list/frontier allocation |
| `fluid-dispatch-args.wgsl` | dispatch_args | Indirect workgroup counts |
| `fluid-predict.wgsl` | predict | Gravity and velocity integration |
| `fluid-boundary.wgsl` | boundary | Static SDF projection + ghost density |
| `fluid-grid-clear.wgsl` | grid_clear | Reset grid cell counts (cursor initialized by finalize) |
| `fluid-grid-count.wgsl` | grid_count | Per-cell particle counts |
| `fluid-grid-scan.wgsl` | grid_scan | Per-block prefix sums |
| `fluid-grid-block-offsets.wgsl` | grid_block_offsets | Block offset computation |
| `fluid-grid-finalize.wgsl` | grid_finalize | Cell start-offset finalization |
| `fluid-grid-scatter.wgsl` | grid_scatter | Particle-to-cell scatter |
| `fluid-neighbor-build.wgsl` | neighbor_build | 27-cell neighbor-list build (clamped bounds, hoisted lengths/strides) |
| `fluid-density.wgsl` | density | Poly6 density constraint (precomputed kernel coefficients) |
| `fluid-correct.wgsl` | correct | Pairwise PBF correction (precomputed kernel coefficients) |
| `fluid-apply-correct.wgsl` | apply_correct | Apply accumulated corrections |
| `fluid-velocity.wgsl` | velocity | Velocity recovery + XSPH/cohesion |
| `fluid-despawn.wgsl` | despawn | Source-depth despawn |
| `fluid-coupling.wgsl` | coupling | Fluid→rigid coupling |
| `fluid-wave-inject.wgsl` | wave_inject | Wave impulse injection |
| `fluid-wave-step.wgsl` | wave_step | Damped 2D wave equation |
| `fluid-surface-bounds-reset.wgsl` | surface_bounds_reset | Active-AABB reset |
| `fluid-surface-bounds-reduce.wgsl` | surface_bounds_reduce | Active-AABB reduction |
| `fluid-surface-density.wgsl` | surface_density | Surface density sampling + mask culling |
| `fluid-surface-smooth-x.wgsl` | surface_smooth_x | X-axis 5-tap smoothing (mask short-circuit) |
| `fluid-surface-smooth.wgsl` | surface_smooth | YZ smoothing + wall mask (mask short-circuit) |
| `fluid-surface-gradient.wgsl` | surface_gradient | Density gradients |
| `fluid-surface-mesh.wgsl` | surface_mesh | Marching-tetrahedra mesh extraction + bucket split/counters |
| `fluid-surface-mesh-finalize.wgsl` | surface_mesh_finalize | Counter→indirect args (bindings 23/36) |

### Fluid Usage Example

```go
package main

import (
    "github.com/Carmen-Shannon/oxy-go/engine/physics"
    "github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
    "github.com/Carmen-Shannon/oxy-go/engine/scene"
)

func main() {
    // Rigid-body handler sized for a single static mesh-collider container.
    ph := physics.NewPhysics(
        physics.WithFixedDt(1.0/60.0),
        physics.WithMaxSubsteps(8),
        physics.WithMaxBodies(8),
        physics.WithMaxParticles(64),
        physics.WithGravity([3]float32{0, -9.81, 0}),
    )

    // GPU position-based fluid solver. Gravity matches the physics handler so
    // fluid and body stepping stay in sync.
    fl := fluid.NewFluid(
        fluid.WithMaxParticles(200000),
        fluid.WithKernelRadius(0.5),
        fluid.WithRestDensity(1000),
        fluid.WithSolverIterations(7),
        fluid.WithGravity([3]float32{0, -9.81, 0}),
        fluid.WithViscosity(0.0005),
        fluid.WithSurfaceTension(50.0),
        fluid.WithSCorrK(0.0001),
        fluid.WithRelaxationEpsilon(0.000001),
        fluid.WithBoundaryRestitution(0.1),
        fluid.WithSurfaceCellSize(0.25),
        fluid.WithSurfaceWave(fluid.SurfaceWaveConfig{
            Min:            [2]float32{-10, -8},
            Max:            [2]float32{10, 8},
            Level:          3.0,
            Speed:          5.0,
            Damping:        0.0015,
            CellSize:       0.15625,
            Injection:      0.0005,
            MinImpactSpeed: 1.0,
        }),
        fluid.WithSource(fluid.Source{
            Origin:       [3]float32{0, 8.5, 0},
            Radius:       0.8,
            Rate:         137,
            Velocity:     6.0,
            Jitter:       3.0,
            DespawnDepth: 10.0,
            Kind:         fluid.SourceKindBurst,
        }),
    )

    // Seed a half-filled at-rest pool on a cubic lattice (spacing = kernel*0.5)
    // before the first step so the fresh-slot frontier accounts for the seeds.
    fl.AddParticles(seedPool(0.25)) // seedPool builds []fluid.Particle (see full example)

    // Wire the fluid into the scene alongside the physics handler.
    sc := scene.NewScene("Fluid Scene", cam, r, // cam/r elided for brevity
        scene.WithPhysicsHandler(ph),
        scene.WithFluidHandler(fl),
    )

    // Static container: a zero-mass box body with a mesh collider is
    // auto-registered with the fluid solver as a static SDF.
    boxBody := physics.NewRigidBody(
        physics.WithMass(0),
        physics.WithStatic(true),
        physics.WithActive(true),
        physics.WithMeshCollider(true),
    )
    // obj := game_object.NewGameObject(game_object.WithRigidBody(boxBody))
    // sc.AddGameObject(obj)
}
```

See [examples/scene_fluid.go](examples/scene_fluid.go) for the complete runnable demo, including the open-top box mesh collider and the `seedPool` cubic-lattice helper. The 60 Hz fixed step keeps the fluid substeps aligned with the scene tick, and each burst lattice raises the 20×16 pool level slowly (~136 particles, ~6.6 mm per burst).

**Example profiling hotkeys.** `examples/scene_fluid.go` wires several A/B profiling toggles so each fluid stage can be isolated in the profiler's FPS output: **F1** toggles surface extraction, **F2** toggles the wave overlay, **F3** cycles the configured solver iterations 3/5/7, **F4** toggles the fluid draw, **F5** toggles the adaptive burst solver, and **P** remains pause/resume. F1 and F4 leave the last generated mesh/args intact so the extracted surface remains on screen (or the draw is skipped) for a clean FPS A/B comparison of that stage's cost.

### Far-Field Fluid Field

The `fluid` sub-package also exposes an independent far-field solver, `fluid.FluidField` (`engine/physics/fluid/fluid_field.go`) — a generic, configurable shallow-fluid heightfield. It is implemented by the unexported `fluidFieldImpl` (`fluid_field_impl.go`), constructed with `fluid.NewFluidField(...)` plus `FluidFieldBuilderOption` functions (`fluid_field_builder.go`), and its 96-byte `GPUFluidFieldGlobals` uniform lives in `engine/physics/fluid/gpu_types.go`. Gravity, damping, wet threshold, shoreline fade depth, bathymetry, initial surface, surface color, and grid/render resolutions are customizable through builder options. `FluidField` is intentionally separate from the PBF `fluid.Fluid` solver and is not part of the exported `scene.Scene` interface.

```go
ff := fluid.NewFluidField(
    fluid.WithFluidFieldInitialLevel(1.0),
    fluid.WithFluidFieldSurfaceColor([4]float32{0.1, 0.4, 0.75, 0.62}),
    fluid.WithFluidFieldGravity(9.81),
    fluid.WithFluidFieldDamping(0.02),
    fluid.WithFluidFieldWetThreshold(0.001),
)
```

**Builder options**

| Option | Description |
| ------ | ----------- |
| `WithFluidFieldDomain` | XZ domain bounds of the heightfield grid |
| `WithFluidFieldCells` | Simulation cell count |
| `WithFluidFieldRenderCells` | Render cell count |
| `WithFluidFieldBedHeight` | Flat bed elevation |
| `WithFluidFieldBathymetry` | Spatially varying bed elevation |
| `WithFluidFieldInitialLevel` | Initial surface level |
| `WithFluidFieldInitialSurface` | Initial surface heightfield |
| `WithFluidFieldSurfaceColor` | RGBA surface color |
| `WithFluidFieldGravity` | Gravitational acceleration |
| `WithFluidFieldDamping` | Velocity damping coefficient |
| `WithFluidFieldWetThreshold` | Wet/dry cell threshold |
| `WithFluidFieldShoreFadeDepth` | Shoreline alpha fade depth range, driving the far-field vertex shoreline alpha fade; values ≤ 0, NaN, or ±Inf are ignored |

**Defaults** (applied before options):

| Parameter | Default |
| --------- | ------- |
| Domain | `(-500, -500)` … `(500, 500)` |
| Cells | `256 × 256` |
| RenderCells | `128 × 128` |
| BedHeight | `0` |
| InitialLevel | `1.0` |
| SurfaceColor | `{0.1, 0.4, 0.75, 0.62}` |
| Gravity | `9.81` |
| Damping | `0.02` |
| WetThreshold | `0.001` |
| ShoreFadeDepth | `0.75` |

**State grid and globals.** Each cell holds one `vec4` of a 2-slice ping-pong `array<vec4<f32>>` state storing `(depth h, velocity u, velocity v, bed elevation b)`. The 96-byte `GPUFluidFieldGlobals` uniform (six `vec4`s; the WGSL `FluidFieldGlobals` struct) layout:

| Field | Lanes | Description |
| ----- | ----- | ----------- |
| `Origin` | `minX, minZ, cellX, cellZ` | Domain origin and per-cell XZ size |
| `Dims` | `cellsX, cellsZ, readSlice, writeSlice` | Grid dimensions and ping-pong slices |
| `Params` | `dt, gravity, damping, wetThreshold` | Step parameters |
| `Render` | `renderNodesX, renderNodesZ, renderCellsX, renderCellsZ` | Render grid mapping |
| `Color` | `rgba` | Surface color |
| `Shore` | `shoreFadeDepth, reserved, reserved, reserved` | Shoreline alpha fade depth (world units) |

**WGSL stages** (both workgroup size 256):

| File | Stage | Description |
| ---- | ----- | ----------- |
| `fluid-field-swe-step.wgsl` | `swe_step` | Stabilized staggered-grid (C-grid) shallow-water step: depth at cell centers, per-cell `u` as the +X face velocity and `v` as the +Z face velocity (boundary faces zeroed); symplectic momentum step using free-surface `eta = bed + h`, nonlinear upwind momentum advection (`(u·∇)u` / `(v·∇)v`) evaluated once per shared C-grid face so both adjacent cells derive the identical momentum flux, adding wave steepening and cross-wave interaction, wet/dry overtopping guard, exponential velocity damping, and CFL displacement clamp with coefficient `0.35` (`max_speed = 0.35 * min(dx, dz) / dt`); conservative upwind donor-cell continuity with donor depth zeroed for dry cells and depth clamped non-negative, zeroed below wet threshold; ping-pong write. Replaces the previous collocated central-difference/forward-Euler scheme, which was unstable and produced grid-scale checkerboard growth. |
| `fluid-field-mesh.wgsl` | `mesh_update` | Bilinear surface/depth sampling, finite-difference normal/tangent, shoreline alpha fade from the sampled cell depth via `smoothstep(wetThreshold, wetThreshold + max(shoreFadeDepth, wetThreshold*2), h)` (dry `h = 0` still yields alpha 0); a small render-only vertical surface lift (`0.20 * max(dx, dz)`, scaled smoothly from `wetThreshold` to `wetThreshold + 0.08` m) is applied to the rendered surface only — finite-difference normals use the true (unlifted) surface — to prevent shallow-water terrain z-fighting; emits the 64-byte lit vertex layout with UV |

**Bindings.** Fluid-field compute shaders use canonical bindings:

| Binding | Name | Description |
| ------- | ---- | ----------- |
| 0 | `fluid.BindingFluidFieldState` | Ping-pong state grid |
| 1 | `fluid.BindingFluidFieldGlobals` | `GPUFluidFieldGlobals` (96 bytes) |
| 2 | `fluid.BindingFluidFieldVertices` | Vertex output |

The stage bind-group provider names are `swe_step` and `mesh_update`, and the mesh provider is exposed via `MeshProvider()`.

**Scene integration.** The scene wires the solver through the `scene.WithFluidFieldHandler(ff)` builder option — no `scene.Scene` interface change. A lazy `initFluidField()` creates the state, globals, vertex, and index buffers and registers them on `ff.Buffers()`; builds the static indexed grid triangles `[v00, v01, v10]` and `[v10, v01, v11]`; wires and registers the compute pipelines; and creates the far-field fluid material (name `fluid_field_surface`, `FluidSurface: 3.0`) sharing the local fluid lit pipeline plus a prepass material bind group. `dispatchFluidField(deltaTime)` accumulates fixed timesteps (1/60 or the physics `FixedDt`, capped at 4 substeps), calls `ff.Step`, uploads the staged writes, dispatches `swe_step` when `substeps > 0`, then dispatches `mesh_update` every frame. Far-field fluid rendering only becomes active once the local fluid surface render pipeline/material setup (`initFluid`) has initialized.

**Rendering.** In `lit-frag-csm.wgsl`, `fluid_surface >= 0.5 && < 2.5` is the local PBF fluid (existing smooth-normal/clip/color behavior), while `fluid_surface >= 2.5` is far-field fluid: it keeps the vertex normal, skips the local fluid clip bounds and gradient sampling, takes tint and base opacity from the vertex color (dry vertices carry alpha 0 and are discarded), and shares the Fresnel/absorption/refraction composite. The far-field fluid material uses roughness `0.34` (the heightfield has no resolved high-frequency ripples, so the broader specular lobe avoids blown-out sun glint). Far-water-only shoreline fading uses the opaque scene depth snapshot (`fluid_scene_depth`): the fragment reconstructs the opaque background world position from the snapshot depth and inverse view-projection, measures `shore_dist` as the world-space distance to the far-water fragment, and multiplies `base_opacity` by `smoothstep(0, FAR_SHORE_FADE_DISTANCE, shore_dist)` with `FAR_SHORE_FADE_DISTANCE = 0.6`, discarding the fragment when the faded `base_opacity <= 0.001` so the distant water rolls into the beach without a hard alpha edge; the far-water Fresnel alpha is proportional to the faded `base_opacity` (`base_opacity * (1.0 + fresnel_weight * 1.25)`) so the shore fade reaches zero instead of Fresnel restoring opacity (local PBF fluid keeps its own shoreline handling). In the refraction composite the far-water `out_alpha` floor is lowered to `0.01` so the shoreline fade stays smooth, while local PBF keeps its higher `0.08` minimum. The far-water refraction composite blends toward a direct alpha composite at low soft alpha (`smoothstep(0.55, 0.80, soft_alpha)`) because inverse-alpha refraction is infeasible at very low opacity, while local PBF fluid always uses the refraction composite. The far-field fluid is drawn in `drawFluidFieldForward` via prepass + color using direct `DrawCall`s with the shared lit/prepass pipelines, before the local pool color; the HDR color snapshot is refreshed after the far-field fluid so the local pool refraction sees the far-field color. The far-field fluid is not drawn into the G-buffer or shadow passes — it opts out of SSR/contact shadows and leaves the opaque lakebed depth for refraction.

**Scope and limitations.** This is the far-field solver/render foundation from Phases 0–1. Not yet implemented: local-window movement, open-boundary far↔local exchange (volume/momentum), rigid/swimmer handoff, seam blending, and clipmap/tiled far-field scaling. The visual wave overlay remains local-pool-only. Far-field drawing currently requires a local fluid handler to have initialized the shared fluid surface render resources.
