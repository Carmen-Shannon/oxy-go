// Package physics provides a GPU-accelerated rigid body physics system driven
// entirely by compute shaders.
//
// The primary [Physics] interface manages body and particle registration,
// per-frame fixed-timestep simulation stepping, GPU buffer staging, and
// asynchronous readback of results. Individual bodies are represented by
// [RigidBody], and mesh surfaces are discretized into [Particle] volumes via
// [VoxelizeMesh]. Instances are created with [NewPhysics] using the
// option-builder pattern.
package physics

import (
	"encoding/binary"
	"math"
	"sort"
	"sync"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// PhysicsState is a named type for rigid body state bit flags.
// These values are injected into WGSL shaders via the @oxy:inject annotation system.
type PhysicsState int

const (
	// PhysicsStateActive is the bit flag indicating an active rigid body (bit 0).
	// This value is injected into WGSL shaders via the @oxy:inject annotation system.
	PhysicsStateActive PhysicsState = 1

	// PhysicsStateStatic is the bit flag indicating a static rigid body (bit 1).
	// This value is injected into WGSL shaders via the @oxy:inject annotation system.
	PhysicsStateStatic PhysicsState = 2

	// PhysicsStateKinematic is the bit flag indicating a kinematic rigid body (bit 2).
	// This value is injected into WGSL shaders via the @oxy:inject annotation system.
	PhysicsStateKinematic PhysicsState = 4
)

// Physics defines the interface for the GPU-accelerated rigid body physics system.
// It manages body/particle registration, per-frame simulation stepping, GPU buffer
// staging, and asynchronous readback of simulation results. All physics compute
// pipeline dispatches and buffer bindings are driven through this interface.
type Physics interface {
	// BodiesCount returns the number of body slots currently allocated (including
	// slots on the free list that have been deactivated but not yet reclaimed).
	//
	// Returns:
	//   - int: the total number of allocated body slots
	BodiesCount() int

	// ParticleCount returns the total number of particles across all registered bodies.
	//
	// Returns:
	//   - int: the total particle count
	ParticleCount() int

	// FixedDt returns the fixed simulation timestep used for each physics substep.
	// The substep cadence itself is scene-owned (see PrepareStep); this is a
	// read-only accessor so consumers (e.g. a fluid solver) can match the
	// rigid-body integration rate without mutating it.
	//
	// Returns:
	//   - float32: the fixed timestep in seconds
	FixedDt() float32

	// Buffers returns the primary BindGroupProvider that owns the physics storage
	// buffers (bodies at binding 0, particles at binding 1, etc.).
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the physics buffer provider
	Buffers() bind_group_provider.BindGroupProvider

	// Bgp returns the BindGroupProvider associated with the given compute stage key
	// (e.g. "collision", "integrate", "grid_insert").
	//
	// Parameters:
	//   - key: the stage identifier
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the provider for the requested stage, or nil if not found
	Bgp(key string) bind_group_provider.BindGroupProvider

	// Bgps returns the full map of compute-stage BindGroupProviders keyed by stage name.
	//
	// Returns:
	//   - map[string]bind_group_provider.BindGroupProvider: all compute-stage providers
	Bgps() map[string]bind_group_provider.BindGroupProvider

	// PipelineKey returns the compute pipeline cache key for the given stage name.
	//
	// Parameters:
	//   - key: the stage identifier
	//
	// Returns:
	//   - string: the pipeline cache key associated with the stage
	PipelineKey(key string) string

	// MaxBodies returns the upper limit of rigid bodies the system can hold.
	//
	// Returns:
	//   - int: the maximum body count
	MaxBodies() int

	// MaxParticles returns the upper limit of particles across all bodies.
	//
	// Returns:
	//   - int: the maximum particle count
	MaxParticles() int

	// MaxGridCells returns the upper limit of spatial grid cells (x*y*z cap).
	//
	// Returns:
	//   - int: the maximum grid cell count
	MaxGridCells() int

	// RegisterMeshCollider registers a static triangle mesh collider from a model.
	// modelMatrix is a column-major 4x4 model-to-world transform.
	// ownerBodyIndex is the physics body slot index of the rigid body that owns
	// this collider; it is attributed to the contact records emitted for
	// mesh-collider collisions so callers can resolve the owning object.
	// Returns the collider ID, or an error if the model is invalid/skinned or capacity is exceeded.
	//
	// Parameters:
	//   - mdl: the model whose mesh provides the collision geometry.
	//   - modelMatrix: column-major 4x4 model-to-world transform.
	//   - ownerBodyIndex: the physics body slot index of the owning rigid body (>= 0).
	//
	// Returns:
	//   - int: the collider ID assigned to this registration.
	//   - error: non-nil when the model is nil, invalid, skinned, the owner body
	//     index is negative, or the collider buffer capacity is exceeded.
	RegisterMeshCollider(mdl model.Model, modelMatrix [16]float32, ownerBodyIndex int) (int, error)

	// MaxMeshColliderWords returns the configured collider storage buffer capacity in uint32 words.
	//
	// Returns:
	//   - int: the collider buffer capacity in uint32 words.
	MaxMeshColliderWords() int

	// MaxMeshColliders returns the upper limit of registered mesh colliders.
	//
	// Returns:
	//   - int: the maximum mesh collider count
	MaxMeshColliders() int

	// MeshColliderSizes returns the triangle and BVH node counts for a registered
	// mesh collider.
	//
	// Parameters:
	//   - id: the collider ID returned by RegisterMeshCollider.
	//
	// Returns:
	//   - triangles: the number of ordered triangles in the collider.
	//   - nodes: the number of BVH nodes in the collider.
	//   - ok: true when the collider ID is valid, false otherwise.
	MeshColliderSizes(id int) (triangles, nodes uint32, ok bool)

	// SetPipelineKey associates a compute pipeline cache key with the given stage name.
	//
	// Parameters:
	//   - name: the stage identifier
	//   - key: the pipeline cache key to store
	SetPipelineKey(name, key string)

	// SlotsPerCell returns the number of body index slots per grid cell in the
	// spatial hash grid.
	//
	// Returns:
	//   - uint32: the slots-per-cell count
	SlotsPerCell() uint32

	// BodyIdxMask returns the bitmask used to extract the body index from a
	// packed body+bone index.
	//
	// Returns:
	//   - uint32: the body index mask
	BodyIdxMask() uint32

	// RegisterBody registers a rigid body in the physics system, uploading its GPU
	// data (body struct, particles, sync mapping) via staged buffer writes. If a
	// previously freed slot exists it is reused; otherwise a new slot is allocated.
	//
	// Parameters:
	//   - objID: the unique game-object identifier used for lookup
	//   - position: world-space spawn position (XYZ)
	//   - rotation: Euler rotation angles in radians (XYZ)
	//   - rb: the RigidBody carrying mass, particles, and physics properties
	//   - instanceID: the Animator instance ID written to the sync map
	//
	// Returns:
	//   - int: the body slot index assigned to this registration
	RegisterBody(objID uint64, position, rotation [3]float32, rb RigidBody, instanceID uint32) int

	// RemoveBody deactivates a body by zeroing its GPU flags and inverse mass,
	// and returns the body slot to the free list for reuse by future registrations.
	//
	// Parameters:
	//   - objID: the unique game-object identifier to remove
	RemoveBody(objID uint64)

	// BodyIndex returns the GPU body buffer slot index for the given object ID.
	//
	// Parameters:
	//   - objID: the unique object identifier
	//
	// Returns:
	//   - int: the zero-based body slot index
	//   - bool: true if the object was found
	BodyIndex(objID uint64) (int, bool)

	// BodyParticleInfo returns the particle start index and count for a given body slot.
	//
	// Parameters:
	//   - bodyIndex: the body slot index returned by RegisterBody
	//
	// Returns:
	//   - start: the first particle index in the global particle buffer
	//   - count: the number of particles belonging to this body
	BodyParticleInfo(bodyIndex int) (start, count uint32)

	// StagedWriteData drains and returns all pending GPU buffer writes that have been
	// queued since the last call. The internal queue is reset after draining.
	//
	// Returns:
	//   - []bind_group_provider.BufferWrite: the accumulated buffer writes
	StagedWriteData() []bind_group_provider.BufferWrite

	// PrepareStep advances the physics accumulator by dt and determines how many
	// fixed-timestep substeps to execute this frame. It also drains pending
	// per-body forces/torques into staged buffer writes and builds the
	// GPUPhysicsGlobals uniform data.
	//
	// Parameters:
	//   - dt: wall-clock frame delta time in seconds
	//
	// Returns:
	//   - substeps: the number of fixed-timestep substeps to dispatch (0 if none)
	//   - globalsData: serialized GPUPhysicsGlobals bytes for GPU upload, or nil if substeps is 0
	PrepareStep(dt float32) (substeps int, globalsData []byte)

	// RequestReadback flags that a GPU-to-CPU readback of the body buffer should
	// be initiated on the next command submission.
	RequestReadback()

	// ConsumeReadbackRequest checks whether a readback was requested, clears the
	// request flag, and sets readbackPending so the scene knows a copy is in-flight.
	//
	// Returns:
	//   - bool: true if a readback was requested and consumed
	ConsumeReadbackRequest() bool

	// ReadbackPending returns whether a GPU readback copy is currently in-flight.
	//
	// Returns:
	//   - bool: true if a readback is pending
	ReadbackPending() bool

	// ClearReadbackPending resets the pending readback flag after the mapping
	// callback has completed.
	ClearReadbackPending()

	// StagingBuffer returns the GPU staging buffer used for readback mapping.
	//
	// Returns:
	//   - *wgpu.Buffer: the staging buffer, or nil if not yet created
	StagingBuffer() *wgpu.Buffer

	// SetStagingBuffer sets the GPU staging buffer used for readback mapping.
	//
	// Parameters:
	//   - buf: the staging buffer to store
	SetStagingBuffer(buf *wgpu.Buffer)

	// ProcessReadback unmarshals body positions and quaternions from the raw GPU
	// body buffer readback data and updates the corresponding CPU-side RigidBody
	// state. Each GPUBody is 160 bytes; only the Position (offset 0, 16 bytes)
	// and Quaternion (offset 16, 16 bytes) are extracted.
	//
	// Parameters:
	//   - data: the raw byte slice containing bodiesCount × 160 bytes of GPUBody data
	ProcessReadback(data []byte)

	// CollisionRecordCapacity returns the maximum number of contact records the
	// GPU contact buffer (and its staging readback) can hold per frame.
	//
	// Returns:
	//   - int: the contact record capacity
	CollisionRecordCapacity() int

	// CollisionStagingBuffer returns the GPU staging buffer used for collision
	// contact readback mapping.
	//
	// Returns:
	//   - *wgpu.Buffer: the collision staging buffer, or nil if not yet created
	CollisionStagingBuffer() *wgpu.Buffer

	// SetCollisionStagingBuffer sets the GPU staging buffer used for collision
	// contact readback mapping.
	//
	// Parameters:
	//   - buf: the collision staging buffer to store
	SetCollisionStagingBuffer(buf *wgpu.Buffer)

	// ProcessCollisionReadback decodes a collision staging readback into deduped
	// [collision.CollisionEvent] values and appends them to the pending event
	// queue. The first 4 bytes are the record count (u32 LE) and records start
	// at byte offset 16, each 48 bytes in GPUContact layout. Invalid records are
	// skipped, unordered pairs are deduped keeping the maximum depth, and the
	// result is sorted by (ObjectA, ObjectB). The pending queue is bounded and
	// the oldest events are dropped once it reaches capacity. It also diffs the
	// frame's contact set against the previous frame's set and dispatches
	// [Physics.OnCollisionEvent] enter/exit notifications (exits first, then
	// enters, each sorted by (ObjectA, ObjectB)). A readback shorter than 16
	// bytes returns without altering that state, while a valid frame with zero
	// contacts emits exits for every previously active pair. When the raw header
	// count exceeds the number of records that could be read back (a truncated,
	// saturated buffer), no exits are emitted and previously-known pairs absent
	// from the truncated set are carried forward so dropped records do not
	// produce spurious exits followed by spurious re-enters.
	//
	// Parameters:
	//   - data: the raw byte slice containing a 16-byte header followed by contact records
	ProcessCollisionReadback(data []byte)

	// TakeCollisionEvents drains and returns all pending collision events,
	// clearing the internal queue. The queue is bounded and the oldest events
	// are dropped once it reaches capacity.
	//
	// Returns:
	//   - []collision.CollisionEvent: the drained collision events, or nil if none are pending
	TakeCollisionEvents() []collision.CollisionEvent

	// OnCollisionEvent registers an edge-triggered handler invoked when a
	// colliding object pair enters or exits between consecutive
	// ProcessCollisionReadback calls. Handlers run synchronously on the calling
	// goroutine (the scene render goroutine inside PrepareCompute, where the
	// scene read lock is held); no physics lock is held while invoking user code.
	// The returned cleanup closure unregisters the handler and is idempotent.
	//
	// Parameters:
	//   - handler: the notification callback
	//
	// Returns:
	//   - func(): cleanup closure that unregisters the handler
	OnCollisionEvent(handler func(collision.CollisionNotification)) (unsubscribe func())

	// Lifecycle returns the Lifecycle object for managing the physics system's lifecycle events.
	//
	// Returns:
	//   - lifecycle.Lifecycle: the lifecycle manager for the physics system
	Lifecycle() lifecycle.Lifecycle

	// Snapshot returns a JSON-serializable editor view of the physics system.
	// It exposes the authored scalar settings, gravity, and boundary planes
	// only; GPU buffers, runtime staging/readback state, body slots, and
	// lifecycle state are excluded.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the authored physics configuration
	Snapshot() map[string]any
}

func (p *physicsImpl) BodiesCount() int                               { return p.bodiesCount }
func (p *physicsImpl) ParticleCount() int                             { return p.particleCount }
func (p *physicsImpl) FixedDt() float32                               { return p.fixedDt }
func (p *physicsImpl) Buffers() bind_group_provider.BindGroupProvider { return p.buffers }
func (p *physicsImpl) PipelineKey(key string) string                  { return p.pipelineKeys[key] }
func (p *physicsImpl) PipelineKeys() map[string]string                { return p.pipelineKeys }
func (p *physicsImpl) MaxBodies() int                                 { return p.maxBodies }
func (p *physicsImpl) MaxParticles() int                              { return p.maxParticles }
func (p *physicsImpl) MaxGridCells() int                              { return p.maxGridCells }
func (p *physicsImpl) SetPipelineKey(name, key string)                { p.pipelineKeys[name] = key }
func (p *physicsImpl) SlotsPerCell() uint32                           { return p.slotsPerCell }
func (p *physicsImpl) BodyIdxMask() uint32                            { return p.bodyIdxMask }
func (p *physicsImpl) RequestReadback()                               { p.readbackRequested.Store(true) }
func (p *physicsImpl) ReadbackPending() bool                          { return p.readbackPending.Load() }
func (p *physicsImpl) ClearReadbackPending()                          { p.readbackPending.Store(false) }
func (p *physicsImpl) StagingBuffer() *wgpu.Buffer                    { return p.stagingBuffer }
func (p *physicsImpl) SetStagingBuffer(buf *wgpu.Buffer)              { p.stagingBuffer = buf }
func (p *physicsImpl) Lifecycle() lifecycle.Lifecycle                 { return p.lc }

func (p *physicsImpl) Bgp(key string) bind_group_provider.BindGroupProvider {
	return p.bgps[key]
}

func (p *physicsImpl) Bgps() map[string]bind_group_provider.BindGroupProvider {
	return p.bgps
}

func (p *physicsImpl) ConsumeReadbackRequest() bool {
	if !p.readbackRequested.Swap(false) {
		return false
	}
	p.readbackPending.Store(true)
	return true
}

func (p *physicsImpl) ProcessReadback(data []byte) {
	bodySize := (&GPUBody{}).Size()
	count := p.bodiesCount
	if len(data) < count*bodySize {
		count = len(data) / bodySize
	}

	for i := 0; i < count; i++ {
		base := i * bodySize

		// Position: offset 0, 4 × float32 (xyz, w unused)
		var pos [3]float32
		pos[0] = math.Float32frombits(binary.LittleEndian.Uint32(data[base : base+4]))
		pos[1] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+4 : base+8]))
		pos[2] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+8 : base+12]))

		// Quaternion: offset 16, 4 × float32 (xyzw)
		var quat [4]float32
		quat[0] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+16 : base+20]))
		quat[1] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+20 : base+24]))
		quat[2] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+24 : base+28]))
		quat[3] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+28 : base+32]))

		if i < len(p.bodies) && p.bodies[i] != nil {
			p.bodies[i].SetPosition(pos)
			p.bodies[i].SetQuaternion(quat)
		}
	}
}

func (p *physicsImpl) CollisionRecordCapacity() int         { return p.collisionRecordCapacity }
func (p *physicsImpl) CollisionStagingBuffer() *wgpu.Buffer { return p.collisionStagingBuffer }
func (p *physicsImpl) SetCollisionStagingBuffer(buf *wgpu.Buffer) {
	p.collisionStagingBuffer = buf
}

func (p *physicsImpl) ProcessCollisionReadback(data []byte) {
	if len(data) < 16 {
		return
	}

	rawCount := binary.LittleEndian.Uint32(data[0:4])
	count := rawCount
	if count > uint32(p.collisionRecordCapacity) {
		count = uint32(p.collisionRecordCapacity)
	}
	recordSize := (&GPUContact{}).Size()
	if available := uint32((len(data) - 16) / recordSize); count > available {
		count = available
	}
	// The shader emitted more contact records than the readback could hold, so
	// the decoded set below is incomplete and must not be diffed against the
	// previous frame as if it were a full snapshot.
	truncated := count < rawCount

	best := make(map[collisionPairKey]collision.CollisionEvent, count)

	for i := uint32(0); i < count; i++ {
		base := 16 + int(i)*recordSize
		bodyA := binary.LittleEndian.Uint32(data[base : base+4])
		bodyB := binary.LittleEndian.Uint32(data[base+4 : base+8])

		objA, okA := p.slotObjectID(bodyA)
		objB, okB := p.slotObjectID(bodyB)
		if !okA || !okB {
			continue
		}
		if objA > objB {
			objA, objB = objB, objA
		}
		if objA == objB {
			continue
		}

		depth := math.Float32frombits(binary.LittleEndian.Uint32(data[base+8 : base+12]))

		var point, normal [3]float32
		point[0] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+16 : base+20]))
		point[1] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+20 : base+24]))
		point[2] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+24 : base+28]))
		normal[0] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+32 : base+36]))
		normal[1] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+36 : base+40]))
		normal[2] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+40 : base+44]))

		key := collisionPairKey{a: objA, b: objB}
		ev := collision.CollisionEvent{
			ObjectA: objA,
			ObjectB: objB,
			Depth:   depth,
			Point:   point,
			Normal:  normal,
		}
		if existing, ok := best[key]; !ok || depth > existing.Depth {
			best[key] = ev
		}
	}

	if len(best) > 0 {
		events := make([]collision.CollisionEvent, 0, len(best))
		for _, ev := range best {
			events = append(events, ev)
		}
		sort.Slice(events, func(i, j int) bool {
			if events[i].ObjectA != events[j].ObjectA {
				return events[i].ObjectA < events[j].ObjectA
			}
			return events[i].ObjectB < events[j].ObjectB
		})

		p.collisionMu.Lock()
		p.pendingCollisions = append(p.pendingCollisions, events...)
		if len(p.pendingCollisions) > defaultCollisionEventBufferSize {
			// Bound the queue: keep the newest events and drop the oldest. This also
			// handles a single frame whose events slice is larger than the cap.
			keep := make([]collision.CollisionEvent, defaultCollisionEventBufferSize)
			copy(keep, p.pendingCollisions[len(p.pendingCollisions)-defaultCollisionEventBufferSize:])
			p.pendingCollisions = keep
		}
		p.collisionMu.Unlock()
	}

	p.collisionMu.Lock()
	current := make(map[collisionPairKey]collision.CollisionEvent, len(best))
	for key, ev := range best {
		current[key] = ev
	}

	notifications := make([]collision.CollisionNotification, 0, len(p.prevCollisions)+len(current))

	// A truncated readback dropped some contact records, so the decoded set is
	// incomplete: previous-frame pairs absent from it are carried forward rather
	// than reported as exited, preventing a saturated buffer from producing
	// spurious exits (and a spurious re-enter next frame). Enters for genuinely
	// new pairs still fire normally.
	var exitKeys []collisionPairKey
	if truncated {
		for key, ev := range p.prevCollisions {
			if _, ok := current[key]; !ok {
				current[key] = ev
			}
		}
	} else {
		exitKeys = make([]collisionPairKey, 0, len(p.prevCollisions))
		for key := range p.prevCollisions {
			if _, ok := current[key]; !ok {
				exitKeys = append(exitKeys, key)
			}
		}
		sort.Slice(exitKeys, func(i, j int) bool {
			if exitKeys[i].a != exitKeys[j].a {
				return exitKeys[i].a < exitKeys[j].a
			}
			return exitKeys[i].b < exitKeys[j].b
		})
	}
	for _, key := range exitKeys {
		notifications = append(notifications, collision.CollisionNotification{
			Event: p.prevCollisions[key],
			Phase: collision.EventPhaseExit,
		})
	}

	enterKeys := make([]collisionPairKey, 0, len(current))
	for key := range current {
		if _, ok := p.prevCollisions[key]; !ok {
			enterKeys = append(enterKeys, key)
		}
	}
	sort.Slice(enterKeys, func(i, j int) bool {
		if enterKeys[i].a != enterKeys[j].a {
			return enterKeys[i].a < enterKeys[j].a
		}
		return enterKeys[i].b < enterKeys[j].b
	})
	for _, key := range enterKeys {
		notifications = append(notifications, collision.CollisionNotification{
			Event: current[key],
			Phase: collision.EventPhaseEnter,
		})
	}

	p.prevCollisions = current
	p.collisionMu.Unlock()

	for _, notification := range notifications {
		p.collisionMu.Lock()
		handlers := make([]*collisionHandler, len(p.collisionHandlers))
		copy(handlers, p.collisionHandlers)
		p.collisionMu.Unlock()

		for _, h := range handlers {
			h.fn(notification)
		}
	}
}

func (p *physicsImpl) TakeCollisionEvents() []collision.CollisionEvent {
	p.collisionMu.Lock()
	defer p.collisionMu.Unlock()
	events := p.pendingCollisions
	p.pendingCollisions = nil
	return events
}

func (p *physicsImpl) OnCollisionEvent(handler func(collision.CollisionNotification)) (unsubscribe func()) {
	p.collisionMu.Lock()
	entry := &collisionHandler{fn: handler}
	p.collisionHandlers = append(p.collisionHandlers, entry)
	p.collisionMu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			p.collisionMu.Lock()
			defer p.collisionMu.Unlock()
			for i, h := range p.collisionHandlers {
				if h == entry {
					p.collisionHandlers = append(p.collisionHandlers[:i], p.collisionHandlers[i+1:]...)
					return
				}
			}
		})
	}
}

func (p *physicsImpl) RegisterBody(objID uint64, position, rotation [3]float32, rb RigidBody, instanceID uint32) int {
	particleCountU := uint32(len(rb.Particles()))

	var bodyIndex int
	var particleStart uint32

	if len(p.freeBodySlots) > 0 {
		// Reuse a freed slot — keeps bodiesCount/particleCount bounded.
		bodyIndex = p.freeBodySlots[len(p.freeBodySlots)-1]
		p.freeBodySlots = p.freeBodySlots[:len(p.freeBodySlots)-1]
		particleStart = uint32(p.bodyParticleInfo[bodyIndex][0])
		p.bodies[bodyIndex] = rb
		p.bodyObjectIDs[bodyIndex] = objID
		p.syncMap[bodyIndex] = int(instanceID)
	} else {
		// Allocate a new slot.
		bodyIndex = p.bodiesCount
		particleStart = uint32(p.particleCount)
		p.bodies = append(p.bodies, rb)
		p.bodyObjectIDs = append(p.bodyObjectIDs, objID)
		p.syncMap = append(p.syncMap, int(instanceID))
		p.bodyParticleInfo = append(p.bodyParticleInfo, [2]int{})
		p.bodiesCount++
		p.particleCount += int(particleCountU)
	}

	p.bodiesMap[objID] = bodyIndex
	p.bodyParticleInfo[bodyIndex] = [2]int{int(particleStart), int(particleCountU)}

	quat := common.EulerToQuaternion(rotation)

	// linear momentum: P = mass * velocity (§29.1.1 Eq. 1)
	vel := rb.Velocity()
	mass := rb.Mass()
	linearMomentum := [4]float32{vel[0] * mass, vel[1] * mass, vel[2] * mass, 0}

	// angular momentum: L = I_body * ω (§29.1.2 Eq. 4)
	// recover I_body from the stored inverse via common.Invert3x3
	invI := rb.InverseInertiaTensorBody()
	inertiaTensor, ok := common.Invert3x3(invI)
	angVel := rb.AngularVelocity()
	var angularMomentum [4]float32
	if ok {
		angularMomentum = [4]float32{
			inertiaTensor[0]*angVel[0] + inertiaTensor[1]*angVel[1] + inertiaTensor[2]*angVel[2],
			inertiaTensor[3]*angVel[0] + inertiaTensor[4]*angVel[1] + inertiaTensor[5]*angVel[2],
			inertiaTensor[6]*angVel[0] + inertiaTensor[7]*angVel[1] + inertiaTensor[8]*angVel[2],
			0,
		}
	}

	var flags uint32
	if rb.Active() {
		flags |= uint32(PhysicsStateActive)
	}
	if rb.Static() {
		flags |= uint32(PhysicsStateStatic)
	}
	if rb.Kinematic() {
		flags |= uint32(PhysicsStateKinematic)
	}

	// convert row-major [9]float32 inverse inertia tensor to column-major padded [12]float32
	// for WGSL mat3x3<f32> storage layout (3 columns × vec4 stride)
	invIPadded := [12]float32{
		invI[0], invI[3], invI[6], 0,
		invI[1], invI[4], invI[7], 0,
		invI[2], invI[5], invI[8], 0,
	}

	particleStart = uint32(p.bodyParticleInfo[bodyIndex][0])
	particleCount := particleCountU

	gpuBody := GPUBody{
		Position:        [4]float32{position[0], position[1], position[2], 0},
		Quaternion:      quat,
		LinearMomentum:  linearMomentum,
		AngularMomentum: angularMomentum,
		InvInertiaTBody: invIPadded,
		InverseMass:     rb.InverseMass(),
		ParticleStart:   particleStart,
		ParticleCount:   particleCount,
		Flags:           flags,
	}

	// stage body data write at the correct slot offset
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  0,
		Offset:   uint64(bodyIndex) * 160,
		Data:     gpuBody.Marshal(),
	})

	// stage per-body material props at the body's slot in the BodyProps buffer
	// (canonical binding 6). Friction, bounce, and rolling resistance are the
	// per-body RigidBody values and now live in the contact model.
	bodyProps := GPUBodyProps{
		Friction:          rb.Friction(),
		Bounce:            rb.Bounce(),
		RollingResistance: rb.RollingResistance(),
	}
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  6,
		Offset:   uint64(bodyIndex) * uint64(bodyProps.Size()),
		Data:     bodyProps.Marshal(),
	})

	// batch all particles into a single write at the correct start offset
	particles := rb.Particles()
	particleSize := (&GPUParticle{}).Size()
	isStatic := rb.Static()
	particleData := make([]byte, 0, len(particles)*particleSize)
	for _, part := range particles {
		// Pack bodyIndex in the low 24 bits and boneIndex in the upper 8 bits
		// of local_position.w. For non-kinematic particles boneIndex is 0 so
		// the packed value equals bodyIndex, preserving backward compatibility.
		packed := uint32(bodyIndex) | (part.BoneIndex << 24)

		// Surface normal validity flag: w = 1.0 for static body particles
		// that have a computed surface normal (enables Fix A gating in the
		// collision shader). Kinematic/dynamic particles get w = 0.0 so the
		// gating check is skipped (their normals aren't in world space).
		var snW float32
		if isStatic {
			snW = 1.0
		}

		gpuPart := GPUParticle{
			LocalPosition: [4]float32{
				part.LocalPosition[0],
				part.LocalPosition[1],
				part.LocalPosition[2],
				math.Float32frombits(packed),
			},
			SurfaceNormal: [4]float32{
				part.SurfaceNormal[0],
				part.SurfaceNormal[1],
				part.SurfaceNormal[2],
				snW,
			},
		}
		particleData = append(particleData, gpuPart.Marshal()...)
	}

	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  1,
		Offset:   uint64(particleStart) * uint64(particleSize),
		Data:     particleData,
	})

	// stage sync mapping entry (body index → Animator instance ID)
	syncData := make([]byte, 4)
	binary.LittleEndian.PutUint32(syncData, instanceID)
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  7,
		Offset:   uint64(bodyIndex) * 4,
		Data:     syncData,
	})

	// derive particle diameter from first registered body
	if p.particleDiameter == 0 && rb.ParticleRadius() > 0 {
		p.particleDiameter = rb.ParticleRadius() * 2
	}

	return bodyIndex
}

func (p *physicsImpl) RemoveBody(objID uint64) {
	idx, ok := p.bodiesMap[objID]
	if !ok {
		return
	}

	delete(p.bodiesMap, objID)
	p.bodies[idx] = nil
	p.bodyObjectIDs[idx] = 0
	p.freeBodySlots = append(p.freeBodySlots, idx)

	// zero flags (offset 124 within GPUBody) to mark inactive
	flagsData := make([]byte, 4)
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  0,
		Offset:   uint64(idx)*160 + 124,
		Data:     flagsData,
	})

	// zero inverse mass (offset 112) to prevent integration
	invMassData := make([]byte, 4)
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  0,
		Offset:   uint64(idx)*160 + 112,
		Data:     invMassData,
	})

	// Deactivate every mesh collider owned by the removed slot. Zeroing the
	// descriptor flags word (word 5, binding 8) stops the stale collider from
	// resolving contacts to whatever object later reuses this body slot: the
	// collision shader skips colliders whose
	// (flags & (FLAG_MESH_COLLIDER_STATIC | FLAG_MESH_COLLIDER_SKINNED)) == 0,
	// and the skinned refit/skin shaders skip colliders without
	// FLAG_MESH_COLLIDER_SKINNED.
	for id, owner := range p.meshColliderOwners {
		if owner != idx {
			continue
		}
		flagsOffset := uint64(id)*uint64(MeshColliderDescWords)*4 + 5*4
		p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
			Provider: p.buffers,
			Binding:  8,
			Offset:   flagsOffset,
			Data:     make([]byte, 4),
		})
		p.meshColliderOwners[id] = -1
	}
}

func (p *physicsImpl) BodyIndex(objID uint64) (int, bool) {
	idx, ok := p.bodiesMap[objID]
	return idx, ok
}

func (p *physicsImpl) BodyParticleInfo(bodyIndex int) (start, count uint32) {
	if bodyIndex < 0 || bodyIndex >= len(p.bodyParticleInfo) {
		return 0, 0
	}
	info := p.bodyParticleInfo[bodyIndex]
	return uint32(info[0]), uint32(info[1])
}

func (p *physicsImpl) StagedWriteData() []bind_group_provider.BufferWrite {
	w := p.stagedWriteData
	p.stagedWriteData = p.stagedWriteData[:0]
	return w
}

func (p *physicsImpl) PrepareStep(dt float32) (substeps int, globalsData []byte) {
	// drain pending forces/torques from all registered RigidBodies and stage
	// buffer writes targeting GPUBody.ExternalForce (offset 128) and GPUBody.ExternalTorque (offset 144)
	for i, rb := range p.bodies {
		if rb == nil {
			continue
		}
		rbImpl, ok := rb.(*rigidBody)
		if !ok {
			continue
		}

		force := rbImpl.drainForce()
		torque := rbImpl.drainTorque()

		hasForce := force[0] != 0 || force[1] != 0 || force[2] != 0
		hasTorque := torque[0] != 0 || torque[1] != 0 || torque[2] != 0

		if hasForce {
			data := make([]byte, 16)
			for j := 0; j < 3; j++ {
				binary.LittleEndian.PutUint32(data[j*4:], math.Float32bits(force[j]))
			}
			p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
				Provider: p.buffers,
				Binding:  0,
				Offset:   uint64(i)*160 + 128,
				Data:     data,
			})
		}

		if hasTorque {
			data := make([]byte, 16)
			for j := 0; j < 3; j++ {
				binary.LittleEndian.PutUint32(data[j*4:], math.Float32bits(torque[j]))
			}
			p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
				Provider: p.buffers,
				Binding:  0,
				Offset:   uint64(i)*160 + 144,
				Data:     data,
			})
		}
	}

	p.accumulator += dt
	substeps = 0
	for p.accumulator >= p.fixedDt && substeps < p.maxSubsteps {
		p.accumulator -= p.fixedDt
		substeps++
	}

	// Clamp leftover accumulator so unprocessed time never snowballs across
	// frames. Without this cap, sustained low frame-rates accumulate a growing
	// time debt that the fixed-timestep loop can never repay, causing the
	// simulation to fall permanently behind wall-clock time.
	if p.accumulator > p.fixedDt {
		p.accumulator = p.fixedDt
	}

	if substeps == 0 {
		return 0, nil
	}

	globals := GPUPhysicsGlobals{
		DeltaTime:         p.fixedDt,
		ParticleDiameter:  p.particleDiameter,
		SpringCoeff:       p.springCoeff,
		DampingCoeff:      p.dampingCoeff,
		ShearCoeff:        p.shearCoeff,
		BodyCount:         uint32(p.bodiesCount),
		ParticleCount:     uint32(p.particleCount),
		MaxGridCells:      uint32(p.maxGridCells),
		BoundaryCount:     uint32(p.boundaryCount),
		GravityX:          p.gravity[0],
		GravityY:          p.gravity[1],
		GravityZ:          p.gravity[2],
		BoundaryPlanes:    p.boundaryPlanes,
		BoundaryYRanges:   p.boundaryYRanges,
		MeshColliderCount: uint32(p.meshColliderCount),
	}

	return substeps, globals.Marshal()
}

func (p *physicsImpl) Snapshot() map[string]any {
	boundaries := make([][6]float32, 0, p.boundaryCount)
	for i := 0; i < p.boundaryCount; i++ {
		boundaries = append(boundaries, [6]float32{
			p.boundaryPlanes[i][0], p.boundaryPlanes[i][1], p.boundaryPlanes[i][2], p.boundaryPlanes[i][3],
			p.boundaryYRanges[i][0], p.boundaryYRanges[i][1],
		})
	}
	return map[string]any{
		"fixedDt":              p.fixedDt,
		"maxSubsteps":          p.maxSubsteps,
		"maxBodies":            p.maxBodies,
		"maxParticles":         p.maxParticles,
		"maxGridCells":         p.maxGridCells,
		"maxMeshColliderWords": p.maxMeshColliderWords,
		"maxMeshColliders":     p.maxMeshColliders,
		"springCoeff":          p.springCoeff,
		"dampingCoeff":         p.dampingCoeff,
		"shearCoeff":           p.shearCoeff,
		"gravity":              p.gravity,
		"boundaryPlanes":       boundaries,
		"slotsPerCell":         p.slotsPerCell,
		"bodyIdxMask":          p.bodyIdxMask,
	}
}
