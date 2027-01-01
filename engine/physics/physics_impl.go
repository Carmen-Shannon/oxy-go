package physics

import (
	"sync"
	"sync/atomic"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// defaultCollisionEventBufferSize bounds the pendingCollisions queue. When a
// frame's collision events would grow the queue beyond this size, the oldest
// events are dropped to keep memory usage bounded.
const defaultCollisionEventBufferSize = 1024

// collisionPairKey is the normalized (min, max) object-ID pair identifying a
// colliding pair across readback frames.
type collisionPairKey struct {
	a, b uint64
}

// collisionHandler is a registered edge-triggered collision event subscriber.
type collisionHandler struct {
	fn func(collision.CollisionNotification)
}

// physicsImpl is the implementation of the Physics interface. It manages GPU-side
// rigid body simulation state including body/particle registration, fixed-timestep
// accumulation, staged buffer writes, and asynchronous GPU readback.
type physicsImpl struct {
	bodies        []RigidBody
	bodiesMap     map[uint64]int
	bodiesCount   int
	particleCount int
	syncMap       []int

	freeBodySlots    []int    // stack of reusable body indices
	bodyParticleInfo [][2]int // [particleStart, particleCount] per body slot

	buffers bind_group_provider.BindGroupProvider
	bgps    map[string]bind_group_provider.BindGroupProvider

	pipelineKeys map[string]string

	accumulator      float32
	fixedDt          float32
	maxSubsteps      int
	maxBodies        int
	maxParticles     int
	maxGridCells     int
	particleDiameter float32

	springCoeff, dampingCoeff, shearCoeff float32

	slotsPerCell uint32
	bodyIdxMask  uint32

	meshColliderCount    int
	maxMeshColliders     int
	maxMeshColliderWords int
	colliderWordOffset   int

	meshColliderTriCounts  []uint32
	meshColliderNodeCounts []uint32

	// meshColliderOwners holds the owning body slot index per registered mesh
	// collider ID, or -1 once the owning body has been removed and the
	// collider deactivated.
	meshColliderOwners []int

	gravity [3]float32

	boundaryPlanes  [6][4]float32
	boundaryYRanges [6][4]float32
	boundaryCount   int

	readbackRequested atomic.Bool
	readbackPending   atomic.Bool
	stagingBuffer     *wgpu.Buffer
	stagedWriteData   []bind_group_provider.BufferWrite

	bodyObjectIDs []uint64 // reverse map: body slot index → object ID

	collisionRecordCapacity int
	collisionStagingBuffer  *wgpu.Buffer

	collisionMu       sync.Mutex
	pendingCollisions []collision.CollisionEvent

	collisionHandlers []*collisionHandler
	prevCollisions    map[collisionPairKey]collision.CollisionEvent

	lc lifecycle.Lifecycle
}

// slotObjectID resolves a GPU body slot index to its registered object ID.
// It reports false for out-of-range slots, deactivated (nil) bodies, or slots
// whose object ID is zero (never registered).
//
// Parameters:
//   - slot: the GPU body slot index from a contact record
//
// Returns:
//   - uint64: the object ID mapped to the slot
//   - bool: true when the slot resolved to a live registered body
func (p *physicsImpl) slotObjectID(slot uint32) (uint64, bool) {
	if int(slot) >= len(p.bodies) || int(slot) >= len(p.bodyObjectIDs) {
		return 0, false
	}
	if p.bodies[slot] == nil {
		return 0, false
	}
	objID := p.bodyObjectIDs[slot]
	if objID == 0 {
		return 0, false
	}
	return objID, true
}
