package physics

import (
	"sync"
	"sync/atomic"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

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

	lc lifecycle.Lifecycle
}

// Snapshot returns a JSON-serializable editor view of this physics system.
// It exposes the authored scalar settings, gravity, and boundary planes only;
// GPU buffers, runtime staging/readback state, body slots, and lifecycle state
// are excluded.
//
// Returns:
//   - map[string]any: a JSON-ready map of the physics configuration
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
