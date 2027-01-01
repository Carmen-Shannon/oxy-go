package scene

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"sync"

	"github.com/Carmen-Shannon/automation/tools/worker"
	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/debugdraw"
	"github.com/Carmen-Shannon/oxy-go/engine/game_object"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/light"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/animator"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/gbuffer"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/composition"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssao"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssr"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/taa"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
)

// boneParticleUpdateGroup tracks the GPU resources needed to transform a kinematic
// body's particles through the skeletal animator's bone matrices each frame. Each
// kinematic-animated body gets its own group with a BGP that binds the shared
// particle/body buffers from physics and the scratch_matrices buffer from the
// owning Animator.
type boneParticleUpdateGroup struct {
	bgp           bind_group_provider.BindGroupProvider
	particleStart uint32
	particleCount uint32
	boneCount     uint32
	instanceIndex uint32
	anim          animator.Animator
}

// meshColliderUpdateGroup tracks the GPU resources needed to skin and refit a
// skinned mesh collider's BVH each frame. Each skinned collider gets its own
// group with a skin BGP (binding the shared collider_data buffer, the animator's
// scratch_matrices/model_data/bone_data buffers, and a per-collider params uniform)
// and a refit BGP (collider_data plus its own params uniform).
type meshColliderUpdateGroup struct {
	skinBGP       bind_group_provider.BindGroupProvider
	refitBGP      bind_group_provider.BindGroupProvider
	colliderID    uint32
	boneCount     uint32
	instanceIndex uint32
	triCount      uint32
	nodeCount     uint32
	anim          animator.Animator
}

// drawCacheKey uniquely identifies a cached bind group slice for one
// (animator, material pipeline) pair.
type drawCacheKey struct {
	anim        animator.Animator
	pipelineKey string
}

type scene struct {
	mu *sync.RWMutex

	common.DelegateImpl[Scene]

	name string
	lc   lifecycle.Lifecycle

	animatorPool      map[model.Model][]animator.Animator
	registry          map[uint64]game_object.GameObject // non-ephemeral objects by ID
	ephemeralRegistry map[uint64]game_object.GameObject // ephemeral objects by ID (not persisted)
	nextID            uint64
	usedIDs           map[uint64]struct{} // tracks all issued IDs including ephemeral and removed objects so IDs are never reused

	physicsHandler   physics.Physics
	collisionHandler collision.Collision
	debugDraw        debugdraw.DebugDraw // may be nil

	// collisionReadbackPending is true when a collision contact copy was encoded
	// during the previous frame's substeps and is ready to map and process at
	// the next frame start.
	collisionReadbackPending bool

	fluidHandler     fluid.Fluid
	fluidInitialized bool
	fluidAccumulator float32

	// Fluid surface extraction state. The surface_density/surface_mesh compute
	// stages populate the surface vertex buffer and indirect draw args; the lit
	// and shadow identity bind groups feed the surface mesh render and shadow
	// passes, and fluidSurfaceLitKey names the registered lit render pipeline.
	fluidSurfaceMaterial       material.Material
	fluidSurfaceAirMaterial    material.Material
	fluidSurfaceInstanceBGP    bind_group_provider.BindGroupProvider
	fluidSurfaceShadowBGP      bind_group_provider.BindGroupProvider
	fluidSurfaceLitKey         string
	fluidSurfaceShadowKey      string
	fluidSurfacePrepassKey     string
	fluidSurfacePrepassPoolBGP bind_group_provider.BindGroupProvider
	fluidSurfacePrepassAirBGP  bind_group_provider.BindGroupProvider

	// Far-field shallow-water surface state. The fluid-field compute stages
	// advance a two-slice heightfield grid and tessellate a render mesh, which
	// is drawn with the shared local fluid lit pipeline in FluidSurface mode 3.
	fluidFieldHandler     fluid.FluidField
	fluidFieldInitialized bool
	fluidFieldAccumulator float32
	fluidFieldMaterial    material.Material
	fluidFieldPrepassBGP  bind_group_provider.BindGroupProvider

	// Screen-space fluid refraction snapshot textures. The opaque HDR color and
	// depth are copied each frame before the translucent fluid surface draws so
	// the lit fragment shader can refract the scene behind the water and apply
	// depth-based absorption in group 6 bindings 4 and 5.
	fluidRefractionColorView *wgpu.TextureView
	fluidRefractionColorTex  *wgpu.Texture
	fluidRefractionDepthView *wgpu.TextureView
	fluidRefractionDepthTex  *wgpu.Texture

	// Per-animator sync dispatch state. Each unique Animator that has physics
	// bodies gets its own group with a dedicated sync_map buffer and AnimationData
	// reference. This allows the sync shader to write each body's transform to the
	// correct Animator's AnimationData slot without cross-group interference
	// (bodies not belonging to a group are masked by a sentinel).
	physicsSyncGroup    map[int]bind_group_provider.BindGroupProvider
	physicsSyncPipeline map[int]string                    // group ID -> sync pipeline key (simple or skeletal)
	physicsSyncAnimMap  map[animator.Animator]int         // animator -> group ID in physicsSyncGroup
	physicsSyncWrites   []bind_group_provider.BufferWrite // staged per-group sync_map writes
	physicsAnimBinding  int                               // cached AnimationData binding in compute shader (-1 = not resolved)

	// Per-kinematic-body bone particle update state. Each kinematic body with
	// skeletal animation gets a boneParticleUpdateGroup that dispatches the
	// bone_particle_update shader after animator compute to transform particles
	// through the current bone matrices.
	boneParticleUpdateGroups []*boneParticleUpdateGroup

	// Per-skinned-collider update state. Each skinned mesh collider gets a
	// meshColliderUpdateGroup that dispatches the mesh-collider-skin and
	// mesh-collider-refit shaders after animator compute to skin the collider's
	// triangles and refit its BVH from the current bone matrices.
	meshColliderUpdateGroups []*meshColliderUpdateGroup

	cam camera.Camera

	// cameraGroupIndex and cameraGroupDesc record the bind group index and layout
	// descriptor the camera bind group was created with, so render pipelines that
	// bind the camera (e.g. material pipelines with custom fragment shaders) can
	// override their merged layout with the camera's actual layout.
	cameraGroupIndex int
	cameraGroupDesc  wgpu.BindGroupLayoutDescriptor

	r renderer.Renderer

	screenWidth  int
	screenHeight int

	initialScreenWidth  int
	initialScreenHeight int

	cullingDisabled bool // when true, skips frustum plane distribution to animators

	// Lighting subsystem — manages lights, shadow mapping, and Forward+ culling state.
	lightHandler   light.LightingHandler
	gBufferHandler gbuffer.Handler

	// Post-processing handlers — owned by the scene, initialized lazily.
	ssaoHandler        ssao.Handler
	ssrHandler         ssr.Handler
	compositionHandler composition.Handler
	taaHandler         taa.Handler

	lightObjects []game_object.GameObject // objects with attached lights (ephemeral and non-ephemeral)

	// Per-frame spot/point shadow state, populated by PrepareShadows.
	lightShadowEntries []light.GPULightShadowEntry // rebuilt each frame
	lightShadowMap     map[light.Light]uint32      // light → entry index (current frame)
	lightPrevSlotMap   map[light.Light]uint32      // light → entry index (previous frame, for migration detection)

	tileBufferCapacity int // number of tiles the tile GPU buffers were sized for

	// Pre-allocated slices reused each frame to avoid per-frame allocations.
	writePool              []bind_group_provider.BufferWrite             // reusable coalesced buffer write slice
	drawBindGroupsPool     []bind_group_provider.BindGroupProvider       // reusable bind group slice for DrawCalls
	drawDeclsPool          []shader.Annotation                           // reusable annotations slice for DrawCalls
	drawGroupProvidersPool map[int]bind_group_provider.BindGroupProvider // reusable group-providers map for DrawCalls

	// computePool manages a bounded set of reusable goroutines for the parallel
	// CPU prep phase of PrepareCompute. Workers persist across frames, avoiding
	// per-frame goroutine spawn/teardown overhead.
	computePool    worker.DynamicWorkerPool
	computeWorkers int // stored so we can log/inspect the configured count
	maxBonesGPU    uint64

	// collisionEventsEnabled enables per-frame collision-event readback from the
	// physics contact buffer into CollisionEvents. Disabled by default.
	collisionEventsEnabled bool

	// instanceLookup provides O(1) reverse lookup from (Animator, instanceSlot) → objID.
	// Maintained by Add/Remove so the swap-remove fixup in Remove avoids an O(N) registry scan.
	instanceLookup map[animator.Animator]map[uint32]uint64

	// shadowIndirectBuffers holds a dedicated DrawIndexedIndirect argument buffer for each
	// animator. Written by the CPU pre-pass in PrepareShadows and consumed by every shadow
	// depth pass for that animator without going through the compute culling path.
	shadowIndirectBuffers map[animator.Animator]*wgpu.Buffer
	animIndirectBinding   map[animator.Animator]int
	// shadowAnimationProviders binds raw simple AnimationData for non-skinned shadow depth shaders.
	shadowAnimationProviders map[animator.Animator]bind_group_provider.BindGroupProvider

	injections map[string]string

	// hizFallbackView is a 1×1 R32Float placeholder bound to the animator_hiz slot
	// before the real SSR Hi-Z pyramid is available (e.g. during createAnimator).
	hizFallbackTexture *wgpu.Texture
	hizFallbackView    *wgpu.TextureView

	postProcessingInitialized bool

	lodEnabled    bool
	lod1Distance  float32
	lod2Distance  float32
	lodShadowBias int
	lodLevelCache map[animator.Animator]int

	// drawBindGroupCache caches the resolved []BindGroupProvider for each
	// (animator, pipeline) pair. Rebuilt in parallel when drawCacheDirty is true;
	// consumed directly by the serial draw loop each frame.
	drawBindGroupCache map[drawCacheKey][]bind_group_provider.BindGroupProvider
	drawCacheDirty     bool

	// materialGPUStates records the per-material GPU group metadata captured
	// during initMaterialGPU so texture replacement can rebuild bind groups in
	// place without re-scanning shader declarations.
	materialGPUStates map[material.Material]*materialGPUState
}

// materialGroupGPUState captures the per-group GPU metadata needed to rebuild a
// material bind group in place when its textures are replaced.
type materialGroupGPUState struct {
	groupIdx      int
	provider      bind_group_provider.BindGroupProvider
	bindingRoles  map[int]shader.AnnotationArg
	paramsBinding int
}

// materialGPUState records the fragment shader and per-group metadata for a
// material whose GPU resources were initialized by initMaterialGPU.
type materialGPUState struct {
	providerName   string
	fragmentShader shader.Shader
	groups         []materialGroupGPUState
}

// snapshotLighting returns the lighting subsystem snapshot, or nil when no
// lighting handler is attached. The caller must already hold the scene read
// lock; this helper does not lock the scene mutex.
//
// Returns:
//   - map[string]any: the lighting handler snapshot, or nil
func (s *scene) snapshotLighting() map[string]any {
	if s.lightHandler == nil {
		return nil
	}
	m := map[string]any{
		"ambientColor":     s.lightHandler.AmbientColor(),
		"tileSize":         s.lightHandler.TileSize(),
		"maxLightsPerTile": s.lightHandler.MaxLightsPerTile(),
		"maxGPULights":     s.lightHandler.MaxGPULights(),
	}
	if sh := s.lightHandler.ShadowHandler(); sh != nil {
		m["shadow"] = map[string]any{
			"near":            sh.ShadowNear(),
			"far":             sh.ShadowFar(),
			"normalBiasScale": sh.ShadowNormalBiasScale(),
			"mapResolution":   sh.ShadowMapResolution(),
			"pcfRadius":       sh.PCFRadius(),
			"pcfSamples":      sh.PCFSamples(),
			"pcfSamplesSpot":  sh.PCFSamplesSpot(),
			"innerRadius":     sh.ShadowInnerRadius(),
			"cascadeCount":    sh.CascadeCount(),
			"atlasSlots":      sh.LightShadowAtlasSlots(),
			"atlasCols":       sh.LightShadowAtlasCols(),
			"tileSize":        sh.LightShadowTileSize(),
		}
	}
	if ch := s.lightHandler.ContactShadowHandler(); ch != nil {
		m["contactShadow"] = map[string]any{
			"enabled":     ch.Enabled(),
			"stepCount":   ch.StepCount(),
			"maxDistance": ch.MaxDistance(),
			"thickness":   ch.Thickness(),
		}
	}
	return m
}

// snapshotGBuffer returns the G-buffer handler snapshot, or nil when no
// G-buffer handler is attached. The caller must already hold the scene read
// lock; this helper does not lock the scene mutex.
//
// Returns:
//   - map[string]any: the G-buffer handler snapshot, or nil
func (s *scene) snapshotGBuffer() map[string]any {
	if s.gBufferHandler == nil {
		return nil
	}
	return map[string]any{
		"screenWidth":  s.gBufferHandler.ScreenWidth(),
		"screenHeight": s.gBufferHandler.ScreenHeight(),
	}
}

// snapshotSSAO returns the SSAO handler snapshot, or nil when no SSAO handler
// is attached. The caller must already hold the scene read lock; this helper
// does not lock the scene mutex.
//
// Returns:
//   - map[string]any: the SSAO handler snapshot, or nil
func (s *scene) snapshotSSAO() map[string]any {
	if s.ssaoHandler == nil {
		return nil
	}
	return map[string]any{
		"screenWidth":    s.ssaoHandler.ScreenWidth(),
		"screenHeight":   s.ssaoHandler.ScreenHeight(),
		"sampleCount":    s.ssaoHandler.SampleCount(),
		"maxSamples":     s.ssaoHandler.MaxSamples(),
		"screenRadius":   s.ssaoHandler.ScreenRadius(),
		"bias":           s.ssaoHandler.Bias(),
		"power":          s.ssaoHandler.Power(),
		"blurRadius":     s.ssaoHandler.BlurRadius(),
		"halfResolution": s.ssaoHandler.HalfResolution(),
	}
}

// snapshotSSR returns the SSR handler snapshot, or nil when no SSR handler is
// attached. The caller must already hold the scene read lock; this helper does
// not lock the scene mutex.
//
// Returns:
//   - map[string]any: the SSR handler snapshot, or nil
func (s *scene) snapshotSSR() map[string]any {
	if s.ssrHandler == nil {
		return nil
	}
	return map[string]any{
		"screenWidth":     s.ssrHandler.ScreenWidth(),
		"screenHeight":    s.ssrHandler.ScreenHeight(),
		"maxSteps":        s.ssrHandler.MaxSteps(),
		"maxDistance":     s.ssrHandler.MaxDistance(),
		"thickness":       s.ssrHandler.Thickness(),
		"stride":          s.ssrHandler.Stride(),
		"roughnessCutoff": s.ssrHandler.RoughnessCutoff(),
	}
}

// snapshotTAA returns the TAA handler snapshot, or nil when no TAA handler is
// attached. The caller must already hold the scene read lock; this helper does
// not lock the scene mutex.
//
// Returns:
//   - map[string]any: the TAA handler snapshot, or nil
func (s *scene) snapshotTAA() map[string]any {
	if s.taaHandler == nil {
		return nil
	}
	return map[string]any{
		"screenWidth":               s.taaHandler.ScreenWidth(),
		"screenHeight":              s.taaHandler.ScreenHeight(),
		"blendFactor":               s.taaHandler.BlendFactor(),
		"historyRectificationScale": s.taaHandler.HistoryRectificationScale(),
		"rawHistoryOnly":            s.taaHandler.RawHistoryOnly(),
		"jitterScale":               s.taaHandler.JitterScale(),
	}
}

// snapshotComposition returns the composition handler snapshot, or nil when no
// composition handler is attached. The caller must already hold the scene read
// lock; this helper does not lock the scene mutex.
//
// Returns:
//   - map[string]any: the composition handler snapshot, or nil
func (s *scene) snapshotComposition() map[string]any {
	if s.compositionHandler == nil {
		return nil
	}
	return map[string]any{
		"screenWidth":            s.compositionHandler.ScreenWidth(),
		"screenHeight":           s.compositionHandler.ScreenHeight(),
		"toneMappingEnabled":     s.compositionHandler.ToneMappingEnabled(),
		"exposure":               s.compositionHandler.Exposure(),
		"autoExposureEnabled":    s.compositionHandler.AutoExposureEnabled(),
		"adaptSpeed":             s.compositionHandler.AdaptSpeed(),
		"minExposure":            s.compositionHandler.MinExposure(),
		"maxExposure":            s.compositionHandler.MaxExposure(),
		"luminanceWorkgroupSize": s.compositionHandler.LuminanceWorkgroupSize(),
		"bloomEnabled":           s.compositionHandler.BloomEnabled(),
		"bloomThreshold":         s.compositionHandler.BloomThreshold(),
		"bloomIntensity":         s.compositionHandler.BloomIntensity(),
		"bloomMipCount":          s.compositionHandler.BloomMipCount(),
	}
}

// allocateID returns a fresh, never-before-issued object ID. The caller must
// either hold s.mu or be in a construction-time context where no concurrent
// access is possible. It lazily initializes usedIDs, normalizes nextID to at
// least 1, and skips any candidate ID that has already been issued (tracked in
// usedIDs) or is currently present in the registry (which is also recorded as
// used before continuing). The chosen ID is recorded in usedIDs so it is never
// reused, including after the object is removed.
//
// Returns:
//   - uint64: a new object ID
func (s *scene) allocateID() uint64 {
	if s.usedIDs == nil {
		s.usedIDs = make(map[uint64]struct{})
	}
	if s.nextID == 0 {
		s.nextID = 1
	}
	for {
		id := s.nextID
		s.nextID++
		if _, used := s.usedIDs[id]; used {
			continue
		}
		if _, exists := s.registry[id]; exists {
			s.usedIDs[id] = struct{}{}
			continue
		}
		s.usedIDs[id] = struct{}{}
		return id
	}
}

// reserveID validates and records an explicitly supplied object ID, panicking if
// the ID is zero or has already been issued (tracked in usedIDs) or is currently
// present in the registry. The caller must either hold s.mu or be in a
// construction-time context where no concurrent access is possible.
//
// Parameters:
//   - id: the explicit object ID to reserve
func (s *scene) reserveID(id uint64) {
	if id == 0 {
		panic("scene: object ID 0 is reserved for automatic assignment")
	}
	if s.usedIDs == nil {
		s.usedIDs = make(map[uint64]struct{})
	}
	if _, used := s.usedIDs[id]; used {
		panic(fmt.Sprintf("scene: object ID %d is already in use", id))
	}
	if _, exists := s.registry[id]; exists {
		panic(fmt.Sprintf("scene: object ID %d is already in use", id))
	}
	s.usedIDs[id] = struct{}{}
}

// sceneLifecycleChildren snapshots the current scene lifecycle children.
//
// Returns:
//   - []animator.Animator: snapshot of all registered animators
//   - physics.Physics: current physics handler, if present
func (s *scene) sceneLifecycleChildren() ([]animator.Animator, physics.Physics) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	anims := make([]animator.Animator, 0)
	for _, group := range s.animatorPool {
		for _, a := range group {
			if a != nil {
				anims = append(anims, a)
			}
		}
	}

	return anims, s.physicsHandler
}

// transitionChildLifecycle advances a child lifecycle toward the requested target state
// using only legal lifecycle transitions.
//
// Parameters:
//   - lc: child lifecycle to transition
//   - target: target lifecycle state
//
// Returns:
//   - error: error if any attempted transition fails
func transitionChildLifecycle(lc lifecycle.Lifecycle, target lifecycle.LifecycleState) error {
	if lc == nil {
		return nil
	}

	switch target {
	case lifecycle.LifecycleStateRunning:
		switch lc.State() {
		case lifecycle.LifecycleStateRunning:
			return nil
		case lifecycle.LifecycleStatePaused, lifecycle.LifecycleStateDraining:
			return lc.SetState(lifecycle.LifecycleStateRunning)
		default:
			return nil
		}

	case lifecycle.LifecycleStatePaused:
		if lc.State() == lifecycle.LifecycleStateRunning {
			return lc.SetState(lifecycle.LifecycleStatePaused)
		}
		return nil

	case lifecycle.LifecycleStateDraining:
		switch lc.State() {
		case lifecycle.LifecycleStateDraining:
			return nil
		case lifecycle.LifecycleStateRunning, lifecycle.LifecycleStateErrored:
			return lc.SetState(lifecycle.LifecycleStateDraining)
		default:
			return nil
		}

	case lifecycle.LifecycleStateStopped:
		switch lc.State() {
		case lifecycle.LifecycleStateStopped:
			return nil
		case lifecycle.LifecycleStateRegistered, lifecycle.LifecycleStatePaused, lifecycle.LifecycleStateDraining:
			return lc.SetState(lifecycle.LifecycleStateStopped)
		case lifecycle.LifecycleStateRunning:
			if err := lc.SetState(lifecycle.LifecycleStateDraining); err != nil {
				return err
			}
			if lc.State() == lifecycle.LifecycleStateDraining {
				return lc.SetState(lifecycle.LifecycleStateStopped)
			}
			return nil
		case lifecycle.LifecycleStateErrored:
			if err := lc.SetState(lifecycle.LifecycleStateDraining); err != nil {
				return err
			}
			if lc.State() == lifecycle.LifecycleStateDraining {
				return lc.SetState(lifecycle.LifecycleStateStopped)
			}
			return nil
		default:
			return nil
		}

	case lifecycle.LifecycleStateRemoved:
		if lc.State() == lifecycle.LifecycleStateRemoved {
			return nil
		}
		if err := transitionChildLifecycle(lc, lifecycle.LifecycleStateStopped); err != nil {
			return err
		}
		if lc.State() == lifecycle.LifecycleStateStopped {
			return lc.SetState(lifecycle.LifecycleStateRemoved)
		}
		return nil

	default:
		return nil
	}
}

// transitionSceneChildren transitions all scene child lifecycles to the target state.
//
// Parameters:
//   - target: target lifecycle state
//
// Returns:
//   - error: joined errors from failed child transitions
func (s *scene) transitionSceneChildren(target lifecycle.LifecycleState) error {
	anims, ph := s.sceneLifecycleChildren()

	var errs []error
	for _, a := range anims {
		if err := transitionChildLifecycle(a.Lifecycle(), target); err != nil {
			modelName := "<nil>"
			if mdl := a.Model(); mdl != nil {
				modelName = mdl.Name()
			}
			errs = append(errs, fmt.Errorf("animator %q lifecycle transition to %v failed: %w", modelName, target, err))
		}
	}

	if ph != nil {
		if err := transitionChildLifecycle(ph.Lifecycle(), target); err != nil {
			errs = append(errs, fmt.Errorf("physics lifecycle transition to %v failed: %w", target, err))
		}
	}

	return errors.Join(errs...)
}

// registerLifecycleHooks wires scene lifecycle transitions to child lifecycle fan-out
// and scene resource cleanup.
func (s *scene) registerLifecycleHooks() {
	if s.lc == nil {
		return
	}

	s.lc.OnTransitionTo(lifecycle.LifecycleStateRunning, lifecycle.Hook(func() error {
		return s.transitionSceneChildren(lifecycle.LifecycleStateRunning)
	}))

	s.lc.OnTransitionTo(lifecycle.LifecycleStatePaused, lifecycle.Hook(func() error {
		return s.transitionSceneChildren(lifecycle.LifecycleStatePaused)
	}))

	s.lc.OnTransitionTo(lifecycle.LifecycleStateDraining, lifecycle.Hook(func() error {
		return s.transitionSceneChildren(lifecycle.LifecycleStateDraining)
	}))

	s.lc.OnTransitionTo(lifecycle.LifecycleStateStopped, lifecycle.Hook(func() error {
		return s.transitionSceneChildren(lifecycle.LifecycleStateStopped)
	}))

	s.lc.OnTransitionTo(lifecycle.LifecycleStateRemoved, lifecycle.Hook(func() error {
		childErr := s.transitionSceneChildren(lifecycle.LifecycleStateRemoved)
		cleanupErr := s.releaseSceneResources()
		return errors.Join(childErr, cleanupErr)
	}))
}

// releaseSceneResources releases scene-owned GPU resources for lifecycle Removed.
//
// Returns:
//   - error: joined errors if cleanup fails
func (s *scene) releaseSceneResources() error {
	if s.r != nil {
		s.r.WaitIdle()
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	s.releaseResolutionDependentResources()
	s.releaseLightingResources()
	s.releasePostProcessingResources()
	s.releasePhysicsResources()

	if s.hizFallbackView != nil {
		s.hizFallbackView.Release()
		s.hizFallbackView = nil
	}
	if s.hizFallbackTexture != nil {
		s.hizFallbackTexture.Release()
		s.hizFallbackTexture = nil
	}

	s.lightObjects = nil
	s.lightShadowEntries = nil
	s.lightShadowMap = nil
	s.lightPrevSlotMap = nil
	s.writePool = nil
	s.drawBindGroupsPool = nil
	s.drawDeclsPool = nil
	s.drawGroupProvidersPool = nil
	s.drawBindGroupCache = nil
	s.shadowIndirectBuffers = nil
	s.animIndirectBinding = nil
	s.shadowAnimationProviders = nil
	s.instanceLookup = nil
	s.lodLevelCache = nil
	s.injections = nil
	s.drawCacheDirty = true
	s.postProcessingInitialized = false
	s.tileBufferCapacity = 0

	s.animatorPool = make(map[model.Model][]animator.Animator)
	s.registry = make(map[uint64]game_object.GameObject)
	s.ephemeralRegistry = make(map[uint64]game_object.GameObject)
	s.physicsSyncGroup = make(map[int]bind_group_provider.BindGroupProvider)
	s.physicsSyncPipeline = make(map[int]string)
	s.physicsSyncAnimMap = make(map[animator.Animator]int)

	return nil
}

// releasePhysicsResources releases physics GPU resources owned by the scene and
// clears any shared buffer references before releasing dependent providers.
func (s *scene) releasePhysicsResources() {
	for _, bgp := range s.physicsSyncGroup {
		if bgp == nil {
			continue
		}
		for slot := 0; slot < 2; slot++ {
			bgp.SetSlot(slot)
			bgp.SetBuffer(0, nil)
			bgp.SetBuffer(2, nil)
			bgp.SetBuffer(3, nil)
		}
		bgp.Release()
	}
	s.physicsSyncGroup = make(map[int]bind_group_provider.BindGroupProvider)
	s.physicsSyncPipeline = make(map[int]string)
	s.physicsSyncAnimMap = make(map[animator.Animator]int)
	s.physicsSyncWrites = nil

	for _, group := range s.boneParticleUpdateGroups {
		if group == nil || group.bgp == nil {
			continue
		}
		for slot := 0; slot < 2; slot++ {
			group.bgp.SetSlot(slot)
			group.bgp.SetBuffer(0, nil)
			group.bgp.SetBuffer(1, nil)
			group.bgp.SetBuffer(2, nil)
			group.bgp.SetBuffer(4, nil)
			if slot == 1 {
				group.bgp.SetBuffer(3, nil)
			}
		}
		group.bgp.Release()
	}
	s.boneParticleUpdateGroups = nil

	for _, group := range s.meshColliderUpdateGroups {
		if group == nil {
			continue
		}
		if group.skinBGP != nil {
			for slot := 0; slot < 2; slot++ {
				group.skinBGP.SetSlot(slot)
				group.skinBGP.SetBuffer(0, nil)
				group.skinBGP.SetBuffer(2, nil)
				group.skinBGP.SetBuffer(3, nil)
				group.skinBGP.SetBuffer(4, nil)
			}
			// The params uniform is shared across slots; clear slot 1's reference
			// so Release only releases it once.
			group.skinBGP.SetSlot(1)
			group.skinBGP.SetBuffer(1, nil)
			group.skinBGP.Release()
		}
		if group.refitBGP != nil {
			for slot := 0; slot < 2; slot++ {
				group.refitBGP.SetSlot(slot)
				group.refitBGP.SetBuffer(0, nil)
			}
			group.refitBGP.SetSlot(1)
			group.refitBGP.SetBuffer(1, nil)
			group.refitBGP.Release()
		}
	}
	s.meshColliderUpdateGroups = nil

	ph := s.physicsHandler
	if ph == nil {
		return
	}

	for key, bgp := range ph.Bgps() {
		if bgp == nil {
			continue
		}
		for slot := 0; slot < 2; slot++ {
			bgp.SetSlot(slot)
			bgp.SetBuffers(nil)
		}
		bgp.Release()
		ph.Bgps()[key] = nil
	}

	if buffers := ph.Buffers(); buffers != nil {
		buffers.Release()
	}

	if staging := ph.StagingBuffer(); staging != nil {
		staging.Release()
		ph.SetStagingBuffer(nil)
	}

	if collisionStaging := ph.CollisionStagingBuffer(); collisionStaging != nil {
		collisionStaging.Release()
		ph.SetCollisionStagingBuffer(nil)
	}

	s.physicsHandler = nil
}

// releaseLightingResources releases lighting and shadow GPU resources that are not
// handled by resolution-dependent cleanup.
func (s *scene) releaseLightingResources() {
	lh := s.lightHandler
	if lh == nil {
		return
	}

	csHandler := lh.ContactShadowHandler()
	contactEnabled := csHandler != nil && csHandler.Enabled()

	if csHandler != nil {
		for key, bgp := range csHandler.Bgps() {
			if bgp == nil {
				continue
			}
			bgp.SetTextureViews(nil)
			bgp.Release()
			csHandler.SetBgp(key, nil)
		}
	}

	sh := lh.ShadowHandler()
	var csmShadowLit bind_group_provider.BindGroupProvider
	if sh != nil {
		csmShadowLit = sh.Bgp("csm_shadow_lit")
		if csmShadowLit != nil {
			if contactEnabled {
				csmShadowLit.SetTextureView(5, nil)
				csmShadowLit.SetSampler(6, nil)
				if csSampler := csHandler.LinearSampler(); csSampler != nil {
					csSampler.Release()
					csHandler.SetLinearSampler(nil)
				}
			}
			csmShadowLit.Release()
			sh.SetBgp("csm_shadow_lit", nil)
		} else if contactEnabled {
			if csSampler := csHandler.LinearSampler(); csSampler != nil {
				csSampler.Release()
				csHandler.SetLinearSampler(nil)
			}
		}

		for key, bgp := range sh.Bgps() {
			if bgp == nil || key == "csm_shadow_lit" {
				continue
			}
			bgp.Release()
			sh.SetBgp(key, nil)
		}

		if csmShadowLit == nil {
			if view := sh.CSMAtlasTextureView(); view != nil {
				view.Release()
			}
			if view := sh.LightShadowAtlasView(); view != nil {
				view.Release()
			}
			if cmpSampler := sh.ComparisonSampler(); cmpSampler != nil {
				cmpSampler.Release()
			}
		}

		if tex := sh.CSMAtlasTexture(); tex != nil {
			tex.Release()
		}
		if tex := sh.LightShadowAtlas(); tex != nil {
			tex.Release()
		}

		sh.SetCSMAtlasTexture(nil)
		sh.SetCSMAtlasTextureView(nil)
		sh.SetLightShadowAtlas(nil)
		sh.SetLightShadowAtlasView(nil)
		sh.SetComparisonSampler(nil)
	}

	if tileBGP := lh.Bgp("tile_lit"); tileBGP != nil {
		for slot := 0; slot < 2; slot++ {
			tileBGP.SetSlot(slot)
			tileBGP.SetBuffer(1, nil)
			tileBGP.SetBuffer(2, nil)
		}
		tileBGP.Release()
		lh.Bgps()["tile_lit"] = nil
	}

	if cullBGP := lh.Bgp("light_cull"); cullBGP != nil {
		for slot := 0; slot < 2; slot++ {
			cullBGP.SetSlot(slot)
			cullBGP.SetBuffer(1, nil)
		}
		cullBGP.Release()
		lh.Bgps()["light_cull"] = nil
	}

	if lightsBGP := lh.Bgp("lights"); lightsBGP != nil {
		lightsBGP.Release()
		lh.Bgps()["lights"] = nil
	}

	if ssaoLitBGP := lh.Bgp("ssao_lit"); ssaoLitBGP != nil {
		if s.ssaoHandler != nil && s.ssaoHandler.Enabled() {
			ssaoLitBGP.SetTextureViews(nil)
		}
		ssaoLitBGP.Release()
		lh.Bgps()["ssao_lit"] = nil
		if s.ssaoHandler != nil {
			s.ssaoHandler.SetLinearSampler(nil)
		}
	}

	if csHandler != nil {
		csHandler.SetEnabled(false)
		csHandler.SetLinearSampler(nil)
	}

	lh.SetEnabled(false)
}

// releasePostProcessingResources releases post-processing providers and any persistent
// non-resolution resources that remain after resolution-dependent cleanup.
func (s *scene) releasePostProcessingResources() {
	if ch := s.compositionHandler; ch != nil {
		lumBGP := ch.Bgp("luminance_compute")
		if lumBGP != nil {
			lumBGP.SetTextureViews(nil)
			for slot := 0; slot < 2; slot++ {
				lumBGP.SetSlot(slot)
				lumBGP.SetBuffer(2, nil)
			}
			lumBGP.Release()
			ch.SetBgp("luminance_compute", nil)
		}

		compBGP := ch.Bgp("composition")
		if compBGP != nil {
			compBGP.SetTextureView(0, nil)
			if s.ssrHandler != nil && s.ssrHandler.Enabled() {
				compBGP.SetTextureView(2, nil)
			}
			if ch.BloomEnabled() {
				compBGP.SetTextureView(6, nil)
			}
			compBGP.SetSampler(1, nil)
			compBGP.SetSampler(3, nil)
			compBGP.Release()
			ch.SetBgp("composition", nil)
		} else {
			if expBuf := ch.ExposureBuffer(); expBuf != nil {
				expBuf.Release()
			}
		}

		if samp := ch.LinearSampler(); samp != nil {
			samp.Release()
		}

		ch.SetExposureBuffer(nil)
		ch.SetLinearSampler(nil)
		ch.SetEnabled(false)
	}

	if ssaoH := s.ssaoHandler; ssaoH != nil {
		for _, key := range []string{"ssao_compute", "ssao_blur_h", "ssao_blur_v"} {
			bgp := ssaoH.Bgp(key)
			if bgp == nil {
				continue
			}
			bgp.SetTextureViews(nil)
			bgp.Release()
			ssaoH.SetBgp(key, nil)
		}
		ssaoH.SetEnabled(false)
	}

	if ssrH := s.ssrHandler; ssrH != nil {
		for key, bgp := range ssrH.Bgps() {
			if bgp == nil {
				continue
			}
			bgp.SetTextureViews(nil)
			bgp.SetSamplers(nil)
			bgp.Release()
			ssrH.SetBgp(key, nil)
		}
		if samp := ssrH.LinearSampler(); samp != nil {
			samp.Release()
		}
		ssrH.SetLinearSampler(nil)
		ssrH.SetEnabled(false)
	}

	if taaH := s.taaHandler; taaH != nil {
		if samp := taaH.LinearSampler(); samp != nil {
			samp.Release()
		}
		taaH.SetLinearSampler(nil)

		for key, bgp := range taaH.Bgps() {
			if bgp == nil {
				continue
			}
			bgp.SetTextureViews(nil)
			bgp.SetSamplers(nil)
			bgp.Release()
			taaH.SetBgp(key, nil)
		}

		taaH.SetEnabled(false)
	}
}

// shadowPipelineKey resolves the shadow depth pipeline key for the given model
// type and cull mode from the lighting handler's pipeline key map.
func (s *scene) shadowPipelineKey(skinned bool, mode model.ShadowCullMode) string {
	prefix := "shadow_static_"
	if skinned && s.lightHandler.ShadowHandler().PipelineKey("shadow_skinned_back") != "" {
		prefix = "shadow_skinned_"
	}
	tag := "back"
	switch mode {
	case model.ShadowCullModeFront:
		tag = "front"
	case model.ShadowCullModeNone:
		tag = "none"
	}
	return s.lightHandler.ShadowHandler().PipelineKey(prefix + tag)
}

// drawFluidGBuffer issues the fluid surface mesh draw into the active G-Buffer
// pass. It is a no-op unless the fluid handler is initialized, the surface
// material and instance bind group providers are configured, and the G-Buffer
// pass is enabled.
func (s *scene) drawFluidGBuffer() {
	if s.fluidHandler == nil || !s.fluidInitialized || s.fluidSurfaceMaterial == nil || s.fluidSurfaceInstanceBGP == nil {
		return
	}
	if toggle, ok := s.fluidHandler.(interface{ SurfaceDrawEnabled() bool }); ok && !toggle.SurfaceDrawEnabled() {
		return
	}
	if s.gBufferHandler == nil || !s.gBufferHandler.Enabled() {
		return
	}
	pipeKey := s.gBufferHandler.PipelineKey("static")
	if pipeKey == "" {
		return
	}
	cameraBGP := s.cam.BindGroupProvider()
	matBGP := s.fluidSurfaceMaterial.BindGroupProvider()
	mesh := s.fluidHandler.SurfaceMeshProvider()
	indirect := s.fluidHandler.Buffers().Buffer(fluid.BindingSurfaceIndirect)
	if cameraBGP == nil || matBGP == nil || mesh == nil || indirect == nil {
		return
	}
	bindGroups := []bind_group_provider.BindGroupProvider{
		cameraBGP, s.fluidSurfaceInstanceBGP, matBGP,
	}
	_ = s.r.GBufferDrawCallIndirect(pipeKey, mesh, indirect, bindGroups)
	if s.fluidSurfaceAirMaterial != nil {
		airIndirect := s.fluidHandler.Buffers().Buffer(fluid.BindingSurfaceIndirectAir)
		if airIndirect != nil {
			_ = s.r.GBufferDrawCallIndirect(pipeKey, mesh, airIndirect, bindGroups)
		}
	}
}

// drawFluidForward issues the fluid surface mesh draw into the active forward
// lit pass.
//
// The translucent surface renders in four passes. A per-bucket depth prepass
// (pool, then air) writes only the nearest depth for each bucket, and the
// blended color pass then matches that depth exactly (depth Equal, no depth
// write). This prevents overlapping pool/floating sheets in the same bucket
// from double-blending in arbitrary triangle order — the pool/air split is a
// height split and cannot order surfaces that share a bucket.
//
// Returns:
//   - error: a wrapped error when the surface draw call fails
func (s *scene) drawFluidForward() error {
	if s.fluidHandler == nil || !s.fluidInitialized || s.fluidSurfaceMaterial == nil || s.fluidSurfaceInstanceBGP == nil || s.fluidSurfaceLitKey == "" || s.fluidSurfacePrepassKey == "" || s.fluidSurfacePrepassPoolBGP == nil {
		return nil
	}
	if s.fluidSurfaceAirMaterial != nil && s.fluidSurfacePrepassAirBGP == nil {
		return nil
	}
	if toggle, ok := s.fluidHandler.(interface{ SurfaceDrawEnabled() bool }); ok && !toggle.SurfaceDrawEnabled() {
		return nil
	}
	if s.lightHandler == nil || !s.lightHandler.Enabled() {
		return nil
	}
	sh := s.lightHandler.ShadowHandler()
	if sh == nil {
		return nil
	}
	cameraBGP := s.cam.BindGroupProvider()
	matBGP := s.fluidSurfaceMaterial.BindGroupProvider()
	lightsBGP := s.lightHandler.Bgp("lights")
	shadowBGP := sh.Bgp("csm_shadow_lit")
	tilesBGP := s.lightHandler.Bgp("tile_lit")
	ssaoBGP := s.lightHandler.Bgp("ssao_lit")
	mesh := s.fluidHandler.SurfaceMeshProvider()
	indirect := s.fluidHandler.Buffers().Buffer(fluid.BindingSurfaceIndirect)
	if cameraBGP == nil || matBGP == nil || lightsBGP == nil || shadowBGP == nil || tilesBGP == nil || ssaoBGP == nil || mesh == nil || indirect == nil {
		return nil
	}
	prepassKey := s.fluidSurfacePrepassKey

	// Snapshot the opaque HDR color/depth before the translucent fluid surface
	// draws so the lit shader can refract the scene behind the water. The
	// renderer implements SnapshotHDRTextures as an optional capability; when
	// unavailable the refraction bindings keep their fallback views.
	if ch := s.compositionHandler; ch != nil && ch.Enabled() && s.fluidRefractionColorTex != nil && s.fluidRefractionDepthTex != nil {
		if snap, ok := s.r.(interface {
			SnapshotHDRTextures(*wgpu.Texture, *wgpu.Texture, uint32, uint32)
		}); ok {
			srcColor := ch.HDRTexture()
			if srcColor != nil {
				snap.SnapshotHDRTextures(srcColor, s.fluidRefractionColorTex, uint32(s.screenWidth), uint32(s.screenHeight))
			}
		}
	}

	// Draw the far-field fluid field before the local fluid pool so the local
	// pool's refraction snapshot includes the far-field surface. The far-field
	// surface is drawn only when a fluid field handler is initialized; otherwise
	// the snapshot behavior is unchanged.
	if s.fluidFieldHandler != nil && s.fluidFieldInitialized {
		if err := s.drawFluidFieldForward(cameraBGP, lightsBGP, shadowBGP, tilesBGP, ssaoBGP); err != nil {
			return err
		}
		// Refresh the HDR color snapshot so the local pool refraction
		// destination includes the far-field color. Depth is intentionally left
		// as the opaque lakebed/terrain snapshot.
		if ch := s.compositionHandler; ch != nil && ch.Enabled() && s.fluidRefractionColorTex != nil {
			if snap, ok := s.r.(interface {
				SnapshotHDRTextures(*wgpu.Texture, *wgpu.Texture, uint32, uint32)
			}); ok {
				srcColor := ch.HDRTexture()
				if srcColor != nil {
					snap.SnapshotHDRTextures(srcColor, s.fluidRefractionColorTex, uint32(s.screenWidth), uint32(s.screenHeight))
				}
			}
		}
	}

	prepassBindGroups := []bind_group_provider.BindGroupProvider{
		cameraBGP, s.fluidSurfaceInstanceBGP, s.fluidSurfacePrepassPoolBGP,
	}
	if err := s.r.DrawCallIndirect(prepassKey, mesh, indirect, prepassBindGroups); err != nil {
		return fmt.Errorf("fluid depth prepass failed in scene %q: %w", s.name, err)
	}
	bindGroups := []bind_group_provider.BindGroupProvider{
		cameraBGP, s.fluidSurfaceInstanceBGP, matBGP, lightsBGP, shadowBGP, tilesBGP, ssaoBGP,
	}
	if err := s.r.DrawCallIndirect(s.fluidSurfaceLitKey, mesh, indirect, bindGroups); err != nil {
		return fmt.Errorf("fluid draw call failed in scene %q: %w", s.name, err)
	}
	if s.fluidSurfaceAirMaterial != nil {
		if ch := s.compositionHandler; ch != nil && ch.Enabled() && s.fluidRefractionColorTex != nil {
			if snap, ok := s.r.(interface {
				SnapshotHDRTextures(*wgpu.Texture, *wgpu.Texture, uint32, uint32)
			}); ok {
				srcColor := ch.HDRTexture()
				if srcColor != nil {
					snap.SnapshotHDRTextures(srcColor, s.fluidRefractionColorTex, uint32(s.screenWidth), uint32(s.screenHeight))
				}
			}
		}
	}
	if s.fluidSurfaceAirMaterial != nil {
		airBGP := s.fluidSurfaceAirMaterial.BindGroupProvider()
		airIndirect := s.fluidHandler.Buffers().Buffer(fluid.BindingSurfaceIndirectAir)
		if airBGP != nil && airIndirect != nil && s.fluidSurfacePrepassAirBGP != nil {
			airPrepassBindGroups := []bind_group_provider.BindGroupProvider{
				cameraBGP, s.fluidSurfaceInstanceBGP, s.fluidSurfacePrepassAirBGP,
			}
			if err := s.r.DrawCallIndirect(prepassKey, mesh, airIndirect, airPrepassBindGroups); err != nil {
				return fmt.Errorf("fluid air depth prepass failed in scene %q: %w", s.name, err)
			}
			airBindGroups := []bind_group_provider.BindGroupProvider{
				cameraBGP, s.fluidSurfaceInstanceBGP, airBGP, lightsBGP, shadowBGP, tilesBGP, ssaoBGP,
			}
			if err := s.r.DrawCallIndirect(s.fluidSurfaceLitKey, mesh, airIndirect, airBindGroups); err != nil {
				return fmt.Errorf("fluid air draw call failed in scene %q: %w", s.name, err)
			}
		}
	}
	return nil
}

// debugBoxColor is the wireframe color used for resolved box bounding shapes.
var debugBoxColor = [4]float32{0.0, 1.0, 0.35, 1.0}

// debugSphereColor is the wireframe color used for resolved sphere bounding
// shapes.
var debugSphereColor = [4]float32{1.0, 0.65, 0.0, 1.0}

// drawDebugForward feeds the scene's debug drawer the collision handler's
// resolved bounding shapes and renders them as wireframes.
//
// The drawer must be enabled (see [debugdraw.DebugDraw.SetEnabled]); while
// disabled the method returns immediately without queuing or draw work. Box
// and sphere shapes from the collision handler's CollisionDebug capability
// are queued between BeginFrame and Render, which issues a single batched
// line-list draw call with the camera's current view-projection matrix.
//
// Returns:
//   - error: a wrapped error when the debug draw call fails
func (s *scene) drawDebugForward() error {
	if s.debugDraw == nil || !s.debugDraw.Enabled() {
		return nil
	}
	s.debugDraw.BeginFrame()
	if cd, ok := s.collisionHandler.(collision.CollisionDebug); ok {
		for _, shape := range cd.ResolvedBoundingShapes() {
			switch shape.Shape {
			case collision.ShapeTypeBox:
				s.debugDraw.DrawBox(shape.Center, shape.Basis, shape.Extents, debugBoxColor)
			case collision.ShapeTypeSphere:
				s.debugDraw.DrawSphere(shape.Center, shape.Radius, debugSphereColor)
			}
		}
	}
	if err := s.debugDraw.Render(s.cam.ViewProjectionMatrix()); err != nil {
		return fmt.Errorf("debug draw failed in scene %q: %w", s.name, err)
	}
	return nil
}

// drawFluidFieldForward issues the far-field fluid surface draw into the
// active forward lit pass, reusing the local fluid depth-prepass and lit
// pipelines. The far-field surface is excluded from SSR and contact shadows
// via its material params and keeps the local fluid's opaque depth snapshot.
//
// Parameters:
//   - cameraBGP: the camera bind group provider
//   - lightsBGP: the Forward+ light header/array bind group provider
//   - shadowBGP: the CSM shadow bind group provider
//   - tilesBGP: the Forward+ tile bind group provider
//   - ssaoBGP: the SSAO/refraction bind group provider
//
// Returns:
//   - error: a wrapped error when a far-field draw call fails
func (s *scene) drawFluidFieldForward(cameraBGP, lightsBGP, shadowBGP, tilesBGP, ssaoBGP bind_group_provider.BindGroupProvider) error {
	if s.fluidFieldHandler == nil || !s.fluidFieldInitialized || s.fluidFieldMaterial == nil || s.fluidFieldPrepassBGP == nil || s.fluidSurfaceInstanceBGP == nil || s.fluidSurfaceLitKey == "" || s.fluidSurfacePrepassKey == "" {
		return nil
	}
	ff := s.fluidFieldHandler
	mesh := ff.MeshProvider()
	if mesh == nil {
		return nil
	}

	if err := s.r.DrawCall(s.fluidSurfacePrepassKey, mesh, 1, []bind_group_provider.BindGroupProvider{cameraBGP, s.fluidSurfaceInstanceBGP, s.fluidFieldPrepassBGP}); err != nil {
		return fmt.Errorf("fluid field depth prepass failed in scene %q: %w", s.name, err)
	}
	if err := s.r.DrawCall(s.fluidSurfaceLitKey, mesh, 1, []bind_group_provider.BindGroupProvider{cameraBGP, s.fluidSurfaceInstanceBGP, s.fluidFieldMaterial.BindGroupProvider(), lightsBGP, shadowBGP, tilesBGP, ssaoBGP}); err != nil {
		return fmt.Errorf("fluid field draw call failed in scene %q: %w", s.name, err)
	}
	return nil
}

// drawFluidShadow issues the fluid surface mesh draw into the active shadow
// atlas pass for the given shadow target.
//
// Parameters:
//   - targetBGP: the shadow target bind group provider (cascade or atlas tile)
func (s *scene) drawFluidShadow(targetBGP bind_group_provider.BindGroupProvider) {
	if targetBGP == nil || s.fluidHandler == nil || !s.fluidInitialized || s.fluidSurfaceShadowBGP == nil {
		return
	}
	if toggle, ok := s.fluidHandler.(interface{ SurfaceDrawEnabled() bool }); ok && !toggle.SurfaceDrawEnabled() {
		return
	}
	if s.lightHandler == nil || !s.lightHandler.Enabled() {
		return
	}
	pipeKey := s.fluidSurfaceShadowKey
	if pipeKey == "" {
		return
	}
	mesh := s.fluidHandler.SurfaceMeshProvider()
	indirect := s.fluidHandler.Buffers().Buffer(fluid.BindingSurfaceIndirect)
	if mesh == nil || indirect == nil {
		return
	}
	bindGroups := []bind_group_provider.BindGroupProvider{
		targetBGP, s.fluidSurfaceShadowBGP,
	}
	_ = s.r.ShadowDrawCallIndirect(pipeKey, mesh, indirect, bindGroups)
	if s.fluidSurfaceAirMaterial != nil {
		airIndirect := s.fluidHandler.Buffers().Buffer(fluid.BindingSurfaceIndirectAir)
		if airIndirect != nil {
			_ = s.r.ShadowDrawCallIndirect(pipeKey, mesh, airIndirect, bindGroups)
		}
	}
}

// shadowAnimatorBindGroup returns the animator bind group provider expected by
// the shadow depth pipelines.
//
// Parameters:
//   - a: the animator issuing the shadow draw
//
// Returns:
//   - bind_group_provider.BindGroupProvider: the provider bound at shadow group 1
func (s *scene) shadowAnimatorBindGroup(a animator.Animator) bind_group_provider.BindGroupProvider {
	if a == nil {
		return nil
	}
	if a.BackendType() == animator.BackendTypeSimple {
		return s.shadowAnimationProviders[a]
	}
	return a.OutputBindGroupProvider()
}

// animLODLevel returns the LOD level for the given animator from the per-frame cache.
// Returns 0 (base mesh) when LOD is disabled or the animator has no cached level.
func (s *scene) animLODLevel(a animator.Animator) int {
	if !s.lodEnabled {
		return 0
	}
	if level, ok := s.lodLevelCache[a]; ok {
		return level
	}
	return 0
}

// animShadowLODLevel returns the LOD level for shadow rendering of the given
// animator. Adds lodShadowBias to the base LOD level, clamped to the model's
// maximum available LOD.
func (s *scene) animShadowLODLevel(a animator.Animator) int {
	base := s.animLODLevel(a)
	mdl := a.Model()
	if mdl == nil {
		return base
	}
	level := base + s.lodShadowBias
	maxLevel := mdl.LODCount() - 1
	if level > maxLevel {
		level = maxLevel
	}
	return level
}

// buildInjectionMap builds the injection map for WGSL shader pre-processing,
// including dynamic values from the light handler.
func (s *scene) buildInjectionMap() {
	m := map[string]string{
		"max_bones":                  fmt.Sprintf("%du", s.maxBonesGPU),
		"empty_sentinel":             fmt.Sprintf("0x%Xu", uint32(0xFFFFFFFF)),
		"flag_active":                fmt.Sprintf("%du", physics.PhysicsStateActive),
		"flag_static":                fmt.Sprintf("%du", physics.PhysicsStateStatic),
		"flag_kinematic":             fmt.Sprintf("%du", physics.PhysicsStateKinematic),
		"mesh_collider_desc_words":   fmt.Sprintf("%du", physics.MeshColliderDescWords),
		"bvh_node_words":             fmt.Sprintf("%du", physics.BVHNodeWords),
		"mesh_triangle_words":        fmt.Sprintf("%du", physics.MeshTriangleWords),
		"mesh_vertex_skin_words":     fmt.Sprintf("%du", physics.MeshVertexSkinWords),
		"flag_mesh_collider_static":  fmt.Sprintf("%du", physics.MeshColliderFlagStatic),
		"flag_mesh_collider_skinned": fmt.Sprintf("%du", physics.MeshColliderFlagSkinned),
		"mesh_collider_owner_shift":  fmt.Sprintf("%du", physics.MeshColliderOwnerShift),
		"light_type_directional":     fmt.Sprintf("%du", light.LightTypeDirectional),
		"light_type_point":           fmt.Sprintf("%du", light.LightTypePoint),
		"light_type_spot":            fmt.Sprintf("%du", light.LightTypeSpot),
	}
	if s.lightHandler != nil {
		ts := s.lightHandler.TileSize()
		m["tile_size"] = fmt.Sprintf("%du", ts)
		m["luminance_workgroup_size"] = fmt.Sprintf("%du", s.compositionHandler.LuminanceWorkgroupSize())
		m["max_lights_per_tile"] = fmt.Sprintf("%du", s.lightHandler.MaxLightsPerTile())
		m["num_threads"] = fmt.Sprintf("%du", ts*ts)
		m["max_ssao_samples"] = fmt.Sprintf("%du", s.ssaoHandler.MaxSamples())
		m["pcf_samples"] = fmt.Sprintf("%du", s.lightHandler.ShadowHandler().PCFSamples())
		m["pcf_samples_spot"] = fmt.Sprintf("%du", s.lightHandler.ShadowHandler().PCFSamplesSpot())
	}
	if s.physicsHandler != nil {
		m["slots_per_cell"] = fmt.Sprintf("%du", s.physicsHandler.SlotsPerCell())
		m["body_idx_mask"] = fmt.Sprintf("0x%Xu", s.physicsHandler.BodyIdxMask())
	}
	s.injections = m
}

// generateSSAOKernel generates a hemisphere sample kernel of the given size
// (clamped to [1, 32]) as a flat byte buffer of array<vec4<f32>, 32> (512 bytes).
// Samples are distributed in a unit hemisphere with an accelerating distribution
// that biases samples closer to the origin.
func (s *scene) generateSSAOKernel(sampleCount int) []byte {
	if sampleCount < 1 {
		sampleCount = 1
	}
	if sampleCount > s.ssaoHandler.MaxSamples() {
		sampleCount = s.ssaoHandler.MaxSamples()
	}

	buf := make([]byte, s.ssaoHandler.MaxSamples()*16) // MaxSamples × vec4<f32>
	off := 0
	for i := 0; i < s.ssaoHandler.MaxSamples(); i++ {
		var x, y, z float32
		if i < sampleCount {
			// Random point in a hemisphere (z >= 0).
			x = rand.Float32()*2.0 - 1.0
			y = rand.Float32()*2.0 - 1.0
			z = rand.Float32() // [0, 1] — hemisphere
			length := float32(math.Sqrt(float64(x*x + y*y + z*z)))
			if length > 0.0001 {
				x /= length
				y /= length
				z /= length
			}
			// Accelerating distribution: samples near the center of the hemisphere
			// are denser, tapering off toward the edges.
			scale := float32(i) / float32(sampleCount)
			scale = 0.1 + scale*scale*0.9
			x *= scale
			y *= scale
			z *= scale
		}
		binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(x))
		binary.LittleEndian.PutUint32(buf[off+4:off+8], math.Float32bits(y))
		binary.LittleEndian.PutUint32(buf[off+8:off+12], math.Float32bits(z))
		binary.LittleEndian.PutUint32(buf[off+12:off+16], 0) // w = 0
		off += 16
	}
	return buf
}

// initSSAO initializes the SSAO subsystem: creates screen-sized occlusion textures,
// registers the SSAO compute and bilateral blur pipelines, and pre-creates all bind
// group providers with correctly-sized GPU buffers. The G-Buffer must be initialized
// before calling this method.
func (s *scene) initSSAO() {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.ssaoHandler == nil || s.gBufferHandler == nil {
		return
	}
	if !s.gBufferHandler.Enabled() {
		return
	}

	w := s.screenWidth
	h := s.screenHeight
	if w <= 0 || h <= 0 {
		return
	}

	// When half-resolution is enabled, allocate SSAO textures at half the
	// screen dimensions in each axis (quarter pixel count).
	ssaoW := w
	ssaoHeight := h
	if s.ssaoHandler.HalfResolution() {
		ssaoW = max(w/2, 1)
		ssaoHeight = max(h/2, 1)
	}

	// 1. Create SSAO textures (raw, blurred, scratch at SSAO res).
	rawView, rawTex, blurView, blurTex, scratchView, scratchTex := s.r.CreateSSAOTextures(ssaoW, ssaoHeight)
	s.ssaoHandler.SetRawTexture(rawTex)
	s.ssaoHandler.SetRawTextureView(rawView)
	s.ssaoHandler.SetBlurredTexture(blurTex)
	s.ssaoHandler.SetBlurredTextureView(blurView)
	s.ssaoHandler.SetScratchTexture(scratchTex)
	s.ssaoHandler.SetScratchTextureView(scratchView)

	// 2. Create or reuse linear sampler for the blurred SSAO texture in the lit shader.
	linearSamp := s.r.CreateLinearSampler()
	s.ssaoHandler.SetLinearSampler(linearSamp)

	// 3. Register SSAO compute pipeline.
	ssaoCompShader := shader.NewShader("_ssao_compute", shader.ShaderTypeCompute, "engine/renderer/postprocessing/ssao/assets/ssao-compute.wgsl", shader.WithInjections(s.injections))
	ssaoCompKey := "ssao_compute"
	ssaoCompPipe := pipeline.NewPipeline(ssaoCompKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(ssaoCompShader),
	)
	if err := s.r.RegisterPipelines(ssaoCompPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register SSAO compute pipeline: %v", err))
	}
	s.ssaoHandler.SetPipelineKey("ssao_compute", ssaoCompKey)

	// 4. Register bilateral blur compute pipeline.
	blurCompShader := shader.NewShader("_ssao_blur_compute", shader.ShaderTypeCompute, "engine/renderer/postprocessing/ssao/assets/ssao-blur-compute.wgsl", shader.WithInjections(s.injections))
	blurCompKey := "ssao_blur_compute"
	blurCompPipe := pipeline.NewPipeline(blurCompKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(blurCompShader),
	)
	if err := s.r.RegisterPipelines(blurCompPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register SSAO blur compute pipeline: %v", err))
	}
	s.ssaoHandler.SetPipelineKey("ssao_blur", blurCompKey)

	// 5. Create SSAO compute bind group provider.
	ssaoDesc := ssaoCompShader.BindGroupLayoutDescriptor(0)
	ssaoSizeOverrides := map[int]uint64{
		4: uint64((&ssao.GPUSSAOParams{}).Size()), // ssao_params uniform
		5: 32 * 16,                                // ssao_kernel: array<vec4<f32>, 32> = 512 bytes
	}
	ssaoBGP := s.ssaoHandler.Bgp("ssao_compute")
	ssaoBGP.SetTextureView(0, s.gBufferHandler.DepthTextureView())
	ssaoBGP.SetTextureView(1, s.gBufferHandler.NormalTextureView())
	ssaoBGP.SetTextureView(3, rawView)
	if err := s.r.InitBindGroup(ssaoBGP, ssaoDesc, nil, ssaoSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init SSAO compute bind group: %v", err))
	}

	// 6. Create blur bind group providers (bilateral blur, depth-aware).
	blurDesc := blurCompShader.BindGroupLayoutDescriptor(0)
	blurSizeOverrides := map[int]uint64{
		2: uint64((&ssao.GPUBlurParams{}).Size()),
	}

	// Horizontal: raw → scratch, depth from G-Buffer hardware depth texture.
	blurHBGP := s.ssaoHandler.Bgp("ssao_blur_h")
	blurHBGP.SetTextureView(0, rawView)
	blurHBGP.SetTextureView(1, scratchView)
	blurHBGP.SetTextureView(3, s.gBufferHandler.DepthTextureView())
	if err := s.r.InitBindGroup(blurHBGP, blurDesc, nil, blurSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init SSAO blur horizontal bind group: %v", err))
	}

	// Vertical: scratch → blurred, depth from G-Buffer hardware depth texture.
	blurVBGP := s.ssaoHandler.Bgp("ssao_blur_v")
	blurVBGP.SetTextureView(0, scratchView)
	blurVBGP.SetTextureView(1, blurView)
	blurVBGP.SetTextureView(3, s.gBufferHandler.DepthTextureView())
	if err := s.r.InitBindGroup(blurVBGP, blurDesc, nil, blurSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init SSAO blur vertical bind group: %v", err))
	}

	// 7. Generate hemisphere sample kernel and write to the SSAO compute BGP buffer.
	kernelData := s.generateSSAOKernel(s.ssaoHandler.SampleCount())
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: ssaoBGP, Binding: 5, Offset: 0, Data: kernelData},
	})

	s.ssaoHandler.Resize(w, h)
	s.ssaoHandler.SetEnabled(true)

	// Initialize slot 1 SSAO textures
	ssaoH := s.ssaoHandler
	ssaoH.SetSlot(1)
	rawView1, rawTex1, blurView1, blurTex1, scratchView1, scratchTex1 := s.r.CreateSSAOTextures(ssaoW, ssaoHeight)
	ssaoH.SetRawTexture(rawTex1)
	ssaoH.SetRawTextureView(rawView1)
	ssaoH.SetBlurredTexture(blurTex1)
	ssaoH.SetBlurredTextureView(blurView1)
	ssaoH.SetScratchTexture(scratchTex1)
	ssaoH.SetScratchTextureView(scratchView1)
	ssaoH.SetSlot(0)
}

// initSSAOLitBindGroup creates the SSAO bind group provider used by the lit
// fragment shader at @group(6). When the SSAO subsystem is enabled, the real
// blurred occlusion texture and linear sampler are bound. When SSAO is disabled
// or absent, a 1×1 white fallback texture is created so the shader reads ao=1.0
// (no darkening), keeping the bind group layout valid without any conditional
// branching in the shader.
func (s *scene) initSSAOLitBindGroup(litFragmentShader shader.Shader) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if litFragmentShader == nil {
		return
	}

	// Resolve the SSAO bind group index from the lit fragment shader's annotations.
	ssaoGroup := -1
	for _, decl := range litFragmentShader.Declarations() {
		if decl.Type == shader.AnnotationTypeProvider && decl.Group != nil && decl.Args[0] == shader.AnnotationArgSSAO {
			ssaoGroup = *decl.Group
			break
		}
	}
	if ssaoGroup < 0 {
		return
	}

	bgp := s.lightHandler.Bgp("ssao_lit")
	if bgp == nil {
		return
	}

	desc := litFragmentShader.BindGroupLayoutDescriptor(ssaoGroup)

	// Test whether a binding exists in the bind group layout descriptor.
	hasBinding := func(binding uint32) bool {
		for _, e := range desc.Entries {
			if e.Binding == binding {
				return true
			}
		}
		return false
	}

	// Determine whether SSAO is enabled and the blurred texture is available.
	ssaoReady := s.ssaoHandler.Enabled() &&
		s.ssaoHandler.BlurredTextureView() != nil && s.ssaoHandler.LinearSampler() != nil

	if ssaoReady {
		// Bind the real blurred SSAO texture and linear sampler. Fluid refraction
		// bindings 4 and 5 are handled after the loop.
		for _, entry := range desc.Entries {
			binding := int(entry.Binding)
			if entry.Texture.SampleType != wgpu.TextureSampleTypeBindingNotUsed {
				if binding != 4 && binding != 5 {
					bgp.SetTextureView(binding, s.ssaoHandler.BlurredTextureView())
				}
			}
			if entry.Sampler.Type != wgpu.SamplerBindingTypeBindingNotUsed {
				bgp.SetSampler(binding, s.ssaoHandler.LinearSampler())
			}
		}

	} else {
		// Create a 1×1 white fallback texture (ao=1.0, no darkening). Fluid
		// refraction bindings 4 and 5 are handled after the loop so the
		// disabled-SSAO path keeps a single InitTextureView call.
		for _, entry := range desc.Entries {
			binding := int(entry.Binding)
			if entry.Texture.SampleType != wgpu.TextureSampleTypeBindingNotUsed {
				if binding != 4 && binding != 5 {
					if err := s.r.InitTextureView(bgp, binding, common.TextureStagingData{
						Pixels: []byte{255, 255, 255, 255},
						Width:  1,
						Height: 1,
						Linear: true,
					}); err != nil {
						panic(fmt.Sprintf("scene: failed to init SSAO fallback texture: %v", err))
					}
				}
			}
			if entry.Sampler.Type != wgpu.SamplerBindingTypeBindingNotUsed {
				fallbackSampler := common.SamplerStagingData{
					AddressModeU:  wgpu.AddressModeClampToEdge,
					AddressModeV:  wgpu.AddressModeClampToEdge,
					AddressModeW:  wgpu.AddressModeClampToEdge,
					MagFilter:     wgpu.FilterModeLinear,
					MinFilter:     wgpu.FilterModeLinear,
					MipmapFilter:  wgpu.MipmapFilterModeLinear,
					LodMinClamp:   0,
					LodMaxClamp:   1,
					MaxAnisotropy: 1,
				}
				if err := s.r.InitSampler(bgp, binding, fallbackSampler); err != nil {
					panic(fmt.Sprintf("scene: failed to init SSAO fallback sampler: %v", err))
				}
			}
		}

	}

	// Bind fluid refraction snapshots or fallbacks (bindings 4 and 5) only when
	// the concrete renderer provides the optional 1×1 fallback views. Mock
	// renderers do not implement these methods, so they skip these bindings.
	if hasBinding(4) || hasBinding(5) {
		fb, ok := s.r.(interface {
			FluidFallbackColorView() *wgpu.TextureView
			FluidFallbackDepthView() *wgpu.TextureView
		})
		if ok {
			if hasBinding(4) {
				if s.fluidRefractionColorView != nil {
					bgp.SetTextureView(4, s.fluidRefractionColorView)
				} else if v := fb.FluidFallbackColorView(); v != nil {
					bgp.SetTextureView(4, v)
				}
			}
			if hasBinding(5) {
				if s.fluidRefractionDepthView != nil {
					bgp.SetTextureView(5, s.fluidRefractionDepthView)
				} else if sh := s.lightHandler.ShadowHandler(); sh != nil && sh.CSMAtlasTextureView() != nil {
					bgp.SetTextureView(5, sh.CSMAtlasTextureView())
				} else if v := fb.FluidFallbackDepthView(); v != nil {
					bgp.SetTextureView(5, v)
				}
			}
		}
	}

	// Group 6 bindings 2 and 3 are fluid-only (surface gradient storage and
	// surface grid params). Before fluid initialization they need correctly
	// sized fallback buffers so the shared lit pipeline validates; initFluid
	// swaps in the real fluid buffers once the fluid handler is initialized.
	sizeOverrides := map[int]uint64{
		2: 16,
		3: uint64((&fluid.GPUFluidSurfaceParams{}).Size()),
		6: uint64((&fluid.GPUFluidRefractionParams{}).Size()),
	}
	if err := s.r.InitBindGroup(bgp, desc, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init SSAO lit bind group: %v", err))
	}
}

// initFluidRefractionTextures creates the resolution-sized snapshot textures
// used by the fluid refraction composite (HDR color + Depth32Float copy).
func (s *scene) initFluidRefractionTextures() {
	w, h := s.screenWidth, s.screenHeight
	if w <= 0 || h <= 0 || s.r == nil {
		return
	}
	colorView, colorTex, _, _, depthView, depthTex := s.r.CreateCompositionTextures(w, h, 1)
	s.fluidRefractionColorView = colorView
	s.fluidRefractionColorTex = colorTex
	s.fluidRefractionDepthView = depthView
	s.fluidRefractionDepthTex = depthTex
}

// updateFluidRefractionParams uploads the per-frame fluid refraction uniform
// (inverse view-projection, screen size, and tuning) to the lit SSAO bind group.
func (s *scene) updateFluidRefractionParams(vp [16]float32) {
	if s.lightHandler == nil || s.compositionHandler == nil || !s.compositionHandler.Enabled() || s.fluidRefractionColorTex == nil || s.fluidRefractionDepthTex == nil {
		return
	}
	ssaoBGP := s.lightHandler.Bgp("ssao_lit")
	if ssaoBGP == nil {
		return
	}
	paramBuf := ssaoBGP.Buffer(6)
	if paramBuf == nil {
		return
	}
	var invVP [16]float32
	common.Invert4(invVP[:], vp[:])
	params := fluid.GPUFluidRefractionParams{
		InvViewProj:        invVP,
		ScreenSize:         [2]float32{float32(s.screenWidth), float32(s.screenHeight)},
		RefractionStrength: 0.8,
		AbsorptionStrength: 1.0,
		SoftDistance:       0.05,
		MaxThickness:       4.0,
		MinThickness:       3.75,
		Enabled:            1.0,
	}
	s.r.WriteRawBuffer(paramBuf, 0, params.Marshal())
}

// rebindFluidSSAOLit rebinds the shared lit SSAO group 6 with the current fluid
// refraction snapshot textures while preserving the existing buffers/bindings.
func (s *scene) rebindFluidSSAOLit(litFrag shader.Shader) {
	if s.lightHandler == nil || litFrag == nil || s.fluidRefractionColorView == nil || s.fluidRefractionDepthView == nil {
		return
	}
	ssaoLitBGP := s.lightHandler.Bgp("ssao_lit")
	if ssaoLitBGP == nil {
		return
	}
	ssaoLitBGP.SetTextureView(4, s.fluidRefractionColorView)
	ssaoLitBGP.SetTextureView(5, s.fluidRefractionDepthView)
	if err := s.r.InitBindGroup(ssaoLitBGP, litFrag.BindGroupLayoutDescriptor(6), nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to rebind fluid SSAO lit bind group: %v", err))
	}
}

// initGBuffer initializes the G-Buffer MRT textures and registers the static
// and skinned G-Buffer render pipelines. The G-Buffer pre-pass writes per-pixel
// position, normal, and albedo data into screen-sized textures consumed by
// downstream screen-space effects (SSAO, SSR).
func (s *scene) initGBuffer() {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.gBufferHandler == nil {
		return
	}

	w := s.screenWidth
	h := s.screenHeight
	if w <= 0 || h <= 0 {
		return
	}

	// Create G-Buffer MRT textures (normal + albedo + depth; position is
	// reconstructed from depth at read time by compute shaders).
	normView, normTex, albView, albTex, depthView, depthTex := s.r.CreateGBufferTextures(w, h)
	s.gBufferHandler.SetNormalTexture(normTex)
	s.gBufferHandler.SetNormalTextureView(normView)
	s.gBufferHandler.SetAlbedoTexture(albTex)
	s.gBufferHandler.SetAlbedoTextureView(albView)
	s.gBufferHandler.SetDepthTexture(depthTex)
	s.gBufferHandler.SetDepthTextureView(depthView)

	// Initialize slot 1
	gbh := s.gBufferHandler
	gbh.SetSlot(1)
	normView1, normTex1, albView1, albTex1, depthView1, depthTex1 := s.r.CreateGBufferTextures(w, h)
	gbh.SetNormalTexture(normTex1)
	gbh.SetNormalTextureView(normView1)
	gbh.SetAlbedoTexture(albTex1)
	gbh.SetAlbedoTextureView(albView1)
	gbh.SetDepthTexture(depthTex1)
	gbh.SetDepthTextureView(depthView1)
	gbh.SetSlot(0)

	// Load shaders for the G-Buffer pass.
	gbufferFrag := shader.NewShader("_gbuffer_frag", shader.ShaderTypeFragment, "engine/renderer/gbuffer/assets/gbuffer-frag.wgsl", shader.WithInjections(s.injections))
	staticVert := shader.NewShader("_gbuffer_static_vert", shader.ShaderTypeVertex, "engine/light/assets/lit-vert.wgsl", shader.WithInjections(s.injections))
	skinnedVert := shader.NewShader("_gbuffer_skinned_vert", shader.ShaderTypeVertex, "engine/light/assets/lit-skinned-vert.wgsl", shader.WithInjections(s.injections))

	// Register static G-Buffer pipeline.
	staticKey := "gbuffer_static"
	staticPipe := pipeline.NewPipeline(staticKey, pipeline.PipelineTypeRender,
		pipeline.WithVertexShader(staticVert),
		pipeline.WithFragmentShader(gbufferFrag),
	)
	if err := s.r.RegisterGBufferPipeline(staticPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register static G-Buffer pipeline: %v", err))
	}
	s.gBufferHandler.SetPipelineKey("static", staticKey)

	// Register skinned G-Buffer pipeline.
	skinnedKey := "gbuffer_skinned"
	skinnedPipe := pipeline.NewPipeline(skinnedKey, pipeline.PipelineTypeRender,
		pipeline.WithVertexShader(skinnedVert),
		pipeline.WithFragmentShader(gbufferFrag),
	)
	if err := s.r.RegisterGBufferPipeline(skinnedPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register skinned G-Buffer pipeline: %v", err))
	}
	s.gBufferHandler.SetPipelineKey("skinned", skinnedKey)

	s.gBufferHandler.Resize(w, h)
	s.gBufferHandler.SetEnabled(true)
}

// initContactShadows initializes the contact shadow subsystem: creates a
// screen-sized R32Float output texture, registers the contact shadow compute
// pipeline, and pre-creates the bind group provider with correctly-sized GPU
// buffers. The G-Buffer must be initialized before calling this method.
func (s *scene) initContactShadows() {
	s.mu.Lock()
	defer s.mu.Unlock()

	csHandler := s.lightHandler.ContactShadowHandler()
	gbh := s.gBufferHandler
	if csHandler == nil || gbh == nil {
		return
	}
	if !gbh.Enabled() {
		return
	}

	w := s.screenWidth
	h := s.screenHeight
	if w <= 0 || h <= 0 {
		return
	}

	// 1. Create contact shadow output texture (full screen resolution).
	csView, csTex := s.r.CreateContactShadowTextures(w, h)
	csHandler.SetTexture(csTex)
	csHandler.SetTextureView(csView)

	// Initialize slot 1
	csHandler.SetSlot(1)
	csView1, csTex1 := s.r.CreateContactShadowTextures(w, h)
	csHandler.SetTexture(csTex1)
	csHandler.SetTextureView(csView1)
	csHandler.SetSlot(0)

	// 2. Create linear sampler for the lit shader to sample the contact shadow texture.
	csLinearSamp := s.r.CreateLinearSampler()
	csHandler.SetLinearSampler(csLinearSamp)

	// 3. Register contact shadow compute pipeline.
	csCompShader := shader.NewShader("_contact_shadow_compute", shader.ShaderTypeCompute, "engine/light/assets/contact-shadow-compute.wgsl", shader.WithInjections(s.injections))
	csCompKey := "contact_shadow_compute"
	csCompPipe := pipeline.NewPipeline(csCompKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(csCompShader),
	)
	if err := s.r.RegisterPipelines(csCompPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register contact shadow compute pipeline: %v", err))
	}
	csHandler.SetPipelineKey("contact_shadow_compute", csCompKey)

	// 4. Create contact shadow compute bind group provider.
	csDesc := csCompShader.BindGroupLayoutDescriptor(0)
	csSizeOverrides := map[int]uint64{
		4: uint64((&light.GPUContactShadowParams{}).Size()),
	}
	csBGP := csHandler.Bgp("contact_shadow_compute")

	// Slot 0 bind group — output texture is csView (slot 0).
	gbh.SetSlot(0)
	csBGP.SetSlot(0)
	csBGP.SetTextureView(0, gbh.DepthTextureView())
	csBGP.SetTextureView(1, gbh.NormalTextureView())
	csBGP.SetTextureView(2, gbh.AlbedoTextureView())
	csBGP.SetTextureView(3, csView)
	if err := s.r.InitBindGroup(csBGP, csDesc, nil, csSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init contact shadow compute bind group slot 0: %v", err))
	}

	// Slot 1 bind group — output texture is csView1 (slot 1).
	gbh.SetSlot(1)
	csBGP.SetSlot(1)
	csBGP.SetTextureView(0, gbh.DepthTextureView())
	csBGP.SetTextureView(1, gbh.NormalTextureView())
	csBGP.SetTextureView(2, gbh.AlbedoTextureView())
	csBGP.SetTextureView(3, csView1)
	if err := s.r.InitBindGroup(csBGP, csDesc, nil, csSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init contact shadow compute bind group slot 1: %v", err))
	}

	// Reset to slot 0.
	gbh.SetSlot(0)
	csBGP.SetSlot(0)

	csHandler.SetEnabled(true)
}

// initLightBindGroup initializes the GPU resources for the light storage buffer
// using the layout descriptor from the given fragment shader's light group.
func (s *scene) initLightBindGroup(fragmentShader shader.Shader) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if fragmentShader == nil {
		return
	}

	// Resolve the lights bind group index from the shader's pre-processor
	// declarations by matching the LightHeader struct type annotation.
	lightGroup := -1
	for _, decl := range fragmentShader.Declarations() {
		if decl.Type == shader.AnnotationTypeBindingGroup && decl.Group != nil && decl.Args[2] == shader.AnnotationArgLightHeader {
			lightGroup = *decl.Group
			break
		}
	}
	if lightGroup < 0 {
		return
	}

	bgp := s.lightHandler.Bgp("lights")

	// Build buffer size overrides: the light storage buffer (binding 1) must hold
	// MaxGPULights entries so it can accommodate dynamic light counts each frame.
	descriptor := fragmentShader.BindGroupLayoutDescriptor(lightGroup)
	sizeOverrides := make(map[int]uint64)
	for _, entry := range descriptor.Entries {
		binding := int(entry.Binding)
		if entry.Buffer.Type == wgpu.BufferBindingTypeReadOnlyStorage || entry.Buffer.Type == wgpu.BufferBindingTypeStorage {
			// Storage buffer: size it for max lights (header is in a separate uniform binding).
			sizeOverrides[binding] = uint64(s.lightHandler.MaxGPULights()) * uint64((&light.GPULight{}).Size())
		}
	}

	if err := s.r.InitBindGroup(bgp, descriptor, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init light bind group: %v", err))
	}
	bgp.SetSlot(1)
	if err := s.r.InitBindGroup(bgp, descriptor, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init light bind group slot 1: %v", err))
	}
	bgp.SetSlot(0)
}

// initShadowMap initializes the CSM atlas depth texture, per-cascade bind group
// providers, and shadow depth render pipelines for PCF shadow mapping.
func (s *scene) initShadowMap(shadowVertShader, shadowSkinnedVertShader shader.Shader) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if shadowVertShader == nil {
		return
	}

	sh := s.lightHandler.ShadowHandler()
	res := sh.ShadowMapResolution()
	cascadeCount := sh.CascadeCount()
	atlasW := cascadeCount * res

	maxDim := int(s.r.MaxTextureDimension2D())
	if maxDim > 0 && atlasW > maxDim {
		panic(fmt.Sprintf(
			"scene: CSM atlas width %d (%d cascades × %d resolution) exceeds device MaxTextureDimension2D (%d). "+
				"Reduce WithShadowMapResolution.",
			atlasW, cascadeCount, res, maxDim,
		))
	}

	// Create CSM atlas depth texture: (atlasW × res).
	depthView, depthTex := s.r.CreateShadowDepthTexture(atlasW, res)
	sh.SetCSMAtlasTexture(depthTex)
	sh.SetCSMAtlasTextureView(depthView)

	// Create comparison sampler for PCF shadow sampling in the lit fragment shader.
	compSampler := s.r.CreateComparisonSampler()
	sh.SetComparisonSampler(compSampler)

	// Create one "csm_data_N" BGP per cascade — each holds a GPUShadowUniform buffer
	// for the per-cascade shadow depth pass vertex shader (group 0, binding 0).
	shadowGroup := 0
	for _, decl := range shadowVertShader.Declarations() {
		if decl.Type == shader.AnnotationTypeBindingGroup && decl.Group != nil && decl.Args[2] == shader.AnnotationArgShadowUniform {
			shadowGroup = *decl.Group
			break
		}
	}
	desc := shadowVertShader.BindGroupLayoutDescriptor(shadowGroup)
	sizeOverrides := make(map[int]uint64)
	for _, entry := range desc.Entries {
		if entry.Buffer.Type == wgpu.BufferBindingTypeUniform {
			sizeOverrides[int(entry.Binding)] = uint64((&light.GPUShadowUniform{}).Size())
		}
	}
	for i := 0; i < cascadeCount; i++ {
		bgpKey := fmt.Sprintf("csm_data_%d", i)
		sh.SetBgp(bgpKey, bind_group_provider.NewBindGroupProvider(bgpKey))
		bgp := sh.Bgp(bgpKey)
		if err := s.r.InitBindGroup(bgp, desc, nil, sizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init CSM data bind group %d: %v", i, err))
		}
		bgp.SetSlot(1)
		if err := s.r.InitBindGroup(bgp, desc, nil, sizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init CSM data bind group %d slot 1: %v", i, err))
		}
		bgp.SetSlot(0)
	}

	// Compute 2D grid atlas dimensions.
	// Worst case: every GPU light is a point light needing 6 atlas slots.
	totalSlots := s.lightHandler.MaxGPULights() * 6
	tileSize := sh.LightShadowTileSize()

	// Cap grid dimensions at GPU texture limits.
	// The WebGPU spec guarantees at least 8192 for maxTextureDimension2D.
	// Some wgpu backends report uint32-max instead of the real limit,
	// so we clamp to the spec-guaranteed minimum as a safe upper bound.
	const safeMaxTextureDim = 8192
	effectiveMaxDim := maxDim
	if effectiveMaxDim <= 0 || effectiveMaxDim > safeMaxTextureDim {
		effectiveMaxDim = safeMaxTextureDim
	}
	maxTilesPerAxis := effectiveMaxDim / tileSize
	if maxTilesPerAxis < 1 {
		maxTilesPerAxis = 1
	}

	cols := min(int(math.Ceil(math.Sqrt(float64(totalSlots)))), maxTilesPerAxis)
	rows := int(math.Ceil(float64(totalSlots) / float64(cols)))
	if rows > maxTilesPerAxis {
		rows = maxTilesPerAxis
	}
	// Physical atlas capacity.
	atlasCapacity := cols * rows
	sh.SetLightShadowAtlasSlots(atlasCapacity)
	sh.SetLightShadowAtlasCols(cols)

	spotAtlasW := cols * tileSize
	spotAtlasH := rows * tileSize
	spotView, spotTex := s.r.CreateShadowDepthTexture(spotAtlasW, spotAtlasH)
	sh.SetLightShadowAtlas(spotTex)
	sh.SetLightShadowAtlasView(spotView)

	// Create per-slot BGPs for spot/point shadow depth passes.
	for i := range atlasCapacity {
		bgpKey := fmt.Sprintf("spot_shadow_%d", i)
		sh.SetBgp(bgpKey, bind_group_provider.NewBindGroupProvider(bgpKey))
		bgp := sh.Bgp(bgpKey)
		if err := s.r.InitBindGroup(bgp, desc, nil, sizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init spot shadow bind group %d: %v", i, err))
		}
		bgp.SetSlot(1)
		if err := s.r.InitBindGroup(bgp, desc, nil, sizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init spot shadow bind group %d slot 1: %v", i, err))
		}
		bgp.SetSlot(0)
	}

	// Register shadow depth render pipelines for each ShadowCullMode variant.
	cullModes := []struct {
		mode model.ShadowCullMode
		wgpu wgpu.CullMode
		tag  string
	}{
		{model.ShadowCullModeBack, wgpu.CullModeBack, "back"},
		{model.ShadowCullModeFront, wgpu.CullModeFront, "front"},
		{model.ShadowCullModeNone, wgpu.CullModeNone, "none"},
	}

	for _, cm := range cullModes {
		key := "shadow_depth_static_" + cm.tag
		sp := pipeline.NewPipeline(key, pipeline.PipelineTypeRender,
			pipeline.WithVertexShader(shadowVertShader),
			pipeline.WithCullMode(cm.wgpu),
		)
		if err := s.r.RegisterShadowDepthPipeline(sp); err != nil {
			panic(fmt.Sprintf("scene: failed to register shadow depth static pipeline (%s): %v", cm.tag, err))
		}
		sh.SetPipelineKey("shadow_static_"+cm.tag, key)
	}

	if shadowSkinnedVertShader != nil {
		for _, cm := range cullModes {
			key := "shadow_depth_skinned_" + cm.tag
			ssp := pipeline.NewPipeline(key, pipeline.PipelineTypeRender,
				pipeline.WithVertexShader(shadowSkinnedVertShader),
				pipeline.WithCullMode(cm.wgpu),
			)
			if err := s.r.RegisterShadowDepthPipeline(ssp); err != nil {
				panic(fmt.Sprintf("scene: failed to register shadow depth skinned pipeline (%s): %v", cm.tag, err))
			}
			sh.SetPipelineKey("shadow_skinned_"+cm.tag, key)
		}
	}
}

// initCSMShadowLitBindGroup initializes the "csm_shadow_lit" bind group provider
// that lit fragment shaders use to sample the CSM atlas texture. Binds:
//   - @binding(0): CSM atlas texture view (Depth32Float shadow depth atlas)
//   - @binding(1): comparison sampler
//   - @binding(2): GPUCSMData uniform buffer (192 bytes: 32 + 2*80)
func (s *scene) initCSMShadowLitBindGroup(litFragmentShader shader.Shader) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if litFragmentShader == nil {
		return
	}

	sh := s.lightHandler.ShadowHandler()
	if sh.CSMAtlasTextureView() == nil || sh.ComparisonSampler() == nil {
		return // initShadowMap must be called first
	}

	// Resolve the shadow bind group index from the lit fragment shader's
	// provider annotation matching AnnotationArgShadow.
	shadowGroup := -1
	for _, decl := range litFragmentShader.Declarations() {
		if decl.Type == shader.AnnotationTypeProvider && decl.Group != nil && decl.Args[0] == shader.AnnotationArgShadow {
			shadowGroup = *decl.Group
			break
		}
	}
	if shadowGroup < 0 {
		return
	}

	sh.SetBgp("csm_shadow_lit", bind_group_provider.NewBindGroupProvider("csm_shadow_lit"))
	bgp := sh.Bgp("csm_shadow_lit")
	desc := litFragmentShader.BindGroupLayoutDescriptor(shadowGroup)

	// Pre-set texture views and samplers for explicit bindings.
	bgp.SetTextureView(0, sh.CSMAtlasTextureView())
	bgp.SetSampler(1, sh.ComparisonSampler())
	if sh.LightShadowAtlasView() != nil {
		bgp.SetTextureView(3, sh.LightShadowAtlasView())
	}

	sizeOverrides := make(map[int]uint64)
	for _, decl := range litFragmentShader.Declarations() {
		if decl.Type != shader.AnnotationTypeBindingGroup || decl.Group == nil || *decl.Group != shadowGroup || decl.Binding == nil {
			continue
		}
		typeArg := string(decl.Args[2])
		if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
			typeArg = strings.TrimSuffix(stripped, ">")
		}
		switch shader.AnnotationArg(typeArg) {
		case shader.AnnotationArgCSMData:
			sizeOverrides[*decl.Binding] = uint64((&light.GPUCSMData{}).Size())
		case shader.AnnotationArgLightShadowEntry:
			sizeOverrides[*decl.Binding] = uint64(sh.LightShadowAtlasSlots()) * uint64((&light.GPULightShadowEntry{}).Size())
		}
	}

	csHandler := s.lightHandler.ContactShadowHandler()
	fallbackInitialized := false
	initFallback := func() {
		if fallbackInitialized {
			return
		}
		fallback := common.TextureStagingData{
			Pixels: []byte{255, 255, 255, 255},
			Width:  1,
			Height: 1,
			Linear: true,
		}
		if err := s.r.InitTextureView(bgp, 5, fallback); err != nil {
			panic(fmt.Sprintf("scene: failed to init contact shadow fallback texture: %v", err))
		}
		fallbackSampler := common.SamplerStagingData{
			AddressModeU:  wgpu.AddressModeClampToEdge,
			AddressModeV:  wgpu.AddressModeClampToEdge,
			AddressModeW:  wgpu.AddressModeClampToEdge,
			MagFilter:     wgpu.FilterModeLinear,
			MinFilter:     wgpu.FilterModeLinear,
			MipmapFilter:  wgpu.MipmapFilterModeLinear,
			LodMinClamp:   0,
			LodMaxClamp:   1,
			MaxAnisotropy: 1,
		}
		if err := s.r.InitSampler(bgp, 6, fallbackSampler); err != nil {
			panic(fmt.Sprintf("scene: failed to init contact shadow fallback sampler: %v", err))
		}
		fallbackInitialized = true
	}

	for slot := 0; slot < 2; slot++ {
		bgp.SetSlot(slot)
		useContactShadow := false
		if csHandler != nil && csHandler.Enabled() && csHandler.LinearSampler() != nil {
			csHandler.SetSlot(slot)
			if csHandler.TextureView() != nil {
				bgp.SetTextureView(5, csHandler.TextureView())
				bgp.SetSampler(6, csHandler.LinearSampler())
				useContactShadow = true
			}
		}
		if !useContactShadow {
			initFallback()
		}
		if err := s.r.InitBindGroup(bgp, desc, nil, sizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init CSM shadow lit bind group slot %d: %v", slot, err))
		}
	}

	if csHandler != nil {
		csHandler.SetSlot(0)
	}
	bgp.SetSlot(0)
}

// initLightCullResources initializes the Forward+ light culling pipeline and buffer resources.
func (s *scene) initLightCullResources(cullComputeShader, litFragmentShader shader.Shader, screenWidth, screenHeight int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.initLightCullResourcesLocked(cullComputeShader, litFragmentShader, screenWidth, screenHeight)
}

// initLightCullResourcesLocked is the lock-free inner body of initLightCullResources.
// Caller must hold s.mu.
func (s *scene) initLightCullResourcesLocked(cullComputeShader, litFragmentShader shader.Shader, screenWidth, screenHeight int) {
	if cullComputeShader == nil || litFragmentShader == nil {
		return
	}
	lightsBGP := s.lightHandler.Bgp("lights")
	if lightsBGP.Buffer(1) == nil {
		return // initLightBindGroup must be called first
	}

	s.lightHandler.Resize(screenWidth, screenHeight)
	tileCountX := s.lightHandler.TileCountX()
	tileCountY := s.lightHandler.TileCountY()

	numTiles := uint64(tileCountX) * uint64(tileCountY)

	// ── 1. Create compute BGP (cull shader's @group(0)) ────────────────
	// binding 0: cull_uniforms (uniform, 160 bytes)
	// binding 1: cull_lights (storage, read) — shared from lightsBGP binding 1
	// binding 2: tile_light_counts (storage, rw) — new buffer
	// binding 3: tile_light_indices (storage, rw) — new buffer
	cullBGP := s.lightHandler.Bgp("light_cull")

	// Nil out the tile storage buffer slots so InitBindGroup always recreates
	// them at the current capacity. The old GPU buffer objects are still referenced
	// by tileBGP bindings 1 and 2 and must not be released here; they will be
	// released implicitly when tileBGP is rebuilt below and the wgpu device drops
	// the last reference.
	for _, slot := range []int{0, 1} {
		cullBGP.SetSlot(slot)
		cullBGP.SetBuffer(2, nil)
		cullBGP.SetBuffer(3, nil)
	}
	cullBGP.SetSlot(0)

	// Pre-set the lights buffer from lightsBGP so InitBindGroup reuses it.
	if lightsBuffer := lightsBGP.Buffer(1); lightsBuffer != nil {
		cullBGP.SetBuffer(1, lightsBuffer)
	}

	cullDesc := cullComputeShader.BindGroupLayoutDescriptor(0)
	sizeOverrides := map[int]uint64{
		0: uint64((&light.GPULightCullUniforms{}).Size()),           // LightCullUniforms
		2: numTiles * 4,                                             // tile_light_counts: one u32 per tile
		3: numTiles * uint64(s.lightHandler.MaxLightsPerTile()) * 4, // tile_light_indices
	}

	if err := s.r.InitBindGroup(cullBGP, cullDesc, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init light cull bind group: %v", err))
	}

	// Init cull BGP for slot 1: share lights storage buffer from slot 1, create fresh cull uniforms and tile buffers.
	lightsBGP.SetSlot(1)
	slot1LightsBuffer := lightsBGP.Buffer(1)
	lightsBGP.SetSlot(0)
	cullBGP.SetSlot(1)
	if slot1LightsBuffer != nil {
		cullBGP.SetBuffer(1, slot1LightsBuffer)
	}
	if err := s.r.InitBindGroup(cullBGP, cullDesc, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init cull bind group slot 1: %v", err))
	}
	slot1CountsBuf := cullBGP.Buffer(2)
	slot1IndicesBuf := cullBGP.Buffer(3)
	cullBGP.SetSlot(0)

	// ── 2. Register the cull compute pipeline ──────────────────────────
	pipeKey := "light_cull_compute"
	cp := pipeline.NewPipeline(pipeKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(cullComputeShader),
	)
	if err := s.r.RegisterPipelines(cp); err != nil {
		panic(fmt.Sprintf("scene: failed to register light cull compute pipeline: %v", err))
	}
	s.lightHandler.SetPipelineKey("light_cull", pipeKey)

	// ── 3. Create fragment tile BGP (lit frag shader's @group(5)) ──────
	// binding 0: tile_uniforms (uniform, 8 bytes)
	// binding 1: tile_light_counts (storage, read) — shared from cullBGP binding 2
	// binding 2: tile_light_indices (storage, read) — shared from cullBGP binding 3
	tileBGP := s.lightHandler.Bgp("tile_lit")

	if countsBuf := cullBGP.Buffer(2); countsBuf != nil {
		tileBGP.SetBuffer(1, countsBuf)
	}
	if indicesBuf := cullBGP.Buffer(3); indicesBuf != nil {
		tileBGP.SetBuffer(2, indicesBuf)
	}

	// Resolve the tile bind group index from the shader's pre-processor
	// declarations by matching the TileUniforms struct type annotation.
	tileGroup := -1
	for _, decl := range litFragmentShader.Declarations() {
		if decl.Type == shader.AnnotationTypeBindingGroup && decl.Group != nil && decl.Args[2] == shader.AnnotationArgTileUniforms {
			tileGroup = *decl.Group
			break
		}
	}
	if tileGroup < 0 {
		panic("scene: lit fragment shader has no tile bind group")
	}

	tileDesc := litFragmentShader.BindGroupLayoutDescriptor(tileGroup)
	tileSizeOverrides := map[int]uint64{
		0: uint64((&light.GPUTileUniforms{}).Size()), // TileUniforms
	}
	if err := s.r.InitBindGroup(tileBGP, tileDesc, nil, tileSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init tile lit bind group: %v", err))
	}

	// Init tile BGP for slot 1: share slot-1 tile storage buffers from cull BGP, create fresh tile uniforms.
	tileBGP.SetSlot(1)
	if slot1CountsBuf != nil {
		tileBGP.SetBuffer(1, slot1CountsBuf)
	}
	if slot1IndicesBuf != nil {
		tileBGP.SetBuffer(2, slot1IndicesBuf)
	}
	if err := s.r.InitBindGroup(tileBGP, tileDesc, nil, tileSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init tile lit bind group slot 1: %v", err))
	}
	tileBGP.SetSlot(0)

	// ── 4. Write initial tile uniforms ─────────────────────────────────
	tileUniforms := light.GPUTileUniforms{
		TileCountX:       uint32(tileCountX),
		MaxLightsPerTile: uint32(s.lightHandler.MaxLightsPerTile()),
		ScreenWidth:      uint32(s.screenWidth),
		ScreenHeight:     uint32(s.screenHeight),
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: tileBGP, Binding: 0, Offset: 0, Data: tileUniforms.Marshal()},
	})

	s.tileBufferCapacity = tileCountX * tileCountY
}

// initComposition initializes the composition and tone mapping subsystem: creates
// offscreen HDR render targets (with optional MSAA textures), a linear sampler,
// registers the fullscreen composition pipeline, and creates the composition bind
// group provider with pre-set texture views. The G-Buffer must be initialized
// before calling this method so that SSR textures are available for binding.
func (s *scene) initComposition() {
	s.mu.Lock()
	defer s.mu.Unlock()

	ch := s.compositionHandler
	if ch == nil {
		return
	}

	w := s.screenWidth
	h := s.screenHeight
	if w <= 0 || h <= 0 {
		return
	}

	sampleCount := s.r.SampleCount()

	// 1. Create HDR + optional MSAA + depth textures.
	hdrView, hdrTex, msaaView, msaaTex, depthView, depthTex := s.r.CreateCompositionTextures(w, h, sampleCount)
	ch.SetHDRTexture(hdrTex)
	ch.SetHDRTextureView(hdrView)
	ch.SetMSAATexture(msaaTex)
	ch.SetMSAATextureView(msaaView)
	ch.SetDepthTexture(depthTex)
	ch.SetDepthTextureView(depthView)

	// Initialize slot 1 composition textures
	ch.SetSlot(1)
	hdrView1, hdrTex1, msaaView1, msaaTex1, depthView1, depthTex1 := s.r.CreateCompositionTextures(w, h, sampleCount)
	ch.SetHDRTexture(hdrTex1)
	ch.SetHDRTextureView(hdrView1)
	ch.SetMSAATexture(msaaTex1)
	ch.SetMSAATextureView(msaaView1)
	ch.SetDepthTexture(depthTex1)
	ch.SetDepthTextureView(depthView1)
	ch.SetSlot(0)

	// Override the render pipeline color target format to RGBA16Float so that
	// all subsequently registered pipelines target the offscreen HDR texture
	// instead of the swapchain surface format.
	s.r.SetRenderTargetFormat(wgpu.TextureFormatRGBA16Float)

	// 2. Create linear sampler for HDR and SSR texture sampling.
	linearSamp := s.r.CreateLinearSampler()
	ch.SetLinearSampler(linearSamp)

	// 3. Load composition shaders and register the fullscreen pipeline.
	compVert := shader.NewShader("_composition_vert", shader.ShaderTypeVertex, "engine/renderer/postprocessing/composition/assets/composition-vert.wgsl", shader.WithInjections(s.injections))
	compFrag := shader.NewShader("_composition_frag", shader.ShaderTypeFragment, "engine/renderer/postprocessing/composition/assets/composition-frag.wgsl", shader.WithInjections(s.injections))

	compKey := "composition"
	compPipe := pipeline.NewPipeline(compKey, pipeline.PipelineTypeRender,
		pipeline.WithVertexShader(compVert),
		pipeline.WithFragmentShader(compFrag),
	)
	if err := s.r.RegisterCompositionPipeline(compPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register composition pipeline: %v", err))
	}
	ch.SetPipelineKey("composition", compKey)

	// 4. Initialize the composition bind group (group 0): hdr_texture, hdr_sampler,
	// ssr_texture, ssr_sampler, composition_params uniform.
	compBGP := ch.Bgp("composition")
	compDesc := compFrag.BindGroupLayoutDescriptor(0)

	// Pre-set the HDR texture view and sampler.
	compBGP.SetTextureView(0, hdrView)
	compBGP.SetSampler(1, linearSamp)

	// Bind the SSR texture if available, otherwise create a 1×1 black fallback.
	ssrHandler := s.ssrHandler
	if ssrHandler.SSRTextureView() != nil {
		compBGP.SetTextureView(2, ssrHandler.SSRTextureView())
	} else {
		fallback := common.TextureStagingData{
			Pixels: []byte{0, 0, 0, 0},
			Width:  1,
			Height: 1,
			Linear: true,
		}
		if err := s.r.InitTextureView(compBGP, 2, fallback); err != nil {
			panic(fmt.Sprintf("scene: failed to init SSR fallback texture for composition: %v", err))
		}
	}
	compBGP.SetSampler(3, linearSamp)

	s.initLuminance(ch, compBGP)

	s.initBloom(ch, compBGP, w, h)

	sizeOverrides := map[int]uint64{
		4: uint64((&composition.GPUCompositionParams{}).Size()),
		5: 4, // exposure_buffer: single f32
	}
	if err := s.r.InitBindGroup(compBGP, compDesc, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init composition bind group: %v", err))
	}

	ch.Resize(w, h)
	ch.SetEnabled(true)
}

// initLuminance creates the luminance compute pipeline and exposure storage buffer
// used by the auto-exposure system. It registers the luminance pipeline, creates a
// persistent 4-byte exposure buffer (initialized to the composition handler's default
// exposure), wires the luminance BGP, and sets the exposure buffer at binding 5 of
// compBGP so it is included when the composition bind group is finalized.
//
// Must be called after the HDR texture view is set on ch and after bindings 0–3 are
// set on compBGP, but before s.r.InitBindGroup(compBGP, ...) is called.
func (s *scene) initLuminance(ch composition.Handler, compBGP bind_group_provider.BindGroupProvider) {
	expBuf := s.r.CreateBuffer("luminance_exposure", 4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)

	initData := make([]byte, 4)
	binary.LittleEndian.PutUint32(initData, math.Float32bits(ch.Exposure()))
	s.r.WriteRawBuffer(expBuf, 0, initData)
	ch.SetExposureBuffer(expBuf)

	lumShader := shader.NewShader("_luminance_compute", shader.ShaderTypeCompute, "engine/renderer/postprocessing/composition/assets/luminance-compute.wgsl", shader.WithInjections(s.injections))
	lumPipe := pipeline.NewPipeline("luminance_compute", pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(lumShader))
	if err := s.r.RegisterPipelines(lumPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register luminance compute pipeline: %v", err))
	}

	lumBGP := ch.Bgp("luminance_compute")
	lumDesc := lumShader.BindGroupLayoutDescriptor(0)
	lumBGP.SetTextureView(0, ch.HDRTextureView())
	lumBGP.SetBuffer(2, expBuf)
	lumSizeOverrides := map[int]uint64{
		1: (&composition.GPULuminanceParams{}).Size(),
	}
	if err := s.r.InitBindGroup(lumBGP, lumDesc, nil, lumSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init luminance compute bind group: %v", err))
	}

	// Init luminance BGP for slot 1.
	// expBuf (binding 2) is written by the GPU luminance compute shader each frame.
	// Both slots share the same physical expBuf — within-frame GPU-GPU, queue ordering guarantees no cross-frame hazard.
	// Only the luminance params buffer (binding 1) is CPU-written per frame and needs a fresh slot-1 copy.
	lumBGP.SetSlot(1)
	lumBGP.SetBuffer(2, expBuf)
	if err := s.r.InitBindGroup(lumBGP, lumDesc, nil, lumSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init luminance bind group slot 1: %v", err))
	}
	lumBGP.SetSlot(0)

	compBGP.SetBuffer(5, expBuf)
}

// initBloom creates bloom mip chain textures, registers bloom compute pipelines,
// and creates per-mip downsample and upsample bind group providers. When bloom is
// disabled, a 1×1 black fallback texture is bound at composition binding 6.
func (s *scene) initBloom(ch composition.Handler, compBGP bind_group_provider.BindGroupProvider, width, height int) {
	if !ch.BloomEnabled() {
		fallback := common.TextureStagingData{
			Pixels: []byte{0, 0, 0, 0},
			Width:  1,
			Height: 1,
			Linear: true,
		}
		if err := s.r.InitTextureView(compBGP, 6, fallback); err != nil {
			panic(fmt.Sprintf("scene: failed to init bloom fallback texture: %v", err))
		}
		return
	}

	halfW := width / 2
	halfH := height / 2
	if halfW <= 0 || halfH <= 0 {
		return
	}

	downTex, downReadViews, downStorageViews, upTex, upReadViews, upStorageViews, upMip0View, mipCount, err :=
		s.r.CreateBloomTextures(halfW, halfH)
	if err != nil {
		panic(fmt.Sprintf("scene: failed to create bloom textures: %v", err))
	}
	ch.SetBloomDownTexture(downTex)
	ch.SetBloomDownReadViews(downReadViews)
	ch.SetBloomDownStorageViews(downStorageViews)
	ch.SetBloomUpTexture(upTex)
	ch.SetBloomUpReadViews(upReadViews)
	ch.SetBloomUpStorageViews(upStorageViews)
	ch.SetBloomUpMip0View(upMip0View)
	ch.SetBloomMipCount(mipCount)

	downShader := shader.NewShader("_bloom_downsample", shader.ShaderTypeCompute, "engine/renderer/postprocessing/composition/assets/bloom-downsample.wgsl", shader.WithInjections(s.injections))
	downPipe := pipeline.NewPipeline("bloom_downsample", pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(downShader))
	if err := s.r.RegisterPipelines(downPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register bloom downsample pipeline: %v", err))
	}
	ch.SetPipelineKey("bloom_downsample", "bloom_downsample")

	upShader := shader.NewShader("_bloom_upsample", shader.ShaderTypeCompute, "engine/renderer/postprocessing/composition/assets/bloom-upsample.wgsl", shader.WithInjections(s.injections))
	upPipe := pipeline.NewPipeline("bloom_upsample", pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(upShader))
	if err := s.r.RegisterPipelines(upPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register bloom upsample pipeline: %v", err))
	}
	ch.SetPipelineKey("bloom_upsample", "bloom_upsample")

	linearSamp := ch.LinearSampler()

	downDesc := downShader.BindGroupLayoutDescriptor(0)
	bloomParamSize := uint64((&composition.GPUBloomParams{}).Size())
	for i := 0; i < mipCount; i++ {
		bgpName := fmt.Sprintf("bloom_down_%d", i)
		bgp := bind_group_provider.NewBindGroupProvider(bgpName)

		if i == 0 {
			bgp.SetTextureView(0, ch.HDRTextureView())
		} else {
			bgp.SetTextureView(0, downReadViews[i-1])
		}
		bgp.SetSampler(1, linearSamp)
		bgp.SetTextureView(2, downStorageViews[i])

		sizeOverrides := map[int]uint64{3: bloomParamSize}
		if err := s.r.InitBindGroup(bgp, downDesc, nil, sizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init bloom downsample bind group mip %d: %v", i, err))
		}
		ch.SetBgp(bgpName, bgp)
	}

	upDesc := upShader.BindGroupLayoutDescriptor(0)
	for i := mipCount - 2; i >= 0; i-- {
		bgpName := fmt.Sprintf("bloom_up_%d", i)
		bgp := bind_group_provider.NewBindGroupProvider(bgpName)

		if i == mipCount-2 {
			bgp.SetTextureView(0, downReadViews[mipCount-1])
		} else {
			bgp.SetTextureView(0, upReadViews[i+1])
		}
		bgp.SetSampler(1, linearSamp)
		bgp.SetTextureView(2, downReadViews[i])
		bgp.SetTextureView(3, upStorageViews[i])

		if err := s.r.InitBindGroup(bgp, upDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init bloom upsample bind group mip %d: %v", i, err))
		}
		ch.SetBgp(bgpName, bgp)
	}

	compBGP.SetTextureView(6, upMip0View)
}

// prepareLuminance dispatches the luminance compute shader to update the adapted
// exposure storage buffer based on the current HDR frame. No-ops if auto-exposure
// is disabled or the composition handler is not initialized.
func (s *scene) prepareLuminance(dt float32) {
	if s.lightHandler == nil {
		return
	}
	ch := s.compositionHandler
	if ch == nil || !ch.Enabled() || !ch.AutoExposureEnabled() {
		return
	}

	params := composition.GPULuminanceParams{
		ScreenWidth:         uint32(ch.ScreenWidth()),
		ScreenHeight:        uint32(ch.ScreenHeight()),
		AdaptSpeed:          ch.AdaptSpeed(),
		DeltaTime:           dt,
		MinExposure:         ch.MinExposure(),
		MaxExposure:         ch.MaxExposure(),
		KeyValue:            0.18,
		AutoExposureEnabled: 1,
	}

	lumBGP := ch.Bgp("luminance_compute")
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: lumBGP, Binding: 1, Offset: 0, Data: params.Marshal()},
	})
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: "luminance_compute", Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: lumBGP}}, WorkGroupCount: [3]uint32{1, 1, 1}},
	})
}

// initSSR initializes the SSR (screen-space reflections) subsystem: creates the
// half-resolution SSR output texture, the Hi-Z depth pyramid with per-mip views
// and bind groups, registers all compute pipelines (Hi-Z init, Hi-Z downsample,
// SSR compute), and wires up the SSR compute bind group with G-Buffer, HDR, and
// Hi-Z texture views. The G-Buffer and composition subsystems must be initialized
// before calling this method.
func (s *scene) initSSR() {
	s.mu.Lock()
	defer s.mu.Unlock()

	ssrHandler := s.ssrHandler
	gbHandler := s.gBufferHandler
	compHandler := s.compositionHandler
	if ssrHandler == nil || gbHandler == nil || compHandler == nil {
		return
	}
	if !gbHandler.Enabled() || !compHandler.Enabled() {
		return
	}

	w := s.screenWidth
	h := s.screenHeight
	if w <= 0 || h <= 0 {
		return
	}

	// SSR runs at half-resolution.
	halfW := w / 2
	halfH := h / 2
	if halfW <= 0 {
		halfW = 1
	}
	if halfH <= 0 {
		halfH = 1
	}

	// 1. Create SSR output texture (RGBA16Float, storage + texture binding).
	ssrView, ssrTex := s.r.CreateSSRTextures(halfW, halfH)
	ssrHandler.SetSSRTexture(ssrTex)
	ssrHandler.SetSSRTextureView(ssrView)

	// 2. Create linear sampler for composition shader to sample SSR result.
	linearSamp := s.r.CreateLinearSampler()
	ssrHandler.SetLinearSampler(linearSamp)

	// 3. Create Hi-Z depth pyramid texture with full mip chain and per-mip views.
	hizView, hizTex, mipReadViews, mipStorageViews, mipCount := s.r.CreateHiZTextures(w, h)
	ssrHandler.SetHiZTexture(hizTex)
	ssrHandler.SetHiZTextureView(hizView)
	ssrHandler.SetHiZMipCount(mipCount)
	ssrHandler.SetHiZMipReadViews(mipReadViews)
	ssrHandler.SetHiZStorageViews(mipStorageViews)

	// MAX Hi-Z pyramid for slot 0 (same dimensions/mip count as MIN).
	maxHizView, maxHizTex, maxMipReadViews, maxMipStorageViews, _ := s.r.CreateHiZTextures(w, h)
	ssrHandler.SetHiZMaxTexture(maxHizTex)
	ssrHandler.SetHiZMaxTextureView(maxHizView)
	ssrHandler.SetHiZMaxMipReadViews(maxMipReadViews)
	ssrHandler.SetHiZMaxStorageViews(maxMipStorageViews)

	// Initialize slot 1 SSR textures
	ssrHandler.SetSlot(1)
	ssrView1, ssrTex1 := s.r.CreateSSRTextures(halfW, halfH)
	ssrHandler.SetSSRTexture(ssrTex1)
	ssrHandler.SetSSRTextureView(ssrView1)
	hizView1, hizTex1, mipReadViews1, mipStorageViews1, mipCount1 := s.r.CreateHiZTextures(w, h)
	ssrHandler.SetHiZTexture(hizTex1)
	ssrHandler.SetHiZTextureView(hizView1)
	ssrHandler.SetHiZMipCount(mipCount1)
	ssrHandler.SetHiZMipReadViews(mipReadViews1)
	ssrHandler.SetHiZStorageViews(mipStorageViews1)

	// MAX Hi-Z pyramid for slot 1.
	maxHizView1, maxHizTex1, maxMipReadViews1, maxMipStorageViews1, _ := s.r.CreateHiZTextures(w, h)
	ssrHandler.SetHiZMaxTexture(maxHizTex1)
	ssrHandler.SetHiZMaxTextureView(maxHizView1)
	ssrHandler.SetHiZMaxMipReadViews(maxMipReadViews1)
	ssrHandler.SetHiZMaxStorageViews(maxMipStorageViews1)
	ssrHandler.SetSlot(0)

	// 4. Register Hi-Z init compute pipeline (copies depth → Hi-Z mip 0).
	hizInitShader := shader.NewShader("_hiz_init", shader.ShaderTypeCompute, "engine/renderer/postprocessing/ssr/assets/hiz-init-compute.wgsl", shader.WithInjections(s.injections))
	hizInitKey := "hiz_init"
	hizInitPipe := pipeline.NewPipeline(hizInitKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(hizInitShader),
	)
	if err := s.r.RegisterPipelines(hizInitPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register Hi-Z init pipeline: %v", err))
	}
	ssrHandler.SetPipelineKey("hiz_init", hizInitKey)

	// 5. Create Hi-Z init bind group: binding 0 = gbuffer_depth, binding 1 = hiz mip 0 storage.
	hizInitBGP := bind_group_provider.NewBindGroupProvider("hiz_init")
	hizInitBGP.SetTextureView(0, gbHandler.DepthTextureView())
	hizInitBGP.SetTextureView(1, mipStorageViews[0])
	hizInitDesc := hizInitShader.BindGroupLayoutDescriptor(0)
	if err := s.r.InitBindGroup(hizInitBGP, hizInitDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init Hi-Z init bind group: %v", err))
	}
	ssrHandler.SetBgp("hiz_init", hizInitBGP)

	// BGP: hiz_init_max (SLOT 0) — writes GBuffer depth to MAX mip 0.
	hizInitMaxBGP := bind_group_provider.NewBindGroupProvider("hiz_init_max")
	hizInitMaxBGP.SetTextureView(0, gbHandler.DepthTextureView())
	hizInitMaxBGP.SetTextureView(1, maxMipStorageViews[0])
	if err := s.r.InitBindGroup(hizInitMaxBGP, hizInitDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init Hi-Z init_max bind group: %v", err))
	}
	ssrHandler.SetBgp("hiz_init_max", hizInitMaxBGP)

	// 6. Register Hi-Z downsample compute pipeline (min of 2×2 from prev mip).
	hizDownShader := shader.NewShader("_hiz_downsample", shader.ShaderTypeCompute, "engine/renderer/postprocessing/ssr/assets/hiz-downsample-compute.wgsl", shader.WithInjections(s.injections))
	hizDownKey := "hiz_downsample"
	hizDownPipe := pipeline.NewPipeline(hizDownKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(hizDownShader),
	)
	if err := s.r.RegisterPipelines(hizDownPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register Hi-Z downsample pipeline: %v", err))
	}
	ssrHandler.SetPipelineKey("hiz_downsample", hizDownKey)

	// Register MAX downsample pipeline (max of 2×2 from prev mip).
	hizDownMaxShader := shader.NewShader("_hiz_downsample_max", shader.ShaderTypeCompute, "engine/renderer/postprocessing/ssr/assets/hiz-downsample-max-compute.wgsl", shader.WithInjections(s.injections))
	hizDownMaxKey := "hiz_downsample_max"
	hizDownMaxPipe := pipeline.NewPipeline(hizDownMaxKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(hizDownMaxShader),
	)
	if err := s.r.RegisterPipelines(hizDownMaxPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register Hi-Z max downsample pipeline: %v", err))
	}
	ssrHandler.SetPipelineKey("hiz_downsample_max", hizDownMaxKey)

	// 7. Create per-mip downsample bind groups: for each mip level 1..N-1,
	//    binding 0 = read view of mip N-1, binding 1 = storage view of mip N.
	hizDownDesc := hizDownShader.BindGroupLayoutDescriptor(0)
	for i := 1; i < mipCount; i++ {
		bgpName := fmt.Sprintf("hiz_down_%d", i)
		bgp := bind_group_provider.NewBindGroupProvider(bgpName)
		bgp.SetTextureView(0, mipReadViews[i-1])
		bgp.SetTextureView(1, mipStorageViews[i])
		if err := s.r.InitBindGroup(bgp, hizDownDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init Hi-Z downsample bind group mip %d: %v", i, err))
		}
		ssrHandler.SetBgp(bgpName, bgp)
	}

	// BGPs: hiz_down_max_N (SLOT 0) — MAX downsample for mips 1..mipCount-1.
	for i := 1; i < mipCount; i++ {
		maxBGPName := fmt.Sprintf("hiz_down_max_%d", i)
		maxBGP := bind_group_provider.NewBindGroupProvider(maxBGPName)
		maxBGP.SetTextureView(0, maxMipReadViews[i-1])
		maxBGP.SetTextureView(1, maxMipStorageViews[i])
		if err := s.r.InitBindGroup(maxBGP, hizDownDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init Hi-Z max downsample bind group mip %d: %v", i, err))
		}
		ssrHandler.SetBgp(maxBGPName, maxBGP)
	}

	// 7b. Slot 1 Hi-Z init BGP: same layout as slot 0 but bound to slot 1 GBuffer depth and slot 1 mip 0 storage.
	gbHandler.SetSlot(1)
	hizInitBGP1 := bind_group_provider.NewBindGroupProvider("hiz_init_1")
	hizInitBGP1.SetTextureView(0, gbHandler.DepthTextureView())
	hizInitBGP1.SetTextureView(1, mipStorageViews1[0])
	hizInitDesc1 := hizInitShader.BindGroupLayoutDescriptor(0)
	if err := s.r.InitBindGroup(hizInitBGP1, hizInitDesc1, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init Hi-Z init_1 bind group: %v", err))
	}
	ssrHandler.SetBgp("hiz_init_1", hizInitBGP1)

	// BGP: hiz_init_max_1 (SLOT 1).
	hizInitMaxBGP1 := bind_group_provider.NewBindGroupProvider("hiz_init_max_1")
	hizInitMaxBGP1.SetTextureView(0, gbHandler.DepthTextureView())
	hizInitMaxBGP1.SetTextureView(1, maxMipStorageViews1[0])
	if err := s.r.InitBindGroup(hizInitMaxBGP1, hizInitDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init Hi-Z init_max_1 bind group: %v", err))
	}
	ssrHandler.SetBgp("hiz_init_max_1", hizInitMaxBGP1)
	gbHandler.SetSlot(0)

	// 7c. Slot 1 Hi-Z downsample BGPs: same layout as slot 0 but bound to slot 1 mip views.
	for i := 1; i < mipCount1; i++ {
		bgpName1 := fmt.Sprintf("hiz_down_%d_1", i)
		bgp1 := bind_group_provider.NewBindGroupProvider(bgpName1)
		bgp1.SetTextureView(0, mipReadViews1[i-1])
		bgp1.SetTextureView(1, mipStorageViews1[i])
		if err := s.r.InitBindGroup(bgp1, hizDownDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init Hi-Z downsample_1 bind group mip %d: %v", i, err))
		}
		ssrHandler.SetBgp(bgpName1, bgp1)
	}

	// BGPs: hiz_down_max_N_1 (SLOT 1).
	for i := 1; i < mipCount1; i++ {
		maxBGPName1 := fmt.Sprintf("hiz_down_max_%d_1", i)
		maxBGP1 := bind_group_provider.NewBindGroupProvider(maxBGPName1)
		maxBGP1.SetTextureView(0, maxMipReadViews1[i-1])
		maxBGP1.SetTextureView(1, maxMipStorageViews1[i])
		if err := s.r.InitBindGroup(maxBGP1, hizDownDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init Hi-Z max downsample_1 bind group mip %d: %v", i, err))
		}
		ssrHandler.SetBgp(maxBGPName1, maxBGP1)
	}

	// 8. Load SSR compute shader and register compute pipeline.
	ssrCompShader := shader.NewShader("_ssr_compute", shader.ShaderTypeCompute, "engine/renderer/postprocessing/ssr/assets/ssr-compute.wgsl", shader.WithInjections(s.injections))
	ssrCompKey := "ssr_compute"
	ssrCompPipe := pipeline.NewPipeline(ssrCompKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(ssrCompShader),
	)
	if err := s.r.RegisterPipelines(ssrCompPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register SSR compute pipeline: %v", err))
	}
	ssrHandler.SetPipelineKey("ssr_compute", ssrCompKey)

	// 9. Initialize SSR compute bind group (group 0):
	//   binding 0: ssr_params uniform
	//   binding 1: gbuffer_normal texture
	//   binding 2: gbuffer_depth texture
	//   binding 3: hdr_texture
	//   binding 4: ssr_output storage texture
	//   binding 5: hiz_texture (full mip chain)
	ssrBGP := ssrHandler.Bgp("ssr_compute")
	ssrDesc := ssrCompShader.BindGroupLayoutDescriptor(0)

	ssrBGP.SetTextureView(1, gbHandler.NormalTextureView())
	ssrBGP.SetTextureView(2, gbHandler.DepthTextureView())
	ssrBGP.SetTextureView(3, compHandler.HDRTextureView())
	ssrBGP.SetTextureView(4, ssrView)
	ssrBGP.SetTextureView(5, hizView)

	ssrSizeOverrides := map[int]uint64{
		0: uint64((&ssr.GPUSSRParams{}).Size()),
	}
	if err := s.r.InitBindGroup(ssrBGP, ssrDesc, nil, ssrSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init SSR compute bind group: %v", err))
	}

	ssrHandler.Resize(w, h)
	ssrHandler.SetEnabled(true)
	s.refreshAnimatorHiZBindGroups()
}

// initTAA initializes the TAA resolve subsystem: creates two full-resolution
// RGBA16Float ping-pong textures, registers the TAA resolve compute pipeline,
// and creates both slot-indexed compute BGPs. When TAA is enabled, the composition
// BGP's binding 0 is rebound from the raw HDR texture to the TAA resolved texture,
// so the composition pass samples the temporally accumulated output instead.
//
// Must be called after initSSR() (G-Buffer depth views exist) and after
// initComposition() (composition BGP and exposure buffer exist).
func (s *scene) initTAA() {
	s.mu.Lock()
	defer s.mu.Unlock()

	taaH := s.taaHandler
	gbH := s.gBufferHandler
	compH := s.compositionHandler
	if taaH == nil || gbH == nil || compH == nil {
		return
	}
	if !gbH.Enabled() || !compH.Enabled() {
		return
	}

	w := s.screenWidth
	h := s.screenHeight
	if w <= 0 || h <= 0 {
		return
	}

	// 1. Create two ping-pong RGBA16Float textures.
	view0, tex0, view1, tex1 := s.r.CreateTAATextures(w, h)

	taaH.SetSlot(0)
	taaH.SetTAATexture(tex0)
	taaH.SetTAATextureView(view0)

	taaH.SetSlot(1)
	taaH.SetTAATexture(tex1)
	taaH.SetTAATextureView(view1)

	taaH.SetSlot(0)

	// 2. Create a shared linear sampler for history sampling.
	linearSamp := s.r.CreateLinearSampler()
	taaH.SetLinearSampler(linearSamp)

	// 2b. Create the CAS sharpening output texture (single, not ping-ponged).
	sharpenView, sharpenTex := s.r.CreateSharpenTexture(w, h)
	taaH.SetSharpenTexture(sharpenTex)
	taaH.SetSharpenTextureView(sharpenView)

	// 3. Register the TAA resolve compute pipeline.
	taaShader := shader.NewShader("_taa_resolve", shader.ShaderTypeCompute,
		"engine/renderer/postprocessing/taa/assets/taa-resolve.wgsl", shader.WithInjections(s.injections))
	taaKey := "taa_resolve"
	taaPipe := pipeline.NewPipeline(taaKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(taaShader),
	)
	if err := s.r.RegisterPipelines(taaPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register TAA resolve pipeline: %v", err))
	}
	taaH.SetPipelineKey("taa_resolve", taaKey)

	// 3b. Register the CAS sharpening compute pipeline.
	casShader := shader.NewShader("_taa_sharpen", shader.ShaderTypeCompute,
		"engine/renderer/postprocessing/taa/assets/taa-sharpen.wgsl", shader.WithInjections(s.injections))
	casKey := "taa_sharpen"
	casPipe := pipeline.NewPipeline(casKey, pipeline.PipelineTypeCompute,
		pipeline.WithComputeShader(casShader),
	)
	if err := s.r.RegisterPipelines(casPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register TAA sharpen pipeline: %v", err))
	}
	taaH.SetPipelineKey("taa_sharpen", casKey)

	casDesc := casShader.BindGroupLayoutDescriptor(0)
	taaDesc := taaShader.BindGroupLayoutDescriptor(0)
	taaSizeOverrides := map[int]uint64{
		0: uint64((&taa.GPUTAAParams{}).Size()),
	}

	// 4. Create BGP for slot 0: hdr=view0, history=view1, depth=gbH slot 0, resolved=view0 storage.
	bgp0 := taaH.Bgp("taa_resolve_0")
	compH.SetSlot(0)
	bgp0.SetTextureView(1, compH.HDRTextureView())
	gbH.SetSlot(0)
	bgp0.SetTextureView(3, gbH.DepthTextureView())
	bgp0.SetTextureView(2, view1) // history: previous slot's output
	bgp0.SetTextureView(4, view0) // taa_resolved: storage write target for this slot
	bgp0.SetSampler(5, linearSamp)
	if err := s.r.InitBindGroup(bgp0, taaDesc, nil, taaSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init TAA BGP slot 0: %v", err))
	}

	// 5. Create BGP for slot 1: hdr=view1, history=view0, depth=gbH slot 1, resolved=view1 storage.
	bgp1 := taaH.Bgp("taa_resolve_1")
	compH.SetSlot(1)
	bgp1.SetTextureView(1, compH.HDRTextureView())
	gbH.SetSlot(1)
	bgp1.SetTextureView(3, gbH.DepthTextureView())
	bgp1.SetTextureView(2, view0) // history: previous slot's output
	bgp1.SetTextureView(4, view1) // taa_resolved: storage write target for this slot
	bgp1.SetSampler(5, linearSamp)
	if err := s.r.InitBindGroup(bgp1, taaDesc, nil, taaSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init TAA BGP slot 1: %v", err))
	}

	// 5b. Create slot-indexed CAS BGPs.
	//     Slot 0: CAS reads view0 (the slot-0 resolve output); writes to sharpenView.
	//     Slot 1: CAS reads view1 (the slot-1 resolve output); writes to sharpenView.
	//     Both slots share the same sharpenView output — CAS overwrites it each frame.
	bgpCAS0 := taaH.Bgp("taa_sharpen_0")
	bgpCAS0.SetTextureView(0, view0)
	bgpCAS0.SetTextureView(1, sharpenView)
	bgpCAS0.SetSampler(2, linearSamp)
	if err := s.r.InitBindGroup(bgpCAS0, casDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init CAS BGP slot 0: %v", err))
	}

	bgpCAS1 := taaH.Bgp("taa_sharpen_1")
	bgpCAS1.SetTextureView(0, view1)
	bgpCAS1.SetTextureView(1, sharpenView)
	bgpCAS1.SetSampler(2, linearSamp)
	if err := s.r.InitBindGroup(bgpCAS1, casDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init CAS BGP slot 1: %v", err))
	}

	// Restore slots to 0.
	compH.SetSlot(0)
	gbH.SetSlot(0)
	taaH.SetSlot(0)

	taaH.Resize(w, h)
	taaH.SetEnabled(true)

	// 6. Rebind composition input from raw HDR to the shared TAA sharpen output
	//    so composition presents the CAS-filtered TAA result.
	compBGP := compH.Bgp("composition")
	if compBGP == nil {
		return
	}

	compFrag := shader.NewShader("_composition_frag_taa_rebind", shader.ShaderTypeFragment,
		"engine/renderer/postprocessing/composition/assets/composition-frag.wgsl", shader.WithInjections(s.injections))
	compDesc := compFrag.BindGroupLayoutDescriptor(0)
	compSizeOverrides := map[int]uint64{
		4: uint64((&composition.GPUCompositionParams{}).Size()),
	}

	compBGP.SetSlot(0)
	compBGP.SetTextureView(0, sharpenView)
	if err := s.r.InitBindGroup(compBGP, compDesc, nil, compSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to re-init composition BGP slot 0 for TAA sharpen output: %v", err))
	}

	compBGP.SetSlot(1)
	compBGP.SetTextureView(0, sharpenView)
	if err := s.r.InitBindGroup(compBGP, compDesc, nil, compSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to re-init composition BGP slot 1 for TAA sharpen output: %v", err))
	}

	compBGP.SetSlot(0)
}

// initLighting initializes the entire lighting pipeline in the correct order:
// light storage buffer, shadow map resources, shadow lit bind group, and Forward+
// light culling. All lighting shaders are loaded internally from the engine's
// standard light shader assets.
func (s *scene) initLighting(screenWidth, screenHeight int) {
	s.buildInjectionMap()

	litFragShader := shader.NewShader("_lit_frag_csm", shader.ShaderTypeFragment, "engine/light/assets/lit-frag-csm.wgsl", shader.WithInjections(s.injections))
	cullComputeShader := shader.NewShader("_light_cull_compute", shader.ShaderTypeCompute, "engine/light/assets/light-cull-compute.wgsl", shader.WithInjections(s.injections))

	// 1. Light storage buffer (must be first — other steps share this buffer).
	s.initLightBindGroup(litFragShader)

	// 2. Shadow resources — creates depth-only atlas texture, comparison sampler,
	// and PCF shadow render pipelines.
	shadowVertShader := shader.NewShader("_shadow_depth_vert", shader.ShaderTypeVertex, "engine/light/assets/shadow-depth-vert.wgsl", shader.WithInjections(s.injections))
	shadowSkinnedVertShader := shader.NewShader("_shadow_depth_skinned_vert", shader.ShaderTypeVertex, "engine/light/assets/shadow-depth-skinned-vert.wgsl", shader.WithInjections(s.injections))
	s.initShadowMap(shadowVertShader, shadowSkinnedVertShader)

	// 3. Forward+ tile culling pipeline and shared tile buffers (references lights buffer from step 1).
	s.initLightCullResources(cullComputeShader, litFragShader, screenWidth, screenHeight)

	// 4. Re-create the camera bind group with merged VERTEX|FRAGMENT visibility.
	//
	// The camera's bind group was originally created in NewScene from the vertex
	// shader alone (visibility = VERTEX). The lit fragment shader also declares the
	// camera group (visibility = FRAGMENT). The render pipeline merges these into
	// VERTEX|FRAGMENT. WebGPU requires exact bind group layout equivalence, so the
	// camera BGL must be recreated with the combined visibility to pass validation.
	s.reinitCameraBGPForLitPipeline(litFragShader)

	// 5. G-Buffer MRT pre-pass (required by SSAO and SSR).
	s.initGBuffer()

	// 6. SSAO — hemisphere sampling + bilateral blur (requires G-Buffer).
	s.initSSAO()

	// 7. Contact shadows — screen-space ray march (requires G-Buffer).
	s.initContactShadows()

	// 8. Shadow lit BGP (fragment-side shadow sampling — references shadow resources from step 2
	// and the contact-shadow texture from step 7).
	s.initCSMShadowLitBindGroup(litFragShader)

	// 9. SSAO lit bind group — binds blurred SSAO texture at @group(6) for the lit
	// fragment shader. When SSAO is disabled, a 1×1 white fallback is used (ao=1.0).
	s.initSSAOLitBindGroup(litFragShader)

	// 10. Composition — offscreen HDR render target + fullscreen tone-mapping pass.
	// Must come before SSR so the HDR texture exists for SSR to read.
	s.initComposition()

	// 11. SSR — screen-space reflections compute pass (requires G-Buffer + composition HDR texture).
	// Create a 1×1 fallback Hi-Z texture for animators that are registered before the real
	// SSR pyramid is built. The shader guards access with hiz_mip_count == 0.
	if s.hizFallbackView == nil {
		hizFallbackView, hizFallbackTex, _, _, _ := s.r.CreateHiZTextures(1, 1)
		s.hizFallbackTexture = hizFallbackTex
		s.hizFallbackView = hizFallbackView
	}
	s.initSSR()

	// Re-bind the SSR texture on the composition BGP now that it exists.
	if s.ssrHandler.Enabled() && s.compositionHandler.Enabled() {
		compBGP := s.compositionHandler.Bgp("composition")
		if compBGP != nil && s.ssrHandler.SSRTextureView() != nil {
			compBGP.SetTextureView(2, s.ssrHandler.SSRTextureView())
			// Rebuild the composition bind group to pick up the real SSR texture.
			compFrag := shader.NewShader("_composition_frag_rebind", shader.ShaderTypeFragment, "engine/renderer/postprocessing/composition/assets/composition-frag.wgsl", shader.WithInjections(s.injections))
			compDesc := compFrag.BindGroupLayoutDescriptor(0)
			sizeOverrides := map[int]uint64{
				4: uint64((&composition.GPUCompositionParams{}).Size()),
			}
			if err := s.r.InitBindGroup(compBGP, compDesc, nil, sizeOverrides); err != nil {
				panic(fmt.Sprintf("scene: failed to re-init composition bind group with SSR texture: %v", err))
			}
		}
	}

	// 12. TAA — temporal accumulation resolve pass (requires G-Buffer depth + composition HDR).
	s.initTAA()

	// 13. Mark the lighting subsystem as GPU-initialized.
	s.lightHandler.SetEnabled(true)
	s.postProcessingInitialized = true
}

// initPhysics creates GPU buffers, bind groups, and compute pipelines for the
// physics simulation. Called once when the first rigid body is added to the scene.
// Follows the same InitBindGroup + shared buffer + pipeline registration pattern
// used by createAnimator. Caller must hold s.mu write lock.
func (s *scene) initPhysics() {
	s.buildInjectionMap()
	ph := s.physicsHandler

	type stageEntry struct {
		name string
		path string
	}

	stages := []stageEntry{
		{"particle_values", "engine/physics/assets/particle-values.wgsl"},
		{"aabb_reduce", "engine/physics/assets/aabb-reduce.wgsl"},
		{"grid_build_params", "engine/physics/assets/grid-build-params.wgsl"},
		{"grid_clear", "engine/physics/assets/grid-clear.wgsl"},
		{"grid_insert", "engine/physics/assets/grid-insert.wgsl"},
		{"collision", "engine/physics/assets/collision-reaction.wgsl"},
		{"momenta", "engine/physics/assets/compute-momenta.wgsl"},
		{"integrate", "engine/physics/assets/rigid-body-integrate.wgsl"},
		{"sync", "engine/physics/assets/physics-sync.wgsl"},
	}

	shaders := make(map[string]shader.Shader, len(stages))
	for _, st := range stages {
		shaders[st.name] = shader.NewShader("physics_"+st.name, shader.ShaderTypeCompute, st.path, shader.WithInjections(s.injections))
	}

	// Canonical buffer indices on the buffers BGP. These are the contract between
	// physics.go staged writes and the GPU buffer layout.
	annotatedBufferIndex := map[shader.AnnotationArg]int{
		shader.AnnotationArgPhysicsBody:       0,
		shader.AnnotationArgPhysicsParticle:   1,
		shader.AnnotationArgPhysicsGrid:       2,
		shader.AnnotationArgPhysicsGlobals:    3,
		shader.AnnotationArgPhysicsGridParams: 4,
		shader.AnnotationArgPhysicsBodyProps:  6,
	}

	// Manually declared WGSL bindings (atomic types not expressible via annotations)
	// are matched by their variable name from the parsed shader source.
	manualVarBufferIndex := map[string]int{
		"aabb":            5,  // AABB atomics (6 × atomic<u32>)
		"grid":            2,  // atomic view of the grid cell buffer
		"sync_map":        7,  // sync mapping (body index → animator instance ID)
		"collider_data":   8,  // mesh collider BVH + reordered triangle data
		"contact_counter": 9,  // per-frame contact record count (atomic<u32>)
		"contacts":        10, // contact records (array<physics_contact>)
	}

	// Derive per-shader binding→canonical buffer index maps from declarations and
	// var names. Simultaneously collect layout entries for the unified buffers BGP.
	bufferMaps := make(map[string]map[int]int, len(stages))
	collected := make(map[int]wgpu.BindGroupLayoutEntry)

	for _, st := range stages {
		sh := shaders[st.name]
		desc := sh.BindGroupLayoutDescriptor(0)
		bmap := make(map[int]int, len(desc.Entries))

		// Resolve annotated bindings via the declaration list
		for _, decl := range sh.Declarations() {
			typeArg := string(decl.Args[2])
			if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
				typeArg = strings.TrimSuffix(stripped, ">")
			}
			if bufIdx, ok := annotatedBufferIndex[shader.AnnotationArg(typeArg)]; ok {
				bmap[*decl.Binding] = bufIdx
			}
		}

		// Resolve remaining (manually-declared) bindings by WGSL variable name
		for _, entry := range desc.Entries {
			b := int(entry.Binding)
			if _, done := bmap[b]; done {
				continue
			}
			if bufIdx, ok := manualVarBufferIndex[sh.BindGroupVarName(0, b)]; ok {
				bmap[b] = bufIdx
			}
		}

		// Collect layout entries at canonical indices for the buffers BGP descriptor.
		// Prefer entries with larger MinBindingSize so the struct-based entry (e.g.
		// GridCell=16) wins over the atomic element size (u32=4).
		for _, entry := range desc.Entries {
			if canonIdx, ok := bmap[int(entry.Binding)]; ok {
				if existing, exists := collected[canonIdx]; !exists || entry.Buffer.MinBindingSize > existing.Buffer.MinBindingSize {
					e := entry
					e.Binding = uint32(canonIdx)
					collected[canonIdx] = e
				}
			}
		}

		bufferMaps[st.name] = bmap
	}

	// The sync mapping buffer is referenced by the sync shader at binding 1 (manual
	// var) and populated via staged writes during RegisterBody. Add it manually to the
	// buffers BGP descriptor since its canonical index (7) is not discovered from other
	// annotated stages.
	collected[7] = wgpu.BindGroupLayoutEntry{
		Binding: 7, Visibility: wgpu.ShaderStageCompute,
		Buffer: wgpu.BufferBindingLayout{Type: wgpu.BufferBindingTypeStorage, MinBindingSize: 4},
	}

	// The mesh collider data buffer (canonical binding 8) is staged by
	// RegisterMeshCollider and will only be bound to stages that declare
	// collider_data once the collision traversal shader is added.
	collected[8] = wgpu.BindGroupLayoutEntry{
		Binding: 8, Visibility: wgpu.ShaderStageCompute,
		Buffer: wgpu.BufferBindingLayout{Type: wgpu.BufferBindingTypeStorage, MinBindingSize: 4},
	}

	// Assemble the buffers BGP descriptor from collected entries, sorted by binding.
	buffersEntries := make([]wgpu.BindGroupLayoutEntry, 0, len(collected))
	for i := range 11 {
		if e, ok := collected[i]; ok {
			buffersEntries = append(buffersEntries, e)
		}
	}

	maxBodies := uint64(ph.MaxBodies())
	maxParticles := uint64(ph.MaxParticles())
	maxGridCells := uint64(ph.MaxGridCells())

	buffersDesc := wgpu.BindGroupLayoutDescriptor{
		Label:   "physics_buffers",
		Entries: buffersEntries,
	}

	buffersSizeOverrides := map[int]uint64{
		0:  maxBodies * uint64((&physics.GPUBody{}).Size()),
		1:  maxParticles * uint64((&physics.GPUParticle{}).Size()),
		2:  maxGridCells * uint64((&physics.GPUGridCell{}).Size()),
		3:  uint64((&physics.GPUPhysicsGlobals{}).Size()),
		4:  uint64((&physics.GPUGridParams{}).Size()),
		5:  24,                                                                            // aabbAtomics: 6 × u32 (no struct type)
		6:  maxBodies * uint64((&physics.GPUBodyProps{}).Size()),                          // per-body material props (friction/bounce/rolling resistance)
		7:  maxBodies * 4,                                                                 // syncMapping: u32 per body
		8:  uint64(ph.MaxMeshColliderWords()) * 4,                                         // meshCollider data: packed BVH + triangle words
		9:  16,                                                                            // contactCounter: atomic<u32> counter (16-byte buffer)
		10: uint64(ph.CollisionRecordCapacity()) * uint64((&physics.GPUContact{}).Size()), // contact records
	}

	buffersUsageOverrides := map[int]wgpu.BufferUsage{
		0:  wgpu.BufferUsageCopySrc, // allow copy-to-staging for readback
		9:  wgpu.BufferUsageCopySrc, // allow contact counter copy-to-staging
		10: wgpu.BufferUsageCopySrc, // allow contact records copy-to-staging
	}

	if err := s.r.InitBindGroup(ph.Buffers(), buffersDesc, buffersUsageOverrides, buffersSizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init physics buffers BGP: %v", err))
	}

	// Wire shared physical buffers from the buffers BGP into each per-shader BGP,
	// then create bind groups. InitBindGroup skips buffer creation for bindings
	// that already have a buffer set via SetBuffer.
	for _, st := range stages {
		bgp := ph.Bgp(st.name)
		for shaderBinding, canonIdx := range bufferMaps[st.name] {
			bgp.SetBuffer(shaderBinding, ph.Buffers().Buffer(canonIdx))
		}
		// Sync InitBindGroup is deferred to Add() because binding 2
		// (AnimationData) comes from the Animator, not the physics buffers.
		if st.name == "sync" {
			continue
		}
		desc := shaders[st.name].BindGroupLayoutDescriptor(0)
		if err := s.r.InitBindGroup(bgp, desc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init physics BGP %q: %v", st.name, err))
		}
	}

	// Register compute pipelines and store their keys on the physics handler.
	for _, st := range stages {
		sh := shaders[st.name]
		p := pipeline.NewPipeline(sh.Key(), pipeline.PipelineTypeCompute, pipeline.WithComputeShader(sh))
		if err := s.r.RegisterPipelines(p); err != nil {
			panic(fmt.Sprintf("scene: failed to register physics pipeline %q: %v", st.name, err))
		}
		ph.SetPipelineKey(st.name, p.PipelineKey())
	}

	// Register the bone_particle_update pipeline separately. Its BGP is created
	// per-group in createBoneParticleUpdateGroup because it requires buffers from
	// both the physics handler and a specific Animator.
	{
		boneUpdateShader := shader.NewShader("physics_bone_update", shader.ShaderTypeCompute,
			"engine/physics/assets/bone-particle-update.wgsl", shader.WithInjections(s.injections))
		boneUpdatePipe := pipeline.NewPipeline(boneUpdateShader.Key(), pipeline.PipelineTypeCompute,
			pipeline.WithComputeShader(boneUpdateShader))
		if err := s.r.RegisterPipelines(boneUpdatePipe); err != nil {
			panic(fmt.Sprintf("scene: failed to register bone_update pipeline: %v", err))
		}
		ph.SetPipelineKey("bone_update", boneUpdatePipe.PipelineKey())
	}

	// Register the mesh collider skin and refit compute pipelines separately. Their
	// BGPs are created per-collider in createMeshColliderUpdateGroup because they
	// require buffers from both the physics handler and a specific Animator.
	{
		colliderSkinShader := shader.NewShader("physics_collider_skin", shader.ShaderTypeCompute,
			"engine/physics/assets/mesh-collider-skin.wgsl", shader.WithInjections(s.injections))
		colliderSkinPipe := pipeline.NewPipeline(colliderSkinShader.Key(), pipeline.PipelineTypeCompute,
			pipeline.WithComputeShader(colliderSkinShader))
		if err := s.r.RegisterPipelines(colliderSkinPipe); err != nil {
			panic(fmt.Sprintf("scene: failed to register collider_skin pipeline: %v", err))
		}
		ph.SetPipelineKey("collider_skin", colliderSkinPipe.PipelineKey())

		colliderRefitShader := shader.NewShader("physics_collider_refit", shader.ShaderTypeCompute,
			"engine/physics/assets/mesh-collider-refit.wgsl", shader.WithInjections(s.injections))
		colliderRefitPipe := pipeline.NewPipeline(colliderRefitShader.Key(), pipeline.PipelineTypeCompute,
			pipeline.WithComputeShader(colliderRefitShader))
		if err := s.r.RegisterPipelines(colliderRefitPipe); err != nil {
			panic(fmt.Sprintf("scene: failed to register collider_refit pipeline: %v", err))
		}
		ph.SetPipelineKey("collider_refit", colliderRefitPipe.PipelineKey())
	}

	// Register the skeletal physics sync pipeline separately. Skeletal animators
	// keep per-instance model matrices in the animator's model_data buffer (binding
	// 6 of the skeletal compute BGP), not the simple animator's AnimationData
	// layout written by the default sync shader.
	{
		syncSkeletalShader := shader.NewShader("physics_sync_skeletal", shader.ShaderTypeCompute,
			"engine/physics/assets/physics-sync-skeletal.wgsl", shader.WithInjections(s.injections))
		syncSkeletalPipe := pipeline.NewPipeline(syncSkeletalShader.Key(), pipeline.PipelineTypeCompute,
			pipeline.WithComputeShader(syncSkeletalShader))
		if err := s.r.RegisterPipelines(syncSkeletalPipe); err != nil {
			panic(fmt.Sprintf("scene: failed to register sync_skeletal pipeline: %v", err))
		}
		ph.SetPipelineKey("sync_skeletal", syncSkeletalPipe.PipelineKey())
	}

	// Create a staging buffer for GPU→CPU readback of body positions and quaternions.
	// Sized for the full body buffer so any number of bodies up to maxBodies can be read back.
	stagingSize := maxBodies * uint64((&physics.GPUBody{}).Size())
	stagingBuf := s.r.CreateBuffer("physics_staging", stagingSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	ph.SetStagingBuffer(stagingBuf)

	// Create a staging buffer for collision contact readback when collision events
	// are enabled via WithCollisionEvents: a 16-byte header (record count) followed
	// by capacity × 48-byte GPUContact records.
	if s.collisionEventsEnabled {
		collisionStagingSize := 16 + uint64(ph.CollisionRecordCapacity())*uint64((&physics.GPUContact{}).Size())
		collisionStagingBuf := s.r.CreateBuffer("physics_collision_staging", collisionStagingSize, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
		ph.SetCollisionStagingBuffer(collisionStagingBuf)
	}
}

// initFluid creates GPU buffers, bind groups, and compute pipelines for the
// fluid PBF solver. Called lazily on the first PrepareCompute after a fluid
// handler is attached so staged AddParticles writes have a destination buffer.
// Follows the same InitBindGroup + shared buffer + pipeline registration
// pattern used by initPhysics. All fluid shaders use the canonical binding
// indices directly, so no per-stage binding remapping is required.
func (s *scene) initFluid() {
	s.buildInjectionMap()
	fl := s.fluidHandler

	type stageEntry struct {
		name string
		path string
	}

	stages := []stageEntry{
		{"spawn", "engine/physics/fluid/assets/fluid-spawn.wgsl"},
		{"dispatch_args", "engine/physics/fluid/assets/fluid-dispatch-args.wgsl"},
		{"predict", "engine/physics/fluid/assets/fluid-predict.wgsl"},
		{"grid_clear", "engine/physics/fluid/assets/fluid-grid-clear.wgsl"},
		{"grid_count", "engine/physics/fluid/assets/fluid-grid-count.wgsl"},
		{"grid_scan", "engine/physics/fluid/assets/fluid-grid-scan.wgsl"},
		{"grid_block_offsets", "engine/physics/fluid/assets/fluid-grid-block-offsets.wgsl"},
		{"grid_finalize", "engine/physics/fluid/assets/fluid-grid-finalize.wgsl"},
		{"grid_scatter", "engine/physics/fluid/assets/fluid-grid-scatter.wgsl"},
		{"neighbor_build", "engine/physics/fluid/assets/fluid-neighbor-build.wgsl"},
		{"density", "engine/physics/fluid/assets/fluid-density.wgsl"},
		{"correct", "engine/physics/fluid/assets/fluid-correct.wgsl"},
		{"apply_correct", "engine/physics/fluid/assets/fluid-apply-correct.wgsl"},
		{"velocity", "engine/physics/fluid/assets/fluid-velocity.wgsl"},
		{"wave_inject", "engine/physics/fluid/assets/fluid-wave-inject.wgsl"},
		{"boundary", "engine/physics/fluid/assets/fluid-boundary.wgsl"},
		{"despawn", "engine/physics/fluid/assets/fluid-despawn.wgsl"},
		{"wave_step", "engine/physics/fluid/assets/fluid-wave-step.wgsl"},
		{"surface_bounds_reset", "engine/physics/fluid/assets/fluid-surface-bounds-reset.wgsl"},
		{"surface_bounds_reduce", "engine/physics/fluid/assets/fluid-surface-bounds-reduce.wgsl"},
		{"surface_density", "engine/physics/fluid/assets/fluid-surface-density.wgsl"},
		{"surface_smooth_x", "engine/physics/fluid/assets/fluid-surface-smooth-x.wgsl"},
		{"surface_smooth", "engine/physics/fluid/assets/fluid-surface-smooth.wgsl"},
		{"surface_gradient", "engine/physics/fluid/assets/fluid-surface-gradient.wgsl"},
		{"surface_mesh", "engine/physics/fluid/assets/fluid-surface-mesh.wgsl"},
		{"surface_mesh_finalize", "engine/physics/fluid/assets/fluid-surface-mesh-finalize.wgsl"},
	}
	if s.physicsHandler != nil {
		stages = append(stages, stageEntry{"coupling", "engine/physics/fluid/assets/fluid-coupling.wgsl"})
	}

	shaders := make(map[string]shader.Shader, len(stages))
	for _, st := range stages {
		shaders[st.name] = shader.NewShader("fluid_"+st.name, shader.ShaderTypeCompute, st.path, shader.WithInjections(s.injections))
	}

	// minSampleBytes enforces a minimum of one sample (4 bytes) for sample-based
	// bindings whose sample count may legitimately be 0.
	minSampleBytes := func(samples int) uint64 {
		if samples < 1 {
			samples = 1
		}
		return uint64(samples) * 4
	}

	// createFluidBuffer creates an individual shared fluid buffer with the given
	// usage (always OR'd with CopyDst so staged writes can upload to it) and
	// registers it on the shared provider at the given binding.
	createFluidBuffer := func(binding int, size uint64, usage wgpu.BufferUsage) {
		if size < 4 {
			size = 4
		}
		buf := s.r.CreateBuffer(fmt.Sprintf("fluid_buffer_%d", binding), size, usage|wgpu.BufferUsageCopyDst)
		fl.Buffers().SetBuffer(binding, buf)
	}

	// Create every fluid-owned canonical buffer explicitly rather than building a
	// single union bind group layout across all stages. A union layout would
	// contain 17 storage buffers and exceed the per-stage storage buffer limit
	// (8). Each buffer is created independently and later wired into each stage's
	// bind group by binding index. External physics bindings (18 and 19) are
	// intentionally not created here.
	createFluidBuffer(fluid.BindingParticles, uint64(fl.MaxParticles())*uint64((&fluid.GPUFluidParticle{}).Size()), wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingGlobals, uint64((&fluid.GPUFluidGlobals{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingFluidTuningParams, uint64((&fluid.GPUFluidTuningParams{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingGridParams, uint64((&fluid.GPUFluidGridParams{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingGridCounts, uint64(fl.MaxGridCells())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingGridStart, uint64(fl.MaxGridCells())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingGridCursor, uint64(fl.MaxGridCells())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSortedIndices, uint64(fl.MaxParticles())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingDeltaPos, uint64(fl.MaxParticles())*16, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingGridBlockSums, uint64((fl.MaxGridCells()+255)/256)*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingStaticSDF, minSampleBytes(fl.StaticSDFSampleCount()), wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingStaticSDFParams, uint64((&fluid.GPUFluidSDFParams{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingHeightmap, minSampleBytes(fl.HeightmapSampleCount()), wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingHeightmapParams, uint64((&fluid.GPUFluidHeightmapParams{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingSources, uint64(fl.MaxSources())*uint64((&fluid.GPUFluidSource{}).Size()), wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingFreeList, uint64(fl.MaxParticles())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingLifecycleCounters, 16, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingBodySDFHeaders, uint64(fl.MaxFluidBodies())*uint64((&fluid.GPUFluidBodySDFHeader{}).Size()), wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingBodySDFAtlas, minSampleBytes(fl.BodySDFAtlasSampleCount()), wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceParams, uint64((&fluid.GPUFluidSurfaceParams{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingSurfaceDensity, minSampleBytes(fl.SurfaceNodeCount()), wgpu.BufferUsageStorage)
	surfaceNodeCount := fl.SurfaceNodeCount()
	if surfaceNodeCount < 1 {
		surfaceNodeCount = 1
	}
	createFluidBuffer(fluid.BindingSurfaceGradients, uint64(surfaceNodeCount)*16, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceSmoothedDensity, uint64(surfaceNodeCount)*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceVertices, uint64(fl.MaxSurfaceVertices())*64, wgpu.BufferUsageStorage|wgpu.BufferUsageVertex)
	createFluidBuffer(fluid.BindingSurfaceIndirect, 20, wgpu.BufferUsageStorage|wgpu.BufferUsageIndirect)
	createFluidBuffer(fluid.BindingGhostFraction, uint64(fl.MaxParticles())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingDispatchArgs, 16, wgpu.BufferUsageStorage|wgpu.BufferUsageIndirect)
	createFluidBuffer(fluid.BindingNeighborList, uint64(fl.MaxParticles())*uint64(fluid.NeighborListCapacity)*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingNeighborCounts, uint64(fl.MaxParticles())*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceWaveState, uint64(fluid.MaxSurfaceWaveCells)*3*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceWaveParams, uint64((&fluid.GPUFluidWaveParams{}).Size()), wgpu.BufferUsageUniform)
	createFluidBuffer(fluid.BindingSurfaceWaveImpulse, uint64(fluid.MaxSurfaceWaveCells)*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceBounds, 32, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceMask, uint64(surfaceNodeCount)*4, wgpu.BufferUsageStorage)
	createFluidBuffer(fluid.BindingSurfaceIndirectAir, 20, wgpu.BufferUsageStorage|wgpu.BufferUsageIndirect)

	// Zero-initialize the wave state and impulse buffers. GPU buffers are not
	// guaranteed initialized; garbage in the first rotation produced excessive
	// rendering cost before the first wave step wrote valid height data.
	waveStateBuf := fl.Buffers().Buffer(fluid.BindingSurfaceWaveState)
	s.r.WriteRawBuffer(waveStateBuf, 0, make([]byte, uint64(fluid.MaxSurfaceWaveCells)*3*4))
	waveImpulseBuf := fl.Buffers().Buffer(fluid.BindingSurfaceWaveImpulse)
	s.r.WriteRawBuffer(waveImpulseBuf, 0, make([]byte, uint64(fluid.MaxSurfaceWaveCells)*4))

	// Zero-initialize the tuning uniform so a skipped default tuning write (all
	// values zero) still reads zeros on the GPU. The fluid solver only stages a
	// tuning upload when at least one tuning value is nonzero.
	tuningBuf := fl.Buffers().Buffer(fluid.BindingFluidTuningParams)
	s.r.WriteRawBuffer(tuningBuf, 0, make([]byte, uint64((&fluid.GPUFluidTuningParams{}).Size())))

	// Configure the fluid surface mesh provider. The surface_density and
	// surface_mesh compute stages write vertices into the surface vertex buffer
	// and the indirect draw args consumed by the lit render pipeline. The index
	// buffer is an identity sequence (0..MaxSurfaceVertices-1) so the compute
	// stages can drive draws purely through IndexCount.
	vertexBuf := fl.Buffers().Buffer(fluid.BindingSurfaceVertices)
	indexBuf := s.r.CreateBuffer("fluid_surface_indices", uint64(fl.MaxSurfaceVertices())*4, wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst)
	indexData := make([]byte, fl.MaxSurfaceVertices()*4)
	for i := 0; i < fl.MaxSurfaceVertices(); i++ {
		binary.LittleEndian.PutUint32(indexData[i*4:(i+1)*4], uint32(i))
	}
	s.r.WriteRawBuffer(indexBuf, 0, indexData)

	meshProvider := fl.SurfaceMeshProvider()
	meshProvider.SetVertexBuffer(vertexBuf)
	meshProvider.SetIndexBuffer(indexBuf)
	meshProvider.SetIndexCount(fl.MaxSurfaceVertices())

	// Zero the indirect draw args for both buckets. After reset the pool and air
	// draws are empty (IndexCount = 0, InstanceCount = 0) until the
	// surface_mesh/finalize dispatch fills them.
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: fl.Buffers(), Binding: fluid.BindingSurfaceIndirect, Offset: 0, Data: make([]byte, 20)},
		{Provider: fl.Buffers(), Binding: fluid.BindingSurfaceIndirectAir, Offset: 0, Data: make([]byte, 20)},
	})

	// Create the fluid surface identity instance bind group for the lit vertex
	// shader's group 1 (instance data). The mesh renders with an identity model
	// matrix and zero instance flags.
	fluidLitVert := shader.NewShader("fluid_surface_vert", shader.ShaderTypeVertex, "engine/light/assets/lit-vert.wgsl", shader.WithInjections(s.injections))
	instanceBGP := bind_group_provider.NewBindGroupProvider("fluid_surface_instance")
	if err := s.r.InitBindGroup(instanceBGP, fluidLitVert.BindGroupLayoutDescriptor(1), nil, map[int]uint64{0: uint64((&animator.GPUInstanceData{}).Size())}); err != nil {
		panic(fmt.Sprintf("scene: failed to init fluid surface instance BGP: %v", err))
	}
	instanceData := animator.GPUInstanceData{Model: [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}
	s.r.WriteRawBuffer(instanceBGP.Buffer(0), 0, instanceData.Marshal())
	s.fluidSurfaceInstanceBGP = instanceBGP

	// Create the fluid surface identity shadow bind group for the shadow depth
	// vertex shader's group 1 (animation data). The mesh renders with unit scale
	// and zero rotation/translation in the shadow pass.
	fluidShadowVert := shader.NewShader("fluid_surface_shadow_vert", shader.ShaderTypeVertex, "engine/light/assets/shadow-depth-vert.wgsl", shader.WithInjections(s.injections))
	shadowBGP := bind_group_provider.NewBindGroupProvider("fluid_surface_shadow_instance")
	if err := s.r.InitBindGroup(shadowBGP, fluidShadowVert.BindGroupLayoutDescriptor(1), nil, map[int]uint64{0: uint64((&animator.GPUAnimationData{}).Size())}); err != nil {
		panic(fmt.Sprintf("scene: failed to init fluid surface shadow BGP: %v", err))
	}
	shadowData := animator.GPUAnimationData{Scale: [3]float32{1, 1, 1}}
	s.r.WriteRawBuffer(shadowBGP.Buffer(0), 0, shadowData.Marshal())
	s.fluidSurfaceShadowBGP = shadowBGP

	fluidShadowDepthVert := shader.NewShader("fluid_surface_shadow_depth_vert", shader.ShaderTypeVertex, "engine/light/assets/shadow-depth-fluid-vert.wgsl", shader.WithInjections(s.injections))
	fluidShadowPipe := pipeline.NewPipeline("fluid_surface_shadow_depth", pipeline.PipelineTypeRender,
		pipeline.WithVertexShader(fluidShadowDepthVert),
		pipeline.WithCullMode(wgpu.CullModeNone),
	)
	if err := s.r.RegisterShadowDepthPipeline(fluidShadowPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register fluid surface shadow depth pipeline: %v", err))
	}
	s.fluidSurfaceShadowKey = fluidShadowPipe.PipelineKey()

	// Create the fluid surface water material and register the lit render pipeline.
	fluidLitFrag := shader.NewShader("fluid_surface_frag", shader.ShaderTypeFragment, "engine/light/assets/lit-frag-csm.wgsl", shader.WithInjections(s.injections))
	s.initFluidRefractionTextures()

	// The wave overlay pool level, when configured, splits the translucent fluid
	// forward draw into two layered passes: body/pool fragments below the split
	// render first, then air/droplet fragments at/above it composite over them in
	// a deterministic order.
	var fluidSplitY float32
	if levelProvider, ok := fl.(interface{ SurfaceWaveLevel() float32 }); ok {
		if level := levelProvider.SurfaceWaveLevel(); level > 0 {
			fluidSplitY = level + 0.5
		}
	}

	waterMat := material.NewMaterial(
		material.WithName("fluid_surface"),
		material.WithPipelineKey("fluid_surface_lit"),
		material.WithRoughness(0.15),
		material.WithMetallic(0.0),
	)
	if err := s.initMaterialGPU(waterMat, fluidLitFrag, "fluid_surface_material"); err != nil {
		panic(fmt.Sprintf("scene: failed to init fluid surface material: %v", err))
	}
	// The fluid surface opts out of screen-space contact shadows, which
	// self-occlude on curved fluid surfaces; fluid self-shadowing is handled
	// by the dedicated shadow caster depth bias pipeline. It also opts out of
	// screen-space reflections, which otherwise sample the fluid G-Buffer and
	// produce cell-grid artifacts.
	// Fluid uses a cell-sized marching-tetrahedra shadow caster, so its
	// receiving sample needs a full normal offset even at head-on sun angles
	// (the shader's default max(1 - NdotL, 0) floor is zero when NdotL ~ 1).
	// This suppresses cell-facet self-shadow acne on deforming surfaces while
	// keeping the fluid as a normal CSM caster for other objects.
	fluidMatParams := material.GPUMaterialParams{
		AlphaCutoff:           waterMat.AlphaCutoff(),
		ShadowNormalBiasScale: 1.5,
		ContactShadowExcluded: 1.0,
		ShadowNormalBiasFloor: 1.0,
		SSRExcluded:           1.0,
		FluidSurface:          1.0,
		FluidClipMin:          -1e9,
		FluidClipMax:          1e9,
		BaseColor:             waterMat.BaseColor(),
		Metallic:              waterMat.Metallic(),
		Roughness:             waterMat.Roughness(),
		UseMRTexture:          0,
	}
	if fluidSplitY > 0 {
		fluidMatParams.FluidClipMax = fluidSplitY
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{{
		Provider: waterMat.BindGroupProvider(),
		Binding:  6,
		Offset:   0,
		Data:     fluidMatParams.Marshal(),
	}})
	fluidLitPipeline := pipeline.NewPipeline(waterMat.PipelineKey(), pipeline.PipelineTypeRender,
		pipeline.WithVertexShader(fluidLitVert),
		pipeline.WithFragmentShader(fluidLitFrag),
		pipeline.WithBlendEnabled(true),
		pipeline.WithDepthWriteEnabled(false),
		pipeline.WithDepthCompare(wgpu.CompareFunctionEqual),
		pipeline.WithCullMode(wgpu.CullModeBack))
	if err := s.r.RegisterPipelines(fluidLitPipeline); err != nil {
		panic(fmt.Sprintf("scene: failed to register fluid surface lit pipeline: %v", err))
	}
	s.fluidSurfaceMaterial = waterMat
	s.fluidSurfaceLitKey = waterMat.PipelineKey()

	// The air/droplet pass reuses the same lit pipeline (and therefore the same
	// pipeline key) but clips fragments to at/above the split Y so the falling
	// droplet and airborne splashes blend over the already-rendered pool.
	if fluidSplitY > 0 {
		airMat := material.NewMaterial(
			material.WithName("fluid_surface_air"),
			material.WithPipelineKey("fluid_surface_lit"),
			material.WithRoughness(0.15),
			material.WithMetallic(0.0),
		)
		if err := s.initMaterialGPU(airMat, fluidLitFrag, "fluid_surface_air_material"); err != nil {
			panic(fmt.Sprintf("scene: failed to init fluid surface air material: %v", err))
		}
		airMatParams := material.GPUMaterialParams{
			AlphaCutoff:           airMat.AlphaCutoff(),
			ShadowNormalBiasScale: 1.5,
			ContactShadowExcluded: 1.0,
			ShadowNormalBiasFloor: 1.0,
			SSRExcluded:           1.0,
			FluidSurface:          2.0,
			FluidClipMin:          fluidSplitY,
			FluidClipMax:          1e9,
			BaseColor:             airMat.BaseColor(),
			Metallic:              airMat.Metallic(),
			Roughness:             airMat.Roughness(),
			UseMRTexture:          0,
		}
		s.r.WriteBuffers([]bind_group_provider.BufferWrite{{
			Provider: airMat.BindGroupProvider(),
			Binding:  6,
			Offset:   0,
			Data:     airMatParams.Marshal(),
		}})
		s.fluidSurfaceAirMaterial = airMat
	}

	// Register the per-bucket fluid depth prepass. The pool/air split is a
	// height split and cannot order overlapping surfaces that fall in the same
	// bucket, so the prepass writes the nearest depth for each bucket (Less,
	// depth write) and the blended color pass then matches that depth exactly
	// (Equal, no depth write) to avoid double-blending in arbitrary triangle
	// order. Pool and air each get their own prepass draw so the layer order is
	// preserved: pool color renders before air color.
	fluidPrepassVert := shader.NewShader("fluid_surface_depth_prepass_vert", shader.ShaderTypeVertex, "engine/light/assets/fluid-depth-prepass-vert.wgsl", shader.WithInjections(s.injections))
	fluidPrepassFrag := shader.NewShader("fluid_surface_depth_prepass_frag", shader.ShaderTypeFragment, "engine/light/assets/fluid-depth-prepass-frag.wgsl", shader.WithInjections(s.injections))
	fluidPrepassPipe := pipeline.NewPipeline("fluid_surface_depth_prepass", pipeline.PipelineTypeRender,
		pipeline.WithVertexShader(fluidPrepassVert),
		pipeline.WithFragmentShader(fluidPrepassFrag),
		pipeline.WithDepthWriteEnabled(true),
		pipeline.WithDepthCompare(wgpu.CompareFunctionLess),
		pipeline.WithCullMode(wgpu.CullModeBack),
		pipeline.WithWriteMask(wgpu.ColorWriteMaskNone))
	if err := s.r.RegisterPipelines(fluidPrepassPipe); err != nil {
		panic(fmt.Sprintf("scene: failed to register fluid surface depth prepass pipeline: %v", err))
	}
	s.fluidSurfacePrepassKey = fluidPrepassPipe.PipelineKey()

	// Prepass material bind groups contain only the material params uniform
	// (binding 6), sharing the existing material parameter buffers.
	prepassDesc := fluidPrepassFrag.BindGroupLayoutDescriptor(2)
	poolPrepassBGP := bind_group_provider.NewBindGroupProvider("fluid_surface_prepass_pool_material")
	poolPrepassBGP.SetBuffer(6, waterMat.BindGroupProvider().Buffer(6))
	if err := s.r.InitBindGroup(poolPrepassBGP, prepassDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init fluid pool prepass material BGP: %v", err))
	}
	s.fluidSurfacePrepassPoolBGP = poolPrepassBGP

	if s.fluidSurfaceAirMaterial != nil {
		airPrepassBGP := bind_group_provider.NewBindGroupProvider("fluid_surface_prepass_air_material")
		airPrepassBGP.SetBuffer(6, s.fluidSurfaceAirMaterial.BindGroupProvider().Buffer(6))
		if err := s.r.InitBindGroup(airPrepassBGP, prepassDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init fluid air prepass material BGP: %v", err))
		}
		s.fluidSurfacePrepassAirBGP = airPrepassBGP
	}

	// Wire the shared fluid buffers from the buffers BGP into each per-stage BGP
	// and create the bind groups. InitBindGroup skips buffer creation for
	// bindings that already have a buffer set via SetBuffer. The spawn and
	// coupling stages reference external physics buffers (rigid bodies and
	// particles); when the physics handler is absent a dummy buffer is created
	// via stage size overrides so the bind group layout stays valid.
	ph := s.physicsHandler
	for _, st := range stages {
		sh := shaders[st.name]
		bgp := fl.Bgp(st.name)
		desc := sh.BindGroupLayoutDescriptor(0)
		var stageSizeOverrides map[int]uint64
		for _, entry := range desc.Entries {
			switch int(entry.Binding) {
			case fluid.BindingRigidBodies:
				if ph != nil && ph.Buffers().Buffer(0) != nil {
					bgp.SetBuffer(int(entry.Binding), ph.Buffers().Buffer(0))
				} else {
					if stageSizeOverrides == nil {
						stageSizeOverrides = make(map[int]uint64)
					}
					stageSizeOverrides[int(entry.Binding)] = uint64((&physics.GPUBody{}).Size())
				}
			case fluid.BindingRigidParticles:
				if ph != nil && ph.Buffers().Buffer(1) != nil {
					bgp.SetBuffer(int(entry.Binding), ph.Buffers().Buffer(1))
				} else {
					if stageSizeOverrides == nil {
						stageSizeOverrides = make(map[int]uint64)
					}
					stageSizeOverrides[int(entry.Binding)] = uint64((&physics.GPUParticle{}).Size())
				}
			default:
				bgp.SetBuffer(int(entry.Binding), fl.Buffers().Buffer(int(entry.Binding)))
			}
		}
		if err := s.r.InitBindGroup(bgp, desc, nil, stageSizeOverrides); err != nil {
			panic(fmt.Sprintf("scene: failed to init fluid BGP %q: %v", st.name, err))
		}
	}

	// Register compute pipelines and store their keys on the fluid handler.
	for _, st := range stages {
		sh := shaders[st.name]
		p := pipeline.NewPipeline(sh.Key(), pipeline.PipelineTypeCompute, pipeline.WithComputeShader(sh))
		if err := s.r.RegisterPipelines(p); err != nil {
			panic(fmt.Sprintf("scene: failed to register fluid pipeline %q: %v", st.name, err))
		}
		fl.SetPipelineKey(st.name, p.PipelineKey())
	}

	// Rebind the lit SSAO group to the fluid surface gradient field and surface
	// grid params so the forward lighting fragment shader can evaluate a smooth
	// per-pixel normal for fluid fragments. The group was first created with
	// fallback buffers by initSSAOLitBindGroup before fluid resources existed.
	if s.lightHandler != nil {
		if ssaoLitBGP := s.lightHandler.Bgp("ssao_lit"); ssaoLitBGP != nil {
			ssaoLitBGP.SetBuffer(2, fl.Buffers().Buffer(fluid.BindingSurfaceGradients))
			ssaoLitBGP.SetBuffer(3, fl.Buffers().Buffer(fluid.BindingSurfaceParams))
			ssaoLitBGP.SetTextureView(4, s.fluidRefractionColorView)
			ssaoLitBGP.SetTextureView(5, s.fluidRefractionDepthView)
			desc := fluidLitFrag.BindGroupLayoutDescriptor(6)
			if err := s.r.InitBindGroup(ssaoLitBGP, desc, nil, nil); err != nil {
				panic(fmt.Sprintf("scene: failed to rebind fluid SSAO lit bind group: %v", err))
			}
		}
	}

	s.fluidInitialized = true
}

// initFluidField creates GPU buffers, bind groups, and compute pipelines for
// the far-field shallow-water field solver. Called lazily on the first
// PrepareCompute after a fluid field handler is attached and the local fluid
// surface render pipeline is ready, so the staged initial state and globals
// have a destination buffer. The far-field surface reuses the local fluid lit
// and depth-prepass render pipelines with FluidSurface mode 3.
func (s *scene) initFluidField() {
	s.buildInjectionMap()

	// The far-field surface reuses the local fluid render pipelines and
	// instance bind group; return without initializing when they are not ready
	// so this retries after the fluid handler initializes.
	if s.fluidSurfaceLitKey == "" || s.fluidSurfaceInstanceBGP == nil || s.fluidSurfacePrepassKey == "" {
		return
	}
	ff := s.fluidFieldHandler
	if ff == nil {
		return
	}

	// createFluidFieldBuffer creates an individual shared fluid-field buffer
	// with the given usage (always OR'd with CopyDst so staged writes can
	// upload to it) and registers it on the shared provider at the given
	// binding.
	createFluidFieldBuffer := func(binding int, size uint64, usage wgpu.BufferUsage) {
		if size < 4 {
			size = 4
		}
		buf := s.r.CreateBuffer(fmt.Sprintf("fluid_field_buffer_%d", binding), size, usage|wgpu.BufferUsageCopyDst)
		ff.Buffers().SetBuffer(binding, buf)
	}

	createFluidFieldBuffer(fluid.BindingFluidFieldState, uint64(ff.CellCount())*2*16, wgpu.BufferUsageStorage)
	createFluidFieldBuffer(fluid.BindingFluidFieldGlobals, uint64((&fluid.GPUFluidFieldGlobals{}).Size()), wgpu.BufferUsageUniform)
	createFluidFieldBuffer(fluid.BindingFluidFieldVertices, uint64(ff.RenderVertexCount())*64, wgpu.BufferUsageStorage|wgpu.BufferUsageVertex)

	// Configure the fluid-field render mesh provider. The mesh_update compute
	// stage writes vertices into the vertex buffer; the index buffer is a static
	// triangle grid over the render cells so the mesh can be drawn directly.
	vertexBuf := ff.Buffers().Buffer(fluid.BindingFluidFieldVertices)
	indexBuf := s.r.CreateBuffer("fluid_field_indices", uint64(ff.RenderIndexCount())*4, wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst)
	renderNodesX := ff.RenderCellsX() + 1
	renderNodesZ := ff.RenderCellsZ() + 1
	indexData := make([]byte, ff.RenderIndexCount()*4)
	idx := 0
	for iz := 0; iz < renderNodesZ-1; iz++ {
		for ix := 0; ix < renderNodesX-1; ix++ {
			v00 := uint32(iz*renderNodesX + ix)
			v10 := v00 + 1
			v01 := v00 + uint32(renderNodesX)
			v11 := v01 + 1
			binary.LittleEndian.PutUint32(indexData[idx*4:(idx+1)*4], v00)
			idx++
			binary.LittleEndian.PutUint32(indexData[idx*4:(idx+1)*4], v01)
			idx++
			binary.LittleEndian.PutUint32(indexData[idx*4:(idx+1)*4], v10)
			idx++
			binary.LittleEndian.PutUint32(indexData[idx*4:(idx+1)*4], v10)
			idx++
			binary.LittleEndian.PutUint32(indexData[idx*4:(idx+1)*4], v01)
			idx++
			binary.LittleEndian.PutUint32(indexData[idx*4:(idx+1)*4], v11)
			idx++
		}
	}
	s.r.WriteRawBuffer(indexBuf, 0, indexData)

	meshProvider := ff.MeshProvider()
	meshProvider.SetVertexBuffer(vertexBuf)
	meshProvider.SetIndexBuffer(indexBuf)
	meshProvider.SetIndexCount(ff.RenderIndexCount())

	// Drain and upload the initial staged fluid-field writes (initial state and
	// globals) so the first dispatch reads valid data.
	if writes := ff.StagedWriteData(); len(writes) > 0 {
		s.r.WriteBuffers(writes)
	}

	// Create the shallow-water step and mesh update compute pipelines. Both
	// stages share the fluid-field state/globals buffers; the mesh stage also
	// writes the render vertex buffer at binding 2.
	type stageEntry struct {
		name string
		path string
	}
	stages := []stageEntry{
		{"swe_step", "engine/physics/fluid/assets/fluid-field-swe-step.wgsl"},
		{"mesh_update", "engine/physics/fluid/assets/fluid-field-mesh.wgsl"},
	}
	shaders := make(map[string]shader.Shader, len(stages))
	for _, st := range stages {
		shaders[st.name] = shader.NewShader("fluid_field_"+st.name, shader.ShaderTypeCompute, st.path, shader.WithInjections(s.injections))
	}
	for _, st := range stages {
		sh := shaders[st.name]
		bgp := ff.Bgp(st.name)
		desc := sh.BindGroupLayoutDescriptor(0)
		for _, entry := range desc.Entries {
			bgp.SetBuffer(int(entry.Binding), ff.Buffers().Buffer(int(entry.Binding)))
		}
		if err := s.r.InitBindGroup(bgp, desc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init fluid field BGP %q: %v", st.name, err))
		}
	}
	for _, st := range stages {
		sh := shaders[st.name]
		p := pipeline.NewPipeline(sh.Key(), pipeline.PipelineTypeCompute, pipeline.WithComputeShader(sh))
		if err := s.r.RegisterPipelines(p); err != nil {
			panic(fmt.Sprintf("scene: failed to register fluid field pipeline %q: %v", st.name, err))
		}
		ff.SetPipelineKey(st.name, p.PipelineKey())
	}

	// Create the far-field fluid material reusing the local fluid lit pipeline
	// key. FluidSurface mode 3 selects the far-field branch in lit-frag-csm.wgsl,
	// which keeps the vertex normal and per-vertex color/opacity and is never
	// clipped by the local fluid wave-level split.
	fluidLitFrag := shader.NewShader("fluid_field_surface_frag", shader.ShaderTypeFragment, "engine/light/assets/lit-frag-csm.wgsl", shader.WithInjections(s.injections))
	fluidMat := material.NewMaterial(
		material.WithName("fluid_field_surface"),
		material.WithPipelineKey(s.fluidSurfaceLitKey),
		// The heightfield has no resolved high-frequency ripples, so higher
		// roughness avoids a blown-out mirror sun glint and spreads specular
		// over the waves.
		material.WithRoughness(0.34),
		material.WithMetallic(0.0),
	)
	if err := s.initMaterialGPU(fluidMat, fluidLitFrag, "fluid_field_material"); err != nil {
		panic(fmt.Sprintf("scene: failed to init fluid field surface material: %v", err))
	}
	// The far-field surface opts out of screen-space contact shadows and SSR,
	// matching the local fluid surface, and uses FluidSurface mode 3 with the
	// full Y range so it is never clipped by local wave-level splits.
	fluidMatParams := material.GPUMaterialParams{
		AlphaCutoff:           fluidMat.AlphaCutoff(),
		ShadowNormalBiasScale: 1.5,
		ContactShadowExcluded: 1.0,
		ShadowNormalBiasFloor: 1.0,
		SSRExcluded:           1.0,
		FluidSurface:          3.0,
		FluidClipMin:          -1e9,
		FluidClipMax:          1e9,
		BaseColor:             fluidMat.BaseColor(),
		Metallic:              fluidMat.Metallic(),
		Roughness:             fluidMat.Roughness(),
		UseMRTexture:          0,
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{{
		Provider: fluidMat.BindGroupProvider(),
		Binding:  6,
		Offset:   0,
		Data:     fluidMatParams.Marshal(),
	}})

	// Prepass material bind group contains only the material params uniform
	// (binding 6), sharing the far-field fluid material parameter buffer.
	fluidFieldPrepassFrag := shader.NewShader("fluid_field_surface_depth_prepass_frag", shader.ShaderTypeFragment, "engine/light/assets/fluid-depth-prepass-frag.wgsl", shader.WithInjections(s.injections))
	fluidFieldPrepassBGP := bind_group_provider.NewBindGroupProvider("fluid_field_prepass_material")
	fluidFieldPrepassBGP.SetBuffer(6, fluidMat.BindGroupProvider().Buffer(6))
	if err := s.r.InitBindGroup(fluidFieldPrepassBGP, fluidFieldPrepassFrag.BindGroupLayoutDescriptor(2), nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init fluid field prepass material BGP: %v", err))
	}

	s.fluidFieldMaterial = fluidMat
	s.fluidFieldPrepassBGP = fluidFieldPrepassBGP
	s.fluidFieldInitialized = true
}

// dispatchFluidField advances the far-field shallow-water field by one fixed
// timestep and dispatches its compute stages. The shallow-water step runs only
// when at least one substep accumulated; the mesh update stage always runs so
// the render mesh reflects the latest state.
//
// Parameters:
//   - deltaTime: elapsed time since the last frame in seconds
func (s *scene) dispatchFluidField(deltaTime float32) {
	ff := s.fluidFieldHandler
	if ff == nil || !s.fluidFieldInitialized {
		return
	}

	fixedDt := float32(1.0 / 60.0)
	if s.physicsHandler != nil {
		if dt := s.physicsHandler.FixedDt(); dt > 0 {
			fixedDt = dt
		}
	}

	s.fluidFieldAccumulator += deltaTime
	const maxSubsteps = 4
	substeps := 0
	for s.fluidFieldAccumulator >= fixedDt && substeps < maxSubsteps {
		s.fluidFieldAccumulator -= fixedDt
		substeps++
	}
	if s.fluidFieldAccumulator > fixedDt {
		s.fluidFieldAccumulator = fixedDt
	}

	if substeps > 0 {
		ff.Step(fixedDt, substeps)
	}
	if writes := ff.StagedWriteData(); len(writes) > 0 {
		s.r.WriteBuffers(writes)
	}

	// fluidFieldGroups computes the number of work groups needed to cover
	// itemCount invocations for the shader behind the given pipeline key. The
	// workgroup size is read from the parsed WGSL source, not hardcoded.
	fluidFieldGroups := func(pipeKey string, itemCount uint32) [3]uint32 {
		pipe := s.r.Pipeline(pipeKey)
		if pipe == nil {
			return [3]uint32{1, 1, 1}
		}
		shdr := pipe.Shader(shader.ShaderTypeCompute)
		if shdr == nil {
			return [3]uint32{1, 1, 1}
		}
		wgSize := shdr.WorkgroupSize()
		xSize := wgSize[0]
		if xSize == 0 {
			xSize = 1
		}
		groups := (itemCount + xSize - 1) / xSize
		if groups == 0 {
			groups = 1
		}
		return [3]uint32{groups, 1, 1}
	}

	if substeps > 0 {
		sweKey := ff.PipelineKey("swe_step")
		s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
			{PipelineKey: sweKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ff.Bgp("swe_step")}}, WorkGroupCount: fluidFieldGroups(sweKey, uint32(ff.CellCount()))},
		})
	}
	meshKey := ff.PipelineKey("mesh_update")
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: meshKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ff.Bgp("mesh_update")}}, WorkGroupCount: fluidFieldGroups(meshKey, uint32(ff.RenderVertexCount()))},
	})
}

// skeletalModelDataBinding is the binding index of the animator's model_data
// buffer in the skeletal-compute shader's compute bind group provider. Skeletal
// animators consume per-instance model matrices from model_data[instance].model
// (declared at binding 6 via the @oxy:group annotation in skeletal-compute.wgsl),
// so the skeletal physics sync shader writes transforms there instead of the
// simple animator's AnimationData buffer.
const skeletalModelDataBinding = 6

// initPhysicsSyncGroup creates a per-animator sync bind group provider for the
// physics sync shader dispatch. Each group has its own sync_map buffer (initialized
// to the 0xFFFFFFFF sentinel so the shader skips non-member bodies) and references
// the animator's buffer at binding 2 (AnimationData for simple animators, model_data
// for skeletal animators). The bodies and globals buffers are shared from the
// physics handler. Caller must hold s.mu write lock.
//
// Parameters:
//   - anim: the Animator that owns the bodies in this sync group
//
// Returns:
//   - int: the ID of the new sync group in s.physicsSyncGroup
func (s *scene) initPhysicsSyncGroup(anim animator.Animator) int {
	ph := s.physicsHandler
	currentSlot := s.r.CurrentFrameSlot()

	// Discover the AnimationData binding index from the standard simple compute shader (cached).
	if s.physicsAnimBinding < 0 {
		syncComputeShader := shader.NewShader("_sync_compute_init", shader.ShaderTypeCompute, "engine/renderer/animator/assets/simple-compute.wgsl", shader.WithInjections(s.injections))
		for _, decl := range syncComputeShader.Declarations() {
			typeArg := string(decl.Args[2])
			if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
				typeArg = strings.TrimSuffix(stripped, ">")
			}
			if shader.AnnotationArg(typeArg) == shader.AnnotationArgAnimationData {
				s.physicsAnimBinding = *decl.Binding
				break
			}
		}
	}

	// Skeletal animators keep per-instance model matrices in their model_data
	// buffer (binding 6), not the simple animator's AnimationData buffer, so
	// they use the dedicated skeletal sync pipeline and binding.
	skeletal := anim.BackendType() == animator.BackendTypeSkeletal
	syncKey := ph.PipelineKey("sync")
	animBinding := s.physicsAnimBinding
	if skeletal {
		syncKey = ph.PipelineKey("sync_skeletal")
		animBinding = skeletalModelDataBinding
	}

	if s.physicsSyncGroup == nil {
		s.physicsSyncGroup = make(map[int]bind_group_provider.BindGroupProvider)
	}
	if s.physicsSyncPipeline == nil {
		s.physicsSyncPipeline = make(map[int]string)
	}
	groupID := uint32(len(s.physicsSyncGroup))
	bgpLabel := fmt.Sprintf("physics_sync_group_%d", groupID)
	bgp := bind_group_provider.NewBindGroupProvider(bgpLabel)
	animCompute := anim.ComputeBindGroupProvider()
	syncShader := s.r.Pipeline(syncKey).Shader(shader.ShaderTypeCompute)
	syncDesc := syncShader.BindGroupLayoutDescriptor(0)
	sizeOverrides := map[int]uint64{
		1: uint64(ph.MaxBodies()) * 4,
	}

	// Initialize slot 0, letting InitBindGroup create the per-group sync_map buffer.
	animCompute.SetSlot(0)
	bgp.SetSlot(0)
	bgp.SetBuffer(0, ph.Buffers().Buffer(0))
	bgp.SetBuffer(3, ph.Buffers().Buffer(3))
	bgp.SetBuffer(2, animCompute.Buffer(animBinding))
	if err := s.r.InitBindGroup(bgp, syncDesc, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init physics sync BGP for group %d: %v", groupID, err))
	}
	syncMapBuf := bgp.Buffer(1)

	// Initialize slot 1 with the matching animator buffer while sharing the
	// same sync_map buffer so staged writes remain coherent across both slots.
	animCompute.SetSlot(1)
	bgp.SetSlot(1)
	bgp.SetBuffer(0, ph.Buffers().Buffer(0))
	bgp.SetBuffer(1, syncMapBuf)
	bgp.SetBuffer(2, animCompute.Buffer(animBinding))
	bgp.SetBuffer(3, ph.Buffers().Buffer(3))
	if err := s.r.InitBindGroup(bgp, syncDesc, nil, sizeOverrides); err != nil {
		panic(fmt.Sprintf("scene: failed to init physics sync BGP slot 1 for group %d: %v", groupID, err))
	}

	animCompute.SetSlot(currentSlot)
	bgp.SetSlot(currentSlot)

	// Initialize the sync_map buffer to all 0xFFFFFFFF (sentinel). The shader
	// checks this value and skips bodies not belonging to the group.
	sentinelData := make([]byte, ph.MaxBodies()*4)
	for i := 0; i < len(sentinelData); i += 4 {
		binary.LittleEndian.PutUint32(sentinelData[i:i+4], 0xFFFFFFFF)
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: bgp, Binding: 1, Offset: 0, Data: sentinelData},
	})

	s.physicsSyncGroup[int(groupID)] = bgp
	s.physicsSyncPipeline[int(groupID)] = syncKey
	s.physicsSyncAnimMap[anim] = int(groupID)

	return int(groupID)
}

// physDispatchGroups computes the number of work groups needed to cover
// itemCount invocations for the shader behind the given pipeline key.
// The workgroup size is read from the parsed WGSL source, not hardcoded.
//
// Parameters:
//   - pipeKey: the compute pipeline key to look up
//   - itemCount: the number of shader invocations to cover
//
// Returns:
//   - [3]uint32: the compute workgroup count (x, y, z)
func (s *scene) physDispatchGroups(pipeKey string, itemCount uint32) [3]uint32 {
	pipe := s.r.Pipeline(pipeKey)
	if pipe == nil {
		return [3]uint32{1, 1, 1}
	}
	shdr := pipe.Shader(shader.ShaderTypeCompute)
	if shdr == nil {
		return [3]uint32{1, 1, 1}
	}
	wgSize := shdr.WorkgroupSize()
	xSize := wgSize[0]
	if xSize == 0 {
		xSize = 1
	}
	groups := (itemCount + xSize - 1) / xSize
	if groups == 0 {
		groups = 1
	}
	return [3]uint32{groups, 1, 1}
}

// dispatchPhysicsSyncGroups dispatches the physics→animator sync shader for the
// registered sync groups of the requested class. Skeletal groups (pipeline key
// "sync_skeletal") are dispatched before the skeletal animator compute so the
// compute consumes the previous frame's physics body transforms (one-frame
// latency); all other groups are dispatched after the physics substeps so the
// simple animators consume this frame's transforms.
//
// Parameters:
//   - bodyCount: the number of registered physics bodies
//   - skeletal: true to dispatch only skeletal sync groups, false for all others
func (s *scene) dispatchPhysicsSyncGroups(bodyCount uint32, skeletal bool) {
	if len(s.physicsSyncGroup) == 0 || bodyCount == 0 {
		return
	}
	ph := s.physicsHandler
	if ph == nil {
		return
	}
	skeletalKey := ph.PipelineKey("sync_skeletal")
	syncDispatches := make([]renderer.ComputeDispatch, 0, len(s.physicsSyncGroup))
	wgCache := make(map[string][3]uint32, 2)
	for i := 0; i < len(s.physicsSyncGroup); i++ {
		bgp, ok := s.physicsSyncGroup[i]
		if !ok {
			continue
		}
		key := s.physicsSyncPipeline[i]
		if key == "" {
			key = ph.PipelineKey("sync")
		}
		if (key == skeletalKey) != skeletal {
			continue
		}
		wg, ok := wgCache[key]
		if !ok {
			wg = s.physDispatchGroups(key, bodyCount)
			wgCache[key] = wg
		}
		syncDispatches = append(syncDispatches, renderer.ComputeDispatch{
			PipelineKey:    key,
			Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: bgp}},
			WorkGroupCount: wg,
		})
	}
	if len(syncDispatches) > 0 {
		s.r.DispatchComputeBatch(syncDispatches)
	}
}

// refreshPhysicsSyncGroup re-points a physics sync bind group's animator buffer
// bindings at the animator's rebuilt buffers while preserving its sync_map buffer.
//
// Parameters:
//   - bgp: the sync group's bind group provider to refresh
//   - animCompute: the animator's compute bind group provider owning the rebuilt buffers
//   - groupID: the sync group ID whose pipeline key and animator binding are used
//   - slot: the current frame slot to leave the providers configured for
//
// Returns:
//   - error: an error if the physics handler, pipeline, shader, or buffers are unavailable
func (s *scene) refreshPhysicsSyncGroup(bgp bind_group_provider.BindGroupProvider, animCompute bind_group_provider.BindGroupProvider, groupID int, slot int) error {
	ph := s.physicsHandler
	if ph == nil {
		return fmt.Errorf("scene: physics handler unavailable while refreshing physics sync group")
	}

	syncKey := s.physicsSyncPipeline[groupID]
	if syncKey == "" {
		syncKey = ph.PipelineKey("sync")
	}
	animBinding := s.physicsAnimBinding
	if syncKey == ph.PipelineKey("sync_skeletal") {
		animBinding = skeletalModelDataBinding
	}
	if animBinding < 0 {
		return fmt.Errorf("scene: animator binding unavailable while refreshing physics sync group")
	}

	syncPipe := s.r.Pipeline(syncKey)
	if syncPipe == nil {
		return fmt.Errorf("scene: sync pipeline not registered while refreshing physics sync group")
	}
	syncShader := syncPipe.Shader(shader.ShaderTypeCompute)
	if syncShader == nil {
		return fmt.Errorf("scene: sync shader not found while refreshing physics sync group")
	}
	syncDesc := syncShader.BindGroupLayoutDescriptor(0)
	sizeOverrides := map[int]uint64{
		1: uint64(ph.MaxBodies()) * 4,
	}

	// Preserve the per-group sync_map buffer (sentinel + per-body membership).
	// It must survive the re-init so staged writes from physicsSyncWrites remain.
	defer bgp.SetSlot(slot)
	bgp.SetSlot(0)
	syncMap := bgp.Buffer(1)
	if syncMap == nil {
		bgp.SetSlot(1)
		syncMap = bgp.Buffer(1)
	}
	if syncMap == nil {
		return fmt.Errorf("scene: missing sync_map buffer while refreshing physics sync group")
	}

	// Read the rebuilt animator buffers for both frame slots.
	animCompute.SetSlot(0)
	anim0 := animCompute.Buffer(animBinding)
	animCompute.SetSlot(1)
	anim1 := animCompute.Buffer(animBinding)
	animCompute.SetSlot(slot)
	if anim0 == nil || anim1 == nil {
		return fmt.Errorf("scene: missing animator buffer while refreshing physics sync group")
	}

	bgp.SetSlot(0)
	bgp.SetBuffer(0, ph.Buffers().Buffer(0))
	bgp.SetBuffer(1, syncMap)
	bgp.SetBuffer(2, anim0)
	bgp.SetBuffer(3, ph.Buffers().Buffer(3))
	if err := s.r.InitBindGroup(bgp, syncDesc, nil, sizeOverrides); err != nil {
		return fmt.Errorf("scene: failed to refresh physics sync BGP slot 0: %v", err)
	}

	bgp.SetSlot(1)
	bgp.SetBuffer(0, ph.Buffers().Buffer(0))
	bgp.SetBuffer(1, syncMap)
	bgp.SetBuffer(2, anim1)
	bgp.SetBuffer(3, ph.Buffers().Buffer(3))
	if err := s.r.InitBindGroup(bgp, syncDesc, nil, sizeOverrides); err != nil {
		return fmt.Errorf("scene: failed to refresh physics sync BGP slot 1: %v", err)
	}

	bgp.SetSlot(slot)
	return nil
}

// reinitCameraBGPForLitPipeline recreates the camera's bind group with merged
// VERTEX|FRAGMENT visibility so it matches the lit render pipeline's layout.
//
// The camera BGL was originally created from the vertex shader alone (VERTEX).
// When the lit fragment shader also declares the same camera group, the render
// pipeline merges the layout entries with VERTEX|FRAGMENT visibility. WebGPU
// requires exact bind group layout equivalence, so the camera BGL must be
// recreated with the combined visibility to avoid SetBindGroup validation errors.
//
// The existing camera uniform buffer is preserved — only the layout and bind
// group objects are recreated.
//
// Parameters:
//   - litFragShader: the lit fragment shader that may declare a camera group
func (s *scene) reinitCameraBGPForLitPipeline(litFragShader shader.Shader) {
	if litFragShader == nil {
		return
	}

	// Resolve the camera group index from the shader's pre-processor
	// declarations by matching the Camera struct type annotation.
	cameraGroup := -1
	for _, decl := range litFragShader.Declarations() {
		if decl.Type == shader.AnnotationTypeBindingGroup && decl.Group != nil && decl.Args[2] == shader.AnnotationArgCamera {
			cameraGroup = *decl.Group
			break
		}
	}
	if cameraGroup < 0 {
		return // Fragment shader doesn't declare a camera group; no re-init needed.
	}

	bgp := s.cam.BindGroupProvider()
	if bgp == nil {
		return
	}

	// Grab the fragment shader's descriptor and add VERTEX visibility to every
	// entry so the resulting layout matches both shader stages.
	fragDesc := litFragShader.BindGroupLayoutDescriptor(cameraGroup)
	entries := make([]wgpu.BindGroupLayoutEntry, len(fragDesc.Entries))
	copy(entries, fragDesc.Entries)
	for i := range entries {
		entries[i].Visibility |= wgpu.ShaderStageVertex
	}
	mergedDesc := wgpu.BindGroupLayoutDescriptor{
		Label:   fragDesc.Label,
		Entries: entries,
	}

	// Record the camera group layout descriptor so material render pipelines can
	// override their merged camera-group layout with the camera's actual layout.
	s.cameraGroupIndex = cameraGroup
	s.cameraGroupDesc = mergedDesc

	// Clear the old layout so InitBindGroup creates a new one from mergedDesc.
	bgp.SetBindGroupLayout(nil)
	if err := s.r.InitBindGroup(bgp, mergedDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to reinit camera bind group for lit pipeline: %v", err))
	}
	bgp.SetSlot(1)
	if err := s.r.InitBindGroup(bgp, mergedDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to reinit camera bind group slot 1 for lit pipeline: %v", err))
	}
	bgp.SetSlot(0)
}

// patchSyncMapEntry stages a write to the per-group sync_map buffer that maps the
// given object's physics body slot to a new Animator instance ID. Pass 0xFFFFFFFF
// as instanceID to sentinel the entry (disabling sync for that body). Caller must
// hold s.mu write lock. No-op if the object has no physics body or its Animator has
// no sync group.
func (s *scene) patchSyncMapEntry(anim animator.Animator, objID uint64, instanceID uint32) {
	if s.physicsHandler == nil || anim == nil {
		return
	}
	bodyIdx, ok := s.physicsHandler.BodyIndex(objID)
	if !ok {
		return
	}
	sgIdx, exists := s.physicsSyncAnimMap[anim]
	if !exists {
		return
	}
	data := make([]byte, 4)
	binary.LittleEndian.PutUint32(data, instanceID)
	s.physicsSyncWrites = append(s.physicsSyncWrites, bind_group_provider.BufferWrite{
		Provider: s.physicsSyncGroup[sgIdx],
		Binding:  1,
		Offset:   uint64(bodyIdx) * 4,
		Data:     data,
	})
}

// createBoneParticleUpdateGroup sets up a per-kinematic-body bind group provider
// for the bone_particle_update compute shader. The BGP wires the shared particle and
// body buffers from the physics handler with the scratch_matrices buffer from the
// Animator's compute bind group (binding 5 in skeletal-compute.wgsl). A small uniform
// at binding 3 carries the particle range, bone count, and animator instance index.
// Caller must hold s.mu write lock.
//
// Parameters:
//   - anim: the skeletal Animator owning the bone matrices
//   - bodyIndex: the GPU body slot returned by RegisterBody
//   - mdl: the Model with skeleton data (for bone count)
//   - instanceIndex: the Animator instance slot for scratch_matrices indexing
func (s *scene) createBoneParticleUpdateGroup(anim animator.Animator, bodyIndex int, mdl model.Model, instanceIndex uint32) {
	ph := s.physicsHandler

	particleStart, particleCount := ph.BodyParticleInfo(bodyIndex)
	if particleCount == 0 {
		return
	}

	boneCount := uint32(len(mdl.Skeleton().Bones))

	// scratch_matrices lives at binding 5 in the skeletal-compute shader's BGP.
	// This is a manually-declared WGSL binding (no @oxy:group annotation).
	const scratchBinding = 5

	bgpLabel := fmt.Sprintf("bone_particle_update_%d", len(s.boneParticleUpdateGroups))
	bgp := bind_group_provider.NewBindGroupProvider(bgpLabel)

	// Wire shared physics buffers and the animator's scratch_matrices buffer.
	// model_data lives at binding 6 in the skeletal-compute shader's BGP.
	const modelDataBinding = 6

	// Use the bone_update shader's layout descriptor to initialize the bind group.
	boneUpdateKey := ph.PipelineKey("bone_update")
	boneUpdatePipe := s.r.Pipeline(boneUpdateKey)
	if boneUpdatePipe == nil {
		panic("scene: bone_update pipeline not registered")
	}
	boneUpdateShader := boneUpdatePipe.Shader(shader.ShaderTypeCompute)
	boneUpdateDesc := boneUpdateShader.BindGroupLayoutDescriptor(0)

	currentSlot := s.r.CurrentFrameSlot()
	animCompute := anim.ComputeBindGroupProvider()

	// Grab the animator buffers for both frame slots. scratch_matrices is shared
	// across slots; model_data is per-slot.
	animCompute.SetSlot(0)
	scratch := animCompute.Buffer(scratchBinding)
	model0 := animCompute.Buffer(modelDataBinding)
	animCompute.SetSlot(1)
	model1 := animCompute.Buffer(modelDataBinding)
	animCompute.SetSlot(currentSlot)

	// Initialize slot 0, letting InitBindGroup create the params uniform at binding 3.
	bgp.SetSlot(0)
	bgp.SetBuffer(0, ph.Buffers().Buffer(1)) // particles
	bgp.SetBuffer(1, ph.Buffers().Buffer(0)) // bodies
	bgp.SetBuffer(2, scratch)                // scratch_matrices
	bgp.SetBuffer(4, model0)                 // model_data
	if err := s.r.InitBindGroup(bgp, boneUpdateDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init bone particle update BGP slot 0: %v", err))
	}
	params := bgp.Buffer(3)

	// Initialize slot 1 sharing the params uniform across both slots.
	bgp.SetSlot(1)
	bgp.SetBuffer(0, ph.Buffers().Buffer(1)) // particles
	bgp.SetBuffer(1, ph.Buffers().Buffer(0)) // bodies
	bgp.SetBuffer(2, scratch)                // scratch_matrices
	bgp.SetBuffer(3, params)                 // shared params uniform
	bgp.SetBuffer(4, model1)                 // model_data
	if err := s.r.InitBindGroup(bgp, boneUpdateDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init bone particle update BGP slot 1: %v", err))
	}

	// Restore active slots on the provider and animator.
	bgp.SetSlot(currentSlot)
	animCompute.SetSlot(currentSlot)

	// Upload the initial params uniform; bytes 16..31 hold delta_time (f32) and
	// three padding u32s that are updated per frame in PrepareCompute.
	paramsData := make([]byte, 32)
	binary.LittleEndian.PutUint32(paramsData[0:4], particleStart)
	binary.LittleEndian.PutUint32(paramsData[4:8], particleCount)
	binary.LittleEndian.PutUint32(paramsData[8:12], boneCount)
	binary.LittleEndian.PutUint32(paramsData[12:16], instanceIndex)
	// bytes 16..31 are delta_time (f32) + 3 padding u32s; updated per frame in PrepareCompute.
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: bgp, Binding: 3, Offset: 0, Data: paramsData},
	})

	s.boneParticleUpdateGroups = append(s.boneParticleUpdateGroups, &boneParticleUpdateGroup{
		bgp:           bgp,
		particleStart: particleStart,
		particleCount: particleCount,
		boneCount:     boneCount,
		instanceIndex: instanceIndex,
		anim:          anim,
	})
}

// refreshBoneParticleUpdateGroup re-points a bone particle update bind group at the
// animator's rebuilt scratch_matrices and model_data buffers while preserving its
// params uniform.
func (s *scene) refreshBoneParticleUpdateGroup(g *boneParticleUpdateGroup, animCompute bind_group_provider.BindGroupProvider, slot int) error {
	ph := s.physicsHandler
	if ph == nil {
		return fmt.Errorf("scene: physics handler nil while refreshing bone particle update group")
	}
	boneUpdatePipe := s.r.Pipeline(ph.PipelineKey("bone_update"))
	if boneUpdatePipe == nil {
		return fmt.Errorf("scene: bone_update pipeline not registered while refreshing bone particle update group")
	}
	boneUpdateShader := boneUpdatePipe.Shader(shader.ShaderTypeCompute)
	if boneUpdateShader == nil {
		return fmt.Errorf("scene: bone_update shader not found while refreshing bone particle update group")
	}
	boneUpdateDesc := boneUpdateShader.BindGroupLayoutDescriptor(0)

	animCompute.SetSlot(0)
	scratch := animCompute.Buffer(5)
	model0 := animCompute.Buffer(6)
	animCompute.SetSlot(1)
	model1 := animCompute.Buffer(6)
	animCompute.SetSlot(slot)
	if scratch == nil || model0 == nil || model1 == nil {
		return fmt.Errorf("scene: missing animator buffers while refreshing bone particle update group")
	}

	// Preserve the shared params uniform so InitBindGroup never re-creates it.
	defer g.bgp.SetSlot(slot)
	g.bgp.SetSlot(0)
	params := g.bgp.Buffer(3)
	if params == nil {
		g.bgp.SetSlot(1)
		params = g.bgp.Buffer(3)
	}
	if params == nil {
		return fmt.Errorf("scene: missing params uniform while refreshing bone particle update group")
	}

	g.bgp.SetSlot(0)
	g.bgp.SetBuffer(0, ph.Buffers().Buffer(1)) // particles
	g.bgp.SetBuffer(1, ph.Buffers().Buffer(0)) // bodies
	g.bgp.SetBuffer(2, scratch)                // scratch_matrices
	g.bgp.SetBuffer(3, params)                 // shared params uniform
	g.bgp.SetBuffer(4, model0)                 // model_data
	if err := s.r.InitBindGroup(g.bgp, boneUpdateDesc, nil, nil); err != nil {
		return fmt.Errorf("scene: failed to refresh bone particle update BGP slot 0: %v", err)
	}

	g.bgp.SetSlot(1)
	g.bgp.SetBuffer(0, ph.Buffers().Buffer(1)) // particles
	g.bgp.SetBuffer(1, ph.Buffers().Buffer(0)) // bodies
	g.bgp.SetBuffer(2, scratch)                // scratch_matrices
	g.bgp.SetBuffer(3, params)                 // shared params uniform
	g.bgp.SetBuffer(4, model1)                 // model_data
	if err := s.r.InitBindGroup(g.bgp, boneUpdateDesc, nil, nil); err != nil {
		return fmt.Errorf("scene: failed to refresh bone particle update BGP slot 1: %v", err)
	}

	g.bgp.SetSlot(slot)
	animCompute.SetSlot(slot)

	return nil
}

// createMeshColliderUpdateGroup sets up per-skinned-collider bind group providers
// for the mesh-collider-skin and mesh-collider-refit compute shaders. The skin BGP
// wires the shared collider_data buffer from the physics handler (binding 8) with
// the scratch_matrices (binding 5), model_data (binding 6), and bone_data (binding 2)
// buffers from the Animator's compute bind group. A small uniform at binding 1
// carries the collider id, bone count, and animator instance index. The refit BGP
// binds only the collider_data buffer and its own params uniform. Caller must hold
// s.mu write lock.
//
// Parameters:
//   - anim: the skeletal Animator owning the bone matrices
//   - colliderID: the mesh collider ID returned by RegisterMeshCollider
//   - mdl: the Model with skeleton data (for bone count)
//   - instanceIndex: the Animator instance slot for scratch_matrices indexing
func (s *scene) createMeshColliderUpdateGroup(anim animator.Animator, colliderID int, mdl model.Model, instanceIndex uint32) {
	ph := s.physicsHandler

	triangles, nodes, ok := ph.MeshColliderSizes(colliderID)
	if !ok || triangles == 0 || nodes == 0 {
		return
	}

	boneCount := uint32(len(mdl.Skeleton().Bones))
	if boneCount == 0 {
		return
	}

	// scratch_matrices lives at binding 5, model_data at binding 6, and
	// bone_data at binding 2 in the skeletal-compute shader's BGP. These are
	// manually-declared WGSL bindings (no @oxy:group annotation).
	const scratchBinding = 5
	const modelDataBinding = 6
	const boneDataBinding = 2

	currentSlot := s.r.CurrentFrameSlot()

	skinLabel := fmt.Sprintf("mesh_collider_skin_%d", len(s.meshColliderUpdateGroups))
	skinBGP := bind_group_provider.NewBindGroupProvider(skinLabel)

	refitLabel := fmt.Sprintf("mesh_collider_refit_%d", len(s.meshColliderUpdateGroups))
	refitBGP := bind_group_provider.NewBindGroupProvider(refitLabel)

	// Resolve the pipeline shaders for their bind group layout descriptors.
	skinKey := ph.PipelineKey("collider_skin")
	skinPipe := s.r.Pipeline(skinKey)
	if skinPipe == nil {
		panic("scene: collider_skin pipeline not registered")
	}
	skinDesc := skinPipe.Shader(shader.ShaderTypeCompute).BindGroupLayoutDescriptor(0)

	refitKey := ph.PipelineKey("collider_refit")
	refitPipe := s.r.Pipeline(refitKey)
	if refitPipe == nil {
		panic("scene: collider_refit pipeline not registered")
	}
	refitDesc := refitPipe.Shader(shader.ShaderTypeCompute).BindGroupLayoutDescriptor(0)

	animCompute := anim.ComputeBindGroupProvider()

	// Grab the animator buffers for both frame slots. scratch_matrices is shared
	// across slots; model_data and bone_data are per-slot.
	animCompute.SetSlot(0)
	scratch := animCompute.Buffer(scratchBinding)
	model0 := animCompute.Buffer(modelDataBinding)
	bone0 := animCompute.Buffer(boneDataBinding)
	animCompute.SetSlot(1)
	model1 := animCompute.Buffer(modelDataBinding)
	bone1 := animCompute.Buffer(boneDataBinding)
	animCompute.SetSlot(currentSlot)

	colliderBuf := ph.Buffers().Buffer(8)

	// Initialize skin BGP slot 0, letting InitBindGroup create the params uniform.
	skinBGP.SetSlot(0)
	skinBGP.SetBuffer(0, colliderBuf)
	skinBGP.SetBuffer(2, scratch)
	skinBGP.SetBuffer(3, model0)
	skinBGP.SetBuffer(4, bone0)
	if err := s.r.InitBindGroup(skinBGP, skinDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init mesh collider skin BGP: %v", err))
	}
	paramsBuf := skinBGP.Buffer(1)

	// Initialize skin BGP slot 1 sharing the params uniform across both slots.
	skinBGP.SetSlot(1)
	skinBGP.SetBuffer(0, colliderBuf)
	skinBGP.SetBuffer(1, paramsBuf)
	skinBGP.SetBuffer(2, scratch)
	skinBGP.SetBuffer(3, model1)
	skinBGP.SetBuffer(4, bone1)
	if err := s.r.InitBindGroup(skinBGP, skinDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init mesh collider skin BGP slot 1: %v", err))
	}

	// Initialize refit BGP slots, sharing its own params uniform across slots.
	refitBGP.SetSlot(0)
	refitBGP.SetBuffer(0, colliderBuf)
	if err := s.r.InitBindGroup(refitBGP, refitDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init mesh collider refit BGP: %v", err))
	}
	refitParams := refitBGP.Buffer(1)
	refitBGP.SetSlot(1)
	refitBGP.SetBuffer(0, colliderBuf)
	refitBGP.SetBuffer(1, refitParams)
	if err := s.r.InitBindGroup(refitBGP, refitDesc, nil, nil); err != nil {
		panic(fmt.Sprintf("scene: failed to init mesh collider refit BGP slot 1: %v", err))
	}

	// Write the ColliderUpdateParams uniform for both providers. The params
	// buffers are shared across frame slots, so one write per provider covers
	// both slots.
	paramsData := make([]byte, 16)
	binary.LittleEndian.PutUint32(paramsData[0:4], uint32(colliderID))
	binary.LittleEndian.PutUint32(paramsData[4:8], boneCount)
	binary.LittleEndian.PutUint32(paramsData[8:12], instanceIndex)
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: skinBGP, Binding: 1, Offset: 0, Data: paramsData},
		{Provider: refitBGP, Binding: 1, Offset: 0, Data: paramsData},
	})

	// Restore active slots on the new providers.
	skinBGP.SetSlot(currentSlot)
	refitBGP.SetSlot(currentSlot)

	s.meshColliderUpdateGroups = append(s.meshColliderUpdateGroups, &meshColliderUpdateGroup{
		skinBGP:       skinBGP,
		refitBGP:      refitBGP,
		colliderID:    uint32(colliderID),
		boneCount:     boneCount,
		instanceIndex: instanceIndex,
		triCount:      triangles,
		nodeCount:     nodes,
		anim:          anim,
	})
}

// refreshMeshColliderUpdateGroup re-points a mesh collider skin bind group at the
// animator's rebuilt scratch_matrices, model_data, and bone_data buffers while
// preserving its params uniform.
func (s *scene) refreshMeshColliderUpdateGroup(g *meshColliderUpdateGroup, animCompute bind_group_provider.BindGroupProvider, slot int) error {
	ph := s.physicsHandler
	if ph == nil {
		return fmt.Errorf("scene: physics handler nil while refreshing mesh collider update group")
	}
	skinPipe := s.r.Pipeline(ph.PipelineKey("collider_skin"))
	if skinPipe == nil {
		return fmt.Errorf("scene: collider_skin pipeline not registered while refreshing mesh collider update group")
	}
	skinShader := skinPipe.Shader(shader.ShaderTypeCompute)
	if skinShader == nil {
		return fmt.Errorf("scene: collider_skin shader not found while refreshing mesh collider update group")
	}
	skinDesc := skinShader.BindGroupLayoutDescriptor(0)

	animCompute.SetSlot(0)
	scratch := animCompute.Buffer(5)
	model0 := animCompute.Buffer(6)
	bone0 := animCompute.Buffer(2)
	animCompute.SetSlot(1)
	model1 := animCompute.Buffer(6)
	bone1 := animCompute.Buffer(2)
	animCompute.SetSlot(slot)
	if scratch == nil || model0 == nil || bone0 == nil || model1 == nil || bone1 == nil {
		return fmt.Errorf("scene: missing animator buffers while refreshing mesh collider update group")
	}

	// Preserve the shared params uniform across both slots.
	defer g.skinBGP.SetSlot(slot)
	g.skinBGP.SetSlot(0)
	params := g.skinBGP.Buffer(1)
	if params == nil {
		g.skinBGP.SetSlot(1)
		params = g.skinBGP.Buffer(1)
	}
	if params == nil {
		return fmt.Errorf("scene: missing params uniform while refreshing mesh collider update group")
	}

	collider := ph.Buffers().Buffer(8)

	g.skinBGP.SetSlot(0)
	g.skinBGP.SetBuffer(0, collider)
	g.skinBGP.SetBuffer(1, params)
	g.skinBGP.SetBuffer(2, scratch)
	g.skinBGP.SetBuffer(3, model0)
	g.skinBGP.SetBuffer(4, bone0)
	if err := s.r.InitBindGroup(g.skinBGP, skinDesc, nil, nil); err != nil {
		return fmt.Errorf("scene: failed to refresh mesh collider skin BGP slot 0: %v", err)
	}

	g.skinBGP.SetSlot(1)
	g.skinBGP.SetBuffer(0, collider)
	g.skinBGP.SetBuffer(1, params)
	g.skinBGP.SetBuffer(2, scratch)
	g.skinBGP.SetBuffer(3, model1)
	g.skinBGP.SetBuffer(4, bone1)
	if err := s.r.InitBindGroup(g.skinBGP, skinDesc, nil, nil); err != nil {
		return fmt.Errorf("scene: failed to refresh mesh collider skin BGP slot 1: %v", err)
	}

	g.skinBGP.SetSlot(slot)
	return nil
}

// initMaterialGPU creates GPU resources (textures, samplers, bind group) for a single Material
// by inspecting the fragment shader's pre-processed Declarations for @oxy:provider annotations
// with the "material" identity. Multiple material groups are supported: each group with an
// @oxy:provider material annotation gets its own BindGroupProvider, enabling a single material
// to own resources across several bind groups (e.g. textures at group 2, effect uniforms at group 3).
// Per-binding roles (diffuse_texture, normal_texture, etc.) are resolved from the declaration Args,
// eliminating the need for variable-name string matching.
//
// Parameters:
//   - mat: the Material to initialize GPU resources for
//   - fragmentShader: the fragment shader whose @oxy:provider material annotations define the layout
//   - providerName: a unique name prefix for the created BindGroupProviders
//
// Returns:
//   - error: an error if GPU resource creation fails
func (s *scene) initMaterialGPU(mat material.Material, fragmentShader shader.Shader, providerName string) error {
	// Phase 1: Collect all groups annotated with @oxy:provider material and their binding roles.
	type groupInfo struct {
		bindingRoles map[int]shader.AnnotationArg
	}
	materialGroups := make(map[int]*groupInfo)

	for _, decl := range fragmentShader.Declarations() {
		if decl.Type != shader.AnnotationTypeProvider || decl.Group == nil {
			continue
		}
		if decl.Args[0] != shader.AnnotationArgMaterial {
			continue
		}
		g := *decl.Group
		if _, exists := materialGroups[g]; !exists {
			materialGroups[g] = &groupInfo{bindingRoles: make(map[int]shader.AnnotationArg)}
		}
		if len(decl.Args) > 1 && decl.Binding != nil {
			materialGroups[g].bindingRoles[*decl.Binding] = decl.Args[1]
		}
	}

	if len(materialGroups) == 0 {
		return nil
	}

	if s.materialGPUStates == nil {
		s.materialGPUStates = make(map[material.Material]*materialGPUState)
	}
	state := &materialGPUState{
		providerName:   providerName,
		fragmentShader: fragmentShader,
	}

	// Sort group indices so the lowest group (typically the texture group) becomes the
	// primary BindGroupProvider for backward-compatible access via mat.BindGroupProvider().
	groupIndices := make([]int, 0, len(materialGroups))
	for g := range materialGroups {
		groupIndices = append(groupIndices, g)
	}
	sort.Ints(groupIndices)

	// Texture role → material texture lookup
	type textureBinding struct {
		tex  *common.ImportedTexture
		role shader.AnnotationArg
	}
	roleToTexture := map[shader.AnnotationArg]textureBinding{
		shader.AnnotationArgDiffuseTexture:           {tex: mat.DiffuseTexture(), role: shader.AnnotationArgDiffuseTexture},
		shader.AnnotationArgNormalTexture:            {tex: mat.NormalTexture(), role: shader.AnnotationArgNormalTexture},
		shader.AnnotationArgMetallicRoughnessTexture: {tex: mat.MetallicRoughnessTexture(), role: shader.AnnotationArgMetallicRoughnessTexture},
	}
	textureSamplerPairs := map[shader.AnnotationArg]shader.AnnotationArg{
		shader.AnnotationArgDiffuseTexture:           shader.AnnotationArgDiffuseSampler,
		shader.AnnotationArgNormalTexture:            shader.AnnotationArgNormalSampler,
		shader.AnnotationArgMetallicRoughnessTexture: shader.AnnotationArgMetallicRoughnessSampler,
	}

	// Phase 2: For each material group, create a BGP, process textures/samplers, init bind group.
	firstGroup := true
	for _, groupIdx := range groupIndices {
		gi := materialGroups[groupIdx]
		provName := fmt.Sprintf("%s_g%d", providerName, groupIdx)
		provider := bind_group_provider.NewBindGroupProvider(provName)

		// Build binding→role reverse map for this group
		roleToBinding := make(map[shader.AnnotationArg]int)
		for binding, role := range gi.bindingRoles {
			roleToBinding[role] = binding
		}

		// Process user-supplied textures + their paired samplers
		for texRole, tb := range roleToTexture {
			if tb.tex == nil {
				continue
			}
			texBindingIdx, hasTexBinding := roleToBinding[texRole]
			if !hasTexBinding {
				continue
			}

			samplerRole := textureSamplerPairs[texRole]
			samplerBindingIdx, hasSamplerBinding := roleToBinding[samplerRole]

			pixels, width, height, err := tb.tex.Decode()
			if err != nil {
				return fmt.Errorf("failed to decode %s texture: %w", texRole, err)
			}
			isLinear := texRole == shader.AnnotationArgNormalTexture || texRole == shader.AnnotationArgMetallicRoughnessTexture
			stagingData := common.TextureStagingData{
				Pixels: pixels,
				Width:  width,
				Height: height,
				Linear: isLinear,
			}
			if err := s.r.InitTextureView(provider, texBindingIdx, stagingData); err != nil {
				return fmt.Errorf("failed to init %s texture view: %w", texRole, err)
			}
			if hasSamplerBinding {
				samplerData := common.SamplerStagingData{
					AddressModeU:  wgpu.AddressModeRepeat,
					AddressModeV:  wgpu.AddressModeRepeat,
					AddressModeW:  wgpu.AddressModeRepeat,
					MagFilter:     wgpu.FilterModeLinear,
					MinFilter:     wgpu.FilterModeLinear,
					MipmapFilter:  wgpu.MipmapFilterModeLinear,
					LodMinClamp:   0,
					LodMaxClamp:   32,
					MaxAnisotropy: 1,
				}
				if tb.tex.SamplerData != nil {
					samplerData = *tb.tex.SamplerData
				}
				if err := s.r.InitSampler(provider, samplerBindingIdx, samplerData); err != nil {
					return fmt.Errorf("failed to init %s sampler: %w", samplerRole, err)
				}
			}
		}

		// Fill in fallback textures/samplers for any texture or sampler bindings without data.
		descriptor := fragmentShader.BindGroupLayoutDescriptor(groupIdx)
		for _, entry := range descriptor.Entries {
			binding := int(entry.Binding)
			isTexture := entry.Texture.SampleType != wgpu.TextureSampleTypeBindingNotUsed
			isSampler := entry.Sampler.Type != wgpu.SamplerBindingTypeBindingNotUsed

			if isTexture && provider.TextureView(binding) == nil {
				role := gi.bindingRoles[binding]
				var pixel [4]byte
				switch role {
				case shader.AnnotationArgNormalTexture:
					pixel = [4]byte{128, 128, 255, 255}
				case shader.AnnotationArgMetallicRoughnessTexture:
					// Encode the material's scalar roughness (G) and metallic (B) into the
					// fallback 1×1 texture so shaders that read these values from the texture
					// (e.g. the G-Buffer pass for SSR) get the correct material properties.
					roughByte := byte(mat.Roughness() * 255)
					metalByte := byte(mat.Metallic() * 255)
					pixel = [4]byte{0, roughByte, metalByte, 255}
				default:
					pixel = [4]byte{255, 255, 255, 255}
				}
				isLinear := role == shader.AnnotationArgNormalTexture || role == shader.AnnotationArgMetallicRoughnessTexture
				fallback := common.TextureStagingData{
					Pixels: pixel[:],
					Width:  1,
					Height: 1,
					Linear: isLinear,
				}
				if err := s.r.InitTextureView(provider, binding, fallback); err != nil {
					return fmt.Errorf("failed to init fallback texture at binding %d: %w", binding, err)
				}
			}

			if isSampler && provider.Sampler(binding) == nil {
				fallbackSampler := common.SamplerStagingData{
					AddressModeU:  wgpu.AddressModeRepeat,
					AddressModeV:  wgpu.AddressModeRepeat,
					AddressModeW:  wgpu.AddressModeRepeat,
					MagFilter:     wgpu.FilterModeLinear,
					MinFilter:     wgpu.FilterModeLinear,
					MipmapFilter:  wgpu.MipmapFilterModeLinear,
					LodMinClamp:   0,
					LodMaxClamp:   32,
					MaxAnisotropy: 1,
				}
				if err := s.r.InitSampler(provider, binding, fallbackSampler); err != nil {
					return fmt.Errorf("failed to init fallback sampler at binding %d: %w", binding, err)
				}
			}
		}

		// Check for a material_params uniform binding in this group.
		paramsBinding := -1
		for binding, role := range gi.bindingRoles {
			if role == shader.AnnotationArgMaterialParams {
				paramsBinding = binding
				break
			}
		}

		bindingRolesCopy := make(map[int]shader.AnnotationArg, len(gi.bindingRoles))
		for binding, role := range gi.bindingRoles {
			bindingRolesCopy[binding] = role
		}
		state.groups = append(state.groups, materialGroupGPUState{
			groupIdx:      groupIdx,
			provider:      provider,
			bindingRoles:  bindingRolesCopy,
			paramsBinding: paramsBinding,
		})

		var sizeOverrides map[int]uint64
		if paramsBinding >= 0 {
			sizeOverrides = map[int]uint64{
				paramsBinding: uint64((&material.GPUMaterialParams{}).Size()),
			}
		}

		if err := s.r.InitBindGroup(provider, descriptor, nil, sizeOverrides); err != nil {
			return fmt.Errorf("failed to init material bind group for group %d: %w", groupIdx, err)
		}

		if paramsBinding >= 0 {
			write := mat.InitializeParamsTarget(provider, paramsBinding)
			s.r.WriteBuffers([]bind_group_provider.BufferWrite{write})
		}

		// First material group becomes the primary BindGroupProvider for backward compat.
		if firstGroup {
			mat.SetBindGroupProvider(provider)
			firstGroup = false
		}
		mat.SetProvider(groupIdx, provider)
	}

	s.materialGPUStates[mat] = state
	return nil
}

// refreshMaterialTextures re-uploads the material's diffuse, normal, and
// metallic-roughness texture bindings (or their fallback textures when a texture
// is nil), rebuilds the affected material bind groups in place, and uploads the
// material's scalar params including UseMRTexture. The material must have been
// initialized on this scene via initMaterialGPU. The caller must hold s.mu.
//
// Parameters:
//   - mat: the material whose textures to replace
//
// Returns:
//   - error: an error if the material is not initialized, a texture fails to
//     decode, or GPU resource replacement fails
func (s *scene) refreshMaterialTextures(mat material.Material) error {
	state := s.materialGPUStates[mat]
	if state == nil {
		return fmt.Errorf("scene: material %q is not initialized on this scene", mat.Name())
	}

	// Read the current texture pointers once so the refresh observes a
	// consistent snapshot of the material's texture slots.
	textures := map[shader.AnnotationArg]*common.ImportedTexture{
		shader.AnnotationArgDiffuseTexture:           mat.DiffuseTexture(),
		shader.AnnotationArgNormalTexture:            mat.NormalTexture(),
		shader.AnnotationArgMetallicRoughnessTexture: mat.MetallicRoughnessTexture(),
	}

	// Default sampler settings, matching the fallback sampler created by
	// initMaterialGPU for bindings without explicit SamplerData.
	defaultSampler := common.SamplerStagingData{
		AddressModeU:  wgpu.AddressModeRepeat,
		AddressModeV:  wgpu.AddressModeRepeat,
		AddressModeW:  wgpu.AddressModeRepeat,
		MagFilter:     wgpu.FilterModeLinear,
		MinFilter:     wgpu.FilterModeLinear,
		MipmapFilter:  wgpu.MipmapFilterModeLinear,
		LodMinClamp:   0,
		LodMaxClamp:   32,
		MaxAnisotropy: 1,
	}

	// Texture role → paired sampler role, matching initMaterialGPU.
	samplerRoleByTexture := map[shader.AnnotationArg]shader.AnnotationArg{
		shader.AnnotationArgDiffuseTexture:           shader.AnnotationArgDiffuseSampler,
		shader.AnnotationArgNormalTexture:            shader.AnnotationArgNormalSampler,
		shader.AnnotationArgMetallicRoughnessTexture: shader.AnnotationArgMetallicRoughnessSampler,
	}
	textureRoleBySampler := make(map[shader.AnnotationArg]shader.AnnotationArg, len(samplerRoleByTexture))
	for texRole, samplerRole := range samplerRoleByTexture {
		textureRoleBySampler[samplerRole] = texRole
	}

	for _, group := range state.groups {
		descriptor := state.fragmentShader.BindGroupLayoutDescriptor(group.groupIdx)

		roleToBinding := make(map[shader.AnnotationArg]int)
		for binding, role := range group.bindingRoles {
			roleToBinding[role] = binding
		}

		// Pre-decode every non-nil material texture bound by this group before
		// any GPU state is mutated, so a decode failure aborts without a
		// partially-updated bind group.
		decoded := make(map[shader.AnnotationArg]common.TextureStagingData)
		for texRole, tex := range textures {
			if tex == nil {
				continue
			}
			if _, bound := roleToBinding[texRole]; !bound {
				continue
			}
			pixels, width, height, err := tex.Decode()
			if err != nil {
				return fmt.Errorf("scene: failed to decode %s texture for material %q: %w", texRole, mat.Name(), err)
			}
			isLinear := texRole == shader.AnnotationArgNormalTexture || texRole == shader.AnnotationArgMetallicRoughnessTexture
			decoded[texRole] = common.TextureStagingData{
				Pixels: pixels,
				Width:  width,
				Height: height,
				Linear: isLinear,
			}
		}

		// Build the replacement staging data and capture the resources being
		// replaced before mutating the provider.
		textureStaging := make(map[int]common.TextureStagingData)
		samplerStaging := make(map[int]common.SamplerStagingData)
		oldTextureViews := make(map[int]*wgpu.TextureView)
		oldSamplers := make(map[int]*wgpu.Sampler)

		for _, entry := range descriptor.Entries {
			binding := int(entry.Binding)
			isTexture := entry.Texture.SampleType != wgpu.TextureSampleTypeBindingNotUsed
			isSampler := entry.Sampler.Type != wgpu.SamplerBindingTypeBindingNotUsed

			if isTexture {
				oldTextureViews[binding] = group.provider.TextureView(binding)
				role := group.bindingRoles[binding]
				if staging, ok := decoded[role]; ok {
					textureStaging[binding] = staging
				} else {
					textureStaging[binding] = fallbackTextureStaging(role, mat)
				}
			} else if isSampler {
				oldSamplers[binding] = group.provider.Sampler(binding)
				role := group.bindingRoles[binding]
				samplerData := defaultSampler
				if texRole, ok := textureRoleBySampler[role]; ok {
					if tex := textures[texRole]; tex != nil && tex.SamplerData != nil {
						samplerData = *tex.SamplerData
					}
				}
				samplerStaging[binding] = samplerData
			}
		}

		// Install the new texture views and samplers on the existing provider.
		// On any failure the old bind group remains the active one and still
		// references the captured old resources, so releasing them here would be
		// unsafe; the caller receives the wrapped error instead.
		for _, entry := range descriptor.Entries {
			binding := int(entry.Binding)
			if staging, ok := textureStaging[binding]; ok {
				if err := s.r.InitTextureView(group.provider, binding, staging); err != nil {
					return fmt.Errorf("scene: failed to replace texture view at binding %d for material %q: %w", binding, mat.Name(), err)
				}
			}
			if samplerData, ok := samplerStaging[binding]; ok {
				if err := s.r.InitSampler(group.provider, binding, samplerData); err != nil {
					return fmt.Errorf("scene: failed to replace sampler at binding %d for material %q: %w", binding, mat.Name(), err)
				}
			}
		}

		var sizeOverrides map[int]uint64
		if group.paramsBinding >= 0 {
			sizeOverrides = map[int]uint64{
				group.paramsBinding: uint64((&material.GPUMaterialParams{}).Size()),
			}
		}

		if err := s.r.InitBindGroup(group.provider, descriptor, nil, sizeOverrides); err != nil {
			return fmt.Errorf("scene: failed to rebuild material bind group %d for material %q: %w", group.groupIdx, mat.Name(), err)
		}

		// The replacement bind group is now live on the provider; InitBindGroup
		// released the replaced bind group handle. Release the replaced texture
		// views, then samplers.
		releaseMaterialGPUResources(oldTextureViews, oldSamplers)
	}

	// Upload scalar params plus the UseMRTexture flag. The partial writes update
	// only the material surface ranges, preserving renderer flags at offsets 4-31.
	if writes := mat.ParamsWrites(); len(writes) > 0 {
		s.r.WriteBuffers(writes)
	}

	return nil
}

// fallbackTextureStaging builds a 1×1 fallback texture staging buffer for a
// material texture binding that has no user-supplied texture. Normal maps fall
// back to a flat tangent-space normal, metallic-roughness falls back to the
// material's scalar roughness/metallic encoded into the G/B channels, and all
// other roles fall back to opaque white.
//
// Parameters:
//   - role: the binding role of the texture
//   - mat: the material whose scalar metallic/roughness seed the fallback
//
// Returns:
//   - common.TextureStagingData: the 1×1 fallback staging data
func fallbackTextureStaging(role shader.AnnotationArg, mat material.Material) common.TextureStagingData {
	var pixel [4]byte
	switch role {
	case shader.AnnotationArgNormalTexture:
		pixel = [4]byte{128, 128, 255, 255}
	case shader.AnnotationArgMetallicRoughnessTexture:
		roughByte := byte(mat.Roughness() * 255)
		metalByte := byte(mat.Metallic() * 255)
		pixel = [4]byte{0, roughByte, metalByte, 255}
	default:
		pixel = [4]byte{255, 255, 255, 255}
	}
	isLinear := role == shader.AnnotationArgNormalTexture || role == shader.AnnotationArgMetallicRoughnessTexture
	return common.TextureStagingData{
		Pixels: pixel[:],
		Width:  1,
		Height: 1,
		Linear: isLinear,
	}
}

// releaseMaterialGPUResources releases the replaced material GPU resources in
// dependency order: texture views first, then samplers. The replaced bind group
// handle is released by InitBindGroup, so it is not released here. Each handle
// is released at most once, so duplicate pointers across bindings are skipped.
//
// Parameters:
//   - textureViews: the replaced texture views keyed by binding
//   - samplers: the replaced samplers keyed by binding
func releaseMaterialGPUResources(textureViews map[int]*wgpu.TextureView, samplers map[int]*wgpu.Sampler) {
	releasedViews := make(map[*wgpu.TextureView]struct{}, len(textureViews))
	for _, view := range textureViews {
		if view == nil {
			continue
		}
		if _, released := releasedViews[view]; released {
			continue
		}
		view.Release()
		releasedViews[view] = struct{}{}
	}

	releasedSamplers := make(map[*wgpu.Sampler]struct{}, len(samplers))
	for _, sampler := range samplers {
		if sampler == nil {
			continue
		}
		if _, released := releasedSamplers[sampler]; released {
			continue
		}
		sampler.Release()
		releasedSamplers[sampler] = struct{}{}
	}
}

// createAnimator creates a new Animator for the given Model and registers lifecycle
// hooks that initialize and prune animator GPU resources. Caller must hold s.mu write lock.
//
// Parameters:
//   - mdl: the Model to create an Animator for
//   - computeShader: the compute shader for the animator's compute pipeline
//   - vertexShader: the vertex shader for the render pipeline
//   - fragmentShader: the fragment shader for the render pipeline
//   - pipelineOpts: optional pipeline builder options for the render pipeline
//
// Returns:
//   - animator.Animator: the configured Animator
func (s *scene) createAnimator(mdl model.Model, computeShader, vertexShader, fragmentShader shader.Shader, pipelineOpts ...pipeline.PipelineBuilderOption) animator.Animator {
	// Pick backend type based on whether the model uses skeletal animation
	backendType := animator.BackendTypeSimple
	if mdl.Skinned() {
		backendType = animator.BackendTypeSkeletal
	}

	// Discover binding indices for the skeletal animator's bone and packed animation buffers.
	// boneBinding targets the BoneInfo declaration (receives bone data via SetBone/Flush).
	// packedBinding targets the raw "anim_packed" buffer (receives clip/channel/keyframe data via AddClip).
	// For simple animators these default to 0 and are unused.
	boneBinding := 0
	packedBinding := 0
	if backendType == animator.BackendTypeSkeletal {
		for _, decl := range computeShader.Declarations() {
			if decl.Binding == nil {
				continue
			}
			switch decl.Type {
			case shader.AnnotationTypeBindingGroup:
				typeArg := string(decl.Args[2])
				if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
					typeArg = strings.TrimSuffix(stripped, ">")
				}
				if shader.AnnotationArg(typeArg) == shader.AnnotationArgBoneInfo {
					boneBinding = *decl.Binding
				}
			case shader.AnnotationTypeProvider:
				if decl.Args[0] == shader.AnnotationArgAnimatorPacked {
					packedBinding = *decl.Binding
				}
			}
		}
	}

	anim := animator.NewAnimator(backendType, animator.WithModel(mdl, boneBinding, packedBinding))
	anim.SetBoundingRadius(mdl.BoundingRadius())
	anim.SetBoundingBox(mdl.BoundingMin(), mdl.BoundingMax())
	anim.Lifecycle().OnTransitionTo(lifecycle.LifecycleStateStarting, lifecycle.Hook(func() error {
		s.initAnimatorGPU(anim, computeShader, vertexShader, fragmentShader, pipelineOpts...)
		return nil
	}))
	anim.Lifecycle().OnTransitionTo(lifecycle.LifecycleStateRemoved, lifecycle.Hook(func() error {
		s.pruneAnimator(anim)
		return nil
	}))

	return anim
}

// initAnimatorGPU initializes all renderer resources for an Animator and its model.
//
// Parameters:
//   - anim: the Animator to initialize
//   - computeShader: the compute shader for the animator's compute pipeline
//   - vertexShader: the vertex shader for the render pipeline
//   - fragmentShader: the fragment shader for the render pipeline
//   - pipelineOpts: optional pipeline builder options for the render pipeline
func (s *scene) initAnimatorGPU(anim animator.Animator, computeShader, vertexShader, fragmentShader shader.Shader, pipelineOpts ...pipeline.PipelineBuilderOption) {
	mdl := anim.Model()
	if mdl == nil {
		panic("scene: cannot init animator GPU resources without a Model")
	}

	// Init mesh provider GPU resources if not already done (e.g. hand-built models
	// skip this, while loader-produced models will already have VertexBuffer set).
	if meshBGP := mdl.MeshProvider(); meshBGP != nil && meshBGP.VertexBuffer() == nil {
		if err := s.r.InitMeshBuffers(meshBGP, mdl.VertexData(), mdl.IndexData(), mdl.IndexCount()); err != nil {
			panic(fmt.Sprintf("scene: failed to init mesh BGP for model %q: %v", mdl.Name(), err))
		}
	}

	for level := 1; level < mdl.LODCount(); level++ {
		lodBGP := mdl.LODMeshProvider(level)
		if lodBGP != nil && lodBGP.VertexBuffer() == nil {
			lodVData := mdl.LODVertexData(level)
			lodIData := mdl.LODIndexData(level)
			lodICount := mdl.LODIndexCount(level)
			if lodVData != nil && lodIData != nil {
				if err := s.r.InitMeshBuffers(lodBGP, lodVData, lodIData, lodICount); err != nil {
					panic(fmt.Sprintf("scene: failed to init LOD%d mesh BGP for model %q: %v", level, mdl.Name(), err))
				}
			}
		}
	}

	plan := s.animatorBindGroupPlan(anim, computeShader, vertexShader)
	if err := s.initAnimatorBindGroups(anim, plan); err != nil {
		panic(err.Error())
	}

	// Init Hi-Z bind group for the animator (both slots).
	// If the real SSR Hi-Z pyramid isn't ready yet, use the 1×1 fallback texture.
	// The shader guards access via hiz_mip_count == 0.
	hiZBGP := anim.HiZBindGroupProvider()
	if hiZBGP != nil {
		hizViews := [2]*wgpu.TextureView{}
		maxHizViews := [2]*wgpu.TextureView{}
		if s.lightHandler != nil {
			if ssrH := s.ssrHandler; ssrH != nil {
				for slot := range 2 {
					ssrH.SetSlot(slot)
					hizViews[slot] = ssrH.HiZTextureView()
					maxHizViews[slot] = ssrH.HiZMaxTextureView()
				}
				ssrH.SetSlot(0)
			}
		}
		var hiZDesc wgpu.BindGroupLayoutDescriptor
		hiZDescSet := false
		for slot := range 2 {
			hizView := hizViews[slot]
			if hizView == nil {
				hizView = s.hizFallbackView
			}
			maxHizView := maxHizViews[slot]
			if maxHizView == nil {
				maxHizView = s.hizFallbackView
			}
			if hizView == nil || maxHizView == nil {
				continue
			}
			if !hiZDescSet {
				hiZDesc = computeShader.BindGroupLayoutDescriptor(1)
				hiZDescSet = true
			}
			hiZBGP.SetSlot(slot)
			hiZBGP.SetTextureView(0, hizView)
			hiZBGP.SetTextureView(1, maxHizView)
			if err := s.r.InitBindGroup(hiZBGP, hiZDesc, nil, nil); err != nil {
				panic(fmt.Sprintf("scene: failed to init Hi-Z BGP slot %d for model %q: %v", slot, mdl.Name(), err))
			}
		}
		hiZBGP.SetSlot(0)
	}

	shadowBuf := s.r.CreateBuffer("shadow_indirect", 20, wgpu.BufferUsageIndirect|wgpu.BufferUsageCopyDst)
	s.shadowIndirectBuffers[anim] = shadowBuf
	for _, decl := range computeShader.Declarations() {
		if decl.Type == shader.AnnotationTypeBindingGroup && decl.Binding != nil {
			typeArg := string(decl.Args[2])
			if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
				typeArg = strings.TrimSuffix(stripped, ">")
			}
			if shader.AnnotationArg(typeArg) == shader.AnnotationArgIndirectArgs {
				s.animIndirectBinding[anim] = *decl.Binding
				break
			}
		}
	}

	// Register compute pipeline
	cp := pipeline.NewPipeline(computeShader.Key(), pipeline.PipelineTypeCompute, pipeline.WithComputeShader(computeShader))
	if err := s.r.RegisterPipelines(cp); err != nil {
		panic(fmt.Sprintf("scene: failed to register compute pipeline for model %q: %v", mdl.Name(), err))
	}
	anim.Model().SetComputePipelineKey(cp.PipelineKey())

	// Register render pipeline with the model name as key, matching Material.PipelineKey()
	renderOpts := append([]pipeline.PipelineBuilderOption{
		pipeline.WithVertexShader(vertexShader),
		pipeline.WithFragmentShader(fragmentShader),
	}, pipelineOpts...)
	rp := pipeline.NewPipeline(mdl.Name(), pipeline.PipelineTypeRender, renderOpts...)
	if err := s.r.RegisterPipelines(rp); err != nil {
		panic(fmt.Sprintf("scene: failed to register render pipeline for model %q: %v", mdl.Name(), err))
	}

	// Init material GPU resources (textures, samplers, bind groups) for each material
	// that doesn't already have a bind group provider set. For materials with a non-empty
	// PipelineKey, a per-material pipeline is registered (or reused if already present).
	for i, mat := range mdl.RenderMaterials() {
		if mat.BindGroupProvider() != nil {
			continue
		}
		// Register or reuse the per-material pipeline.
		matPipelineKey := mat.PipelineKey()
		if matPipelineKey != "" && s.r.Pipeline(matPipelineKey) == nil {
			// Always prepend the model's standard vertex+fragment shaders so
			// material-level shader overrides take precedence via later options.
			matPipeOpts := []pipeline.PipelineBuilderOption{
				pipeline.WithVertexShader(vertexShader),
				pipeline.WithFragmentShader(fragmentShader),
			}

			cfg := mat.PipelineConfig()
			if cfg.VertexShader != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithVertexShader(shader.NewShader(
					cfg.VertexShader.Key,
					mapPipelineConfigShaderType(cfg.VertexShader.Type),
					cfg.VertexShader.SourcePath,
					shader.WithInjections(cfg.VertexShader.Injections),
				)))
			}
			if cfg.FragmentShader != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithFragmentShader(shader.NewShader(
					cfg.FragmentShader.Key,
					mapPipelineConfigShaderType(cfg.FragmentShader.Type),
					cfg.FragmentShader.SourcePath,
					shader.WithInjections(cfg.FragmentShader.Injections),
				)))
			}
			if cfg.ComputeShader != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithComputeShader(shader.NewShader(
					cfg.ComputeShader.Key,
					mapPipelineConfigShaderType(cfg.ComputeShader.Type),
					cfg.ComputeShader.SourcePath,
					shader.WithInjections(cfg.ComputeShader.Injections),
				)))
			}
			if cfg.DepthTestEnabled != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithDepthTestEnabled(*cfg.DepthTestEnabled))
			}
			if cfg.DepthWriteEnabled != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithDepthWriteEnabled(*cfg.DepthWriteEnabled))
			}
			if cfg.DepthCompare != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithDepthCompare(*cfg.DepthCompare))
			}
			if cfg.DepthBias != nil && cfg.DepthBiasSlopeScale != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithDepthBias(*cfg.DepthBias, *cfg.DepthBiasSlopeScale))
			}
			if cfg.BlendEnabled != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithBlendEnabled(*cfg.BlendEnabled))
			}
			if cfg.BlendState != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithBlendState(cfg.BlendState))
			}
			if cfg.CullMode != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithCullMode(*cfg.CullMode))
			}
			if cfg.Topology != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithTopology(*cfg.Topology))
			}
			if cfg.FrontFace != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithFrontFace(*cfg.FrontFace))
			}
			if cfg.WriteMask != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithWriteMask(*cfg.WriteMask))
			}
			if s.cameraGroupDesc.Entries != nil {
				matPipeOpts = append(matPipeOpts, pipeline.WithBindGroupLayoutOverride(s.cameraGroupIndex, s.cameraGroupDesc))
			}
			mp := pipeline.NewPipeline(matPipelineKey, pipeline.PipelineTypeRender, matPipeOpts...)
			if err := s.r.RegisterPipelines(mp); err != nil {
				panic(fmt.Sprintf("scene: failed to register pipeline %q for model %q material %d: %v", matPipelineKey, mdl.Name(), i, err))
			}
		}
		// Determine which fragment shader to use for GPU resource init.
		var fragShaderForMat shader.Shader
		if matPipelineKey != "" {
			if p := s.r.Pipeline(matPipelineKey); p != nil {
				fragShaderForMat = p.Shader(shader.ShaderTypeFragment)
			}
		}
		if fragShaderForMat == nil {
			fragShaderForMat = fragmentShader
		}
		providerName := fmt.Sprintf("%s_material_%d", mdl.Name(), i)
		if err := s.initMaterialGPU(mat, fragShaderForMat, providerName); err != nil {
			panic(fmt.Sprintf("scene: failed to init material GPU for model %q material %d: %v", mdl.Name(), i, err))
		}
	}

}

// animatorBindGroupPlan captures the capacity-dependent bind group descriptors and
// buffer size/usage overrides for an animator, derived from its shaders without
// performing any GPU work. rebuildAnimatorGPU reuses it to identify the
// capacity-scaled bindings that must be reallocated after Grow.
type animatorBindGroupPlan struct {
	backendType           animator.AnimatorBackendType
	computeDesc           wgpu.BindGroupLayoutDescriptor
	outputDesc            wgpu.BindGroupLayoutDescriptor
	computeUsageOverrides map[int]wgpu.BufferUsage
	computeSizeOverrides  map[int]uint64
	outputSizeOverrides   map[int]uint64
	computeOutputBinding  int
	rawPackedBinding      int
	rawScratchBinding     int
	rawOutputBinding      int
	animationDataBinding  int
	outputInstanceBinding int
	capacityBindings      []int
}

// animatorBindGroupPlan computes the bind group layout and buffer size overrides for
// an animator from its compute and vertex shaders.
//
// It performs no GPU calls; all buffer allocation happens in initAnimatorBindGroups.
//
// Parameters:
//   - anim: the Animator whose shaders are inspected
//   - computeShader: the animator's compute shader
//   - vertexShader: the animator's render vertex shader
//
// Returns:
//   - animatorBindGroupPlan: the computed bind group plan
func (s *scene) animatorBindGroupPlan(anim animator.Animator, computeShader, vertexShader shader.Shader) animatorBindGroupPlan {
	var plan animatorBindGroupPlan
	mdl := anim.Model()
	plan.backendType = anim.BackendType()

	// Identify the compute group from the compute shader's declarations.
	// The animation data binding (simple or skeletal) identifies the correct group.
	computeGroup := 0
	for _, decl := range computeShader.Declarations() {
		if decl.Type != shader.AnnotationTypeBindingGroup || decl.Group == nil {
			continue
		}
		typeArg := string(decl.Args[2])
		if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
			typeArg = strings.TrimSuffix(stripped, ">")
		}
		switch shader.AnnotationArg(typeArg) {
		case shader.AnnotationArgAnimationData, shader.AnnotationArgSkeletalAnimationData:
			computeGroup = *decl.Group
		}
	}

	// Identify the output group in the vertex shader (contains the instance buffer
	// that the compute shader's output feeds into).
	// For static models this is an @oxy:group with AnnotationArgInstanceData.
	// For skinned models this is an @oxy:provider with AnnotationArgAnimator (raw vec4 buffer).
	outputGroup := 0
	outputInstanceBinding := 0
	for _, decl := range vertexShader.Declarations() {
		if decl.Group == nil {
			continue
		}
		switch decl.Type {
		case shader.AnnotationTypeBindingGroup:
			typeArg := string(decl.Args[2])
			if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
				typeArg = strings.TrimSuffix(stripped, ">")
			}
			if shader.AnnotationArg(typeArg) == shader.AnnotationArgInstanceData {
				outputGroup = *decl.Group
				if decl.Binding != nil {
					outputInstanceBinding = *decl.Binding
				}
			}
		case shader.AnnotationTypeProvider:
			if decl.Args[0] == shader.AnnotationArgAnimator {
				outputGroup = *decl.Group
				// Provider identifies the group; the raw instance binding is always 0.
				outputInstanceBinding = 0
			}
		}
	}

	// Derive the per-instance output size from the vertex shader's instance buffer.
	// The compute shader's output buffer and the vertex shader's instance buffer are
	// backed by the same physical GPU buffer, so the per-instance stride must match.
	outputDesc := vertexShader.BindGroupLayoutDescriptor(outputGroup)
	perInstanceOutputSize := uint64((&animator.GPUInstanceData{}).Size())
	for _, entry := range outputDesc.Entries {
		if int(entry.Binding) == outputInstanceBinding && entry.Buffer.MinBindingSize > 0 {
			perInstanceOutputSize = entry.Buffer.MinBindingSize
			break
		}
	}

	// For skeletal animators the output stride is NOT the array element size (vec4 = 16 bytes)
	// but the full per-instance payload: 1 model matrix + 1 flag vec4 + MAX_BONES bone matrices.
	// The WGSL parser returns the element stride for runtime-sized arrays (array<vec4<f32>> → 16),
	// which must be scaled up to the actual per-instance stride that both the compute and vertex
	// shaders use (5 vec4 for model+flags, then 4 vec4 per bone matrix).
	if anim.BackendType() == animator.BackendTypeSkeletal {
		perInstanceOutputSize = 80 + s.maxBonesGPU*64
	}

	// Compute skeletal-specific sizing context (bone count, packed buffer size).
	var boneCount uint64
	var packedBufferSize uint64
	if anim.BackendType() == animator.BackendTypeSkeletal && mdl.Skinned() && mdl.Skeleton() != nil {
		boneCount = uint64(len(mdl.Skeleton().Bones))

		// Compute packed animation buffer size from model data.
		// Packed layout: [clips × 4 u32] [channels × 8 u32] [keyframes × 16 u32]
		totalClips := 0
		totalChannels := 0
		totalKeyframes := 0
		for _, clip := range mdl.Animations() {
			totalClips++
			for _, ch := range clip.Channels {
				totalChannels++
				totalKeyframes += len(ch.PositionKeys) + len(ch.RotationKeys) + len(ch.ScaleKeys)
			}
		}
		totalU32s := totalClips*4 + totalChannels*8 + totalKeyframes*16
		packedBufferSize = uint64(totalU32s) * 4
		if packedBufferSize < 4 {
			packedBufferSize = 4
		}
	}

	// Build buffer size and usage overrides for the compute group.
	// Simple animators: all storage buffers are per-instance (maxInst × element stride).
	// Skeletal animators: bone and packed data are shared (not per-instance), scratch needs
	// extra capacity for blending (2 slots per instance × boneCount matrices).
	maxInst := uint64(anim.MaxInstances())
	computeDesc := computeShader.BindGroupLayoutDescriptor(computeGroup)
	computeSizeOverrides := make(map[int]uint64)
	computeUsageOverrides := make(map[int]wgpu.BufferUsage)

	// Build a binding→type map from the compute shader's declarations for typed bindings.
	computeBindingTypes := make(map[int]shader.AnnotationArg)
	animationDataBinding := -1
	for _, decl := range computeShader.Declarations() {
		if decl.Type != shader.AnnotationTypeBindingGroup || decl.Binding == nil {
			continue
		}
		typeArg := string(decl.Args[2])
		if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
			typeArg = strings.TrimSuffix(stripped, ">")
		}
		typedArg := shader.AnnotationArg(typeArg)
		computeBindingTypes[*decl.Binding] = typedArg
		if typedArg == shader.AnnotationArgAnimationData {
			animationDataBinding = *decl.Binding
		}
	}

	// Resolve raw bindings from provider declarations for output, packed, and scratch buffers.
	rawOutputBinding, rawPackedBinding, rawScratchBinding := -1, -1, -1
	for _, decl := range computeShader.Declarations() {
		if decl.Type != shader.AnnotationTypeProvider || decl.Binding == nil {
			continue
		}
		switch decl.Args[0] {
		case shader.AnnotationArgAnimatorOutput:
			rawOutputBinding = *decl.Binding
		case shader.AnnotationArgAnimatorPacked:
			rawPackedBinding = *decl.Binding
		case shader.AnnotationArgAnimatorScratch:
			rawScratchBinding = *decl.Binding
		}
	}

	computeOutputBinding := -1
	for _, entry := range computeDesc.Entries {
		binding := int(entry.Binding)

		// Check annotated bindings first.
		if typeArg, ok := computeBindingTypes[binding]; ok {
			switch typeArg {
			case shader.AnnotationArgIndirectArgs:
				// Indirect args buffer needs the Indirect usage flag for DrawIndexedIndirect.
				computeUsageOverrides[binding] = wgpu.BufferUsageIndirect
			case shader.AnnotationArgBoneInfo:
				// Shared bone info buffer: one entry per bone, not per-instance.
				if entry.Buffer.MinBindingSize > 0 {
					computeSizeOverrides[binding] = boneCount * entry.Buffer.MinBindingSize
				}
			case shader.AnnotationArgModelData:
				// Per-instance model matrices from CPU.
				if entry.Buffer.MinBindingSize > 0 {
					computeSizeOverrides[binding] = maxInst * entry.Buffer.MinBindingSize
					plan.capacityBindings = append(plan.capacityBindings, binding)
				}
			case shader.AnnotationArgAnimationGlobals, shader.AnnotationArgGlobalData:
				// Uniform buffer — fixed size from the parser, no override needed.
			default:
				// Per-instance storage buffers (animation data, skeletal animation data, etc.).
				if (entry.Buffer.Type == wgpu.BufferBindingTypeStorage || entry.Buffer.Type == wgpu.BufferBindingTypeReadOnlyStorage) &&
					entry.Buffer.MinBindingSize > 0 {
					computeSizeOverrides[binding] = maxInst * entry.Buffer.MinBindingSize
					plan.capacityBindings = append(plan.capacityBindings, binding)
				}
			}
			continue
		}

		// Handle raw (un-annotated) bindings by resolved var name.
		switch binding {
		case rawOutputBinding:
			// Output buffer stores per-instance data that the vertex shader reads.
			computeSizeOverrides[binding] = maxInst * perInstanceOutputSize
			computeOutputBinding = binding
			plan.capacityBindings = append(plan.capacityBindings, binding)
		case rawPackedBinding:
			// Packed animation data buffer: clips, channels, keyframes packed as u32 array.
			computeSizeOverrides[binding] = packedBufferSize
		case rawScratchBinding:
			// Scratch bone matrix workspace: 2 slots per instance (for blending) × boneCount × mat4x4.
			computeSizeOverrides[binding] = maxInst * boneCount * 2 * 64
			plan.capacityBindings = append(plan.capacityBindings, binding)
		}
	}

	// Build buffer size overrides for the output group (vertex shader instance buffer).
	// The shared buffer is already set on the output BGP for the instance binding,
	// so InitBindGroup will reuse it rather than creating a new buffer.
	outputSizeOverrides := make(map[int]uint64)
	for _, entry := range outputDesc.Entries {
		if int(entry.Binding) == outputInstanceBinding &&
			(entry.Buffer.Type == wgpu.BufferBindingTypeStorage || entry.Buffer.Type == wgpu.BufferBindingTypeReadOnlyStorage) &&
			entry.Buffer.MinBindingSize > 0 {
			outputSizeOverrides[int(entry.Binding)] = maxInst * perInstanceOutputSize
		}
	}

	plan.computeDesc = computeDesc
	plan.outputDesc = outputDesc
	plan.computeUsageOverrides = computeUsageOverrides
	plan.computeSizeOverrides = computeSizeOverrides
	plan.outputSizeOverrides = outputSizeOverrides
	plan.computeOutputBinding = computeOutputBinding
	plan.rawPackedBinding = rawPackedBinding
	plan.rawScratchBinding = rawScratchBinding
	plan.rawOutputBinding = rawOutputBinding
	plan.animationDataBinding = animationDataBinding
	plan.outputInstanceBinding = outputInstanceBinding

	return plan
}

// initAnimatorBindGroups allocates the compute and output bind groups (slots 0 and 1)
// for an animator using a previously computed plan.
//
// Parameters:
//   - anim: the Animator whose bind groups are initialized
//   - plan: the bind group plan produced by animatorBindGroupPlan
//
// Returns:
//   - error: error if one occurs
func (s *scene) initAnimatorBindGroups(anim animator.Animator, plan animatorBindGroupPlan) error {
	mdl := anim.Model()

	anim.ComputeBindGroupProvider().SetSlot(0)
	anim.OutputBindGroupProvider().SetSlot(0)

	if err := s.r.InitBindGroup(anim.ComputeBindGroupProvider(), plan.computeDesc, plan.computeUsageOverrides, plan.computeSizeOverrides); err != nil {
		return fmt.Errorf("scene: failed to init compute BGP for model %q: %v", mdl.Name(), err)
	}

	// Share the compute output buffer with the vertex shader's output BGP.
	// The compute shader writes per-instance data into the output buffer through the compute BGP,
	// and the vertex shader reads it from instance_buffer through the output BGP.
	// These must reference the same physical GPU buffer.
	if plan.computeOutputBinding >= 0 {
		if sharedBuf := anim.ComputeBindGroupProvider().Buffer(plan.computeOutputBinding); sharedBuf != nil {
			anim.OutputBindGroupProvider().SetBuffer(plan.outputInstanceBinding, sharedBuf)
		}
	}

	if err := s.r.InitBindGroup(anim.OutputBindGroupProvider(), plan.outputDesc, nil, plan.outputSizeOverrides); err != nil {
		return fmt.Errorf("scene: failed to init output BGP for model %q: %v", mdl.Name(), err)
	}

	// Slot-1 init for compute BGP and output BGP.
	// CPU-written bindings get fresh slot-1 buffers; GPU-only bindings share slot-0 physical buffers.
	computeProvider := anim.ComputeBindGroupProvider()
	outputProvider := anim.OutputBindGroupProvider()

	var slot0OutputBuf, slot0PackedBuf, slot0ScratchBuf *wgpu.Buffer
	if plan.computeOutputBinding >= 0 {
		slot0OutputBuf = computeProvider.Buffer(plan.computeOutputBinding)
	}
	if plan.rawPackedBinding >= 0 {
		slot0PackedBuf = computeProvider.Buffer(plan.rawPackedBinding)
	}
	if plan.rawScratchBinding >= 0 {
		slot0ScratchBuf = computeProvider.Buffer(plan.rawScratchBinding)
	}

	computeProvider.SetSlot(1)
	if slot0OutputBuf != nil {
		computeProvider.SetBuffer(plan.computeOutputBinding, slot0OutputBuf)
	}
	if slot0PackedBuf != nil {
		computeProvider.SetBuffer(plan.rawPackedBinding, slot0PackedBuf)
	}
	if slot0ScratchBuf != nil {
		computeProvider.SetBuffer(plan.rawScratchBinding, slot0ScratchBuf)
	}
	if err := s.r.InitBindGroup(computeProvider, plan.computeDesc, plan.computeUsageOverrides, plan.computeSizeOverrides); err != nil {
		return fmt.Errorf("scene: failed to init compute BGP slot 1 for model %q: %v", mdl.Name(), err)
	}
	computeProvider.SetSlot(0)

	if slot0OutputBuf != nil {
		outputProvider.SetSlot(1)
		outputProvider.SetBuffer(plan.outputInstanceBinding, slot0OutputBuf)
		if err := s.r.InitBindGroup(outputProvider, plan.outputDesc, nil, plan.outputSizeOverrides); err != nil {
			return fmt.Errorf("scene: failed to init output BGP slot 1 for model %q: %v", mdl.Name(), err)
		}
		outputProvider.SetSlot(0)
	}

	if plan.backendType == animator.BackendTypeSimple && plan.animationDataBinding >= 0 {
		s.initSimpleShadowAnimationProvider(anim, plan.animationDataBinding)
	}

	return nil
}

// rebuildAnimatorGPU reallocates the capacity-scaled GPU buffers for an animator
// after Grow increased MaxInstances. It nils only the capacity-scaled bindings so
// shared (packed, bone info, indirect, uniform) buffers survive, then re-runs the
// bind group initialization for both slots.
//
// Parameters:
//   - anim: the Animator whose GPU buffers are rebuilt
//
// Returns:
//   - error: error if one occurs
func (s *scene) rebuildAnimatorGPU(anim animator.Animator) error {
	mdl := anim.Model()
	if mdl == nil {
		return fmt.Errorf("scene: cannot rebuild animator GPU resources without a Model")
	}

	cp := s.r.Pipeline(mdl.ComputePipelineKey())
	rp := s.r.Pipeline(mdl.Name())
	if cp == nil || rp == nil {
		return fmt.Errorf("scene: missing pipeline while rebuilding animator GPU resources for model %q", mdl.Name())
	}

	computeShader := cp.Shader(shader.ShaderTypeCompute)
	vertexShader := rp.Shader(shader.ShaderTypeVertex)
	if computeShader == nil || vertexShader == nil {
		return fmt.Errorf("scene: missing shader while rebuilding animator GPU resources for model %q", mdl.Name())
	}

	plan := s.animatorBindGroupPlan(anim, computeShader, vertexShader)

	slot := s.r.CurrentFrameSlot()
	computeProvider := anim.ComputeBindGroupProvider()
	outputProvider := anim.OutputBindGroupProvider()
	if computeProvider == nil || outputProvider == nil {
		return fmt.Errorf("scene: missing bind group provider while rebuilding animator GPU resources for model %q", mdl.Name())
	}

	for idx := 0; idx < 2; idx++ {
		computeProvider.SetSlot(idx)
		for _, b := range plan.capacityBindings {
			computeProvider.SetBuffer(b, nil)
		}
		outputProvider.SetSlot(idx)
		outputProvider.SetBuffer(plan.outputInstanceBinding, nil)
	}

	if err := s.initAnimatorBindGroups(anim, plan); err != nil {
		return err
	}

	computeProvider.SetSlot(slot)
	outputProvider.SetSlot(slot)
	if h := anim.HiZBindGroupProvider(); h != nil {
		h.SetSlot(slot)
	}
	if sp := s.shadowAnimationProviders[anim]; sp != nil {
		sp.SetSlot(slot)
	}

	if err := s.refreshAnimatorDerivedGroups(anim); err != nil {
		return err
	}

	return nil
}

// refreshAnimatorDerivedGroups re-points scene-owned bind groups that captured the
// animator's capacity-scaled buffers at the buffers produced by initAnimatorBindGroups.
func (s *scene) refreshAnimatorDerivedGroups(anim animator.Animator) error {
	if anim == nil {
		return nil
	}
	animCompute := anim.ComputeBindGroupProvider()
	if animCompute == nil {
		return fmt.Errorf("scene: animator compute bind group provider is nil while refreshing derived groups")
	}
	slot := s.r.CurrentFrameSlot()
	if sgIdx, ok := s.physicsSyncAnimMap[anim]; ok {
		if bgp := s.physicsSyncGroup[sgIdx]; bgp != nil {
			if err := s.refreshPhysicsSyncGroup(bgp, animCompute, sgIdx, slot); err != nil {
				return err
			}
		}
	}
	for _, g := range s.boneParticleUpdateGroups {
		if g == nil || g.bgp == nil || g.anim != anim {
			continue
		}
		if err := s.refreshBoneParticleUpdateGroup(g, animCompute, slot); err != nil {
			return err
		}
	}
	for _, g := range s.meshColliderUpdateGroups {
		if g == nil || g.skinBGP == nil || g.anim != anim {
			continue
		}
		if err := s.refreshMeshColliderUpdateGroup(g, animCompute, slot); err != nil {
			return err
		}
	}
	animCompute.SetSlot(slot)
	return nil
}

// mapPipelineConfigShaderType maps a typed pipeline configuration shader type to
// the shader package's shader type.
//
// Parameters:
//   - t: the pipeline configuration shader type
//
// Returns:
//   - shader.ShaderType: the corresponding shader type
func mapPipelineConfigShaderType(t pipelineconfig.ShaderType) shader.ShaderType {
	switch t {
	case pipelineconfig.ShaderTypeVertex:
		return shader.ShaderTypeVertex
	case pipelineconfig.ShaderTypeFragment:
		return shader.ShaderTypeFragment
	case pipelineconfig.ShaderTypeCompute:
		return shader.ShaderTypeCompute
	default:
		return shader.ShaderTypeVertex
	}
}

// initSimpleShadowAnimationProvider initializes the raw AnimationData bind group
// used by the non-skinned shadow depth shader.
//
// Parameters:
//   - anim: the simple animator whose AnimationData buffers back shadow draws
//   - animationDataBinding: compute bind-group binding index for array<animation_data>
func (s *scene) initSimpleShadowAnimationProvider(anim animator.Animator, animationDataBinding int) {
	if anim == nil || animationDataBinding < 0 {
		return
	}

	computeProvider := anim.ComputeBindGroupProvider()
	if computeProvider == nil {
		return
	}

	shadowVertShader := shader.NewShader("_shadow_simple_anim_init", shader.ShaderTypeVertex,
		"engine/light/assets/shadow-depth-vert.wgsl", shader.WithInjections(s.injections))
	shadowDesc := shadowVertShader.BindGroupLayoutDescriptor(1)
	bgp := bind_group_provider.NewBindGroupProvider(fmt.Sprintf("shadow_simple_anim_%p", anim))

	modelName := "<nil>"
	if mdl := anim.Model(); mdl != nil {
		modelName = mdl.Name()
	}

	currentSlot := s.r.CurrentFrameSlot()

	computeProvider.SetSlot(0)
	slot0AnimBuf := computeProvider.Buffer(animationDataBinding)
	if slot0AnimBuf == nil {
		computeProvider.SetSlot(currentSlot)
		panic(fmt.Sprintf("scene: missing AnimationData buffer at binding %d (slot 0) for model %q", animationDataBinding, modelName))
	}
	bgp.SetSlot(0)
	bgp.SetBuffer(0, slot0AnimBuf)
	if err := s.r.InitBindGroup(bgp, shadowDesc, nil, nil); err != nil {
		computeProvider.SetSlot(currentSlot)
		panic(fmt.Sprintf("scene: failed to init simple shadow animation BGP for model %q: %v", modelName, err))
	}

	computeProvider.SetSlot(1)
	slot1AnimBuf := computeProvider.Buffer(animationDataBinding)
	if slot1AnimBuf == nil {
		computeProvider.SetSlot(currentSlot)
		panic(fmt.Sprintf("scene: missing AnimationData buffer at binding %d (slot 1) for model %q", animationDataBinding, modelName))
	}
	bgp.SetSlot(1)
	bgp.SetBuffer(0, slot1AnimBuf)
	if err := s.r.InitBindGroup(bgp, shadowDesc, nil, nil); err != nil {
		computeProvider.SetSlot(currentSlot)
		panic(fmt.Sprintf("scene: failed to init simple shadow animation BGP slot 1 for model %q: %v", modelName, err))
	}

	computeProvider.SetSlot(currentSlot)
	bgp.SetSlot(currentSlot)

	if s.shadowAnimationProviders == nil {
		s.shadowAnimationProviders = make(map[animator.Animator]bind_group_provider.BindGroupProvider)
	}
	if old := s.shadowAnimationProviders[anim]; old != nil {
		releaseSharedBufferBindGroupProvider(old)
	}
	s.shadowAnimationProviders[anim] = bgp
}

// releaseSharedBufferBindGroupProvider clears shared buffer references before
// releasing provider-owned bind groups and layout.
//
// Parameters:
//   - provider: bind group provider that may reference externally-owned buffers
func releaseSharedBufferBindGroupProvider(provider bind_group_provider.BindGroupProvider) {
	if provider == nil {
		return
	}

	for slot := 0; slot < 2; slot++ {
		provider.SetSlot(slot)
		provider.SetBuffers(nil)
	}

	provider.Release()
}

// releaseSharedTextureViewBindGroupProvider clears shared texture view references
// before releasing provider-owned bind groups and layout.
//
// Parameters:
//   - provider: bind group provider that may reference externally-owned texture views
func releaseSharedTextureViewBindGroupProvider(provider bind_group_provider.BindGroupProvider) {
	if provider == nil {
		return
	}
	for slot := 0; slot < 2; slot++ {
		provider.SetSlot(slot)
		provider.SetTextureViews(nil)
	}
	provider.SetSlot(0)
	provider.Release()
}

// computeWorkgroupSize2D returns the workgroup size for a 2D compute dispatch.
//
// Falls back to the provided defaults if the pipeline or shader is not available.
func (s *scene) computeWorkgroupSize2D(pipeKey string, defaultX, defaultY uint32) (uint32, uint32) {
	pipe := s.r.Pipeline(pipeKey)
	if pipe == nil {
		return defaultX, defaultY
	}
	shdr := pipe.Shader(shader.ShaderTypeCompute)
	if shdr == nil {
		return defaultX, defaultY
	}
	wgSize := shdr.WorkgroupSize()
	x := wgSize[0]
	y := wgSize[1]
	if x == 0 {
		x = defaultX
	}
	if y == 0 {
		y = defaultY
	}
	return x, y
}

// releaseResolutionDependentResources releases old GPU textures and bind groups
// before resize re-initialization.
func (s *scene) releaseResolutionDependentResources() {
	gbh := s.gBufferHandler
	if gbh.Enabled() {
		for slot := 0; slot < 2; slot++ {
			gbh.SetSlot(slot)
			if v := gbh.NormalTextureView(); v != nil {
				v.Release()
			}
			if t := gbh.NormalTexture(); t != nil {
				t.Release()
			}
			gbh.SetNormalTextureView(nil)
			gbh.SetNormalTexture(nil)
			if v := gbh.AlbedoTextureView(); v != nil {
				v.Release()
			}
			if t := gbh.AlbedoTexture(); t != nil {
				t.Release()
			}
			gbh.SetAlbedoTextureView(nil)
			gbh.SetAlbedoTexture(nil)
			if v := gbh.DepthTextureView(); v != nil {
				v.Release()
			}
			if t := gbh.DepthTexture(); t != nil {
				t.Release()
			}
			gbh.SetDepthTextureView(nil)
			gbh.SetDepthTexture(nil)
		}
		gbh.SetSlot(0)
	}

	ssaoH := s.ssaoHandler
	if ssaoH.Enabled() {
		for slot := 0; slot < 2; slot++ {
			ssaoH.SetSlot(slot)
			if v := ssaoH.RawTextureView(); v != nil {
				v.Release()
			}
			if t := ssaoH.RawTexture(); t != nil {
				t.Release()
			}
			ssaoH.SetRawTextureView(nil)
			ssaoH.SetRawTexture(nil)
			if v := ssaoH.BlurredTextureView(); v != nil {
				v.Release()
			}
			if t := ssaoH.BlurredTexture(); t != nil {
				t.Release()
			}
			ssaoH.SetBlurredTextureView(nil)
			ssaoH.SetBlurredTexture(nil)
			if v := ssaoH.ScratchTextureView(); v != nil {
				v.Release()
			}
			if t := ssaoH.ScratchTexture(); t != nil {
				t.Release()
			}
			ssaoH.SetScratchTextureView(nil)
			ssaoH.SetScratchTexture(nil)
		}
		ssaoH.SetSlot(0)
		for _, key := range []string{"ssao_compute", "ssao_blur_h", "ssao_blur_v"} {
			if bgp := ssaoH.Bgp(key); bgp != nil {
				if bg := bgp.BindGroup(); bg != nil {
					bg.Release()
				}
				bgp.SetBindGroup(nil)
			}
		}
	}

	if bgp := s.lightHandler.Bgp("ssao_lit"); bgp != nil {
		if bg := bgp.BindGroup(); bg != nil {
			bg.Release()
		}
		bgp.SetBindGroup(nil)
	}

	csh := s.lightHandler.ContactShadowHandler()
	if csh.Enabled() {
		for slot := 0; slot < 2; slot++ {
			csh.SetSlot(slot)
			if v := csh.TextureView(); v != nil {
				v.Release()
			}
			if t := csh.Texture(); t != nil {
				t.Release()
			}
			csh.SetTextureView(nil)
			csh.SetTexture(nil)
		}
		csh.SetSlot(0)
		if bgp := csh.Bgp("contact_shadow_compute"); bgp != nil {
			for slot := 0; slot < 2; slot++ {
				bgp.SetSlot(slot)
				if bg := bgp.BindGroup(); bg != nil {
					bg.Release()
				}
				bgp.SetBindGroup(nil)
			}
			bgp.SetSlot(0)
		}
	}

	sh := s.lightHandler.ShadowHandler()
	if sh.CSMAtlasTexture() != nil {
		if bgp := sh.Bgp("csm_shadow_lit"); bgp != nil {
			if bg := bgp.BindGroup(); bg != nil {
				bg.Release()
			}
			bgp.SetBindGroup(nil)
		}
	}

	ch := s.compositionHandler
	if ch.Enabled() {
		mipCount := ch.BloomMipCount()
		for slot := 0; slot < 2; slot++ {
			ch.SetSlot(slot)
			if v := ch.HDRTextureView(); v != nil {
				v.Release()
			}
			if t := ch.HDRTexture(); t != nil {
				t.Release()
			}
			ch.SetHDRTextureView(nil)
			ch.SetHDRTexture(nil)
			if v := ch.MSAATextureView(); v != nil {
				v.Release()
			}
			if t := ch.MSAATexture(); t != nil {
				t.Release()
			}
			ch.SetMSAATextureView(nil)
			ch.SetMSAATexture(nil)
			if v := ch.DepthTextureView(); v != nil {
				v.Release()
			}
			if t := ch.DepthTexture(); t != nil {
				t.Release()
			}
			ch.SetDepthTextureView(nil)
			ch.SetDepthTexture(nil)
			if ch.BloomDownTexture() != nil {
				ch.BloomDownTexture().Release()
			}
			for _, v := range ch.BloomDownReadViews() {
				if v != nil {
					v.Release()
				}
			}
			for _, v := range ch.BloomDownStorageViews() {
				if v != nil {
					v.Release()
				}
			}
			ch.SetBloomDownTexture(nil)
			ch.SetBloomDownReadViews(nil)
			ch.SetBloomDownStorageViews(nil)
			if ch.BloomUpTexture() != nil {
				ch.BloomUpTexture().Release()
			}
			for _, v := range ch.BloomUpReadViews() {
				if v != nil {
					v.Release()
				}
			}
			for _, v := range ch.BloomUpStorageViews() {
				if v != nil {
					v.Release()
				}
			}
			if ch.BloomUpMip0View() != nil {
				ch.BloomUpMip0View().Release()
			}
			ch.SetBloomUpTexture(nil)
			ch.SetBloomUpReadViews(nil)
			ch.SetBloomUpStorageViews(nil)
			ch.SetBloomUpMip0View(nil)
		}
		ch.SetSlot(0)
		if bgp := ch.Bgp("composition"); bgp != nil {
			bgp.SetSampler(1, nil)
			bgp.SetSampler(3, nil)
			if bg := bgp.BindGroup(); bg != nil {
				bg.Release()
			}
			bgp.SetBindGroup(nil)
		}
		if bgp := ch.Bgp("luminance_compute"); bgp != nil {
			if bg := bgp.BindGroup(); bg != nil {
				bg.Release()
			}
			bgp.SetBindGroup(nil)
		}
		for i := 0; i < mipCount; i++ {
			if bgp := ch.Bgp(fmt.Sprintf("bloom_down_%d", i)); bgp != nil {
				bgp.SetSamplers(nil)
				bgp.Release()
			}
			if bgp := ch.Bgp(fmt.Sprintf("bloom_up_%d", i)); bgp != nil {
				bgp.SetSamplers(nil)
				bgp.Release()
			}
		}
		if samp := ch.LinearSampler(); samp != nil {
			samp.Release()
		}
		ch.SetLinearSampler(nil)
	}

	ssrH := s.ssrHandler
	if ssrH.Enabled() {
		hizMipCount := ssrH.HiZMipCount()
		for slot := 0; slot < 2; slot++ {
			ssrH.SetSlot(slot)
			if v := ssrH.SSRTextureView(); v != nil {
				v.Release()
			}
			if t := ssrH.SSRTexture(); t != nil {
				t.Release()
			}
			ssrH.SetSSRTextureView(nil)
			ssrH.SetSSRTexture(nil)
			if v := ssrH.HiZTextureView(); v != nil {
				v.Release()
			}
			if t := ssrH.HiZTexture(); t != nil {
				t.Release()
			}
			for _, v := range ssrH.HiZMipReadViews() {
				if v != nil {
					v.Release()
				}
			}
			for _, v := range ssrH.HiZStorageViews() {
				if v != nil {
					v.Release()
				}
			}
			ssrH.SetHiZTextureView(nil)
			ssrH.SetHiZTexture(nil)
			ssrH.SetHiZMipReadViews(nil)
			ssrH.SetHiZStorageViews(nil)
		}
		ssrH.SetSlot(0)
		if bgp := ssrH.Bgp("ssr_compute"); bgp != nil {
			if bg := bgp.BindGroup(); bg != nil {
				bg.Release()
			}
			bgp.SetBindGroup(nil)
		}
		if bgp := ssrH.Bgp("hiz_init"); bgp != nil {
			bgp.Release()
		}
		for i := 1; i < hizMipCount; i++ {
			if bgp := ssrH.Bgp(fmt.Sprintf("hiz_down_%d", i)); bgp != nil {
				bgp.Release()
			}
		}
		if bgp := ssrH.Bgp("hiz_init_max"); bgp != nil {
			bgp.Release()
		}
		for i := 1; i < hizMipCount; i++ {
			if bgp := ssrH.Bgp(fmt.Sprintf("hiz_down_max_%d", i)); bgp != nil {
				bgp.Release()
			}
		}
	}

	taaH := s.taaHandler
	if taaH != nil && taaH.Enabled() {
		for slot := 0; slot < 2; slot++ {
			taaH.SetSlot(slot)
			if v := taaH.TAATextureView(); v != nil {
				v.Release()
			}
			if t := taaH.TAATexture(); t != nil {
				t.Release()
			}
			taaH.SetTAATextureView(nil)
			taaH.SetTAATexture(nil)
		}
		taaH.SetSlot(0)
		for _, key := range []string{"taa_resolve_0", "taa_resolve_1"} {
			if bgp := taaH.Bgp(key); bgp != nil {
				if bg := bgp.BindGroup(); bg != nil {
					bg.Release()
				}
				bgp.SetBindGroup(nil)
			}
		}

		if sv := taaH.SharpenTextureView(); sv != nil {
			sv.Release()
		}
		if st := taaH.SharpenTexture(); st != nil {
			st.Release()
		}
		taaH.SetSharpenTextureView(nil)
		taaH.SetSharpenTexture(nil)

		for _, key := range []string{"taa_sharpen_0", "taa_sharpen_1"} {
			if bgp := taaH.Bgp(key); bgp != nil {
				if bg := bgp.BindGroup(); bg != nil {
					bg.Release()
				}
				bgp.SetBindGroup(nil)
			}
		}
	}

	if s.fluidRefractionColorView != nil {
		s.fluidRefractionColorView.Release()
	}
	if s.fluidRefractionColorTex != nil {
		s.fluidRefractionColorTex.Release()
	}
	if s.fluidRefractionDepthView != nil {
		s.fluidRefractionDepthView.Release()
	}
	if s.fluidRefractionDepthTex != nil {
		s.fluidRefractionDepthTex.Release()
	}
	s.fluidRefractionColorView = nil
	s.fluidRefractionColorTex = nil
	s.fluidRefractionDepthView = nil
	s.fluidRefractionDepthTex = nil
}

// (RegisterPipelines checks pipelineCache for existing keys). InitBindGroup
// reuses existing layouts and buffers.
func (s *scene) resizePostProcessing() {
	if !s.postProcessingInitialized {
		return
	}

	s.r.WaitIdle()
	s.releaseResolutionDependentResources()
	s.drawBindGroupCache = nil

	if s.gBufferHandler.Enabled() {
		s.initGBuffer()
	}
	if s.ssaoHandler.Enabled() {
		s.initSSAO()
	}
	if s.lightHandler.ContactShadowHandler().Enabled() {
		s.initContactShadows()
	}

	litFragShader := shader.NewShader("_lit_frag_resize", shader.ShaderTypeFragment,
		"engine/light/assets/lit-frag-csm.wgsl", shader.WithInjections(s.injections))

	s.initSSAOLitBindGroup(litFragShader)

	if s.lightHandler.ShadowHandler().CSMAtlasTexture() != nil {
		s.initCSMShadowLitBindGroup(litFragShader)
	}

	if s.compositionHandler.Enabled() {
		s.initComposition()
	}
	if s.fluidInitialized && s.compositionHandler.Enabled() {
		s.initFluidRefractionTextures()
		s.rebindFluidSSAOLit(litFragShader)
	}
	if s.ssrHandler.Enabled() {
		s.initSSR()
	}

	if s.ssrHandler.Enabled() && s.compositionHandler.Enabled() {
		compBGP := s.compositionHandler.Bgp("composition")
		if compBGP != nil && s.ssrHandler.SSRTextureView() != nil {
			compBGP.SetTextureView(2, s.ssrHandler.SSRTextureView())
			compFrag := shader.NewShader("_composition_frag_rebind", shader.ShaderTypeFragment,
				"engine/renderer/postprocessing/composition/assets/composition-frag.wgsl", shader.WithInjections(s.injections))
			compDesc := compFrag.BindGroupLayoutDescriptor(0)
			sizeOverrides := map[int]uint64{
				4: uint64((&composition.GPUCompositionParams{}).Size()),
			}
			if err := s.r.InitBindGroup(compBGP, compDesc, nil, sizeOverrides); err != nil {
				panic(fmt.Sprintf("scene: failed to re-init composition bind group on resize: %v", err))
			}
		}
	}

	if s.taaHandler != nil && s.taaHandler.Enabled() {
		s.initTAA()
	}
}

// pruneAnimator removes an empty animator from the pool and releases all GPU
// resources it owns.
// Mesh provider GPU resources are not released — they are model-owned and may
// be shared across animators.
func (s *scene) pruneAnimator(a animator.Animator) {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Remove from animatorPool.
	mdl := a.Model()
	if mdl != nil {
		pool := s.animatorPool[mdl]
		for i, p := range pool {
			if p == a {
				pool = append(pool[:i], pool[i+1:]...)
				break
			}
		}
		if len(pool) == 0 {
			delete(s.animatorPool, mdl)
		} else {
			s.animatorPool[mdl] = pool
		}
	}

	// Release shadow indirect buffer.
	if buf, ok := s.shadowIndirectBuffers[a]; ok && buf != nil {
		buf.Release()
	}
	delete(s.shadowIndirectBuffers, a)
	delete(s.animIndirectBinding, a)
	if bgp, ok := s.shadowAnimationProviders[a]; ok && bgp != nil {
		releaseSharedBufferBindGroupProvider(bgp)
	}
	delete(s.shadowAnimationProviders, a)

	// The Hi-Z provider binds scene/SSR-owned texture views; clear those
	// references before releasing so Release only frees animator-owned resources.
	releaseSharedTextureViewBindGroupProvider(a.HiZBindGroupProvider())

	// Release animator GPU resources (compute + output BGPs, both slots).
	a.Release()

	// Remove reverse-index entry.
	delete(s.instanceLookup, a)
	delete(s.lodLevelCache, a)

	s.drawCacheDirty = true
	// Notify the shadow system to re-render next frame, clearing any stale atlas entries.
	if sh := s.lightHandler.ShadowHandler(); sh != nil {
		sh.MarkAllDirty()
	}
}

// refreshAnimatorHiZBindGroups rebuilds the Hi-Z bind groups for all registered animators
// using the current SSR Hi-Z texture views. Must be called when the Hi-Z texture changes
// (e.g. after initSSR or a resize). Lock-free — caller must hold s.mu or guarantee
// exclusive access (initSSR already holds s.mu.Lock()).
func (s *scene) refreshAnimatorHiZBindGroups() {
	if s.lightHandler == nil {
		return
	}
	ssrH := s.ssrHandler
	if ssrH == nil {
		return
	}

	hizViews := [2]*wgpu.TextureView{}
	maxHizViews := [2]*wgpu.TextureView{}
	for slot := 0; slot < 2; slot++ {
		ssrH.SetSlot(slot)
		hizViews[slot] = ssrH.HiZTextureView()
		maxHizViews[slot] = ssrH.HiZMaxTextureView()
	}
	ssrH.SetSlot(0)

	for _, animGroup := range s.animatorPool {
		for _, a := range animGroup {
			hiZBGP := a.HiZBindGroupProvider()
			if hiZBGP == nil {
				continue
			}
			mdl := a.Model()
			if mdl == nil {
				continue
			}
			computeKey := mdl.ComputePipelineKey()
			pipe := s.r.Pipeline(computeKey)
			if pipe == nil {
				continue
			}
			computeShdr := pipe.Shader(shader.ShaderTypeCompute)
			if computeShdr == nil {
				continue
			}
			hiZDesc := computeShdr.BindGroupLayoutDescriptor(1)
			for slot := 0; slot < 2; slot++ {
				view := hizViews[slot]
				if view == nil {
					view = s.hizFallbackView
				}
				if view == nil {
					continue
				}
				maxView := maxHizViews[slot]
				if maxView == nil {
					maxView = s.hizFallbackView
				}
				if maxView == nil {
					continue
				}
				hiZBGP.SetSlot(slot)
				hiZBGP.SetTextureView(0, view)
				hiZBGP.SetTextureView(1, maxView)
				if err := s.r.InitBindGroup(hiZBGP, hiZDesc, nil, nil); err != nil {
					continue
				}
			}
			hiZBGP.SetSlot(0)
		}
	}
}

func (s *scene) prepareTAA() {
	if s.lightHandler == nil || s.cam == nil {
		return
	}
	taaH := s.taaHandler
	if taaH == nil || !taaH.Enabled() {
		return
	}

	// Halton sequence for sub-pixel jitter (base 2 for X, base 3 for Y).
	// Returns value in [-0.5, 0.5] pixel space, then converted to NDC.
	halton := func(index uint64, base uint64) float32 {
		var result float64
		f := 1.0 / float64(base)
		i := index
		for i > 0 {
			result += f * float64(i%base)
			i /= base
			f /= float64(base)
		}
		return float32(result - 0.5) // center around 0
	}

	// Wrap the Halton sequence at N=8 per Yang et al. [YNS*09] §3.1 recommendation.
	// UE4 uses an 8-sample Halton(2,3) sequence by default. Bounded wrapping ensures
	// all 8 sub-pixel positions are evenly covered each cycle regardless of frame count,
	// and avoids floating-point precision issues in the Halton computation at high indices.
	nextIdx := (taaH.FrameIndex() + 1) % 8
	jitterScale := taaH.JitterScale()
	jx := halton(nextIdx, 2) * jitterScale
	jy := halton(nextIdx, 3) * jitterScale
	taaH.AdvanceFrame(jx, jy)

	// Convert pixel jitter to projection-matrix NDC element units.
	sw := float32(taaH.ScreenWidth())
	sh := float32(taaH.ScreenHeight())
	var ndcX, ndcY float32
	if sw > 0 {
		ndcX = jx * 2.0 / sw
	}
	if sh > 0 {
		ndcY = jy * 2.0 / sh
	}

	// Schedule the jitter for the NEXT frame's cam.Update().
	s.cam.SetJitter(ndcX, ndcY)

	// Build GPUTAAParams from the camera's CURRENT (jittered) matrices.
	// currVP reflects the jittered VP for the current frame (applied last frame's prepareTAA jitter).
	// prevVP reflects the jittered VP that was active in the previous frame.
	currVP := s.cam.ViewProjectionMatrix()
	var invCurrVP [16]float32
	common.Invert4(invCurrVP[:], currVP[:])
	rawHistoryOnly := float32(0.0)
	if taaH.RawHistoryOnly() {
		rawHistoryOnly = 1.0
	}

	params := taa.GPUTAAParams{
		InvCurrViewProj:           invCurrVP,
		PrevViewProj:              s.cam.PrevViewProjectionMatrix(),
		JitterCurr:                [2]float32{taaH.JitterX(), taaH.JitterY()},
		JitterPrev:                [2]float32{taaH.PrevJitterX(), taaH.PrevJitterY()},
		ScreenWidth:               float32(taaH.ScreenWidth()),
		ScreenHeight:              float32(taaH.ScreenHeight()),
		BlendFactor:               taaH.BlendFactor(),
		HistoryRectificationScale: taaH.HistoryRectificationScale(),
		RawHistoryOnly:            rawHistoryOnly,
	}

	// Select the active slot's BGP using the renderer's current frame slot.
	slot := s.r.CurrentFrameSlot()

	bgpKey := "taa_resolve_0"
	if slot == 1 {
		bgpKey = "taa_resolve_1"
	}
	bgp := taaH.Bgp(bgpKey)

	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: bgp, Binding: 0, Offset: 0, Data: params.Marshal()},
	})

	w := uint32(taaH.ScreenWidth())
	h := uint32(taaH.ScreenHeight())
	wgX := (w + 7) / 8
	wgY := (h + 7) / 8

	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{
			PipelineKey:    taaH.PipelineKey("taa_resolve"),
			Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: bgp}},
			WorkGroupCount: [3]uint32{wgX, wgY, 1},
		},
	})

	casBGPKey := "taa_sharpen_0"
	if slot == 1 {
		casBGPKey = "taa_sharpen_1"
	}
	casBGP := taaH.Bgp(casBGPKey)

	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{
			PipelineKey:    taaH.PipelineKey("taa_sharpen"),
			Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: casBGP}},
			WorkGroupCount: [3]uint32{wgX, wgY, 1},
		},
	})
}
