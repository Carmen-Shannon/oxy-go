package scene

import (
	"fmt"
	"runtime"
	"sync"
	"time"

	"github.com/Carmen-Shannon/automation/tools/worker"
	"github.com/Carmen-Shannon/webgpu/wgpu"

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
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/composition"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssao"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssr"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/taa"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
)

// SceneBuilderOption is a functional option for configuring a Scene.
// Use the With* functions to create options.
type SceneBuilderOption func(s *scene)

// WithObjects adds initial objects to the scene.
// Objects without IDs will be assigned new IDs; objects with explicit IDs that
// are already in use cause a panic. Non-ephemeral objects are persisted in the
// registry; their animators are auto-registered.
//
// Parameters:
//   - objects: the objects to add
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithObjects(objects ...game_object.GameObject) SceneBuilderOption {
	return func(s *scene) {
		for _, obj := range objects {
			id := obj.ID()
			if id == 0 {
				id = s.allocateID()
				obj.SetID(id)
			} else {
				s.reserveID(id)
			}
			if obj.Ephemeral() {
				if s.ephemeralRegistry == nil {
					s.ephemeralRegistry = make(map[uint64]game_object.GameObject)
				}
				s.ephemeralRegistry[id] = obj
			} else {
				s.registry[obj.ID()] = obj
			}
		}
	}
}

// WithComputeWorkers sets the number of worker goroutines used during the parallel
// CPU prep phase of PrepareCompute. Defaults to runtime.NumCPU()-1.
// Higher values may improve throughput with many animator groups or skeletal
// animators; lower values reduce scheduling overhead for simple scenes.
//
// Parameters:
//   - n: the number of compute workers (minimum 1)
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithComputeWorkers(n int) SceneBuilderOption {
	return func(s *scene) {
		if n < 1 {
			n = 1
		}
		s.computeWorkers = n
	}
}

// WithCullingDisabled disables GPU frustum culling for the scene. When set to true,
// the scene will not distribute frustum planes to animators, causing them to remain
// in non-culled mode and use regular draw calls instead of indirect draw calls.
// By default culling is enabled (disabled = false).
//
// Parameters:
//   - disabled: true to disable frustum culling, false to enable it (default)
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithCullingDisabled(disabled bool) SceneBuilderOption {
	return func(s *scene) {
		s.cullingDisabled = disabled
	}
}

// WithLighting attaches a pre-configured LightingHandler to the scene, replacing
// the default handler created by NewScene. Use light.NewLightingHandler with
// light.WithShadow* options to configure shadow mapping and ambient color before
// passing the handler here. GPU resources are initialized lazily when the first
// light is added via AddLight.
//
// Parameters:
//   - handler: the pre-configured LightingHandler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithLighting(handler light.LightingHandler) SceneBuilderOption {
	return func(s *scene) {
		s.lightHandler = handler
	}
}

// WithGBufferHandler attaches a pre-configured GBufferHandler to the scene.
//
// Parameters:
//   - handler: the pre-configured GBufferHandler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithGBufferHandler(handler gbuffer.Handler) SceneBuilderOption {
	return func(s *scene) {
		s.gBufferHandler = handler
	}
}

// WithSSAOHandler attaches a pre-configured SSAOHandler to the scene,
// replacing the default handler created by NewScene.
//
// Parameters:
//   - handler: the pre-configured SSAOHandler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithSSAOHandler(handler ssao.Handler) SceneBuilderOption {
	return func(s *scene) {
		s.ssaoHandler = handler
	}
}

// WithCompositionHandler attaches a pre-configured CompositionHandler to the
// scene, replacing the default handler created by NewScene.
//
// Parameters:
//   - handler: the pre-configured CompositionHandler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithCompositionHandler(handler composition.Handler) SceneBuilderOption {
	return func(s *scene) {
		s.compositionHandler = handler
	}
}

// WithSSRHandler attaches a pre-configured SSRHandler to the scene,
// replacing the default handler created by NewScene.
//
// Parameters:
//   - handler: the pre-configured SSRHandler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithSSRHandler(handler ssr.Handler) SceneBuilderOption {
	return func(s *scene) {
		s.ssrHandler = handler
	}
}

// WithTAAHandler attaches a pre-configured TAAHandler to the scene,
// replacing the default handler created by NewScene.
//
// Parameters:
//   - handler: the pre-configured TAAHandler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithTAAHandler(handler taa.Handler) SceneBuilderOption {
	return func(s *scene) {
		s.taaHandler = handler
	}
}

// WithPhysicsHandler attaches a pre-configured Physics handler to the scene.
// GPU resources are initialized lazily when the first rigid body object is
// added via Add. If not called, objects with RigidBodies will be rendered
// without physics simulation — no forces, collisions, or integration will be
// applied.
//
// Parameters:
//   - handler: the pre-configured Physics handler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithPhysicsHandler(handler physics.Physics) SceneBuilderOption {
	return func(s *scene) {
		s.SetPhysicsHandler(handler)
	}
}

// WithCollisionHandler attaches a pre-configured bounding-shape handler to
// the scene. Bounding shapes bound to GameObjects are resolved against their
// transforms during PrepareCompute and overlapping pairs are emitted as
// OverlapEvents. If not called, no collision detection is performed.
//
// Parameters:
//   - handler: the pre-configured Collision handler
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithCollisionHandler(handler collision.Collision) SceneBuilderOption {
	return func(s *scene) {
		s.collisionHandler = handler
	}
}

// WithDebugDraw attaches a debug drawer to the scene. While the drawer is
// enabled, the scene feeds it the collision handler's resolved bounding
// shapes each frame and renders them as wireframes in the geometry pass.
// Passing nil leaves the scene without a debug drawer.
//
// Parameters:
//   - dd: the debug drawer to attach (may be nil)
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithDebugDraw(dd debugdraw.DebugDraw) SceneBuilderOption {
	return func(s *scene) {
		s.debugDraw = dd
	}
}

// WithCollisionEvents enables per-frame collision-event readback from the
// physics contact buffer into CollisionEvents. Disabled by default so scenes
// that never drain collision events avoid the full-buffer copy and GPU map.
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithCollisionEvents() SceneBuilderOption {
	return func(s *scene) {
		s.collisionEventsEnabled = true
	}
}

// WithFluidHandler attaches a fluid handler to the scene, wiring its Phase 1
// PBF compute stages into PrepareCompute. GPU resources are initialized lazily
// on the first PrepareCompute after the handler is attached; Phase 1 is
// invisible (no rendering yet).
//
// Parameters:
//   - handler: the fluid handler to attach
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithFluidHandler(handler fluid.Fluid) SceneBuilderOption {
	return func(s *scene) {
		s.SetFluidHandler(handler)
	}
}

// WithFluidFieldHandler attaches a far-field fluid field handler to the scene,
// wiring its shallow-water (SWE) and mesh-update compute stages into
// PrepareCompute. GPU resources are initialized lazily on the first
// PrepareCompute after the local fluid surface render pipeline is ready. The
// far-field surface is drawn in the forward pass using the local fluid lit
// pipeline (FluidSurface mode 3) and is excluded from G-buffer, shadow, SSR,
// and contact-shadow passes.
//
// Parameters:
//   - handler: the fluid field handler to attach
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithFluidFieldHandler(handler fluid.FluidField) SceneBuilderOption {
	return func(s *scene) {
		s.fluidFieldHandler = handler
	}
}

// WithScreenSize sets the initial screen dimensions on the scene. These dimensions
// are used for Forward+ tile culling calculations and are automatically updated
// when Resize is called. If not set, AddLight will use zero dimensions until the
// first Resize call.
//
// Parameters:
//   - width: screen width in pixels
//   - height: screen height in pixels
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithScreenSize(width, height int) SceneBuilderOption {
	return func(s *scene) {
		s.screenWidth = width
		s.screenHeight = height
	}
}

// WithMaxBonesGPU sets the maximum number of bone matrices per skinned mesh
// instance allocated by the GPU compute animator. Defaults to 64.
//
// Parameters:
//   - n: the maximum bone count (minimum 1)
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithMaxBonesGPU(n uint64) SceneBuilderOption {
	return func(s *scene) {
		if n < 1 {
			n = 1
		}
		s.maxBonesGPU = n
	}
}

// WithLODEnabled enables or disables per-frame Level-of-Detail mesh selection.
// When enabled, the scene selects LOD levels based on camera distance each frame.
//
// Parameters:
//   - enabled: true to enable LOD selection
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithLODEnabled(enabled bool) SceneBuilderOption {
	return func(s *scene) {
		s.lodEnabled = enabled
	}
}

// WithLODDistances sets the camera distance thresholds for LOD level transitions.
// Objects farther than lod1 use LOD1; objects farther than lod2 use LOD2.
//
// Parameters:
//   - lod1: distance at which LOD1 activates
//   - lod2: distance at which LOD2 activates (must be > lod1)
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithLODDistances(lod1, lod2 float32) SceneBuilderOption {
	return func(s *scene) {
		s.lod1Distance = lod1
		s.lod2Distance = lod2
	}
}

// WithLODShadowBias sets the number of extra LOD levels applied to shadow
// rendering. A bias of 1 means shadows use one coarser LOD level than the
// visible mesh, reducing shadow pass geometry.
//
// Parameters:
//   - bias: additional LOD levels for shadow passes (default 1)
//
// Returns:
//   - SceneBuilderOption: option function to apply
func WithLODShadowBias(bias int) SceneBuilderOption {
	return func(s *scene) {
		s.lodShadowBias = bias
	}
}

// NewScene creates a new Scene with the given camera and renderer. Both are
// required and NewScene panics if either is nil. The camera's bind group layout
// is resolved from the pre-processor declarations of the engine's standard
// vertex shader (engine/model/assets/simple-vert.wgsl).
//
// Parameters:
//   - name: the name of the scene
//   - cam: the camera to attach (must not be nil)
//   - r: the renderer to attach (must not be nil)
//   - options: functional options to further configure the scene
//
// Returns:
//   - Scene: the newly created scene
func NewScene(name string, cam camera.Camera, r renderer.Renderer, options ...SceneBuilderOption) Scene {
	if cam == nil {
		panic("scene: NewScene requires a non-nil Camera")
	}
	if r == nil {
		panic("scene: NewScene requires a non-nil Renderer")
	}

	s := &scene{
		mu:                       &sync.RWMutex{},
		name:                     name,
		lc:                       lifecycle.NewLifecycle(),
		cam:                      cam,
		r:                        r,
		animatorPool:             make(map[model.Model][]animator.Animator),
		registry:                 make(map[uint64]game_object.GameObject),
		ephemeralRegistry:        make(map[uint64]game_object.GameObject),
		instanceLookup:           make(map[animator.Animator]map[uint32]uint64),
		shadowIndirectBuffers:    make(map[animator.Animator]*wgpu.Buffer),
		animIndirectBinding:      make(map[animator.Animator]int),
		shadowAnimationProviders: make(map[animator.Animator]bind_group_provider.BindGroupProvider),
		nextID:                   1,
		usedIDs:                  make(map[uint64]struct{}),
		computeWorkers:           max(runtime.NumCPU()-1, 1),
		maxBonesGPU:              64,
		drawBindGroupsPool:       make([]bind_group_provider.BindGroupProvider, 0, 3),
		drawDeclsPool:            make([]shader.Annotation, 0, 32),
		drawGroupProvidersPool:   make(map[int]bind_group_provider.BindGroupProvider, 8),
		lightHandler:             light.NewLightingHandler(),
		gBufferHandler:           gbuffer.NewHandler(),
		ssaoHandler:              ssao.NewHandler(),
		compositionHandler:       composition.NewHandler(composition.WithToneMappingEnabled(true), composition.WithExposure(1.0)),
		ssrHandler:               ssr.NewHandler(),
		taaHandler:               taa.NewHandler(),
		physicsSyncGroup:         make(map[int]bind_group_provider.BindGroupProvider),
		physicsSyncPipeline:      make(map[int]string),
		physicsAnimBinding:       -1,
		lodLevelCache:            make(map[animator.Animator]int),
		lodShadowBias:            1,
		drawBindGroupCache:       make(map[drawCacheKey][]bind_group_provider.BindGroupProvider),
		drawCacheDirty:           true,
		materialGPUStates:        make(map[material.Material]*materialGPUState),
	}

	for _, option := range options {
		option(s)
	}

	s.initialScreenWidth = s.screenWidth
	s.initialScreenHeight = s.screenHeight

	s.buildInjectionMap()
	s.r.SetInjections(s.injections)

	// Initialize the compute pool after options so WithComputeWorkers can override the default.
	// Queue size of 256 accommodates typical animator group counts with headroom.
	s.computePool = worker.NewDynamicWorkerPool(s.computeWorkers, 256, 1*time.Second)

	// Initialize the camera's bind group on the GPU using the layout from the
	// engine's standard vertex shader. The shader is loaded internally so the
	// caller never needs to supply one. The camera group index is resolved from
	// the shader's pre-processor declarations rather than fuzzy var-name matching.
	cameraVertShader := shader.NewShader("_camera_init_vert", shader.ShaderTypeVertex, "engine/model/assets/simple-vert.wgsl", shader.WithInjections(s.injections))
	cameraGroup := 0
	for _, decl := range cameraVertShader.Declarations() {
		if decl.Type == shader.AnnotationTypeBindingGroup && decl.Group != nil && decl.Args[2] == shader.AnnotationArgCamera {
			cameraGroup = *decl.Group
			break
		}
	}
	cameraGroupDesc := cameraVertShader.BindGroupLayoutDescriptor(cameraGroup)
	s.cameraGroupIndex = cameraGroup
	s.cameraGroupDesc = cameraGroupDesc
	if bgp := cam.BindGroupProvider(); bgp != nil {
		if err := r.InitBindGroup(bgp, cameraGroupDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init camera bind group: %v", err))
		}
		bgp.SetSlot(1)
		if err := r.InitBindGroup(bgp, cameraGroupDesc, nil, nil); err != nil {
			panic(fmt.Sprintf("scene: failed to init camera bind group slot 1: %v", err))
		}
		bgp.SetSlot(0)
	}

	// Create a 1×1 Hi-Z fallback texture so animators added before lighting
	// is initialized (or in unlit scenes) always have a valid view bound at
	// @group(1) in the occlusion-culling compute shader.
	hizView, hizTex, _, _, _ := r.CreateHiZTextures(1, 1)
	s.hizFallbackTexture = hizTex
	s.hizFallbackView = hizView

	s.Delegate = s
	s.registerLifecycleHooks()
	return s
}
