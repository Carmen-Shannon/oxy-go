// Package scene provides the orchestration layer for frame-level scene execution and rendering.
//
// It coordinates the [Scene] lifecycle around camera and renderer ownership, animator-driven
// draw preparation, light and shadow integration, physics hooks, and per-frame render/compute
// preparation flow. Construct scenes with [NewScene], and use the exported [Scene] interface as
// the primary entrypoint for scene management.
package scene

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/Carmen-Shannon/automation/tools/worker"
	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/game_object"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/light"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/animator"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/gbuffer"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/composition"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssao"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssr"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/taa"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
)

// Scene manages a collection of Animators (registered implicitly via Add) and an
// optional registry of non-ephemeral GameObjects, with a Camera and Renderer for
// rendering. Rendering is driven entirely by the registered Animator list — each
// Animator owns its instance data and material.
// Scene execution and render eligibility are driven by lifecycle state.
// Thread-safe for concurrent access.
type Scene interface {
	common.Delegate[Scene]

	// Name returns the scene's identifier.
	Name() string

	// SetName sets the scene's identifier.
	SetName(name string)

	// Lifecycle returns the Lifecycle object for managing this scene's lifecycle state.
	// The Engine drives scene startup and shutdown through this lifecycle.
	//
	// Returns:
	//   - lifecycle.Lifecycle: the lifecycle manager for this scene
	Lifecycle() lifecycle.Lifecycle

	// Camera returns the scene's camera.
	Camera() camera.Camera

	// SetCamera replaces the scene's camera.
	//
	// Parameters:
	//   - cam: the new camera
	SetCamera(cam camera.Camera)

	// Renderer returns the scene's renderer.
	Renderer() renderer.Renderer

	// SetRenderer replaces the scene's renderer.
	//
	// Parameters:
	//   - r: the new renderer
	SetRenderer(r renderer.Renderer)

	// SetPhysicsHandler replaces the scene's physics handler. This should be called
	// before adding any rigid body objects. If not set, objects with rigid bodies are
	// added without physics simulation — no forces, collisions, or integration applied.
	//
	// Parameters:
	//   - ph: the pre-configured Physics instance
	SetPhysicsHandler(ph physics.Physics)

	// Count returns the number of persisted GameObjects in the scene's registry. Does not include ephemeral objects.
	//
	// Returns:
	//   - int: count of non-ephemeral GameObjects in the registry
	Count() int

	// CountEphemeral returns the number of ephemeral GameObjects currently being rendered through the scene's animators.
	//
	// Returns:
	//   - int: count of ephemeral GameObjects currently rendered
	CountEphemeral() int

	// GameObjects returns a snapshot copy of all scene GameObjects — both
	// persisted and ephemeral — sorted by ascending object ID. The returned
	// slice is safe for concurrent callers; the scene lock is released before
	// returning.
	//
	// Returns:
	//   - []game_object.GameObject: the scene objects sorted by ID
	GameObjects() []game_object.GameObject

	// Add adds a GameObject to the scene. The scene's Renderer must be attached
	// and the object must carry a Model. The scene automatically creates and manages
	// an Animator for each unique Model, registers its compute and render pipelines,
	// initializes GPU resources, and adds a new instance wired with the object's
	// initial transform data. If the object is not ephemeral it is also persisted
	// in the registry for later lookup or removal by ID.
	//
	// Compute, vertex, and fragment shaders are resolved automatically from the
	// engine's standard shader assets based on whether the model is skinned.
	//
	// Panics if the scene has no Renderer, the object has no Model, or the object
	// carries an explicit ID that is already in use.
	//
	// Parameters:
	//   - obj: the GameObject to add
	//   - pipelineOpts: optional pipeline builder options for the render pipeline (e.g., blending)
	//
	// Returns:
	//   - uint64: the assigned object ID
	AddGameObject(obj game_object.GameObject, pipelineOpts ...pipeline.PipelineBuilderOption) uint64

	// Get retrieves a scene object (persisted or ephemeral) by its ID.
	// Returns nil if not found.
	//
	// Parameters:
	//   - id: the object's unique ID
	//
	// Returns:
	//   - game_object.GameObject: the object or nil
	Get(id uint64) game_object.GameObject

	// Snapshot returns a consistent, JSON-ready view of the scene's state,
	// acquired under a single scene read lock. It composes the Snapshot maps of
	// the scene's camera, objects (persisted and ephemeral), and lights, and
	// includes scene settings (current and initial screen size, LOD settings,
	// shader injections, and compute/GPU budgets) plus the lighting, G-buffer,
	// post-processing, physics, fluid, and fluid-field handler configurations
	// when those handlers are attached and expose a Snapshot method, and the
	// renderer's Snapshot when a renderer exposing that method is attached. Each
	// light snapshot includes a hasAttachedObject flag marking whether the light
	// is attached to a game object. Only plain value types are used — no internal
	// pointers are exposed.
	//
	// Returns:
	//   - map[string]any: the JSON-ready scene snapshot map
	Snapshot() map[string]any

	// RemoveGameObject removes a scene object (persisted or ephemeral) by ID and
	// swap-removes the instance data from its animator.
	//
	// Parameters:
	//   - id: the object's unique ID
	RemoveGameObject(id uint64)

	// UpdateMaterial uploads a material's current scalar surface properties
	// (base color, metallic, roughness, alpha cutoff) to its GPUMaterialParams
	// uniform buffer. The material must have been initialized on a scene first.
	// Panics are avoided; an error is returned when the material is nil, the scene
	// has no renderer, or the material does not expose an initialized params target.
	//
	// Parameters:
	//   - mat: the material whose scalar surface properties to upload
	//
	// Returns:
	//   - error: an error if the material cannot be updated
	UpdateMaterial(mat material.Material) error

	// UpdateMaterialTextures re-uploads the material's diffuse, normal, and
	// metallic-roughness texture bindings (or their fallback textures when a
	// texture is nil), rebuilds the affected material bind groups in place, and
	// uploads the material's scalar params including UseMRTexture. The material
	// must have been initialized on this scene. Texture replacement is intended to
	// be called at a frame boundary, not from inside a JS callback.
	//
	// Parameters:
	//   - mat: the material whose textures to replace
	//
	// Returns:
	//   - error: an error if the material cannot be updated
	UpdateMaterialTextures(mat material.Material) error

	// SyncFrameSlot switches all dual-slot GPU resources (BGPs and post-processing textures)
	// to the given frame slot. Must be called once per frame after SyncGPUTimestamps and
	// before any Prepare* calls.
	//
	// Parameters:
	//   - slot: the frame slot index to activate (0 or 1)
	SyncFrameSlot(slot int)

	// PrepareCompute updates camera matrices, advances animation state,
	// uploads staged buffer writes, and dispatches all compute shaders for this scene.
	// Must be called within a BeginComputeFrame/EndComputeFrame block on the renderer.
	//
	// Parameters:
	//   - deltaTime: elapsed time since the last frame in seconds
	PrepareCompute(deltaTime float32)

	// CullingDisabled returns whether GPU frustum culling is explicitly disabled for this scene.
	// When true, the scene will not distribute frustum planes to animators, keeping them in
	// non-culled mode even when a camera is present.
	//
	// Returns:
	//   - bool: true if culling is disabled
	CullingDisabled() bool

	// SetCullingDisabled enables or disables GPU frustum culling for this scene.
	// When set to true, the scene skips frustum plane distribution and animators
	// fall back to non-culled rendering with regular draw calls.
	//
	// Parameters:
	//   - disabled: true to disable culling, false to enable it
	SetCullingDisabled(disabled bool)

	// DrawCalls issues instanced draw calls for each registered animator.
	// Must be called within a BeginFrame/EndFrame block on the renderer.
	//
	// Returns:
	//   - error: error if a draw call fails
	DrawCalls() error

	// AddLight adds a light source to the scene and lazily initializes the full
	// lighting pipeline (light storage buffer, shadow map, Forward+ culling) on
	// the first call. Subsequent calls simply append the light without
	// re-initializing GPU resources. The lighting shaders are loaded internally
	// from the engine's standard light shader assets. Screen dimensions for
	// Forward+ tile culling are taken from the scene's stored screen size
	// (set via Resize or WithScreenSize).
	//
	// Parameters:
	//   - l: the Light to add
	AddLight(l light.Light)

	// Resize updates the scene's stored screen dimensions and propagates the
	// change to the renderer surface, camera aspect ratio, and (when lighting
	// is enabled) the Forward+ tile grid. Call this from the window's resize
	// callback or whenever the surface dimensions change.
	//
	// Parameters:
	//   - width: the new width in pixels
	//   - height: the new height in pixels
	Resize(width, height int)

	// RemoveLight removes a light source from the scene by reference.
	//
	// Parameters:
	//   - l: the Light to remove
	RemoveLight(l light.Light)

	// DetachLight removes a game object's attached light from the scene's tracking
	// and light lists. This is the cleanup counterpart for objects whose lights
	// were auto-registered during Add(). Non-ephemeral objects are cleaned up
	// automatically via Remove(), but ephemeral object owners must call this
	// explicitly when the object's lifetime ends.
	//
	// Parameters:
	//   - obj: the GameObject whose attached light should be detached
	DetachLight(obj game_object.GameObject)

	// Lights returns all lights currently registered in the scene.
	//
	// Returns:
	//   - []light.Light: the scene's light list
	Lights() []light.Light

	// AmbientColor returns the scene's ambient light color.
	//
	// Returns:
	//   - [3]float32: the ambient RGB color
	AmbientColor() [3]float32

	// SetAmbientColor sets the scene's ambient light color.
	//
	// Parameters:
	//   - color: the ambient RGB color
	SetAmbientColor(color [3]float32)

	// PrepareShadows computes the directional light's view-projection, updates the
	// shadow uniform buffer, and renders the depth-only shadow pass for all drawables.
	// Must be called after PrepareCompute and before BeginFrame each frame.
	// No-ops if no shadow map has been initialized or no shadow-casting directional
	// light exists.
	PrepareShadows()

	// PrepareLights marshals the current light list into the GPU light buffer.
	// Must be called after PrepareShadows (so that the shadow index map is up to date)
	// and before PrepareGBuffer each frame. No-ops if lighting is not initialized.
	PrepareLights()

	// PrepareLightCulling updates the light cull uniform buffer and dispatches the
	// light culling compute shader. Must be called after PrepareCompute (so lights
	// are uploaded) and before DrawCalls.
	PrepareLightCulling()

	// PrepareGBuffer renders the G-Buffer MRT pre-pass for all drawables.
	// Writes world position, normals, and albedo to off-screen textures
	// consumed by screen-space effects (SSAO, SSR). Must be called after
	// PrepareCompute and before PrepareSSAO each frame.
	// No-ops if the G-Buffer subsystem has not been initialized.
	PrepareGBuffer()

	// PrepareSSAO dispatches the SSAO hemisphere sampling compute shader
	// and the bilateral blur passes. Must be called after PrepareGBuffer
	// (so G-Buffer textures are populated) and before DrawCalls.
	// No-ops if the SSAO subsystem has not been initialized.
	PrepareSSAO()

	// PrepareContactShadows dispatches the contact shadow screen-space ray
	// march compute shader. Must be called after PrepareGBuffer (so the
	// G-Buffer depth texture is populated) and before DrawCalls.
	// No-ops if the contact shadow subsystem has not been initialized.
	PrepareContactShadows()

	// PrepareSSR dispatches the SSR compute shader to perform screen-space ray
	// marching against the G-Buffer. Must be called after DrawCalls (so the HDR
	// texture is populated) and before PrepareComposition. No-ops if the SSR
	// subsystem has not been initialized.
	PrepareSSR()

	// PrepareLuminance dispatches the luminance compute shader to update the
	// adapted exposure storage buffer based on the current HDR frame luminance.
	// Must be called after DrawCalls (so the HDR texture is populated) and
	// after PrepareSSR. No-ops if auto-exposure is disabled or the composition
	// handler has not been initialized.
	//
	// Parameters:
	//   - dt: elapsed time since the last frame in seconds
	PrepareLuminance(dt float32)

	// PrepareBloom dispatches the bloom downsample and upsample compute passes
	// to produce the final bloom texture from the HDR scene output. Must be
	// called after PrepareLuminance and before PrepareComposition. No-ops if
	// bloom is disabled or the composition handler has not been initialized.
	PrepareBloom()

	// PrepareTAA dispatches the TAA resolve compute shader, blending the current HDR
	// frame with the accumulated history texture using motion-vector reprojection and
	// neighborhood variance clamping. Must be called after PrepareBloom (so the HDR
	// texture is fully populated) and before PrepareComposition. No-ops if the TAA
	// handler is not initialized or the camera is nil.
	PrepareTAA()

	// PrepareComposition runs the fullscreen composition pass: samples the HDR lit
	// texture and optional SSR texture, applies ACES tone mapping and gamma
	// correction, and writes the final LDR result to the swapchain.
	// AcquireCompositionFrame must be called before this method each frame.
	// Must be called after DrawCalls (and PrepareSSR if active) and before Present.
	// No-ops if the composition subsystem has not been initialized.
	PrepareComposition()

	// AcquireCompositionFrame acquires the swapchain image for the composition
	// pass. Must be called immediately before PrepareComposition each frame.
	// No-ops if the renderer is nil or the scene is not running, returning nil.
	//
	// Returns:
	//   - error: an error if the swapchain image could not be acquired
	AcquireCompositionFrame() error

	// BeginHDRFrame starts the HDR render pass using this scene's composition
	// handler textures. Returns an error if the composition handler is
	// not initialized or the render pass cannot be started.
	//
	// Returns:
	//   - error: an error if the HDR frame could not be started
	BeginHDRFrame() error

	// PhysicsHandler returns the scene's physics handler, which manages GPU-side rigid body simulation state.
	//
	// Returns:
	//   - physics.Physics: the scene's physics handler
	PhysicsHandler() physics.Physics

	// CollisionHandler returns the scene's optional bounding-shape handler,
	// which computes CPU-side overlap events between registered bounding shapes.
	// It is nil unless configured via WithCollisionHandler.
	//
	// Returns:
	//   - collision.Collision: the scene's collision handler, or nil when not configured
	CollisionHandler() collision.Collision

	// SetFluidHandler attaches the fluid handler that drives the GPU-side
	// position-based fluid (PBF) solver. GPU resources are initialized lazily on
	// the first PrepareCompute after the handler is attached.
	//
	// Parameters:
	//   - fl: the fluid handler to attach
	SetFluidHandler(fl fluid.Fluid)

	// FluidHandler returns the scene's fluid handler, which manages GPU-side
	// position-based fluid simulation state.
	//
	// Returns:
	//   - fluid.Fluid: the scene's fluid handler
	FluidHandler() fluid.Fluid

	// FluidFieldHandler returns the scene's far-field fluid field handler,
	// which manages the GPU-side shallow-water simulation state.
	//
	// Returns:
	//   - fluid.FluidField: the scene's fluid field handler
	FluidFieldHandler() fluid.FluidField

	// LightingHandler returns the scene's lighting handler, which manages the
	// light list, shadow mapping, and Forward+ culling state.
	//
	// Returns:
	//   - light.LightingHandler: the scene's lighting handler
	LightingHandler() light.LightingHandler

	// GBufferHandler returns the scene's G-buffer handler, which manages the
	// G-buffer MRT render pass resources.
	//
	// Returns:
	//   - gbuffer.Handler: the scene's G-buffer handler
	GBufferHandler() gbuffer.Handler

	// SSAOHandler returns the scene's SSAO handler, which manages the
	// screen-space ambient occlusion compute resources.
	//
	// Returns:
	//   - ssao.Handler: the scene's SSAO handler
	SSAOHandler() ssao.Handler

	// CompositionHandler returns the scene's composition handler, which manages
	// tone mapping, bloom, and final LDR output resources.
	//
	// Returns:
	//   - composition.Handler: the scene's composition handler
	CompositionHandler() composition.Handler

	// SSRHandler returns the scene's SSR handler, which manages the
	// screen-space reflection compute resources.
	//
	// Returns:
	//   - ssr.Handler: the scene's SSR handler
	SSRHandler() ssr.Handler

	// TAAHandler returns the scene's TAA handler, which manages the temporal
	// anti-aliasing resolve resources.
	//
	// Returns:
	//   - taa.Handler: the scene's TAA handler
	TAAHandler() taa.Handler

	// ComputeWorkers returns the configured number of goroutines used by the
	// scene's parallel CPU prep phase.
	//
	// Returns:
	//   - int: the configured compute worker count
	ComputeWorkers() int

	// MaxBonesGPU returns the maximum number of bones the scene's shaders are
	// compiled to support on the GPU.
	//
	// Returns:
	//   - uint64: the maximum GPU bone count
	MaxBonesGPU() uint64

	// LODEnabled returns whether level-of-detail selection is enabled for the
	// scene's animators.
	//
	// Returns:
	//   - bool: true if LOD selection is enabled
	LODEnabled() bool

	// LODDistances returns the two LOD transition distances.
	//
	// Returns:
	//   - lod1: the first LOD transition distance
	//   - lod2: the second LOD transition distance
	LODDistances() (lod1, lod2 float32)

	// LODShadowBias returns the LOD selection bias applied when rendering shadow
	// passes.
	//
	// Returns:
	//   - int: the LOD shadow bias
	LODShadowBias() int

	// ScreenSize returns the scene's current screen dimensions.
	//
	// Returns:
	//   - width: the current screen width in pixels
	//   - height: the current screen height in pixels
	ScreenSize() (width, height int)

	// InitialScreenSize returns the scene's initial screen dimensions.
	//
	// Returns:
	//   - width: the initial screen width in pixels
	//   - height: the initial screen height in pixels
	InitialScreenSize() (width, height int)

	// ShaderInjections returns a copy of the scene's shader preprocessor
	// injections. The returned map is safe for the caller to mutate and never
	// exposes the scene's internal map.
	//
	// Returns:
	//   - map[string]string: a copy of the shader injection map
	ShaderInjections() map[string]string
}

var _ Scene = &scene{}

func (s *scene) Name() string                          { return s.name }
func (s *scene) SetName(name string)                   { s.name = name }
func (s *scene) Lifecycle() lifecycle.Lifecycle        { return s.lc }
func (s *scene) Camera() camera.Camera                 { return s.cam }
func (s *scene) SetCamera(cam camera.Camera)           { s.cam = cam }
func (s *scene) Renderer() renderer.Renderer           { return s.r }
func (s *scene) SetRenderer(r renderer.Renderer)       { s.r = r }
func (s *scene) PhysicsHandler() physics.Physics       { return s.physicsHandler }
func (s *scene) CollisionHandler() collision.Collision { return s.collisionHandler }
func (s *scene) FluidHandler() fluid.Fluid             { return s.fluidHandler }
func (s *scene) FluidFieldHandler() fluid.FluidField {
	return s.fluidFieldHandler
}
func (s *scene) LightingHandler() light.LightingHandler  { return s.lightHandler }
func (s *scene) GBufferHandler() gbuffer.Handler         { return s.gBufferHandler }
func (s *scene) SSAOHandler() ssao.Handler               { return s.ssaoHandler }
func (s *scene) CompositionHandler() composition.Handler { return s.compositionHandler }
func (s *scene) SSRHandler() ssr.Handler                 { return s.ssrHandler }
func (s *scene) TAAHandler() taa.Handler                 { return s.taaHandler }
func (s *scene) ComputeWorkers() int                     { return s.computeWorkers }
func (s *scene) MaxBonesGPU() uint64                     { return s.maxBonesGPU }
func (s *scene) LODEnabled() bool                        { return s.lodEnabled }
func (s *scene) LODDistances() (lod1, lod2 float32)      { return s.lod1Distance, s.lod2Distance }
func (s *scene) LODShadowBias() int                      { return s.lodShadowBias }
func (s *scene) ScreenSize() (width, height int)         { return s.screenWidth, s.screenHeight }
func (s *scene) InitialScreenSize() (width, height int) {
	return s.initialScreenWidth, s.initialScreenHeight
}

func (s *scene) ShaderInjections() map[string]string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.injections == nil {
		return map[string]string{}
	}
	injections := make(map[string]string, len(s.injections))
	for k, v := range s.injections {
		injections[k] = v
	}
	return injections
}
func (s *scene) CullingDisabled() bool            { return s.cullingDisabled }
func (s *scene) SetCullingDisabled(disabled bool) { s.cullingDisabled = disabled }
func (s *scene) AmbientColor() [3]float32         { return s.lightHandler.AmbientColor() }
func (s *scene) SetAmbientColor(color [3]float32) { s.lightHandler.SetAmbientColor(color) }
func (s *scene) Get(id uint64) game_object.GameObject {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.objectByIDLocked(id)
}

// objectByIDLocked returns the scene object with the given ID, checking the
// persisted registry first and then the ephemeral registry. The caller must
// hold s.mu (read or write).
//
// Parameters:
//   - id: the object's unique ID
//
// Returns:
//   - game_object.GameObject: the object, or nil if not found
func (s *scene) objectByIDLocked(id uint64) game_object.GameObject {
	if obj, ok := s.registry[id]; ok {
		return obj
	}
	return s.ephemeralRegistry[id]
}

func (s *scene) SetPhysicsHandler(ph physics.Physics) {
	ph.Lifecycle().OnTransitionTo(lifecycle.LifecycleStateStarting, lifecycle.Hook(func() error {
		s.initPhysics()
		return nil
	}))
	s.physicsHandler = ph
}

func (s *scene) SetFluidHandler(fl fluid.Fluid) {
	s.fluidHandler = fl
}

func (s *scene) AddLight(l light.Light) {
	if !s.lightHandler.Enabled() {
		if s.r != nil {
			s.r.WaitIdle()
		}
		s.initLighting(s.screenWidth, s.screenHeight)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.lightHandler.AddLight(l)
}

func (s *scene) Resize(width, height int) {
	s.mu.Lock()
	if s.screenWidth == width && s.screenHeight == height {
		s.mu.Unlock()
		return
	}
	s.screenWidth = width
	s.screenHeight = height
	s.r.Resize(width, height)

	if height > 0 {
		s.cam.SetAspect(float32(width) / float32(height))
	}
	if s.lightHandler.Enabled() {
		s.lightHandler.Resize(width, height)
	}
	if s.gBufferHandler.Enabled() {
		s.gBufferHandler.Resize(width, height)
	}
	if s.ssaoHandler.Enabled() {
		s.ssaoHandler.Resize(width, height)
	}
	if s.compositionHandler.Enabled() {
		s.compositionHandler.Resize(width, height)
	}
	if s.ssrHandler.Enabled() {
		s.ssrHandler.Resize(width, height)
	}
	if taaH := s.taaHandler; taaH != nil && taaH.Enabled() {
		taaH.Resize(width, height)
	}
	needTileCullReinit := s.lightHandler.TileCountX()*s.lightHandler.TileCountY() > s.tileBufferCapacity
	s.mu.Unlock()

	// Recreate resolution-dependent GPU resources (textures + bind groups).
	s.resizePostProcessing()

	// If the new tile count exceeds the allocated tile buffer capacity,
	// re-init the Forward+ cull resources with larger buffers.
	if needTileCullReinit {
		cullComputeShader := shader.NewShader("_light_cull_compute", shader.ShaderTypeCompute,
			"engine/light/assets/light-cull-compute.wgsl", shader.WithInjections(s.injections))
		litFragShader := shader.NewShader("_lit_frag_csm", shader.ShaderTypeFragment,
			"engine/light/assets/lit-frag-csm.wgsl", shader.WithInjections(s.injections))
		s.initLightCullResources(cullComputeShader, litFragShader, width, height)
	}
}

func (s *scene) RemoveLight(l light.Light) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.lightHandler.RemoveLight(l)
	delete(s.lightPrevSlotMap, l)
}

func (s *scene) DetachLight(obj game_object.GameObject) {
	s.mu.Lock()
	defer s.mu.Unlock()
	l := obj.Light()
	if l == nil {
		return
	}
	s.lightHandler.RemoveLight(l)
	for i, o := range s.lightObjects {
		if o == obj {
			s.lightObjects = append(s.lightObjects[:i], s.lightObjects[i+1:]...)
			break
		}
	}
}

func (s *scene) Lights() []light.Light {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lightHandler.Lights()
}

func (s *scene) PrepareGBuffer() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.gBufferHandler == nil || !s.gBufferHandler.Enabled() || s.r == nil {
		return
	}

	s.r.BeginGBufferFrame()
	s.r.BeginGBufferPass(
		s.gBufferHandler.NormalTextureView(),
		s.gBufferHandler.AlbedoTextureView(),
		s.gBufferHandler.DepthTextureView(),
	)

	for _, anim := range s.animatorPool {
		for _, a := range anim {
			if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
				continue
			}
			// TODO investigate if we can remove this
			if a.InstanceCount() == 0 {
				continue
			}

			mdl := a.Model()
			if mdl == nil {
				continue
			}
			meshProvider := mdl.LODMeshProvider(s.animLODLevel(a))
			if meshProvider == nil {
				continue
			}

			// Select the appropriate G-Buffer pipeline based on whether the model is skinned.
			pipeKey := s.gBufferHandler.PipelineKey("static")
			if mdl.Skinned() {
				pipeKey = s.gBufferHandler.PipelineKey("skinned")
			}
			if pipeKey == "" {
				continue
			}

			// Build bind groups for the G-Buffer pass:
			//   group(0) = camera BGP
			//   group(1) = output BGP (instance/bone matrices from compute shader)
			//   group(2) = material BGP
			cameraBGP := s.cam.BindGroupProvider()
			if cameraBGP == nil {
				continue
			}

			mats := mdl.RenderMaterials()
			if len(mats) == 0 {
				continue
			}

			for _, mat := range mats {
				matBGP := mat.BindGroupProvider()
				if matBGP == nil {
					continue
				}

				gbufferBindGroups := []bind_group_provider.BindGroupProvider{
					cameraBGP,
					a.OutputBindGroupProvider(),
					matBGP,
				}

				// Use indirect draw when GPU frustum culling is active.
				if a.CullingEnabled() {
					if indBuf := a.IndirectBuffer(s.animIndirectBinding[a]); indBuf != nil {
						_ = s.r.GBufferDrawCallIndirect(pipeKey, meshProvider, indBuf, gbufferBindGroups)
						continue
					}
				}

				_ = s.r.GBufferDrawCall(pipeKey, meshProvider, a.InstanceCount(), gbufferBindGroups)
			}
		}
	}

	if s.fluidInitialized && s.fluidRefractionDepthTex != nil && s.gBufferHandler != nil {
		if snap, ok := s.r.(interface {
			SnapshotGBufferDepth(*wgpu.Texture, *wgpu.Texture, uint32, uint32)
		}); ok {
			srcDepth := s.gBufferHandler.DepthTexture()
			if srcDepth != nil {
				snap.SnapshotGBufferDepth(srcDepth, s.fluidRefractionDepthTex, uint32(s.screenWidth), uint32(s.screenHeight))
			}
		}
	}

	s.drawFluidGBuffer()

	s.r.EndGBufferPass()
	s.r.EndGBufferFrame()
}

func (s *scene) PrepareSSAO() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.ssaoHandler == nil || !s.ssaoHandler.Enabled() || s.r == nil || s.cam == nil {
		return
	}

	w := s.ssaoHandler.ScreenWidth()
	h := s.ssaoHandler.ScreenHeight()

	// Compute the G-Buffer coordinate scale: 2.0 when running at half-resolution,
	// 1.0 at full resolution. The SSAO compute and blur shaders multiply their
	// texture coordinates by this value when reading from full-res G-Buffer textures.
	var gbufferScale float32 = 1.0
	var gbufferScaleI int32 = 1
	if s.ssaoHandler.HalfResolution() {
		gbufferScale = 2.0
		gbufferScaleI = 2
	}

	ssaoW := w
	ssaoH := h
	if s.ssaoHandler.HalfResolution() {
		ssaoW = max(w/2, 1)
		ssaoH = max(h/2, 1)
	}

	// Compute the inverse view-projection matrix for depth-to-world reconstruction.
	vp := s.cam.ViewProjectionMatrix()
	var invVP [16]float32
	common.Invert4(invVP[:], vp[:])

	// Get camera position from the controller.
	var camPos [3]float32
	if ctrl := s.cam.Controller(); ctrl != nil {
		camPos[0], camPos[1], camPos[2] = ctrl.Position()
	}

	// Compute view-adaptive world-space radius from screen-space pixel radius.
	screenRadius := s.ssaoHandler.ScreenRadius()
	camDist := float32(1.0)
	if ctrl := s.cam.Controller(); ctrl != nil {
		if d := ctrl.Radius(); d > 0 {
			camDist = d
		}
	}
	fov := s.cam.Fov()
	worldRadius := screenRadius * (2.0 * camDist * float32(math.Tan(float64(fov/2.0)))) / float32(ssaoH)

	// Build and write SSAO uniform parameters.
	ssaoParams := ssao.GPUSSAOParams{
		Projection:     s.cam.ViewProjectionMatrix(),
		InvViewProj:    invVP,
		Radius:         worldRadius,
		Bias:           s.ssaoHandler.Bias(),
		Power:          s.ssaoHandler.Power(),
		SampleCount:    uint32(s.ssaoHandler.SampleCount()),
		ScreenWidth:    float32(ssaoW),
		ScreenHeight:   float32(ssaoH),
		GBufferScale:   gbufferScale,
		CameraPosition: camPos,
	}

	ssaoBGP := s.ssaoHandler.Bgp("ssao_compute")
	blurHBGP := s.ssaoHandler.Bgp("ssao_blur_h")
	blurVBGP := s.ssaoHandler.Bgp("ssao_blur_v")

	// Write SSAO params to the compute BGP uniform buffer.
	hParams := ssao.GPUBlurParams{
		Direction:    [2]int32{1, 0},
		Radius:       int32(s.ssaoHandler.BlurRadius()),
		GBufferScale: gbufferScaleI,
	}
	vParams := ssao.GPUBlurParams{
		Direction:    [2]int32{0, 1},
		Radius:       int32(s.ssaoHandler.BlurRadius()),
		GBufferScale: gbufferScaleI,
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: ssaoBGP, Binding: 4, Offset: 0, Data: ssaoParams.Marshal()},
		{Provider: blurHBGP, Binding: 2, Offset: 0, Data: hParams.Marshal()},
		{Provider: blurVBGP, Binding: 2, Offset: 0, Data: vParams.Marshal()},
	})

	// Dispatch SSAO compute + bilateral blur.
	ssaoWGX, ssaoWGY := s.computeWorkgroupSize2D(s.ssaoHandler.PipelineKey("ssao_compute"), 16, 16)
	workGroupsX := (uint32(ssaoW) + ssaoWGX - 1) / ssaoWGX
	workGroupsY := (uint32(ssaoH) + ssaoWGY - 1) / ssaoWGY
	wg := [3]uint32{workGroupsX, workGroupsY, 1}

	// Each dispatch is a separate compute pass to ensure automatic GPU barriers
	// between the SSAO compute output and the blur reads (READ-AFTER-WRITE).
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: s.ssaoHandler.PipelineKey("ssao_compute"), Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ssaoBGP}}, WorkGroupCount: wg},
	})
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: s.ssaoHandler.PipelineKey("ssao_blur"), Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: blurHBGP}}, WorkGroupCount: wg},
	})
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: s.ssaoHandler.PipelineKey("ssao_blur"), Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: blurVBGP}}, WorkGroupCount: wg},
	})
}

func (s *scene) PrepareContactShadows() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	csHandler := s.lightHandler.ContactShadowHandler()
	if csHandler == nil || !csHandler.Enabled() || s.r == nil || s.cam == nil {
		return
	}
	if csHandler.TextureView() == nil {
		return
	}

	// Find directional light direction.
	var lightDir [3]float32
	found := false
	for _, l := range s.lightHandler.Lights() {
		if l.Enabled() && l.CastsShadows() && l.Type() == light.LightTypeDirectional {
			lightDir = l.Direction()
			found = true
			break
		}
	}
	if !found {
		return
	}

	// Compute inverse view-projection.
	vp := s.cam.ViewProjectionMatrix()
	var invVP [16]float32
	common.Invert4(invVP[:], vp[:])

	// Camera position.
	var camPos [3]float32
	if ctrl := s.cam.Controller(); ctrl != nil {
		camPos[0], camPos[1], camPos[2] = ctrl.Position()
	}

	csW := float32(s.screenWidth)
	csH := float32(s.screenHeight)

	params := light.GPUContactShadowParams{
		ViewProj:       vp,
		InvViewProj:    invVP,
		LightDirection: lightDir,
		StepCount:      uint32(csHandler.StepCount()),
		MaxDistance:    csHandler.MaxDistance(),
		Thickness:      csHandler.Thickness(),
		ScreenWidth:    csW,
		ScreenHeight:   csH,
		CameraPosition: camPos,
	}

	csBGP := csHandler.Bgp("contact_shadow_compute")
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: csBGP, Binding: 4, Offset: 0, Data: params.Marshal()},
	})

	csWGX, csWGY := s.computeWorkgroupSize2D(csHandler.PipelineKey("contact_shadow_compute"), 16, 16)
	workGroupsX := (uint32(s.screenWidth) + csWGX - 1) / csWGX
	workGroupsY := (uint32(s.screenHeight) + csWGY - 1) / csWGY

	s.r.BeginComputeFrame()
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: csHandler.PipelineKey("contact_shadow_compute"), Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: csBGP}}, WorkGroupCount: [3]uint32{workGroupsX, workGroupsY, 1}},
	})
	s.r.EndComputeFrame()
}

func (s *scene) PrepareSSR() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	ssrHandler := s.ssrHandler
	compHandler := s.compositionHandler
	if ssrHandler == nil || !ssrHandler.Enabled() || compHandler == nil || !compHandler.Enabled() || s.r == nil || s.cam == nil {
		return
	}

	w := ssrHandler.ScreenWidth()
	h := ssrHandler.ScreenHeight()

	// Determine which slot's Hi-Z BGPs to use for this frame.
	slot := s.r.CurrentFrameSlot()
	hizInitKey := "hiz_init"
	hizInitMaxKey := "hiz_init_max"
	downKeySuffix := ""
	if slot == 1 {
		hizInitKey = "hiz_init_1"
		hizInitMaxKey = "hiz_init_max_1"
		downKeySuffix = "_1"
	}

	// Build and write SSR uniform parameters.
	ssrParams := ssr.GPUSSRParams{
		Projection:      s.cam.ProjectionMatrix(),
		InvProjection:   s.cam.InverseProjectionMatrix(),
		View:            s.cam.ViewMatrix(),
		MaxDistance:     ssrHandler.MaxDistance(),
		Thickness:       ssrHandler.Thickness(),
		Stride:          ssrHandler.Stride(),
		MaxSteps:        uint32(ssrHandler.MaxSteps()),
		ScreenWidth:     float32(w),
		ScreenHeight:    float32(h),
		RoughnessCutoff: ssrHandler.RoughnessCutoff(),
		HiZMipCount:     uint32(ssrHandler.HiZMipCount()),
	}

	ssrBGP := ssrHandler.Bgp("ssr_compute")
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: ssrBGP, Binding: 0, Offset: 0, Data: ssrParams.Marshal()},
	})

	s.r.BeginComputeFrame()

	// --- Hi-Z depth pyramid generation ---
	mipCount := ssrHandler.HiZMipCount()

	// Pass 0: copy GBuffer depth → Hi-Z mip 0 (full resolution).
	hizInitBGP := ssrHandler.Bgp(hizInitKey)
	hizIWGX, hizIWGY := s.computeWorkgroupSize2D(ssrHandler.PipelineKey("hiz_init"), 8, 8)
	initWGX := (uint32(w) + hizIWGX - 1) / hizIWGX
	initWGY := (uint32(h) + hizIWGY - 1) / hizIWGY
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{
			PipelineKey:    ssrHandler.PipelineKey("hiz_init"),
			Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: hizInitBGP}},
			WorkGroupCount: [3]uint32{initWGX, initWGY, 1},
		},
	})

	// Passes 1..N-1: min-downsample each mip level from the previous.
	// Each dispatch is a separate pass to provide implicit barriers for the READ-AFTER-WRITE chain.
	mipW := w
	mipH := h
	hizDWGX, hizDWGY := s.computeWorkgroupSize2D(ssrHandler.PipelineKey("hiz_downsample"), 8, 8)
	for i := 1; i < mipCount; i++ {
		mipW = max(mipW/2, 1)
		mipH = max(mipH/2, 1)
		bgp := ssrHandler.Bgp(fmt.Sprintf("hiz_down_%d%s", i, downKeySuffix))
		wgX := (uint32(mipW) + hizDWGX - 1) / hizDWGX
		wgY := (uint32(mipH) + hizDWGY - 1) / hizDWGY
		s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
			{
				PipelineKey:    ssrHandler.PipelineKey("hiz_downsample"),
				Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: bgp}},
				WorkGroupCount: [3]uint32{wgX, wgY, 1},
			},
		})
	}

	// ── MAX Hi-Z pyramid: mip 0 init + downsample chain ──────────────────────────
	// Mip 0: copy GBuffer depth → MAX mip 0 (same pipeline as min init, different BGP).
	hizInitMaxBGP := ssrHandler.Bgp(hizInitMaxKey)
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{{
		PipelineKey:    ssrHandler.PipelineKey("hiz_init"),
		Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: hizInitMaxBGP}},
		WorkGroupCount: [3]uint32{initWGX, initWGY, 1},
	}})

	// Mips 1..N-1: max-downsample.
	mipWMax := w
	mipHMax := h
	hizDMaxWGX, hizDMaxWGY := s.computeWorkgroupSize2D(ssrHandler.PipelineKey("hiz_downsample_max"), 8, 8)
	for i := 1; i < mipCount; i++ {
		mipWMax = max(mipWMax/2, 1)
		mipHMax = max(mipHMax/2, 1)
		bgpMax := ssrHandler.Bgp(fmt.Sprintf("hiz_down_max_%d%s", i, downKeySuffix))
		wgMaxX := (uint32(mipWMax) + hizDMaxWGX - 1) / hizDMaxWGX
		wgMaxY := (uint32(mipHMax) + hizDMaxWGY - 1) / hizDMaxWGY
		s.r.DispatchComputeBatch([]renderer.ComputeDispatch{{
			PipelineKey:    ssrHandler.PipelineKey("hiz_downsample_max"),
			Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: bgpMax}},
			WorkGroupCount: [3]uint32{wgMaxX, wgMaxY, 1},
		}})
	}

	// --- SSR compute dispatch at half-resolution ---
	halfW := w / 2
	halfH := h / 2
	if halfW <= 0 {
		halfW = 1
	}
	if halfH <= 0 {
		halfH = 1
	}
	ssrWGX, ssrWGY := s.computeWorkgroupSize2D(ssrHandler.PipelineKey("ssr_compute"), 8, 8)
	workGroupsX := (uint32(halfW) + ssrWGX - 1) / ssrWGX
	workGroupsY := (uint32(halfH) + ssrWGY - 1) / ssrWGY
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{
			PipelineKey:    ssrHandler.PipelineKey("ssr_compute"),
			Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: ssrBGP}},
			WorkGroupCount: [3]uint32{workGroupsX, workGroupsY, 1},
		},
	})

	s.r.EndComputeFrame()
}

func (s *scene) PrepareLuminance(dt float32) {
	s.prepareLuminance(dt)
}

func (s *scene) PrepareBloom() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.lightHandler == nil || s.r == nil {
		return
	}
	ch := s.compositionHandler
	if ch == nil || !ch.Enabled() || !ch.BloomEnabled() || ch.BloomMipCount() <= 0 {
		return
	}

	mipCount := ch.BloomMipCount()

	// Write bloom params for each downsample BGP.
	writes := make([]bind_group_provider.BufferWrite, mipCount)
	for i := 0; i < mipCount; i++ {
		params := composition.GPUBloomParams{}
		if i == 0 {
			params.Threshold = ch.BloomThreshold()
		}
		writes[i] = bind_group_provider.BufferWrite{
			Provider: ch.Bgp(fmt.Sprintf("bloom_down_%d", i)),
			Binding:  3,
			Offset:   0,
			Data:     params.Marshal(),
		}
	}
	s.r.WriteBuffers(writes)

	s.r.BeginComputeFrame()

	// Pre-compute mip dimensions.
	halfW := ch.ScreenWidth() / 2
	halfH := ch.ScreenHeight() / 2
	mipDims := make([][2]int, mipCount)
	w, h := halfW, halfH
	for i := 0; i < mipCount; i++ {
		mipDims[i] = [2]int{w, h}
		w = max(w/2, 1)
		h = max(h/2, 1)
	}

	// Downsample chain.
	downKey := ch.PipelineKey("bloom_downsample")
	for i := 0; i < mipCount; i++ {
		wgX := (uint32(mipDims[i][0]) + 7) / 8
		wgY := (uint32(mipDims[i][1]) + 7) / 8
		s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
			{PipelineKey: downKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ch.Bgp(fmt.Sprintf("bloom_down_%d", i))}}, WorkGroupCount: [3]uint32{wgX, wgY, 1}},
		})
	}

	// Upsample chain: from lowest mip up to mip 0.
	upKey := ch.PipelineKey("bloom_upsample")
	for i := mipCount - 2; i >= 0; i-- {
		wgX := (uint32(mipDims[i][0]) + 7) / 8
		wgY := (uint32(mipDims[i][1]) + 7) / 8
		s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
			{PipelineKey: upKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ch.Bgp(fmt.Sprintf("bloom_up_%d", i))}}, WorkGroupCount: [3]uint32{wgX, wgY, 1}},
		})
	}

	s.r.EndComputeFrame()
}

func (s *scene) PrepareTAA() {
	s.mu.RLock()
	defer s.mu.RUnlock()
	s.prepareTAA()
}

func (s *scene) PrepareComposition() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	compHandler := s.compositionHandler
	if compHandler == nil || !compHandler.Enabled() || s.r == nil {
		return
	}

	// Write composition params uniform.
	compParams := composition.GPUCompositionParams{
		Exposure: compHandler.Exposure(),
	}
	if compHandler.ToneMappingEnabled() {
		compParams.ToneMappingEnabled = 1
	}
	if compHandler.AutoExposureEnabled() {
		compParams.AutoExposureEnabled = 1
	}
	if compHandler.BloomEnabled() {
		compParams.BloomEnabled = 1
		compParams.BloomIntensity = compHandler.BloomIntensity()
	}
	compBGP := compHandler.Bgp("composition")
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: compBGP, Binding: 4, Offset: 0, Data: compParams.Marshal()},
	})

	s.r.BeginCompositionPass()
	_ = s.r.CompositionDrawCall(compHandler.PipelineKey("composition"), []bind_group_provider.BindGroupProvider{compBGP})
	s.r.EndCompositionPass()
	s.r.EndCompositionFrame()
}

func (s *scene) AcquireCompositionFrame() error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.r == nil || s.lc == nil || s.lc.State() != lifecycle.LifecycleStateRunning {
		return nil
	}
	return s.r.BeginCompositionFrame()
}

func (s *scene) BeginHDRFrame() error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	ch := s.compositionHandler
	if ch == nil || !ch.Enabled() || s.r == nil {
		return fmt.Errorf("scene %q: composition not initialized", s.name)
	}

	sampleCount := s.r.SampleCount()
	if sampleCount > 1 && ch.MSAATextureView() != nil {
		// MSAA active: render to multi-sampled texture, resolve into HDR.
		s.r.BeginHDRFrame(ch.MSAATextureView(), ch.HDRTextureView(), ch.DepthTextureView(), sampleCount)
		return nil
	}
	// No MSAA: render directly to HDR texture.
	s.r.BeginHDRFrame(ch.HDRTextureView(), nil, ch.DepthTextureView(), 1)
	return nil
}

func (s *scene) PrepareLights() {
	if !s.lightHandler.Enabled() {
		return
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	lightsBGP := s.lightHandler.Bgp("lights")
	rawLights := s.lightHandler.Lights()
	lightsToMarshal := rawLights
	if len(rawLights) > s.lightHandler.MaxGPULights() {
		const lightSortEpsilon = float32(1e-4)
		var eyeX, eyeY, eyeZ float32
		if ctrl := s.cam.Controller(); ctrl != nil {
			eyeX, eyeY, eyeZ = ctrl.Position()
		}
		importanceOf := func(l light.Light) float32 {
			if l.Type() == light.LightTypeDirectional {
				return math.MaxFloat32
			}
			pos := l.Position()
			dx := pos[0] - eyeX
			dy := pos[1] - eyeY
			dz := pos[2] - eyeZ
			dist2 := dx*dx + dy*dy + dz*dz
			if dist2 < lightSortEpsilon {
				dist2 = lightSortEpsilon
			}
			return l.Intensity() * l.Range() / dist2
		}
		sorted := make([]light.Light, len(rawLights))
		copy(sorted, rawLights)
		slices.SortFunc(sorted, func(a, b light.Light) int {
			impA := importanceOf(a)
			impB := importanceOf(b)
			if impA > impB {
				return -1
			}
			if impA < impB {
				return 1
			}
			return 0
		})
		lightsToMarshal = sorted
	}
	lightData := s.lightHandler.MarshalLightBuffer(lightsToMarshal, s.lightShadowMap)
	writes := []bind_group_provider.BufferWrite{
		{
			Provider: lightsBGP,
			Binding:  0, // light_header uniform
			Offset:   0,
			Data:     lightData[:16], // GPULightHeader is 16 bytes
		},
	}
	if len(lightData) > 16 {
		writes = append(writes, bind_group_provider.BufferWrite{
			Provider: lightsBGP,
			Binding:  1, // lights storage array
			Offset:   0,
			Data:     lightData[16:],
		})
	}
	s.r.WriteBuffers(writes)
}

// shadowTransformEntry caches a single instance's position and scale for
// use across all shadow pass iterations within a frame.
type shadowTransformEntry struct {
	pos   [3]float32
	scale [3]float32
}

func (s *scene) PrepareShadows() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if !s.lightHandler.Enabled() || s.r == nil {
		return
	}

	sh := s.lightHandler.ShadowHandler()

	// Find the first enabled, shadow-casting directional light.
	var shadowLight light.Light
	for _, l := range s.lightHandler.Lights() {
		if l.Enabled() && l.CastsShadows() && l.Type() == light.LightTypeDirectional {
			shadowLight = l
			break
		}
	}

	writes := []bind_group_provider.BufferWrite{}

	// ── CSM cascade data (only when a directional shadow light exists) ──
	var cascadeCount int
	var res int
	var csmData *light.GPUCSMData
	if shadowLight != nil {
		res = sh.ShadowMapResolution()
		cascadeCount = sh.CascadeCount()
		innerRadius := sh.ShadowInnerRadius()

		csmData = &light.GPUCSMData{
			TexelSize:         [2]float32{1.0 / float32(res), 1.0 / float32(res)},
			Bias:              shadowLight.ShadowBias(),
			InnerRadius:       innerRadius,
			PCFRadius:         sh.PCFRadius(),
			ShadowMaxDistance: sh.ShadowFar(),
		}

		camNear := s.cam.Near()
		camFar := sh.ShadowFar()
		var cameraPosition [3]float32
		if ctrl := s.cam.Controller(); ctrl != nil {
			cameraPosition[0], cameraPosition[1], cameraPosition[2] = ctrl.Position()
		}
		csmData.ComputeCascades(
			shadowLight.Direction(),
			camNear, camFar,
			s.cam.Fov(),
			s.cam.Aspect(),
			s.cam.ViewMatrix(),
			cameraPosition,
			innerRadius,
			sh.ShadowNormalBiasScale(),
			res,
		)

		// Write CSM data to the csm_shadow_lit BGP uniform buffer (binding 2).
		csmShadowLitBGP := sh.Bgp("csm_shadow_lit")
		if csmShadowLitBGP.Buffer(2) != nil {
			writes = append(writes, bind_group_provider.BufferWrite{
				Provider: csmShadowLitBGP,
				Binding:  2,
				Offset:   0,
				Data:     csmData.Marshal(),
			})
		}

		// Write per-cascade ShadowUniform to "csm_data_i" BGPs.
		for i := 0; i < cascadeCount; i++ {
			c := csmData.Cascades[i]
			cascadeUniform := light.GPUShadowUniform{LightVP: c.LightVP}
			bgpKey := fmt.Sprintf("csm_data_%d", i)
			cascadeBGP := sh.Bgp(bgpKey)
			writes = append(writes, bind_group_provider.BufferWrite{
				Provider: cascadeBGP,
				Binding:  0,
				Offset:   0,
				Data:     cascadeUniform.Marshal(),
			})
		}
	}

	// ── Spot/point shadow VP computation (always) ──
	s.lightShadowEntries = s.lightShadowEntries[:0]
	s.lightShadowMap = make(map[light.Light]uint32, sh.LightShadowAtlasSlots())
	slotIdx := 0
	maxSlots := sh.LightShadowAtlasSlots()
	tileSize := sh.LightShadowTileSize()

	if s.lightPrevSlotMap == nil {
		s.lightPrevSlotMap = make(map[light.Light]uint32)
	}

	// Extract camera frustum for per-light visibility rejection.
	// Lights whose entire influence sphere lies outside the camera frustum are skipped entirely —
	// no atlas slot, no shadow depth pass, no lightShadowMap entry.
	var cameraFrustum common.Frustum
	hasCameraFrustum := !s.cullingDisabled && s.cam != nil
	if hasCameraFrustum {
		vp := s.cam.ViewProjectionMatrix()
		cameraFrustum = common.ExtractFrustumFromMatrix(vp[:])
	}

	spotFrustums := make(map[light.Light]common.Frustum)

	for _, l := range s.lightHandler.Lights() {
		if slotIdx >= maxSlots {
			break
		}
		if !l.Enabled() || !l.CastsShadows() || l.Type() != light.LightTypeSpot {
			continue
		}

		pos := l.Position()
		dir := l.Direction()
		rng := l.Range()
		outerCos := l.OuterCone()

		halfAngle := float32(math.Acos(float64(outerCos)))
		fovY := halfAngle * 2.0
		near := float32(math.Max(1.0, float64(rng)*0.005))
		far := rng

		var view, proj, vp [16]float32
		target := [3]float32{pos[0] + dir[0], pos[1] + dir[1], pos[2] + dir[2]}

		up := [3]float32{0, 1, 0}
		absDy := dir[1]
		if absDy < 0 {
			absDy = -absDy
		}
		if absDy > 0.99 {
			up = [3]float32{1, 0, 0}
		}

		common.LookAt(view[:], pos[0], pos[1], pos[2], target[0], target[1], target[2], up[0], up[1], up[2])
		common.Perspective(proj[:], fovY, 1.0, near, far)
		common.Mul4(vp[:], proj[:], view[:])
		spotFrustums[l] = common.ExtractFrustumFromMatrix(vp[:])

		cols := sh.LightShadowAtlasCols()
		rows := maxSlots / cols
		col := slotIdx % cols
		row := slotIdx / cols
		atlasRect := [4]float32{
			float32(col) / float32(cols),
			float32(row) / float32(rows),
			1.0 / float32(cols),
			1.0 / float32(rows),
		}

		entry := light.GPULightShadowEntry{
			LightVP:    vp,
			AtlasRect:  atlasRect,
			Bias:       l.ShadowBias(),
			Near:       near,
			Far:        far,
			ShadowType: light.ShadowTypeSpot,
		}

		s.lightShadowMap[l] = uint32(slotIdx)
		s.lightShadowEntries = append(s.lightShadowEntries, entry)
		newSlot := uint32(slotIdx)
		if prev, ok := s.lightPrevSlotMap[l]; ok && prev != newSlot {
			sh.ForceMarkDirty(l)
		}
		s.lightPrevSlotMap[l] = newSlot

		spotUniform := light.GPUShadowUniform{LightVP: vp}
		bgpKey := fmt.Sprintf("spot_shadow_%d", slotIdx)
		spotBGP := sh.Bgp(bgpKey)
		writes = append(writes, bind_group_provider.BufferWrite{
			Provider: spotBGP,
			Binding:  0,
			Offset:   0,
			Data:     spotUniform.Marshal(),
		})

		slotIdx++
	}

	// Determine whether any enabled shadow-casting point light exists so the
	// bail check below does not prematurely skip the unified point-light loop.
	hasPointShadows := false
	for _, l := range s.lightHandler.Lights() {
		if l.Enabled() && l.CastsShadows() && l.Type() == light.LightTypePoint {
			hasPointShadows = true
			break
		}
	}

	// Bail if no shadow work at all.
	if shadowLight == nil && len(s.lightShadowEntries) == 0 && !hasPointShadows {
		return
	}

	s.r.WriteBuffers(writes)

	for _, anims := range s.animatorPool {
		for _, a := range anims {
			if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
				continue
			}
			if a.InstanceCount() == 0 {
				continue
			}
			mdl := a.Model()
			if mdl == nil || !mdl.CastsShadows() {
				continue
			}
			if buf, ok := s.shadowIndirectBuffers[a]; ok && buf != nil {
				args := animator.GPUIndirectArgs{
					IndexCount:    uint32(mdl.LODIndexCount(s.animShadowLODLevel(a))),
					InstanceCount: a.InstanceCount(),
					FirstIndex:    0,
					BaseVertex:    0,
					FirstInstance: 0,
				}
				s.r.WriteRawBuffer(buf, 0, args.Marshal())
			}
		}
	}

	// Build a per-frame transform cache for all shadow-casting animators.
	// One lock acquisition per instance at cache-build time; zero locks during face iteration.
	shadowTransforms := make(map[animator.Animator][]shadowTransformEntry)
	for _, anims := range s.animatorPool {
		for _, a := range anims {
			if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
				continue
			}
			count := a.InstanceCount()
			if count == 0 {
				continue
			}
			mdl := a.Model()
			if mdl == nil || !mdl.CastsShadows() {
				continue
			}
			// Physics-driven instances update transforms on the GPU only; CPU
			// instance transforms are stale and must not drive shadow culling.
			if _, isPhysics := s.physicsSyncAnimMap[a]; isPhysics {
				continue
			}
			entries := make([]shadowTransformEntry, count)
			for idx := uint32(0); idx < count; idx++ {
				p, sc := a.InstanceTransform(idx)
				entries[idx] = shadowTransformEntry{pos: p, scale: sc}
			}
			shadowTransforms[a] = entries
		}
	}

	// Point light VP pre-computation: compute face VPs, build shadow entries, write uniforms,
	// and store frustums for the atlas render phase.
	pointFaceFrustums := make(map[light.Light][6]common.Frustum)
	pointSlotBase := make(map[light.Light]int)
	pointSlotIdx := slotIdx
	for _, l := range s.lightHandler.Lights() {
		if pointSlotIdx+5 >= maxSlots {
			break
		}
		if !l.Enabled() || !l.CastsShadows() || l.Type() != light.LightTypePoint {
			continue
		}

		pos := l.Position()
		rng := l.Range()
		near := float32(math.Max(1.0, float64(rng)*0.005))
		far := rng

		var proj [16]float32
		common.Perspective(proj[:], math.Pi/2.0, 1.0, near, far)

		type cubeFace struct {
			dir [3]float32
			up  [3]float32
		}
		faces := [6]cubeFace{
			{dir: [3]float32{1, 0, 0}, up: [3]float32{0, -1, 0}},
			{dir: [3]float32{-1, 0, 0}, up: [3]float32{0, -1, 0}},
			{dir: [3]float32{0, 1, 0}, up: [3]float32{0, 0, 1}},
			{dir: [3]float32{0, -1, 0}, up: [3]float32{0, 0, -1}},
			{dir: [3]float32{0, 0, 1}, up: [3]float32{0, -1, 0}},
			{dir: [3]float32{0, 0, -1}, up: [3]float32{0, -1, 0}},
		}

		s.lightShadowMap[l] = uint32(len(s.lightShadowEntries))
		newSlot := s.lightShadowMap[l]
		if prev, ok := s.lightPrevSlotMap[l]; ok && prev != newSlot {
			sh.ForceMarkDirty(l)
		}
		s.lightPrevSlotMap[l] = newSlot

		cols := sh.LightShadowAtlasCols()
		rows := maxSlots / cols

		var ptWrites []bind_group_provider.BufferWrite
		var ff [6]common.Frustum
		for fi := 0; fi < 6; fi++ {
			target := [3]float32{
				pos[0] + faces[fi].dir[0],
				pos[1] + faces[fi].dir[1],
				pos[2] + faces[fi].dir[2],
			}
			var view, vp [16]float32
			common.LookAt(view[:], pos[0], pos[1], pos[2], target[0], target[1], target[2], faces[fi].up[0], faces[fi].up[1], faces[fi].up[2])
			common.Mul4(vp[:], proj[:], view[:])
			ff[fi] = common.ExtractFrustumFromMatrix(vp[:])

			si := pointSlotIdx + fi
			col := si % cols
			row := si / cols
			atlasRect := [4]float32{
				float32(col) / float32(cols),
				float32(row) / float32(rows),
				1.0 / float32(cols),
				1.0 / float32(rows),
			}

			entry := light.GPULightShadowEntry{
				LightVP:    vp,
				AtlasRect:  atlasRect,
				Bias:       l.ShadowBias(),
				Near:       near,
				Far:        far,
				ShadowType: light.ShadowTypeCubeFace,
			}
			s.lightShadowEntries = append(s.lightShadowEntries, entry)

			bgpKey := fmt.Sprintf("spot_shadow_%d", si)
			bgp := sh.Bgp(bgpKey)
			uniform := light.GPUShadowUniform{LightVP: vp}
			ptWrites = append(ptWrites, bind_group_provider.BufferWrite{
				Provider: bgp,
				Binding:  0,
				Offset:   0,
				Data:     uniform.Marshal(),
			})
		}
		s.r.WriteBuffers(ptWrites)

		pointFaceFrustums[l] = ff
		pointSlotBase[l] = pointSlotIdx
		pointSlotIdx += 6
	}

	// Determine whether any light will actually render to the spot/point atlas.
	hasAtlasWork := false
	for _, l := range s.lightHandler.Lights() {
		if !l.Enabled() || !l.CastsShadows() {
			continue
		}
		if l.Type() == light.LightTypeSpot {
			if _, ok := s.lightShadowMap[l]; ok {
				hasAtlasWork = true
				break
			}
		}
		if l.Type() == light.LightTypePoint {
			if _, ok := pointFaceFrustums[l]; ok {
				pos := l.Position()
				if !hasCameraFrustum || cameraFrustum.IntersectSphere(pos, l.Range()) {
					hasAtlasWork = true
					break
				}
			}
		}
	}

	s.r.BeginShadowFrame()

	// CSM cascade depth passes — single atlas pass, per-cascade viewport switch.
	if shadowLight != nil {
		s.r.BeginShadowAtlasPass(sh.CSMAtlasTextureView())
		for i := 0; i < cascadeCount; i++ {
			bgpKey := fmt.Sprintf("csm_data_%d", i)
			cascadeBGP := sh.Bgp(bgpKey)
			x := uint32(i * res)
			s.r.SetShadowViewport(x, 0, uint32(res), uint32(res))
			cascadeFrustum := common.ExtractFrustumFromMatrix(csmData.Cascades[i].LightVP[:])

			for _, anim := range s.animatorPool {
				for _, a := range anim {
					if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
						continue
					}
					if a.InstanceCount() == 0 {
						continue
					}
					mdl := a.Model()
					if mdl == nil || !mdl.CastsShadows() {
						continue
					}
					meshProvider := mdl.LODMeshProvider(s.animShadowLODLevel(a))
					if meshProvider == nil {
						continue
					}

					cullMode := mdl.ShadowCullMode()
					pipeKey := s.shadowPipelineKey(mdl.Skinned(), cullMode)
					if pipeKey == "" {
						continue
					}

					mdlMin, mdlMax := mdl.BoundingMin(), mdl.BoundingMax()
					_, isPhysics := s.physicsSyncAnimMap[a]
					visible := isPhysics
					if !visible {
						for _, entry := range shadowTransforms[a] {
							wMin, wMax := common.TransformAABB(mdlMin, mdlMax, entry.pos, entry.scale)
							if cascadeFrustum.IntersectAABB(wMin, wMax) {
								visible = true
								break
							}
						}
					}
					if !visible {
						continue
					}

					shadowAnimBGP := s.shadowAnimatorBindGroup(a)
					if shadowAnimBGP == nil {
						continue
					}

					shadowBindGroups := []bind_group_provider.BindGroupProvider{
						cascadeBGP,
						shadowAnimBGP,
					}

					if buf, ok := s.shadowIndirectBuffers[a]; ok && buf != nil {
						_ = s.r.ShadowDrawCallIndirect(pipeKey, meshProvider, buf, shadowBindGroups)
					}
				}
			}

			s.drawFluidShadow(cascadeBGP)
		}
		s.r.EndShadowAtlasPass()
	}

	// Spot and point shadow depth passes — single atlas pass, per-tile viewport switch.
	if hasAtlasWork {
		s.r.BeginShadowAtlasPass(sh.LightShadowAtlasView())

		// Spot lights.
		for _, l := range s.lightHandler.Lights() {
			if !l.Enabled() || !l.CastsShadows() || l.Type() != light.LightTypeSpot {
				continue
			}
			slotI, ok := s.lightShadowMap[l]
			if !ok {
				continue
			}

			i := int(slotI)
			bgpKey := fmt.Sprintf("spot_shadow_%d", i)
			spotBGP := sh.Bgp(bgpKey)
			cols := sh.LightShadowAtlasCols()
			col := uint32(i % cols)
			row := uint32(i / cols)
			x := col * uint32(tileSize)
			y := row * uint32(tileSize)
			s.r.SetShadowViewport(x, y, uint32(tileSize), uint32(tileSize))

			spotFrustum := spotFrustums[l]
			lPos := l.Position()
			lRange := l.Range()
			for _, anim := range s.animatorPool {
				for _, a := range anim {
					if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
						continue
					}
					if a.InstanceCount() == 0 {
						continue
					}
					mdl := a.Model()
					if mdl == nil || !mdl.CastsShadows() {
						continue
					}
					meshProvider := mdl.LODMeshProvider(s.animShadowLODLevel(a))
					if meshProvider == nil {
						continue
					}

					cullMode := mdl.ShadowCullMode()
					pipeKey := s.shadowPipelineKey(mdl.Skinned(), cullMode)
					if pipeKey == "" {
						continue
					}

					mdlMin, mdlMax := mdl.BoundingMin(), mdl.BoundingMax()
					boundR := mdl.BoundingRadius()
					_, isPhysics := s.physicsSyncAnimMap[a]
					visible := isPhysics
					if !visible {
						for _, entry := range shadowTransforms[a] {
							iPos := entry.pos
							iScale := entry.scale
							dx := iPos[0] - lPos[0]
							dy := iPos[1] - lPos[1]
							dz := iPos[2] - lPos[2]
							dist := float32(math.Sqrt(float64(dx*dx + dy*dy + dz*dz)))
							maxS := iScale[0]
							if iScale[1] > maxS {
								maxS = iScale[1]
							}
							if iScale[2] > maxS {
								maxS = iScale[2]
							}
							if dist > lRange+boundR*maxS {
								continue
							}
							wMin, wMax := common.TransformAABB(mdlMin, mdlMax, iPos, iScale)
							if spotFrustum.IntersectAABB(wMin, wMax) {
								visible = true
								break
							}
						}
					}
					if !visible {
						continue
					}

					shadowAnimBGP := s.shadowAnimatorBindGroup(a)
					if shadowAnimBGP == nil {
						continue
					}

					shadowBindGroups := []bind_group_provider.BindGroupProvider{
						spotBGP,
						shadowAnimBGP,
					}

					if buf, ok := s.shadowIndirectBuffers[a]; ok && buf != nil {
						_ = s.r.ShadowDrawCallIndirect(pipeKey, meshProvider, buf, shadowBindGroups)
					}
				}
			}

			s.drawFluidShadow(spotBGP)
		}

		// Point lights.
		for _, l := range s.lightHandler.Lights() {
			ff, exists := pointFaceFrustums[l]
			if !exists {
				continue
			}
			base := pointSlotBase[l]
			pos := l.Position()
			rng := l.Range()

			lightVisible := !hasCameraFrustum || cameraFrustum.IntersectSphere(pos, l.Range())
			if !lightVisible {
				continue
			}

			cols := sh.LightShadowAtlasCols()
			for fi := 0; fi < 6; fi++ {
				faceFrustum := ff[fi]

				faceHasGeometry := false
			outerScan:
				for _, anim := range s.animatorPool {
					for _, a := range anim {
						if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
							continue
						}
						if a.InstanceCount() == 0 {
							continue
						}
						mdl := a.Model()
						if mdl == nil || !mdl.CastsShadows() {
							continue
						}
						if _, isPhysics := s.physicsSyncAnimMap[a]; isPhysics {
							faceHasGeometry = true
							break outerScan
						}
						mdlMin, mdlMax := mdl.BoundingMin(), mdl.BoundingMax()
						boundR := mdl.BoundingRadius()
						for _, entry := range shadowTransforms[a] {
							iPos := entry.pos
							iScale := entry.scale
							dx := iPos[0] - pos[0]
							dy := iPos[1] - pos[1]
							dz := iPos[2] - pos[2]
							dist := float32(math.Sqrt(float64(dx*dx + dy*dy + dz*dz)))
							maxS := iScale[0]
							if iScale[1] > maxS {
								maxS = iScale[1]
							}
							if iScale[2] > maxS {
								maxS = iScale[2]
							}
							if dist > rng+boundR*maxS {
								continue
							}
							wMin, wMax := common.TransformAABB(mdlMin, mdlMax, iPos, iScale)
							if faceFrustum.IntersectAABB(wMin, wMax) {
								faceHasGeometry = true
								break outerScan
							}
						}
					}
				}
				if !faceHasGeometry {
					continue
				}

				si := base + fi
				bgpKey := fmt.Sprintf("spot_shadow_%d", si)
				spotBGP := sh.Bgp(bgpKey)
				col := uint32(si % cols)
				row := uint32(si / cols)
				x := col * uint32(tileSize)
				y := row * uint32(tileSize)
				s.r.SetShadowViewport(x, y, uint32(tileSize), uint32(tileSize))

				for _, anim := range s.animatorPool {
					for _, a := range anim {
						if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
							continue
						}
						if a.InstanceCount() == 0 {
							continue
						}
						mdl := a.Model()
						if mdl == nil || !mdl.CastsShadows() {
							continue
						}
						meshProvider := mdl.LODMeshProvider(s.animShadowLODLevel(a))
						if meshProvider == nil {
							continue
						}

						cullMode := mdl.ShadowCullMode()
						pipeKey := s.shadowPipelineKey(mdl.Skinned(), cullMode)
						if pipeKey == "" {
							continue
						}

						mdlMin, mdlMax := mdl.BoundingMin(), mdl.BoundingMax()
						boundR := mdl.BoundingRadius()
						_, isPhysics := s.physicsSyncAnimMap[a]
						visible := isPhysics
						if !visible {
							for _, entry := range shadowTransforms[a] {
								iPos := entry.pos
								iScale := entry.scale
								dx := iPos[0] - pos[0]
								dy := iPos[1] - pos[1]
								dz := iPos[2] - pos[2]
								dist := float32(math.Sqrt(float64(dx*dx + dy*dy + dz*dz)))
								maxS := iScale[0]
								if iScale[1] > maxS {
									maxS = iScale[1]
								}
								if iScale[2] > maxS {
									maxS = iScale[2]
								}
								if dist > rng+boundR*maxS {
									continue
								}
								wMin, wMax := common.TransformAABB(mdlMin, mdlMax, iPos, iScale)
								if faceFrustum.IntersectAABB(wMin, wMax) {
									visible = true
									break
								}
							}
						}
						if !visible {
							continue
						}

						shadowAnimBGP := s.shadowAnimatorBindGroup(a)
						if shadowAnimBGP == nil {
							continue
						}

						shadowBindGroups := []bind_group_provider.BindGroupProvider{
							spotBGP,
							shadowAnimBGP,
						}

						if buf, ok := s.shadowIndirectBuffers[a]; ok && buf != nil {
							_ = s.r.ShadowDrawCallIndirect(pipeKey, meshProvider, buf, shadowBindGroups)
						}
					}
				}

				s.drawFluidShadow(spotBGP)
			}
		}

		s.r.EndShadowAtlasPass()
	}

	// Write the complete shadow entry data (spot + point) to csm_shadow_lit binding 4.
	if csmBGP := sh.Bgp("csm_shadow_lit"); csmBGP != nil && csmBGP.Buffer(4) != nil && len(s.lightShadowEntries) > 0 {
		entryData := make([]byte, 0, len(s.lightShadowEntries)*96)
		for _, e := range s.lightShadowEntries {
			entryData = append(entryData, e.Marshal()...)
		}
		s.r.WriteBuffers([]bind_group_provider.BufferWrite{
			{Provider: csmBGP, Binding: 4, Offset: 0, Data: entryData},
		})
	}

	s.r.EndShadowFrame()
}

func (s *scene) PrepareLightCulling() {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if !s.lightHandler.Enabled() || s.r == nil || s.cam == nil {
		return
	}

	// Count enabled lights. Even when zero we must still dispatch the cull
	// shader so that tile counts are zeroed out — otherwise stale tile data
	// from the previous frame causes disabled lights to keep rendering.
	var lightCount uint32
	for _, l := range s.lightHandler.Lights() {
		if l.Enabled() {
			lightCount++
		}
	}

	// Build and write cull uniforms.
	cullBGP := s.lightHandler.Bgp("light_cull")
	uniforms := light.GPULightCullUniforms{
		InvProj:      s.cam.InverseProjectionMatrix(),
		ViewMatrix:   s.cam.ViewMatrix(),
		TileCountX:   uint32(s.lightHandler.TileCountX()),
		TileCountY:   uint32(s.lightHandler.TileCountY()),
		ScreenWidth:  uint32(s.lightHandler.ScreenWidth()),
		ScreenHeight: uint32(s.lightHandler.ScreenHeight()),
		LightCount:   lightCount,
		Near:         s.cam.Near(),
		Far:          s.cam.Far(),
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: cullBGP, Binding: 0, Offset: 0, Data: uniforms.Marshal()},
	})

	// Also update tile uniforms for the lit shader so screen dimensions
	// and tile counts stay in sync after resize.
	tileBGP := s.lightHandler.Bgp("tile_lit")
	tileUniforms := light.GPUTileUniforms{
		TileCountX:       uint32(s.lightHandler.TileCountX()),
		MaxLightsPerTile: uint32(s.lightHandler.MaxLightsPerTile()),
		ScreenWidth:      uint32(s.lightHandler.ScreenWidth()),
		ScreenHeight:     uint32(s.lightHandler.ScreenHeight()),
	}
	s.r.WriteBuffers([]bind_group_provider.BufferWrite{
		{Provider: tileBGP, Binding: 0, Offset: 0, Data: tileUniforms.Marshal()},
	})

	// Dispatch the light culling compute shader.
	s.r.BeginComputeFrame()
	s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
		{PipelineKey: s.lightHandler.PipelineKey("light_cull"), Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: cullBGP}}, WorkGroupCount: [3]uint32{uint32(s.lightHandler.TileCountX()), uint32(s.lightHandler.TileCountY()), 1}},
	})
	s.r.EndComputeFrame()
}

func (s *scene) Count() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.registry)
}

func (s *scene) CountEphemeral() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	count := 0
	for _, anim := range s.animatorPool {
		for _, a := range anim {
			count += int(a.InstanceCount())
		}
	}
	return count
}

func (s *scene) AddGameObject(obj game_object.GameObject, pipelineOpts ...pipeline.PipelineBuilderOption) uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()

	mdl := obj.Model()
	if mdl == nil {
		panic("scene: cannot Add a GameObject without a Model")
	}

	if id := obj.ID(); id == 0 {
		obj.SetID(s.allocateID())
	} else {
		s.reserveID(id)
	}

	// Auto-resolve standard shaders based on skinning and whether lighting is active.
	var computeShader, vertexShader, fragmentShader shader.Shader
	if mdl.Skinned() {
		computeShader = shader.NewShader(mdl.Name()+"_compute", shader.ShaderTypeCompute, "engine/renderer/animator/assets/skeletal-compute.wgsl", shader.WithInjections(s.injections))
		if s.lightHandler.Enabled() {
			vertexShader = shader.NewShader(mdl.Name()+"_vertex", shader.ShaderTypeVertex, "engine/light/assets/lit-skinned-vert.wgsl", shader.WithInjections(s.injections))
		} else {
			vertexShader = shader.NewShader(mdl.Name()+"_vertex", shader.ShaderTypeVertex, "engine/model/assets/skinned-vert.wgsl", shader.WithInjections(s.injections))
		}
	} else {
		computeShader = shader.NewShader(mdl.Name()+"_compute", shader.ShaderTypeCompute, "engine/renderer/animator/assets/simple-compute.wgsl", shader.WithInjections(s.injections))
		if s.lightHandler.Enabled() {
			vertexShader = shader.NewShader(mdl.Name()+"_vertex", shader.ShaderTypeVertex, "engine/light/assets/lit-vert.wgsl", shader.WithInjections(s.injections))
		} else {
			vertexShader = shader.NewShader(mdl.Name()+"_vertex", shader.ShaderTypeVertex, "engine/model/assets/simple-vert.wgsl", shader.WithInjections(s.injections))
		}
	}
	if s.lightHandler.Enabled() {
		fragmentShader = shader.NewShader(mdl.Name()+"_fragment", shader.ShaderTypeFragment, "engine/light/assets/lit-frag-csm.wgsl", shader.WithInjections(s.injections))
	} else {
		fragmentShader = shader.NewShader(mdl.Name()+"_fragment", shader.ShaderTypeFragment, "engine/model/assets/textured-frag.wgsl", shader.WithInjections(s.injections))
	}

	// Lookup or create an Animator for this Model
	animPool, exists := s.animatorPool[mdl]
	var anim animator.Animator
	if !exists {
		anim = s.createAnimator(mdl, computeShader, vertexShader, fragmentShader, pipelineOpts...)
		animPool = []animator.Animator{anim}
		s.animatorPool[mdl] = animPool
	} else {
		for _, a := range animPool {
			if a.Lifecycle().State() != lifecycle.LifecycleStateRunning {
				continue
			}
			if a.InstanceCount() < a.MaxInstances() {
				anim = a
				break
			}
		}
		if anim == nil {
			anim = s.createAnimator(mdl, computeShader, vertexShader, fragmentShader, pipelineOpts...)
			animPool = append(animPool, anim)
			s.animatorPool[mdl] = animPool
		}
	}

	if anim.Lifecycle().State() == lifecycle.LifecycleStateRegistered {
		_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateStarting)
	}
	if anim.Lifecycle().State() == lifecycle.LifecycleStateStarting {
		_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateRunning)
	}

	// Capture initial transform from the GameObject BEFORE wiring the animator.
	// TransformData returns the builder-supplied initial values (position, scale,
	// rotation, rotation speed) when the animator is nil. Once SetAnimator is called,
	// it would read from the animator's zero-initialized instance slot instead.
	pos, scale, rot, rotSpeed := obj.TransformData()

	// Wire the object to the animator and add an instance
	obj.SetAnimator(anim)
	idx, err := anim.AddInstance()
	if err != nil {
		panic(fmt.Sprintf("scene: failed to add instance for model %q: %v", mdl.Name(), err))
	}
	obj.SetAnimatorInstanceID(int(idx))

	// Push initial transform data from the GameObject into the animator slot
	anim.SetInstanceData(idx, pos, scale, rotSpeed, rot)
	if obj.ContactShadowExcluded() {
		anim.SetInstanceFlags(idx, animator.InstanceFlagContactShadowExcluded)
	}

	// Update reverse-index so Remove() can find the swapped object in O(1).
	if s.instanceLookup[anim] == nil {
		s.instanceLookup[anim] = make(map[uint32]uint64)
	}
	s.instanceLookup[anim][idx] = obj.ID()

	// Track the object by ID. Ephemeral objects live in the ephemeral registry;
	// non-ephemeral objects are persisted in the main registry.
	if obj.Ephemeral() {
		if s.ephemeralRegistry == nil {
			s.ephemeralRegistry = make(map[uint64]game_object.GameObject)
		}
		s.ephemeralRegistry[obj.ID()] = obj
	} else {
		s.registry[obj.ID()] = obj
	}

	// If the object has an attached light, track it for automatic position sync
	// and register the light with the handler's light list.
	if l := obj.Light(); l != nil {
		s.lightObjects = append(s.lightObjects, obj)
		s.lightHandler.AddLight(l)
	}

	ph := s.Delegate.PhysicsHandler()
	if obj.RigidBody() != nil && ph != nil {
		bodyIndex := ph.RegisterBody(obj.ID(), [3]float32{pos[0], pos[1], pos[2]}, [3]float32{rot[0], rot[1], rot[2]}, obj.RigidBody(), uint32(obj.AnimatorInstanceID()))

		if ph.Lifecycle().State() == lifecycle.LifecycleStateRegistered {
			_ = ph.Lifecycle().SetState(lifecycle.LifecycleStateStarting)
		}
		if ph.Lifecycle().State() == lifecycle.LifecycleStateStarting {
			_ = ph.Lifecycle().SetState(lifecycle.LifecycleStateRunning)
		}

		// Ensure this animator has a sync group. Each unique Animator that
		// owns physics bodies gets its own sync dispatch with a per-group
		// sync_map buffer (sentinel-initialized) and the animator's own
		// AnimationData buffer. Bodies not belonging to a group are skipped
		// by the shader via the 0xFFFFFFFF sentinel.
		if s.physicsSyncAnimMap == nil {
			s.physicsSyncAnimMap = make(map[animator.Animator]int)
		}
		if s.physicsSyncGroup == nil {
			s.physicsSyncGroup = make(map[int]bind_group_provider.BindGroupProvider)
		}
		sgIdx, exists := s.physicsSyncAnimMap[anim]
		if !exists {
			sgIdx = s.initPhysicsSyncGroup(anim)
		}

		// Stage a write of this body's instance_id into the group's sync_map buffer.
		instanceData := make([]byte, 4)
		binary.LittleEndian.PutUint32(instanceData, uint32(obj.AnimatorInstanceID()))
		s.physicsSyncWrites = append(s.physicsSyncWrites, bind_group_provider.BufferWrite{
			Provider: s.physicsSyncGroup[sgIdx],
			Binding:  1,
			Offset:   uint64(bodyIndex) * 4,
			Data:     instanceData,
		})

		// For kinematic bodies on skeletal animators, create a bone particle
		// update group so the bone_particle_update shader transforms their
		// particles through the current bone matrices each frame.
		rb := obj.RigidBody()
		mdl := obj.Model()
		if rb.Kinematic() && mdl != nil && mdl.Skinned() && mdl.Skeleton() != nil {
			s.createBoneParticleUpdateGroup(anim, bodyIndex, mdl, uint32(obj.AnimatorInstanceID()))
		}

		// Bodies with the mesh-collider opt-in register an exact BVH triangle
		// collider from the object's model instead of voxelized particles.
		type meshColliderProvider interface{ MeshCollider() bool }
		if mc, ok := obj.RigidBody().(meshColliderProvider); ok && mc.MeshCollider() && mdl != nil {
			modelMatrix := [16]float32{}
			common.BuildModelMatrix(modelMatrix[:], pos[0], pos[1], pos[2], rot[0], rot[1], rot[2], scale[0], scale[1], scale[2])
			colliderID, err := ph.RegisterMeshCollider(mdl, modelMatrix)
			if err != nil {
				panic(fmt.Sprintf("scene: failed to register mesh collider for model %q: %v", mdl.Name(), err))
			}
			if mdl.Skinned() && mdl.Skeleton() != nil {
				s.createMeshColliderUpdateGroup(anim, colliderID, mdl, uint32(obj.AnimatorInstanceID()))
			}
			if fl := s.fluidHandler; fl != nil {
				if rb.Static() {
					if err := fl.AddStaticCollider(mdl, modelMatrix); err != nil {
						panic(fmt.Sprintf("scene: failed to register static fluid collider for model %q: %v", mdl.Name(), err))
					}
				} else {
					localMatrix := [16]float32{}
					common.BuildModelMatrix(localMatrix[:], 0, 0, 0, 0, 0, 0, scale[0], scale[1], scale[2])
					if err := fl.AddDynamicBody(mdl, localMatrix, bodyIndex); err != nil {
						panic(fmt.Sprintf("scene: failed to register dynamic fluid body for model %q: %v", mdl.Name(), err))
					}
				}
			}
		}
	}

	s.drawCacheDirty = true
	return obj.ID()
}

func (s *scene) RemoveGameObject(id uint64) {
	s.mu.Lock()

	obj := s.objectByIDLocked(id)
	if obj == nil {
		s.mu.Unlock()
		return
	}

	if _, exists := s.registry[id]; exists {
		delete(s.registry, id)
	} else {
		delete(s.ephemeralRegistry, id)
	}

	// Remove attached light from scene tracking lists
	if l := obj.Light(); l != nil {
		s.lightHandler.RemoveLight(l)
		sh := s.lightHandler.ShadowHandler()
		sh.OnLightRemoved(l)
		for i, o := range s.lightObjects {
			if o == obj {
				s.lightObjects = append(s.lightObjects[:i], s.lightObjects[i+1:]...)
				break
			}
		}
	}

	// Swap-remove the instance data from the animator and patch the physics
	// sync_map so the sync shader writes each body's transform to the correct
	// Animator instance slot after the swap.
	anim := obj.Animator()
	if anim != nil {
		removedIdx := obj.AnimatorInstanceID()
		if removedIdx >= 0 {
			swappedFrom, swapped := anim.RemoveInstance(uint32(removedIdx))

			// Remove the deleted object's entry from the reverse-index.
			if lut := s.instanceLookup[anim]; lut != nil {
				delete(lut, uint32(removedIdx))
			}

			if swapped {
				// The instance at swappedFrom was moved into removedIdx.
				// Use the reverse-index for O(1) lookup instead of scanning
				// the entire registry.
				if lut := s.instanceLookup[anim]; lut != nil {
					if swappedObjID, ok := lut[swappedFrom]; ok {
						if o := s.objectByIDLocked(swappedObjID); o != nil {
							o.SetAnimatorInstanceID(removedIdx)
							s.patchSyncMapEntry(anim, o.ID(), uint32(removedIdx))
						}
						// Update the reverse-index: swappedFrom is gone, now lives at removedIdx.
						delete(lut, swappedFrom)
						lut[uint32(removedIdx)] = swappedObjID
					}
				}
			}
			obj.SetAnimatorInstanceID(-1)
		}
	}

	pruneEmptyAnimator := anim != nil && anim.InstanceCount() == 0

	// Sentinel the removed body's sync_map entry and deactivate its GPU slot.
	ph := s.Delegate.PhysicsHandler()
	if ph != nil {
		s.patchSyncMapEntry(anim, obj.ID(), 0xFFFFFFFF)
		ph.RemoveBody(obj.ID())
	}

	s.drawCacheDirty = true
	s.mu.Unlock()

	// Prune empty animator from pool after releasing the scene lock so lifecycle
	// hooks can safely acquire s.mu during Removed cleanup.
	if pruneEmptyAnimator {
		switch anim.Lifecycle().State() {
		case lifecycle.LifecycleStateRunning:
			_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateDraining)
		case lifecycle.LifecycleStatePaused:
			_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateStopped)
		case lifecycle.LifecycleStateDraining:
			_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateStopped)
		}

		if anim.Lifecycle().State() == lifecycle.LifecycleStateDraining {
			_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateStopped)
		}
		if anim.Lifecycle().State() == lifecycle.LifecycleStateStopped {
			_ = anim.Lifecycle().SetState(lifecycle.LifecycleStateRemoved)
		}
	}
}

// UpdateMaterial uploads a material's current scalar surface properties to its
// GPUMaterialParams uniform buffer. The material must have been initialized on
// this scene first (via AddGameObject or initMaterialGPU) so it exposes a params
// target. Scalar uniform updates do not change providers or pipelines, so the
// draw cache is left untouched.
//
// Parameters:
//   - mat: the material whose scalar surface properties to upload
//
// Returns:
//   - error: an error if the material is nil, the scene has no renderer, or the
//     material does not expose an initialized params target
func (s *scene) UpdateMaterial(mat material.Material) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if mat == nil {
		return fmt.Errorf("scene: cannot update a nil material")
	}
	if s.r == nil {
		return fmt.Errorf("scene: cannot update material without a renderer")
	}

	writes := mat.ParamsWrites()
	if len(writes) == 0 {
		return fmt.Errorf("scene: material params target is not initialized")
	}

	s.r.WriteBuffers(writes)
	return nil
}

// UpdateMaterialTextures re-uploads the material's diffuse, normal, and
// metallic-roughness texture bindings (or their fallback textures when a
// texture is nil), rebuilds the affected material bind groups in place, and
// uploads the material's scalar params including UseMRTexture. The material
// must have been initialized on this scene. Texture replacement is intended to
// be called at a frame boundary, not from inside a JS callback.
//
// Parameters:
//   - mat: the material whose textures to replace
//
// Returns:
//   - error: an error if the material is nil, the scene has no renderer, or the
//     material is not initialized on this scene
func (s *scene) UpdateMaterialTextures(mat material.Material) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if mat == nil {
		return fmt.Errorf("scene: cannot update textures on a nil material")
	}
	if s.r == nil {
		return fmt.Errorf("scene: cannot update material textures without a renderer")
	}

	s.r.WaitIdle()

	return s.refreshMaterialTextures(mat)
}

func (s *scene) SyncFrameSlot(slot int) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	// Phase 4: switch post-processing handler texture slots.
	if s.lightHandler != nil {
		if gbh := s.gBufferHandler; gbh != nil {
			gbh.SetSlot(slot)
		}
		if ssao := s.ssaoHandler; ssao != nil {
			ssao.SetSlot(slot)
		}
		if cs := s.lightHandler.ContactShadowHandler(); cs != nil {
			cs.SetSlot(slot)
			if bgp := cs.Bgp("contact_shadow_compute"); bgp != nil {
				bgp.SetSlot(slot)
			}
		}
		if ch := s.compositionHandler; ch != nil {
			ch.SetSlot(slot)
			if lumBGP := ch.Bgp("luminance_compute"); lumBGP != nil {
				lumBGP.SetSlot(slot)
			}
		}
		if ssr := s.ssrHandler; ssr != nil {
			ssr.SetSlot(slot)
		}
		if taaH := s.taaHandler; taaH != nil {
			taaH.SetSlot(slot)
		}

		// Phase 3: switch confirmed dual-slot BGPs on the lighting handler.
		if bgp := s.lightHandler.Bgp("lights"); bgp != nil {
			bgp.SetSlot(slot)
		}
		if bgp := s.lightHandler.Bgp("light_cull"); bgp != nil {
			bgp.SetSlot(slot)
		}
		if bgp := s.lightHandler.Bgp("tile_lit"); bgp != nil {
			bgp.SetSlot(slot)
		}

		// Phase 3: switch confirmed dual-slot shadow handler BGPs.
		if sh := s.lightHandler.ShadowHandler(); sh != nil {
			if bgp := sh.Bgp("csm_shadow_lit"); bgp != nil {
				bgp.SetSlot(slot)
			}
			for i := 0; i < sh.CascadeCount(); i++ {
				if bgp := sh.Bgp(fmt.Sprintf("csm_data_%d", i)); bgp != nil {
					bgp.SetSlot(slot)
				}
			}
			for i := 0; i < sh.LightShadowAtlasSlots(); i++ {
				if bgp := sh.Bgp(fmt.Sprintf("spot_shadow_%d", i)); bgp != nil {
					bgp.SetSlot(slot)
				}
			}
		}
	}

	// Phase 3: switch camera BGP.
	if s.cam != nil {
		if bgp := s.cam.BindGroupProvider(); bgp != nil {
			bgp.SetSlot(slot)
		}
	}

	// Phase 3: switch animator BGPs.
	for _, animGroup := range s.animatorPool {
		for _, a := range animGroup {
			if compute := a.ComputeBindGroupProvider(); compute != nil {
				compute.SetSlot(slot)
			}
			if output := a.OutputBindGroupProvider(); output != nil {
				output.SetSlot(slot)
			}
			if hiZ := a.HiZBindGroupProvider(); hiZ != nil {
				hiZ.SetSlot(slot)
			}
			if shadowAnim := s.shadowAnimationProviders[a]; shadowAnim != nil {
				shadowAnim.SetSlot(slot)
			}
		}
	}

	for _, bgp := range s.physicsSyncGroup {
		if bgp != nil {
			bgp.SetSlot(slot)
		}
	}

	for _, group := range s.meshColliderUpdateGroups {
		if group == nil {
			continue
		}
		if group.skinBGP != nil {
			group.skinBGP.SetSlot(slot)
		}
		if group.refitBGP != nil {
			group.refitBGP.SetSlot(slot)
		}
	}

	for _, group := range s.boneParticleUpdateGroups {
		if group == nil || group.bgp == nil {
			continue
		}
		group.bgp.SetSlot(slot)
	}
}

func (s *scene) PrepareCompute(deltaTime float32) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	// Update camera matrices and write VP matrix to GPU once per frame
	var gpuPlanes [6]animator.GPUFrustumPlane
	hasFrustum := false
	s.cam.Update()
	vpMat := s.cam.ViewProjectionMatrix()

	// Gather Hi-Z data for animator occlusion culling.
	hiZMipCount := 0
	projX := float32(0)
	if s.lightHandler != nil {
		if ssrHandler := s.ssrHandler; ssrHandler != nil {
			hiZMipCount = ssrHandler.HiZMipCount()
		}
	}
	projMat := s.cam.ProjectionMatrix()
	projX = projMat[0]
	if camBGP := s.cam.BindGroupProvider(); camBGP != nil {
		camUniform := camera.GPUCameraUniform{
			ViewProj: vpMat,
			View:     s.cam.ViewMatrix(),
		}
		if ctrl := s.cam.Controller(); ctrl != nil {
			camUniform.CameraPosition[0], camUniform.CameraPosition[1], camUniform.CameraPosition[2] = ctrl.Position()
		}
		s.r.WriteBuffers([]bind_group_provider.BufferWrite{
			{
				Provider: camBGP,
				Binding:  0,
				Offset:   0,
				Data:     camUniform.Marshal(),
			},
		})
	}

	// Extract frustum planes from the VP matrix for GPU-side culling
	frustum := common.ExtractFrustumFromMatrix(vpMat[:])
	for i := range 6 {
		gpuPlanes[i] = animator.GPUFrustumPlane{
			Normal:   frustum.Planes[i].Normal,
			Distance: frustum.Planes[i].Distance,
		}
	}
	hasFrustum = !s.cullingDisabled

	// Sync attached lights: copy each game object's world position to its light.
	for _, obj := range s.lightObjects {
		if l := obj.Light(); l != nil && obj.Enabled() {
			x, y, z := obj.Position()
			l.SetPosition(x, y, z)
		}
	}

	// Process all animator groups in three phases:
	// Pre-pass (serial): rebuild GPU buffers for any groups that grew since last frame.
	// Phase 1 (parallel): fan out CPU-only prep work across goroutines.
	// Phase 2 (serial): coalesce buffer writes and dispatch compute shaders.

	if s.r != nil {
		var pending []animator.Animator
		for _, anim := range s.animatorPool {
			for _, a := range anim {
				state := a.Lifecycle().State()
				if state != lifecycle.LifecycleStateRunning && state != lifecycle.LifecycleStatePaused {
					continue
				}
				if !a.NeedsRebuild() {
					continue
				}
				pending = append(pending, a)
			}
		}
		if len(pending) > 0 {
			s.r.WaitIdle()
			for _, a := range pending {
				if err := s.rebuildAnimatorGPU(a); err != nil {
					panic(fmt.Sprintf("scene: failed to rebuild animator GPU resources: %v", err))
				}
				a.ClearNeedsRebuild()
			}
			s.drawCacheDirty = true
		}
	}

	// Phase 1: parallel CPU prep — submit each animator's prep work to the
	// compute pool. Workers are reused across frames (no goroutine spawn overhead).
	// A WaitGroup provides per-frame barrier sync since pool.Wait() blocks until
	// workers idle-exit which is unsuitable for frame-rate workloads.
	var wg sync.WaitGroup
	var lodMu sync.Mutex
	var camPosX, camPosY, camPosZ float32
	if s.lodEnabled {
		if ctrl := s.cam.Controller(); ctrl != nil {
			camPosX, camPosY, camPosZ = ctrl.Position()
		}
	}
	taskID := 0
	for _, anim := range s.animatorPool {
		for _, a := range anim {
			state := a.Lifecycle().State()
			if state != lifecycle.LifecycleStateRunning && state != lifecycle.LifecycleStatePaused {
				continue
			}
			if a.InstanceCount() == 0 {
				continue
			}
			animDeltaTime := deltaTime
			if state == lifecycle.LifecycleStatePaused {
				animDeltaTime = 0
			}

			mdl := a.Model()
			if mdl == nil {
				continue
			}
			pipeKey := mdl.ComputePipelineKey()
			if pipeKey == "" {
				continue
			}
			pipe := s.r.Pipeline(pipeKey)
			if pipe == nil {
				continue
			}
			shdr := pipe.Shader(shader.ShaderTypeCompute)
			if shdr == nil {
				continue
			}

			wg.Add(1)
			aCap := a // capture for closure
			deltaTimeCap := animDeltaTime
			id := taskID
			taskID++
			s.computePool.SubmitTask(worker.Task{
				ID: id,
				Do: func() (any, error) {
					defer wg.Done()

					uniformBinding, instanceBinding, boneBinding, modelBinding := 0, 0, 0, 0
					for _, decl := range shdr.Declarations() {
						if decl.Type != shader.AnnotationTypeBindingGroup || decl.Binding == nil {
							continue
						}
						typeArg := string(decl.Args[2])
						if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
							typeArg = strings.TrimSuffix(stripped, ">")
						}
						switch shader.AnnotationArg(typeArg) {
						case shader.AnnotationArgGlobalData, shader.AnnotationArgAnimationGlobals:
							uniformBinding = *decl.Binding
						case shader.AnnotationArgAnimationData, shader.AnnotationArgSkeletalAnimationData:
							instanceBinding = *decl.Binding
						case shader.AnnotationArgBoneInfo:
							boneBinding = *decl.Binding
						case shader.AnnotationArgModelData:
							modelBinding = *decl.Binding
						}
					}

					// Feed frustum planes to the animator for GPU-side culling.
					// This must happen before PrepareFrame so the uniform data includes the planes.
					if hasFrustum {
						aCap.SetFrustumPlanes(gpuPlanes)
					}

					aCap.SetScreenSize(s.screenWidth, s.screenHeight)
					aCap.SetProjectionX(projX)
					aCap.SetHiZMipCount(hiZMipCount)
					aCap.SetViewProj(vpMat)

					aCap.PrepareFrame(deltaTimeCap, uniformBinding)
					aCap.Flush(instanceBinding, boneBinding, modelBinding)

					if s.lodEnabled {
						lodLevel := 0
						if mdl.LODCount() > 1 && aCap.InstanceCount() > 0 {
							minDist := float32(math.MaxFloat32)
							for i := uint32(0); i < aCap.InstanceCount(); i++ {
								pos, _ := aCap.InstanceTransform(i)
								dx := pos[0] - camPosX
								dy := pos[1] - camPosY
								dz := pos[2] - camPosZ
								dist := float32(math.Sqrt(float64(dx*dx + dy*dy + dz*dz)))
								if dist < minDist {
									minDist = dist
								}
							}
							if minDist >= s.lod2Distance {
								lodLevel = 2
							} else if minDist >= s.lod1Distance {
								lodLevel = 1
							}
							maxLevel := mdl.LODCount() - 1
							if lodLevel > maxLevel {
								lodLevel = maxLevel
							}
						}
						lodMu.Lock()
						s.lodLevelCache[aCap] = lodLevel
						lodMu.Unlock()
					}
					return nil, nil
				},
			})
		}
	}
	wg.Wait()

	// Phase 2: coalesced GPU submission — collect all buffer writes from all animators into a single
	// slice, then submit once to the renderer. This reduces mutex acquisitions from N to 1 for writes.
	// For each animator with culling enabled, reset the indirect args buffer to zero instance count
	// before collecting its writes, so the compute shader can atomically count visible instances.
	allWrites := s.writePool[:0]
	for _, anim := range s.animatorPool {
		for _, a := range anim {
			state := a.Lifecycle().State()
			if state != lifecycle.LifecycleStateRunning && state != lifecycle.LifecycleStatePaused {
				continue
			}
			if a.InstanceCount() == 0 {
				continue
			}
			if a.CullingEnabled() {
				if m := a.Model(); m != nil {
					lodLevel := s.animLODLevel(a)
					if mp := m.LODMeshProvider(lodLevel); mp != nil {
						a.ResetIndirectArgs(uint32(mp.IndexCount()), s.animIndirectBinding[a])
					}
				}
			}

			allWrites = append(allWrites, a.StagedWriteData()...)
		}
	}
	s.writePool = allWrites

	if len(allWrites) > 0 {
		s.r.WriteBuffers(allWrites)
	}

	// dispatchAnimatorsByBackend dispatches the compute shader for every animator
	// matching the given predicate. It is factored out so the skeletal pass can run
	// before physics (populating scratch_matrices) while the simple pass runs after
	// physics (consuming the physics→animator sync writes).
	dispatchAnimators := func(predicate func(animator.Animator) bool) {
		var animDispatches []renderer.ComputeDispatch
		for _, anim := range s.animatorPool {
			for _, a := range anim {
				state := a.Lifecycle().State()
				if state != lifecycle.LifecycleStateRunning && state != lifecycle.LifecycleStatePaused {
					continue
				}
				if a.InstanceCount() == 0 {
					continue
				}
				if !predicate(a) {
					continue
				}
				mdl := a.Model()
				if mdl == nil {
					continue
				}
				key := mdl.ComputePipelineKey()
				if key == "" {
					continue
				}
				pipe := s.r.Pipeline(key)
				if pipe == nil {
					continue
				}
				shdr := pipe.Shader(shader.ShaderTypeCompute)
				if shdr == nil {
					continue
				}
				// Dispatch the correct number of workgroups to cover all instances.
				// shdr.WorkgroupSize() returns the per-workgroup thread count (e.g. 256),
				// NOT the number of groups. We need ceil(instanceCount / workgroupSize).
				wgSize := shdr.WorkgroupSize()
				xSize := wgSize[0]
				if xSize == 0 {
					xSize = 1
				}
				instCount := a.InstanceCount()
				groups := (instCount + xSize - 1) / xSize
				animDispatches = append(animDispatches, renderer.ComputeDispatch{
					PipelineKey: key,
					Providers: []renderer.ComputeGroupProvider{
						{Group: 0, Provider: a.ComputeBindGroupProvider()},
						{Group: 1, Provider: a.HiZBindGroupProvider()},
					},
					WorkGroupCount: [3]uint32{groups, 1, 1},
				})
			}
		}
		if len(animDispatches) > 0 {
			s.r.DispatchComputeBatch(animDispatches)
		}
	}

	// Skeletal animators run before physics so scratch_matrices holds the current
	// animation pose for the bone update and mesh collider passes below.
	dispatchAnimators(func(a animator.Animator) bool {
		return a.BackendType() == animator.BackendTypeSkeletal
	})

	// Dispatch bone particle update for kinematic bodies before physics.
	// The skeletal animator has populated scratch_matrices with the current bone
	// world matrices; this shader transforms each kinematic particle through its
	// bone matrix so this frame's physics collision pipeline sees the animated pose.
	if ph := s.physicsHandler; ph != nil && len(s.boneParticleUpdateGroups) > 0 {
		boneUpdateKey := ph.PipelineKey("bone_update")
		boneUpdatePipe := s.r.Pipeline(boneUpdateKey)
		if boneUpdatePipe != nil {
			boneUpdateShader := boneUpdatePipe.Shader(shader.ShaderTypeCompute)
			if boneUpdateShader != nil {
				wgSize := boneUpdateShader.WorkgroupSize()
				xSize := wgSize[0]
				if xSize == 0 {
					xSize = 1
				}
				boneParamWrites := make([]bind_group_provider.BufferWrite, 0, len(s.boneParticleUpdateGroups))
				for _, bg := range s.boneParticleUpdateGroups {
					paramsData := make([]byte, 32)
					binary.LittleEndian.PutUint32(paramsData[0:4], bg.particleStart)
					binary.LittleEndian.PutUint32(paramsData[4:8], bg.particleCount)
					binary.LittleEndian.PutUint32(paramsData[8:12], bg.boneCount)
					binary.LittleEndian.PutUint32(paramsData[12:16], bg.instanceIndex)
					binary.LittleEndian.PutUint32(paramsData[16:20], math.Float32bits(deltaTime))
					boneParamWrites = append(boneParamWrites, bind_group_provider.BufferWrite{
						Provider: bg.bgp,
						Binding:  3,
						Offset:   0,
						Data:     paramsData,
					})
				}
				if len(boneParamWrites) > 0 {
					s.r.WriteBuffers(boneParamWrites)
				}
				boneDispatches := make([]renderer.ComputeDispatch, 0, len(s.boneParticleUpdateGroups))
				for _, bg := range s.boneParticleUpdateGroups {
					groups := (bg.particleCount + xSize - 1) / xSize
					if groups == 0 {
						groups = 1
					}
					boneDispatches = append(boneDispatches, renderer.ComputeDispatch{
						PipelineKey:    boneUpdateKey,
						Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: bg.bgp}},
						WorkGroupCount: [3]uint32{groups, 1, 1},
					})
				}
				if len(boneDispatches) > 0 {
					s.r.DispatchComputeBatch(boneDispatches)
				}
			}
		}
	}

	// Dispatch mesh collider skinning and BVH refit before physics so
	// scratch_matrices holds the current bone world matrices. Two separate
	// compute batches provide a GPU barrier between the skin writes and the
	// refit reads. The refit bounds cover the interpolated triangle range so the
	// collision pass sees a conservatively swept AABB for this frame's pose.
	if ph := s.physicsHandler; ph != nil && len(s.meshColliderUpdateGroups) > 0 {
		skinKey := ph.PipelineKey("collider_skin")
		refitKey := ph.PipelineKey("collider_refit")
		skinPipe := s.r.Pipeline(skinKey)
		refitPipe := s.r.Pipeline(refitKey)
		if skinPipe != nil && refitPipe != nil {
			skinShader := skinPipe.Shader(shader.ShaderTypeCompute)
			refitShader := refitPipe.Shader(shader.ShaderTypeCompute)
			if skinShader != nil && refitShader != nil {
				skinWG := skinShader.WorkgroupSize()
				skinX := skinWG[0]
				if skinX == 0 {
					skinX = 1
				}
				skinDispatches := make([]renderer.ComputeDispatch, 0, len(s.meshColliderUpdateGroups))
				for _, g := range s.meshColliderUpdateGroups {
					if g == nil || g.skinBGP == nil || g.triCount == 0 {
						continue
					}
					groups := (g.triCount + skinX - 1) / skinX
					if groups == 0 {
						groups = 1
					}
					skinDispatches = append(skinDispatches, renderer.ComputeDispatch{
						PipelineKey:    skinKey,
						Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: g.skinBGP}},
						WorkGroupCount: [3]uint32{groups, 1, 1},
					})
				}
				if len(skinDispatches) > 0 {
					s.r.DispatchComputeBatch(skinDispatches)
				}

				refitDispatches := make([]renderer.ComputeDispatch, 0, len(s.meshColliderUpdateGroups))
				for _, g := range s.meshColliderUpdateGroups {
					if g == nil || g.refitBGP == nil || g.nodeCount == 0 {
						continue
					}
					// One workgroup per collider: the refit shader's single
					// invocation walks all nodes in reverse index order.
					refitDispatches = append(refitDispatches, renderer.ComputeDispatch{
						PipelineKey:    refitKey,
						Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: g.refitBGP}},
						WorkGroupCount: [3]uint32{1, 1, 1},
					})
				}
				if len(refitDispatches) > 0 {
					s.r.DispatchComputeBatch(refitDispatches)
				}
			}
		}
	}

	// ── Physics compute dispatch ───────────────────────────────────────
	// Runs BEFORE the simple animator compute dispatch so the sync shader's writes to
	// AnimationData are visible when the simple animator reads it for model-matrix
	// generation and frustum culling. Skeletal animators ran before this block so
	// scratch_matrices holds the current pose for the bone and collider passes. The
	// 8-stage GPU rigid body pipeline uses a
	// fixed-timestep accumulator. PrepareStep returns the number of substeps for
	// this frame and the marshaled globals uniform. Each substep dispatches the full
	// pipeline: particle values → AABB reduce → grid build params → grid clear →
	// grid insert → collision → compute momenta → integrate. Between substeps,
	// only the AABB atomics buffer is reset; body and particle data persist in the
	// storage buffers across stages.
	fl := s.fluidHandler
	if fl != nil && !s.fluidInitialized {
		if s.r != nil {
			s.r.WaitIdle()
		}
		s.initFluid()
	}
	if fl != nil && s.fluidInitialized {
		s.updateFluidRefractionParams(vpMat)
	}

	// The far-field fluid field initializes after the local fluid surface
	// render pipeline exists (it reuses the fluid lit and depth-prepass
	// pipelines), then advances its own shallow-water and mesh-update compute
	// stages each frame independent of the local PBF fluid.
	if s.fluidFieldHandler != nil && !s.fluidFieldInitialized {
		s.initFluidField()
	}
	if s.fluidFieldHandler != nil && s.fluidFieldInitialized {
		s.dispatchFluidField(deltaTime)
	}

	// Resolve the fluid handler once and build the shared fluid dispatch
	// helpers. Both the coupled physics path and the fluid-only path below use
	// these closures so the PBF dispatch sequence is defined in exactly one
	// place.
	var (
		fluidDispatchGroups   func(pipeKey string, itemCount uint32) [3]uint32
		fluidParticleDispatch func(pipeKey, bgpName string, itemCount uint32) renderer.ComputeDispatch
		dispatchFluidSubstep  func()
		dispatchFluidCoupling func(rigidParticleCount uint32)
		dispatchFluidSurface  func()
	)
	if fl != nil {
		// fluidDispatchGroups computes the number of work groups needed to cover
		// itemCount invocations for the shader behind the given pipeline key.
		// The workgroup size is read from the parsed WGSL source, not hardcoded.
		fluidDispatchGroups = func(pipeKey string, itemCount uint32) [3]uint32 {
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

		// fluidParticleDispatch builds a particle-range compute dispatch that
		// reads its workgroup count from the dispatch args buffer. WorkGroupCount
		// is retained as the direct-dispatch count used when no indirect buffer
		// is bound.
		fluidParticleDispatch = func(pipeKey, bgpName string, itemCount uint32) renderer.ComputeDispatch {
			return renderer.ComputeDispatch{
				PipelineKey:    pipeKey,
				Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp(bgpName)}},
				WorkGroupCount: fluidDispatchGroups(pipeKey, itemCount),
				IndirectBuffer: fl.Buffers().Buffer(fluid.BindingDispatchArgs),
			}
		}

		spawnKey := fl.PipelineKey("spawn")
		predictKey := fl.PipelineKey("predict")
		boundaryKey := fl.PipelineKey("boundary")
		gridClearKey := fl.PipelineKey("grid_clear")
		gridCountKey := fl.PipelineKey("grid_count")
		gridScanKey := fl.PipelineKey("grid_scan")
		gridBlockOffsetsKey := fl.PipelineKey("grid_block_offsets")
		gridFinalizeKey := fl.PipelineKey("grid_finalize")
		gridScatterKey := fl.PipelineKey("grid_scatter")
		densityKey := fl.PipelineKey("density")
		correctKey := fl.PipelineKey("correct")
		applyCorrectKey := fl.PipelineKey("apply_correct")
		velocityKey := fl.PipelineKey("velocity")
		despawnKey := fl.PipelineKey("despawn")
		waveInjectKey := fl.PipelineKey("wave_inject")
		couplingKey := fl.PipelineKey("coupling")
		dispatchArgsKey := fl.PipelineKey("dispatch_args")
		neighborBuildKey := fl.PipelineKey("neighbor_build")

		// dispatchFluidSubstep dispatches one full PBF substep: spawn →
		// dispatch_args → predict → boundary → grid build (clear/count/scan/block
		// offsets/finalize/scatter) → neighbor_build → density constraint
		// iterations (density/correct/apply-correct, boundary after the final
		// iteration) → velocity → despawn. Separate compute passes provide
		// automatic GPU barriers between dependent stages.
		dispatchFluidSubstep = func() {
			particleCount := fl.SimulationParticleCount()
			cellCount := fl.GridCellCount()
			if particleCount == 0 || cellCount == 0 {
				return
			}

			iterations := fl.SolverIterations()
			if cur, ok := fl.(interface{ CurrentSolverIterations() int }); ok {
				if n := cur.CurrentSolverIterations(); n > 0 {
					iterations = n
				}
			}
			if iterations < 1 {
				iterations = 1
			}

			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: spawnKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("spawn")}}, WorkGroupCount: fluidDispatchGroups(spawnKey, uint32(fl.MaxSources()))},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: dispatchArgsKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("dispatch_args")}}, WorkGroupCount: [3]uint32{1, 1, 1}},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(predictKey, "predict", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(boundaryKey, "boundary", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridClearKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_clear")}}, WorkGroupCount: fluidDispatchGroups(gridClearKey, cellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(gridCountKey, "grid_count", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridScanKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_scan")}}, WorkGroupCount: fluidDispatchGroups(gridScanKey, cellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridBlockOffsetsKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_block_offsets")}}, WorkGroupCount: fluidDispatchGroups(gridBlockOffsetsKey, 1)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridFinalizeKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_finalize")}}, WorkGroupCount: fluidDispatchGroups(gridFinalizeKey, cellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(gridScatterKey, "grid_scatter", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(neighborBuildKey, "neighbor_build", particleCount),
			})
			for iter := 0; iter < iterations; iter++ {
				s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
					fluidParticleDispatch(densityKey, "density", particleCount),
				})
				s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
					fluidParticleDispatch(correctKey, "correct", particleCount),
				})
				s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
					fluidParticleDispatch(applyCorrectKey, "apply_correct", particleCount),
				})
				if iter == iterations-1 {
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						fluidParticleDispatch(boundaryKey, "boundary", particleCount),
					})
				}
			}
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(velocityKey, "velocity", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(waveInjectKey, "wave_inject", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(despawnKey, "despawn", particleCount),
			})
		}

		// dispatchFluidCoupling dispatches the fluid→rigid coupling stage over
		// the rigid particle slots. Only invoked from the coupled physics path.
		dispatchFluidCoupling = func(rigidParticleCount uint32) {
			if rigidParticleCount == 0 {
				return
			}
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: couplingKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("coupling")}}, WorkGroupCount: fluidDispatchGroups(couplingKey, rigidParticleCount)},
			})
		}

		// dispatchFluidSurface regenerates the extracted fluid surface mesh. The
		// surface_density stage scatters particle density onto the surface grid
		// nodes and surface_mesh marches the field into the surface vertex buffer
		// and indirect draw args. The indirect args are reset to an empty draw
		// first, and a missing pipeline key or empty grid leaves the surface zeroed.
		dispatchFluidSurface = func() {
			if toggle, ok := fl.(interface{ SurfaceExtractionEnabled() bool }); ok && !toggle.SurfaceExtractionEnabled() {
				return
			}
			surfaceDensityKey := fl.PipelineKey("surface_density")
			surfaceSmoothXKey := fl.PipelineKey("surface_smooth_x")
			surfaceSmoothKey := fl.PipelineKey("surface_smooth")
			surfaceGradientKey := fl.PipelineKey("surface_gradient")
			surfaceMeshKey := fl.PipelineKey("surface_mesh")
			surfaceMeshFinalizeKey := fl.PipelineKey("surface_mesh_finalize")
			waveStepKey := fl.PipelineKey("wave_step")
			surfaceBoundsResetKey := fl.PipelineKey("surface_bounds_reset")
			surfaceBoundsReduceKey := fl.PipelineKey("surface_bounds_reduce")

			// Reset the mesh-stage atomic counters. surface_indirect is counter
			// storage during the mesh stage: [0] pool count, [1] air count,
			// [2] total reserved, [3] maxVertices. Zero the air indirect args too
			// so both draws stay empty until the mesh/finalize dispatch fills them.
			surfaceReset := make([]byte, 20)
			binary.LittleEndian.PutUint32(surfaceReset[12:16], uint32(fl.MaxSurfaceVertices()))
			s.r.WriteBuffers([]bind_group_provider.BufferWrite{
				{Provider: fl.Buffers(), Binding: fluid.BindingSurfaceIndirect, Offset: 0, Data: surfaceReset},
				{Provider: fl.Buffers(), Binding: fluid.BindingSurfaceIndirectAir, Offset: 0, Data: make([]byte, 20)},
			})

			if surfaceBoundsResetKey == "" || surfaceBoundsReduceKey == "" || surfaceDensityKey == "" || surfaceSmoothXKey == "" || surfaceSmoothKey == "" || surfaceGradientKey == "" || surfaceMeshKey == "" || surfaceMeshFinalizeKey == "" {
				return
			}

			nodeCount := uint32(fl.SurfaceNodeCount())
			cellCount := uint32(fl.SurfaceCellCount())
			if nodeCount == 0 || cellCount == 0 {
				return
			}

			// Rebuild the spatial grid from final particle positions after PBF
			// corrections so surface_density samples current final positions
			// rather than the pre-solve predicted grid.
			particleCount := fl.SimulationParticleCount()
			gridCellCount := fl.GridCellCount()
			if particleCount == 0 || gridCellCount == 0 {
				return
			}
			// Refresh the indirect dispatch args from the current front before the
			// grid rebuild so surface extraction is correct even on frames that
			// ran no fluid substep.
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: dispatchArgsKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("dispatch_args")}}, WorkGroupCount: [3]uint32{1, 1, 1}},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridClearKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_clear")}}, WorkGroupCount: fluidDispatchGroups(gridClearKey, gridCellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(gridCountKey, "grid_count", particleCount),
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridScanKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_scan")}}, WorkGroupCount: fluidDispatchGroups(gridScanKey, gridCellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridBlockOffsetsKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_block_offsets")}}, WorkGroupCount: fluidDispatchGroups(gridBlockOffsetsKey, 1)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: gridFinalizeKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("grid_finalize")}}, WorkGroupCount: fluidDispatchGroups(gridFinalizeKey, gridCellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(gridScatterKey, "grid_scatter", particleCount),
			})

			// Reduce live particle positions into the active surface AABB so the
			// surface extraction stages can early-out away from the live fluid.
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceBoundsResetKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_bounds_reset")}}, WorkGroupCount: [3]uint32{1, 1, 1}},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				fluidParticleDispatch(surfaceBoundsReduceKey, "surface_bounds_reduce", particleCount),
			})

			// Advance the surface wave heightfield before surface_density so the
			// gradient and mesh stages sample the updated wave slice.
			if waveStepKey != "" {
				s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
					{PipelineKey: waveStepKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("wave_step")}}, WorkGroupCount: fluidDispatchGroups(waveStepKey, uint32(fluid.MaxSurfaceWaveCells))},
				})
			}

			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceDensityKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_density")}}, WorkGroupCount: fluidDispatchGroups(surfaceDensityKey, nodeCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceSmoothXKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_smooth_x")}}, WorkGroupCount: fluidDispatchGroups(surfaceSmoothXKey, nodeCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceSmoothKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_smooth")}}, WorkGroupCount: fluidDispatchGroups(surfaceSmoothKey, nodeCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceGradientKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_gradient")}}, WorkGroupCount: fluidDispatchGroups(surfaceGradientKey, nodeCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceMeshKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_mesh")}}, WorkGroupCount: fluidDispatchGroups(surfaceMeshKey, cellCount)},
			})
			s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
				{PipelineKey: surfaceMeshFinalizeKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: fl.Bgp("surface_mesh_finalize")}}, WorkGroupCount: [3]uint32{1, 1, 1}},
			})
		}
	}

	ph := s.Delegate.PhysicsHandler()
	if ph != nil {
		// physDispatchGroups computes the number of work groups needed to cover
		// itemCount invocations for the shader behind the given pipeline key.
		// The workgroup size is read from the parsed WGSL source, not hardcoded.
		physDispatchGroups := func(pipeKey string, itemCount uint32) [3]uint32 {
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

		// Dispatch the physics→animator sync shader for each registered sync group.
		dispatchPhysicsSync := func(bodyCount uint32) {
			if len(s.physicsSyncGroup) == 0 || bodyCount == 0 {
				return
			}
			syncKey := ph.PipelineKey("sync")
			syncWG := physDispatchGroups(syncKey, bodyCount)
			syncDispatches := make([]renderer.ComputeDispatch, 0, len(s.physicsSyncGroup))
			for i := 0; i < len(s.physicsSyncGroup); i++ {
				if bgp, ok := s.physicsSyncGroup[i]; ok {
					syncDispatches = append(syncDispatches, renderer.ComputeDispatch{
						PipelineKey:    syncKey,
						Providers:      []renderer.ComputeGroupProvider{{Group: 0, Provider: bgp}},
						WorkGroupCount: syncWG,
					})
				}
			}
			if len(syncDispatches) > 0 {
				s.r.DispatchComputeBatch(syncDispatches)
			}
		}

		switch ph.Lifecycle().State() {
		case lifecycle.LifecycleStateRunning:
			// Process any pending GPU→CPU readback from the previous frame's copy command.
			// By this point the compute command buffer containing the CopyBufferToBuffer has
			// been submitted (EndComputeFrame from the prior frame), so the staging buffer is
			// safe to map synchronously. This only runs when game logic called RequestReadback.
			if ph.ReadbackPending() {
				bodySize := uint64((&physics.GPUBody{}).Size())
				readSize := uint64(ph.BodiesCount()) * bodySize
				if readSize > 0 {
					data, err := s.r.ReadMappedBuffer(ph.StagingBuffer(), 0, readSize)
					if err == nil {
						ph.ProcessReadback(data)
					}
				}
				ph.ClearReadbackPending()
			}

			// Opt-in collision-event readback: decode the previous frame's contact
			// readback into CollisionEvents. When enabled, the full contact buffer
			// is copied into staging each frame; only the emitted records are
			// mapped back to avoid a large per-frame allocation.
			if s.collisionEventsEnabled && s.collisionReadbackPending {
				if staging := ph.CollisionStagingBuffer(); staging != nil {
					header, err := s.r.ReadMappedBuffer(staging, 0, 16)
					if err == nil && len(header) >= 4 {
						count := binary.LittleEndian.Uint32(header[0:4])
						if count > uint32(ph.CollisionRecordCapacity()) {
							count = uint32(ph.CollisionRecordCapacity())
						}
						readSize := 16 + uint64(count)*uint64((&physics.GPUContact{}).Size())
						data, err := s.r.ReadMappedBuffer(staging, 0, readSize)
						if err == nil {
							ph.ProcessCollisionReadback(data)
						}
					}
				}
				s.collisionReadbackPending = false
			}

			// Collect staged writes (body registrations, removals, force drains).
			// PrepareStep MUST be called first so that force drains from ApplyForce()
			// are staged into the same write batch as body registrations. Without this,
			// newly spawned bodies spend their first physics frame with zero external
			// force (no gravity), causing them to sit at the spawn point while collision
			// forces from overlapping neighbors fling them apart.
			substeps, globalsData := ph.PrepareStep(deltaTime)
			physWrites := ph.StagedWriteData()

			// Append per-group sync_map writes staged during Add() calls.
			if len(s.physicsSyncWrites) > 0 {
				physWrites = append(physWrites, s.physicsSyncWrites...)
				s.physicsSyncWrites = s.physicsSyncWrites[:0]
			}

			// When a fluid handler is present, drive the fluid solver with the
			// same fixed timestep and substep cadence as rigid bodies. Fluid
			// staged writes are uploaded with the physics write batch so
			// particle/source/SDF/globals data is resident before any dispatch.
			fluidCoupled := fl != nil
			if fluidCoupled {
				flFixedDt := ph.FixedDt()
				if flFixedDt <= 0 {
					flFixedDt = 1.0 / 60.0
				}
				fl.Step(flFixedDt, substeps)
				physWrites = append(physWrites, fl.StagedWriteData()...)
			}

			bodyCount := uint32(ph.BodiesCount())

			if substeps > 0 {
				// Write globals uniform once — it is constant across all substeps
				// since fixedDt does not change within a frame.
				physWrites = append(physWrites, bind_group_provider.BufferWrite{
					Provider: ph.Buffers(),
					Binding:  3,
					Offset:   0,
					Data:     globalsData,
				})

				// Reset the per-frame contact counter before the substeps dispatch
				// so the collision shader starts emitting records at slot 0.
				physWrites = append(physWrites, bind_group_provider.BufferWrite{
					Provider: ph.Buffers(),
					Binding:  9,
					Offset:   0,
					Data:     make([]byte, 4),
				})

				if len(physWrites) > 0 {
					s.r.WriteBuffers(physWrites)
				}

				particleCount := uint32(ph.ParticleCount())

				// Pre-build AABB atomics reset payload (6 × u32):
				//   indices 0–2 (min): 0xFFFFFFFF (largest sortable uint → will be atomicMin'd down)
				//   indices 3–5 (max): 0x00000000 (smallest sortable uint → will be atomicMax'd up)
				aabbReset := make([]byte, 24)
				binary.LittleEndian.PutUint32(aabbReset[0:4], 0xFFFFFFFF)
				binary.LittleEndian.PutUint32(aabbReset[4:8], 0xFFFFFFFF)
				binary.LittleEndian.PutUint32(aabbReset[8:12], 0xFFFFFFFF)
				// indices 3–5 are already zero from make()

				pvKey := ph.PipelineKey("particle_values")
				arKey := ph.PipelineKey("aabb_reduce")
				gbKey := ph.PipelineKey("grid_build_params")
				gcKey := ph.PipelineKey("grid_clear")
				giKey := ph.PipelineKey("grid_insert")
				crKey := ph.PipelineKey("collision")
				cmKey := ph.PipelineKey("momenta")
				iKey := ph.PipelineKey("integrate")

				for sub := 0; sub < substeps; sub++ {
					// WriteBuffers must precede the dispatch batch (Queue.writeBuffer takes effect
					// before the next GPU submit, providing the AABB reset before any dispatch runs).
					// The per-substep mesh-collider pose interpolation globals are written in the
					// same batch so the collision shader blends between the previous and current
					// skinned triangle positions for this substep.
					alpha := float32(sub+1) / float32(substeps)
					alphaData := make([]byte, 4)
					binary.LittleEndian.PutUint32(alphaData, math.Float32bits(alpha))
					frameDtData := make([]byte, 4)
					binary.LittleEndian.PutUint32(frameDtData, math.Float32bits(deltaTime))
					s.r.WriteBuffers([]bind_group_provider.BufferWrite{
						{Provider: ph.Buffers(), Binding: 5, Offset: 0, Data: aabbReset},
						{Provider: ph.Buffers(), Binding: 3, Offset: 244, Data: alphaData},
						{Provider: ph.Buffers(), Binding: 3, Offset: 248, Data: frameDtData},
					})
					// Each physics pipeline stage depends on the previous stage's output.
					// Separate compute passes provide automatic GPU barriers (READ-AFTER-WRITE).
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: pvKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("particle_values")}}, WorkGroupCount: physDispatchGroups(pvKey, particleCount)},
					})
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: arKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("aabb_reduce")}}, WorkGroupCount: physDispatchGroups(arKey, particleCount)},
					})
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: gbKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("grid_build_params")}}, WorkGroupCount: physDispatchGroups(gbKey, 1)},
					})
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: gcKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("grid_clear")}}, WorkGroupCount: physDispatchGroups(gcKey, uint32(ph.MaxGridCells()))},
					})
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: giKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("grid_insert")}}, WorkGroupCount: physDispatchGroups(giKey, particleCount)},
					})
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: crKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("collision")}}, WorkGroupCount: physDispatchGroups(crKey, particleCount)},
					})
					// Coupled order: rigid particle-values/aabb/grid/collision →
					// fluid solve → fluid-coupling → rigid compute-momenta → integrate.
					if fluidCoupled {
						dispatchFluidSubstep()
						dispatchFluidCoupling(uint32(ph.ParticleCount()))
					}
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: cmKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("momenta")}}, WorkGroupCount: physDispatchGroups(cmKey, bodyCount)},
					})
					s.r.DispatchComputeBatch([]renderer.ComputeDispatch{
						{PipelineKey: iKey, Providers: []renderer.ComputeGroupProvider{{Group: 0, Provider: ph.Bgp("integrate")}}, WorkGroupCount: physDispatchGroups(iKey, bodyCount)},
					})
				}

				// Regenerate the fluid surface after the coupled substeps complete.
				if fluidCoupled {
					dispatchFluidSurface()
				}

				// If game logic requested a readback, encode a GPU→GPU copy of the bodies
				// buffer into the staging buffer. The next frame will map and process it.
				if ph.ConsumeReadbackRequest() {
					if staging := ph.StagingBuffer(); staging != nil {
						copySize := uint64(bodyCount) * uint64((&physics.GPUBody{}).Size())
						s.r.CopyBufferToBuffer(ph.Buffers().Buffer(0), staging, 0, 0, copySize)
					}
				}

				// Opt-in collision-event readback: when enabled, copy the contact
				// counter (16-byte header) and the full record buffer into the
				// collision staging buffer. The next frame maps the header first
				// and then only the emitted records.
				if s.collisionEventsEnabled {
					if staging := ph.CollisionStagingBuffer(); staging != nil {
						recordBytes := uint64(ph.CollisionRecordCapacity()) * uint64((&physics.GPUContact{}).Size())
						s.r.CopyBufferToBuffer(ph.Buffers().Buffer(9), staging, 0, 0, 16)
						s.r.CopyBufferToBuffer(ph.Buffers().Buffer(10), staging, 0, 16, recordBytes)
						s.collisionReadbackPending = true
					}
				}
			} else if len(physWrites) > 0 {
				// No substeps this frame (accumulator hasn't reached fixedDt yet),
				// but we still need to flush registration/removal writes.
				s.r.WriteBuffers(physWrites)
			}

			// Keep physics-controlled AnimationData coherent each running frame,
			// including accumulator-only frames with substeps == 0.
			dispatchPhysicsSync(bodyCount)

		case lifecycle.LifecycleStatePaused:
			physWrites := ph.StagedWriteData()

			// Append per-group sync_map writes staged during Add() calls.
			if len(s.physicsSyncWrites) > 0 {
				physWrites = append(physWrites, s.physicsSyncWrites...)
				s.physicsSyncWrites = s.physicsSyncWrites[:0]
			}

			bodyCount := uint32(ph.BodiesCount())
			bodyCountData := make([]byte, 4)
			binary.LittleEndian.PutUint32(bodyCountData, bodyCount)
			physWrites = append(physWrites, bind_group_provider.BufferWrite{
				Provider: ph.Buffers(),
				Binding:  3,
				Offset:   20,
				Data:     bodyCountData,
			})

			// While paused, stage fluid globals/grid params so the bind group
			// stays coherent, but do not step or dispatch the fluid solver.
			if fl != nil {
				flFixedDt := ph.FixedDt()
				if flFixedDt <= 0 {
					flFixedDt = 1.0 / 60.0
				}
				fl.Step(flFixedDt, 0)
				physWrites = append(physWrites, fl.StagedWriteData()...)
			}

			if len(physWrites) > 0 {
				s.r.WriteBuffers(physWrites)
			}

			// While paused, skip integration but keep both frame-slot animator
			// buffers synchronized from current physics body transforms.
			dispatchPhysicsSync(bodyCount)
		}
	}

	// Resolve bounding shapes and compute this frame's overlap pairs. This
	// runs every frame regardless of physics state, and uses the lock-free
	// accessor because PrepareCompute already holds s.mu.RLock().
	if s.collisionHandler != nil {
		s.collisionHandler.Prepare(func(id uint64) (collision.Transform, bool) {
			obj := s.objectByIDLocked(id)
			if obj == nil {
				return collision.Transform{}, false
			}
			pos, scale, rot, _ := obj.TransformData()
			return collision.Transform{Position: pos, Rotation: rot, Scale: scale}, true
		})
	}

	// Fluid PBF dispatch runs after the rigid-body physics block and before the
	// simple animator compute dispatch. When physics is running or paused the
	// fluid solver is stepped and dispatched by the coupled physics path above;
	// this block only drives fluid in fluid-only mode (no physics handler, or
	// physics in an idle/stopped state). The scene owns substep cadence via a
	// fixed-timestep accumulator (defaulting to 1/60, or the physics handler's
	// FixedDt when set). Coupling is never dispatched in fluid-only mode.
	if fl != nil {
		fluidOnly := true
		if ph != nil {
			switch ph.Lifecycle().State() {
			case lifecycle.LifecycleStateRunning, lifecycle.LifecycleStatePaused:
				fluidOnly = false
			}
		}

		if fluidOnly {
			fixedDt := float32(1.0 / 60.0)
			if ph != nil {
				if dt := ph.FixedDt(); dt > 0 {
					fixedDt = dt
				}
			}

			s.fluidAccumulator += deltaTime
			const maxSubsteps = 4
			substeps := 0
			for s.fluidAccumulator >= fixedDt && substeps < maxSubsteps {
				s.fluidAccumulator -= fixedDt
				substeps++
			}
			if s.fluidAccumulator > fixedDt {
				s.fluidAccumulator = fixedDt
			}

			fl.Step(fixedDt, substeps)
			if writes := fl.StagedWriteData(); len(writes) > 0 {
				s.r.WriteBuffers(writes)
			}

			if substeps > 0 && fl.SimulationParticleCount() > 0 && fl.GridCellCount() > 0 {
				for sub := 0; sub < substeps; sub++ {
					dispatchFluidSubstep()
				}
			}

			if substeps > 0 {
				dispatchFluidSurface()
			}
		}
	}

	// Simple animators run after physics so the physics→animator sync shader's
	// AnimationData writes (positions/rotations of physics-controlled bodies) are
	// visible when their compute shader builds model matrices and performs
	// frustum culling.
	dispatchAnimators(func(a animator.Animator) bool {
		return a.BackendType() == animator.BackendTypeSimple
	})
}

func (s *scene) DrawCalls() error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	// Parallel pre-pass: rebuild the bind group cache when the animator pool has changed.
	// Each (animator, material pipeline) pair is processed concurrently via the compute pool;
	// cache writes are serialized by cacheMu. On steady-state frames the cache is read directly
	// by the serial draw loop below with no declaration-scanning overhead.
	if s.drawCacheDirty {
		var prewg sync.WaitGroup
		var cacheMu sync.Mutex
		newCache := make(map[drawCacheKey][]bind_group_provider.BindGroupProvider)
		taskID := 0
		for _, anim := range s.animatorPool {
			for _, a := range anim {
				state := a.Lifecycle().State()
				if state != lifecycle.LifecycleStateRunning && state != lifecycle.LifecycleStatePaused {
					continue
				}
				if a.InstanceCount() == 0 {
					continue
				}
				mdl := a.Model()
				if mdl == nil {
					continue
				}
				mats := mdl.RenderMaterials()
				if len(mats) == 0 {
					continue
				}
				for _, mat := range mats {
					pipelineKey := mat.PipelineKey()
					if pipelineKey == "" {
						continue
					}
					rp := s.r.Pipeline(pipelineKey)
					if rp == nil {
						continue
					}
					renderShader := rp.Shader(shader.ShaderTypeVertex)
					if renderShader == nil {
						continue
					}
					if s.computePool == nil {
						continue
					}
					prewg.Add(1)
					aCap := a
					mCap := mat
					mdlCap := mdl
					pkeyCap := pipelineKey
					rpCap := rp
					rsCap := renderShader
					id := taskID
					taskID++
					s.computePool.SubmitTask(worker.Task{
						ID: id,
						Do: func() (any, error) {
							defer prewg.Done()

							allDecls := make([]shader.Annotation, 0, 32)
							allDecls = append(allDecls, rsCap.Declarations()...)
							if fragShader := rpCap.Shader(shader.ShaderTypeFragment); fragShader != nil {
								allDecls = append(allDecls, fragShader.Declarations()...)
							}

							maxGroup := -1
							groupProviders := make(map[int]bind_group_provider.BindGroupProvider, 8)
							for _, decl := range allDecls {
								if decl.Group == nil {
									continue
								}
								g := *decl.Group
								if g > maxGroup {
									maxGroup = g
								}
								if _, exists := groupProviders[g]; exists {
									continue
								}

								var provider bind_group_provider.BindGroupProvider
								switch decl.Type {
								case shader.AnnotationTypeProvider:
									switch decl.Args[0] {
									case shader.AnnotationArgCamera:
										provider = s.cam.BindGroupProvider()
									case shader.AnnotationArgMaterial:
										if mp := mCap.Provider(g); mp != nil {
											provider = mp
										} else {
											provider = mCap.BindGroupProvider()
										}
									case shader.AnnotationArgLights:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.Bgp("lights")
										}
									case shader.AnnotationArgShadow:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.ShadowHandler().Bgp("csm_shadow_lit")
										}
									case shader.AnnotationArgTiles:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.Bgp("tile_lit")
										}
									case shader.AnnotationArgEffect:
										if ep := mdlCap.EffectProvider(); ep != nil {
											provider = ep
										}
									case shader.AnnotationArgAnimator:
										provider = aCap.OutputBindGroupProvider()
									case shader.AnnotationArgSSAO:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.Bgp("ssao_lit")
										}
									}
								case shader.AnnotationTypeBindingGroup:
									typeArg := string(decl.Args[2])
									if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
										typeArg = strings.TrimSuffix(stripped, ">")
									}
									switch shader.AnnotationArg(typeArg) {
									case shader.AnnotationArgCamera:
										provider = s.cam.BindGroupProvider()
									case shader.AnnotationArgInstanceData:
										provider = aCap.OutputBindGroupProvider()
									case shader.AnnotationArgLight, shader.AnnotationArgLightHeader:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.Bgp("lights")
										}
									case shader.AnnotationArgShadowUniform, shader.AnnotationArgCSMData:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.ShadowHandler().Bgp("csm_shadow_lit")
										}
									case shader.AnnotationArgTileUniforms:
										if s.lightHandler.Enabled() {
											provider = s.lightHandler.Bgp("tile_lit")
										}
									case shader.AnnotationArgOverlayParams:
										if bp := mCap.BindGroupProvider(); bp != nil {
											provider = bp
										} else if ep := mdlCap.EffectProvider(); ep != nil {
											provider = ep
										}
									case shader.AnnotationArgEffectParams:
										if ep := mdlCap.EffectProvider(); ep != nil {
											provider = ep
										} else if mp := mCap.Provider(g); mp != nil {
											provider = mp
										}
									}
								}

								if provider != nil {
									groupProviders[g] = provider
								}
							}

							bindGroups := make([]bind_group_provider.BindGroupProvider, 0, maxGroup+1)
							valid := maxGroup >= 0
							for g := 0; g <= maxGroup; g++ {
								p, ok := groupProviders[g]
								if !ok || p == nil {
									valid = false
									break
								}
								bindGroups = append(bindGroups, p)
							}
							if !valid {
								return nil, nil
							}

							cacheMu.Lock()
							newCache[drawCacheKey{aCap, pkeyCap}] = bindGroups
							cacheMu.Unlock()
							return nil, nil
						},
					})
				}
			}
		}
		prewg.Wait()
		s.drawBindGroupCache = newCache
		s.drawCacheDirty = false
	}

	// Serial draw loop. On cache hits (steady-state frames after a dirty rebuild) the hot
	// path is a map lookup + draw call with no declaration scanning. On cache misses (first
	// frame when drawCacheDirty was false, or when computePool is nil), the fallback runs
	// the original inline provider resolution — identical to the pre-optimization behavior —
	// and caches the result for subsequent frames.
	var builtCache map[drawCacheKey][]bind_group_provider.BindGroupProvider
	for _, anim := range s.animatorPool {
		for _, a := range anim {
			state := a.Lifecycle().State()
			if state != lifecycle.LifecycleStateRunning && state != lifecycle.LifecycleStatePaused {
				continue
			}
			if a.InstanceCount() == 0 {
				continue
			}

			mdl := a.Model()
			if mdl == nil {
				continue
			}
			meshProvider := mdl.LODMeshProvider(s.animLODLevel(a))
			if meshProvider == nil {
				continue
			}

			mats := mdl.RenderMaterials()
			if len(mats) == 0 {
				continue
			}

			for _, mat := range mats {
				pipelineKey := mat.PipelineKey()
				if pipelineKey == "" {
					continue
				}

				bindGroups, ok := s.drawBindGroupCache[drawCacheKey{a, pipelineKey}]
				if !ok {
					// Cache miss: fall back to inline declaration scanning (original behavior).
					// This path runs on the first frame (drawCacheDirty=false, nil cache) and
					// whenever computePool is nil. The result is stored in builtCache so
					// subsequent frames are fast.
					rp := s.r.Pipeline(pipelineKey)
					if rp == nil {
						continue
					}
					renderShader := rp.Shader(shader.ShaderTypeVertex)
					if renderShader == nil {
						continue
					}

					allDecls := s.drawDeclsPool[:0]
					allDecls = append(allDecls, renderShader.Declarations()...)
					if fragShader := rp.Shader(shader.ShaderTypeFragment); fragShader != nil {
						allDecls = append(allDecls, fragShader.Declarations()...)
					}
					s.drawDeclsPool = allDecls

					maxGroup := -1
					clear(s.drawGroupProvidersPool)
					groupProviders := s.drawGroupProvidersPool
					for _, decl := range allDecls {
						if decl.Group == nil {
							continue
						}
						g := *decl.Group
						if g > maxGroup {
							maxGroup = g
						}
						if _, exists := groupProviders[g]; exists {
							continue
						}

						var provider bind_group_provider.BindGroupProvider
						switch decl.Type {
						case shader.AnnotationTypeProvider:
							switch decl.Args[0] {
							case shader.AnnotationArgCamera:
								provider = s.cam.BindGroupProvider()
							case shader.AnnotationArgMaterial:
								if mp := mat.Provider(g); mp != nil {
									provider = mp
								} else {
									provider = mat.BindGroupProvider()
								}
							case shader.AnnotationArgLights:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.Bgp("lights")
								}
							case shader.AnnotationArgShadow:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.ShadowHandler().Bgp("csm_shadow_lit")
								}
							case shader.AnnotationArgTiles:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.Bgp("tile_lit")
								}
							case shader.AnnotationArgEffect:
								if ep := mdl.EffectProvider(); ep != nil {
									provider = ep
								}
							case shader.AnnotationArgAnimator:
								provider = a.OutputBindGroupProvider()
							case shader.AnnotationArgSSAO:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.Bgp("ssao_lit")
								}
							}
						case shader.AnnotationTypeBindingGroup:
							typeArg := string(decl.Args[2])
							if stripped, ok2 := strings.CutPrefix(typeArg, "array<"); ok2 {
								typeArg = strings.TrimSuffix(stripped, ">")
							}
							switch shader.AnnotationArg(typeArg) {
							case shader.AnnotationArgCamera:
								provider = s.cam.BindGroupProvider()
							case shader.AnnotationArgInstanceData:
								provider = a.OutputBindGroupProvider()
							case shader.AnnotationArgLight, shader.AnnotationArgLightHeader:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.Bgp("lights")
								}
							case shader.AnnotationArgShadowUniform, shader.AnnotationArgCSMData:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.ShadowHandler().Bgp("csm_shadow_lit")
								}
							case shader.AnnotationArgTileUniforms:
								if s.lightHandler.Enabled() {
									provider = s.lightHandler.Bgp("tile_lit")
								}
							case shader.AnnotationArgOverlayParams:
								if bp := mat.BindGroupProvider(); bp != nil {
									provider = bp
								} else if ep := mdl.EffectProvider(); ep != nil {
									provider = ep
								}
							case shader.AnnotationArgEffectParams:
								if ep := mdl.EffectProvider(); ep != nil {
									provider = ep
								} else if mp := mat.Provider(g); mp != nil {
									provider = mp
								}
							}
						}

						if provider != nil {
							groupProviders[g] = provider
						}
					}

					builtSlice := s.drawBindGroupsPool[:0]
					skipMaterial := false
					for g := 0; g <= maxGroup; g++ {
						p, ok2 := groupProviders[g]
						if !ok2 || p == nil {
							skipMaterial = true
							break
						}
						builtSlice = append(builtSlice, p)
					}
					s.drawBindGroupsPool = builtSlice
					if skipMaterial {
						continue
					}

					// Cache the built result so future frames hit the fast path.
					cached := make([]bind_group_provider.BindGroupProvider, len(builtSlice))
					copy(cached, builtSlice)
					if builtCache == nil {
						builtCache = make(map[drawCacheKey][]bind_group_provider.BindGroupProvider)
					}
					builtCache[drawCacheKey{a, pipelineKey}] = cached
					bindGroups = builtSlice
				}

				if a.CullingEnabled() {
					if indBuf := a.IndirectBuffer(s.animIndirectBinding[a]); indBuf != nil {
						if err := s.r.DrawCallIndirect(pipelineKey, meshProvider, indBuf, bindGroups); err != nil {
							return fmt.Errorf("indirect draw call failed for animator in scene %q: %w", s.name, err)
						}
						continue
					}
				}

				if err := s.r.DrawCall(pipelineKey, meshProvider, a.InstanceCount(), bindGroups); err != nil {
					return fmt.Errorf("draw call failed for animator in scene %q: %w", s.name, err)
				}
			}
		}
	}

	if err := s.drawFluidForward(); err != nil {
		return err
	}

	// Merge any inline-built entries into the persistent cache so future frames are fast.
	if len(builtCache) > 0 {
		if s.drawBindGroupCache == nil {
			s.drawBindGroupCache = builtCache
		} else {
			for k, v := range builtCache {
				s.drawBindGroupCache[k] = v
			}
		}
	}

	return nil
}

func (s *scene) GameObjects() []game_object.GameObject {
	s.mu.RLock()
	objs := make([]game_object.GameObject, 0, len(s.registry)+len(s.ephemeralRegistry))
	for _, obj := range s.registry {
		if obj == nil {
			continue
		}
		objs = append(objs, obj)
	}
	for _, obj := range s.ephemeralRegistry {
		if obj == nil {
			continue
		}
		objs = append(objs, obj)
	}
	s.mu.RUnlock()

	sort.Slice(objs, func(i, j int) bool {
		return objs[i].ID() < objs[j].ID()
	})
	return objs
}

func (s *scene) Snapshot() map[string]any {
	s.mu.RLock()
	defer s.mu.RUnlock()

	injections := make(map[string]string, len(s.injections))
	for k, v := range s.injections {
		injections[k] = v
	}

	snap := map[string]any{
		"name":              s.name,
		"objects":           []map[string]any{},
		"lights":            []map[string]any{},
		"cullingDisabled":   s.cullingDisabled,
		"lodEnabled":        s.lodEnabled,
		"lod1Distance":      s.lod1Distance,
		"lod2Distance":      s.lod2Distance,
		"lodShadowBias":     s.lodShadowBias,
		"computeWorkers":    s.computeWorkers,
		"maxBonesGPU":       s.maxBonesGPU,
		"screenSize":        [2]int{s.screenWidth, s.screenHeight},
		"initialScreenSize": [2]int{s.initialScreenWidth, s.initialScreenHeight},
		"shaderInjections":  injections,
	}

	ambient := [3]float32{}
	if s.lightHandler != nil {
		ambient = s.lightHandler.AmbientColor()
	}
	snap["ambientColor"] = ambient

	if m := s.snapshotLighting(); m != nil {
		snap["lighting"] = m
	}
	if m := s.snapshotGBuffer(); m != nil {
		snap["gbuffer"] = m
	}
	if m := s.snapshotSSAO(); m != nil {
		snap["ssao"] = m
	}
	if m := s.snapshotSSR(); m != nil {
		snap["ssr"] = m
	}
	if m := s.snapshotTAA(); m != nil {
		snap["taa"] = m
	}
	if m := s.snapshotComposition(); m != nil {
		snap["composition"] = m
	}
	if s.physicsHandler != nil {
		if sn, ok := s.physicsHandler.(interface{ Snapshot() map[string]any }); ok {
			snap["physics"] = sn.Snapshot()
		}
	}
	if s.collisionHandler != nil {
		if sn, ok := s.collisionHandler.(interface{ Snapshot() map[string]any }); ok {
			snap["collision"] = sn.Snapshot()
		}
	}
	if s.fluidHandler != nil {
		if sn, ok := s.fluidHandler.(interface{ Snapshot() map[string]any }); ok {
			snap["fluid"] = sn.Snapshot()
		}
	}
	if s.fluidFieldHandler != nil {
		if sn, ok := s.fluidFieldHandler.(interface{ Snapshot() map[string]any }); ok {
			snap["fluidField"] = sn.Snapshot()
		}
	}

	if s.cam != nil {
		snap["camera"] = s.cam.Snapshot()
	}

	if s.r != nil {
		if sn, ok := s.r.(interface{ Snapshot() map[string]any }); ok {
			snap["renderer"] = sn.Snapshot()
		}
	}

	objs := make([]game_object.GameObject, 0, len(s.registry)+len(s.ephemeralRegistry))
	for _, obj := range s.registry {
		if obj == nil {
			continue
		}
		objs = append(objs, obj)
	}
	for _, obj := range s.ephemeralRegistry {
		if obj == nil {
			continue
		}
		objs = append(objs, obj)
	}
	sort.Slice(objs, func(i, j int) bool {
		return objs[i].ID() < objs[j].ID()
	})

	objects := make([]map[string]any, 0, len(objs))
	for _, obj := range objs {
		objects = append(objects, obj.Snapshot())
	}
	snap["objects"] = objects

	attached := make(map[light.Light]uint64)
	for _, obj := range s.lightObjects {
		if obj == nil {
			continue
		}
		if l := obj.Light(); l != nil {
			attached[l] = obj.ID()
		}
	}

	lights := make([]map[string]any, 0)
	if s.lightHandler != nil {
		for _, l := range s.lightHandler.Lights() {
			if l == nil {
				continue
			}
			ls := l.Snapshot()
			id, hasAttached := attached[l]
			ls["attachedObjectID"] = id
			ls["hasAttachedObject"] = hasAttached
			lights = append(lights, ls)
		}
	}
	snap["lights"] = lights

	return snap
}
