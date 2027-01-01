//go:build ignore

package main

import (
	"fmt"
	"log"
	"math"
	"strings"
	"sync"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine"
	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/debugdraw"
	"github.com/Carmen-Shannon/oxy-go/engine/game_object"
	"github.com/Carmen-Shannon/oxy-go/engine/light"
	"github.com/Carmen-Shannon/oxy-go/engine/loader"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	bgp "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
	"github.com/Carmen-Shannon/oxy-go/engine/window"
)

// Scene design constants. The Fox model is ~100 units tall at scale 1, so the
// scene derives sceneScale from the loaded AABB height to keep this layout
// proportional: every world-space quantity below is expressed for a 4-unit-tall
// reference fox and multiplied by sceneScale.
const (
	foxDesignHeight = 4.0

	// Platform geometry (top surface at y = 0).
	platformHalfXBase = 2.0
	platformHalfYBase = 0.25
	platformHalfZBase = 2.0

	// Platform spacing along the X axis.
	platformXBase = 4.0

	// Spawn height above the platform tops.
	spawnYBase = 10.0

	// Collision particle radius for the physics fox.
	particleRadiusBase = 0.05

	// Physics fox rigid body.
	physicsFoxMass = 1.0
	jumpForceBase  = 580.0

	// Kinematic fox scripted motion.
	kinematicFallSpeedBase = 2.0
	kinematicRiseSpeedBase = 6.0

	// Leg collision box half extents.
	legHalfXBase = 0.15
	legHalfYBase = 0.10
	legHalfZBase = 0.15

	// Simulation and timing.
	fixedDt       = 1.0 / 120.0
	maxSubsteps   = 8
	groundedDelay = 2.0
	riseDuration  = 0.5
	gravityY      = -2.0
)

// foxPhase tracks where a fox is in the fall → grounded → jump/rise cycle.
type foxPhase int

const (
	foxPhaseFalling foxPhase = iota
	foxPhaseGrounded
	foxPhaseJumping
	foxPhaseRising
)

// foxState is the per-fox contact state machine shared between the render
// goroutine (event handlers) and the tick goroutine. All field access is
// guarded by mu.
type foxState struct {
	mu          sync.Mutex
	phase       foxPhase
	groundTimer float32
	riseTimer   float32
	y           float32 // kinematic fox only
}

// enterGrounded puts the fox in the grounded phase and resets its ground timer.
func (s *foxState) enterGrounded() {
	s.mu.Lock()
	s.phase = foxPhaseGrounded
	s.groundTimer = 0
	s.mu.Unlock()
}

// physicsLeftPlatform moves a physics fox back to falling when it leaves its
// platform. A fox that was mid-jump also falls after contact loss.
func (s *foxState) physicsLeftPlatform() {
	s.mu.Lock()
	if s.phase == foxPhaseGrounded || s.phase == foxPhaseJumping {
		s.phase = foxPhaseFalling
	}
	s.mu.Unlock()
}

// kinematicLeftPlatform moves a kinematic fox back to falling when the last leg
// loses contact. A scripted rise is left alone because contact loss at the apex
// of the rise is expected.
func (s *foxState) kinematicLeftPlatform() {
	s.mu.Lock()
	if s.phase == foxPhaseGrounded {
		s.phase = foxPhaseFalling
	}
	s.mu.Unlock()
}

// main sets up the collision demo: a physics fox (rigid body + voxel particles)
// on a static mesh-collider platform, and a kinematic fox (scripted motion) with
// bone-bound box shapes over a box-shape platform, both looping a
// fall/contact/jump cycle with a red contact tint overlay.
func main() {
	// Engine and window.
	eng := engine.NewEngine(
		engine.WithProfiling(true),
		engine.WithTickRate(60),
		engine.WithWindow(window.NewWindow(
			window.WithTitle("Oxy Engine - Collision"),
			window.WithWidth(1920),
			window.WithHeight(1080),
		)),
	)

	// Renderer.
	r := renderer.NewRenderer(
		renderer.BackendTypeWGPU,
		eng.Window(),
		renderer.WithPresentMode(renderer.PresentModeUncapped),
	)

	// Debug drawer: renders the kinematic collision bounding shapes as
	// wireframes when toggled on with the C key.
	dd := debugdraw.NewDebugDraw(r)
	defer dd.Release()

	// Load two independent Fox models so their materials and animators stay
	// independent. loader.Load caches models per loader by path, so each load
	// uses its own loader instance to get a fresh model.
	physicsFoxModel, err := loader.NewLoader(loader.BackendTypeGLTF).Load("examples/assets/models/Fox.glb")
	if err != nil {
		log.Fatalf("Failed to load physics Fox model: %v", err)
	}
	kinematicFoxModel, err := loader.NewLoader(loader.BackendTypeGLTF).Load("examples/assets/models/Fox.glb")
	if err != nil {
		log.Fatalf("Failed to load kinematic Fox model: %v", err)
	}

	// Scene scale: normalize the loaded model to the 4-unit design reference.
	foxHeight := physicsFoxModel.BoundingMax()[1] - physicsFoxModel.BoundingMin()[1]
	if foxHeight <= 0 {
		foxHeight = 100.0 // Fox.glb is ~100 units tall at scale 1
	}
	sceneScale := foxHeight / foxDesignHeight

	platformHalfX := platformHalfXBase * sceneScale
	platformHalfY := platformHalfYBase * sceneScale
	platformHalfZ := platformHalfZBase * sceneScale
	platformCenterY := -platformHalfY
	physicsPlatformX := -platformXBase * sceneScale
	kinematicPlatformX := platformXBase * sceneScale
	spawnY := spawnYBase * sceneScale
	particleRadius := particleRadiusBase * sceneScale
	jumpForce := jumpForceBase * sceneScale
	kinematicFallSpeed := kinematicFallSpeedBase * sceneScale
	kinematicRiseSpeed := kinematicRiseSpeedBase * sceneScale
	legHalfX := legHalfXBase * sceneScale
	legHalfY := legHalfYBase * sceneScale
	legHalfZ := legHalfZBase * sceneScale

	// Camera.
	cam := camera.NewCamera(
		camera.WithFov(float32(45.0*math.Pi/180.0)),
		camera.WithAspect(float32(eng.Window().Width())/float32(eng.Window().Height())),
		camera.WithNear(0.5),
		camera.WithFar(10000),
		camera.WithController(camera.NewCameraController(
			camera.WithRadius(40*sceneScale),
			camera.WithTarget(0, 4*sceneScale, 0),
			camera.WithElevation(0.3),
			camera.WithAzimuth(0.5),
			camera.WithPanSpeed(1.0),
			camera.WithRadiusBounds(1, 20000),
			camera.WithZoomSpeed(16.0),
			camera.WithMouseSensitivity(0.002),
		)),
	)

	// Lighting: directional sun with shadow mapping (no TAA/SSAO).
	lightingHandler := light.NewLightingHandler(
		light.WithShadowHandler(light.NewShadowHandler(
			light.WithShadowNearFar(0.1, 1000),
			light.WithShadowMapResolution(4096),
			light.WithShadowInnerRadius(70),
			light.WithShadowNormalBiasScale(1.0),
		)),
	)

	// Physics: voxelized fox particles + gravity; enough bodies/particles for
	// the dynamic fox and its static platform.
	physicsFoxParticles := physics.VoxelizeMesh(physicsFoxModel, particleRadius, true)
	ph := physics.NewPhysics(
		physics.WithFixedDt(fixedDt),
		physics.WithMaxSubsteps(maxSubsteps),
		physics.WithMaxBodies(64),
		physics.WithMaxParticles(max(len(physicsFoxParticles)+1024, 4096)),
		// Gravity scales with the model scale to preserve the intended
		// fall/jump timing at the design reference size.
		physics.WithGravity([3]float32{0, gravityY * sceneScale, 0}),
	)

	// CPU bounding-shape collision for the kinematic pair.
	col := collision.NewCollision()

	// Scene.
	sc := scene.NewScene("Collision", cam, r,
		scene.WithScreenSize(eng.Window().Width(), eng.Window().Height()),
		scene.WithLighting(lightingHandler),
		scene.WithPhysicsHandler(ph),
		scene.WithCollisionHandler(col),
		scene.WithCollisionEvents(),
		scene.WithDebugDraw(dd),
	)

	// Directional sun.
	sun := light.NewLight(light.LightTypeDirectional,
		light.WithDirection(-0.4, -1.0, -0.3),
		light.WithColor(1.0, 0.95, 0.85),
		light.WithIntensity(1.5),
		light.WithCastsShadows(true),
		light.WithShadowBias(0.001),
		light.WithEnabled(true),
	)
	sc.AddLight(sun)
	sc.SetAmbientColor([3]float32{0.12, 0.12, 0.15})

	// Tint materials and original material snapshots.
	injections := buildDefaultInjectionMap()
	tintMatPhysics := buildTintMaterial(physicsFoxModel.Name()+"_physics_tint", injections)
	tintMatKinematic := buildTintMaterial(kinematicFoxModel.Name()+"_kinematic_tint", injections)

	originalPhysicsMats := make([]material.Material, len(physicsFoxModel.RenderMaterials()))
	copy(originalPhysicsMats, physicsFoxModel.RenderMaterials())
	originalKinematicMats := make([]material.Material, len(kinematicFoxModel.RenderMaterials()))
	copy(originalKinematicMats, kinematicFoxModel.RenderMaterials())

	// Physics platform: static rigid body with an exact mesh collider (the same
	// pairing used for the container in scene_physics.go).
	physicsPlatformModel := buildBoxModel("physics_platform", platformHalfX, platformHalfY, platformHalfZ, [4]float32{0.3, 0.35, 0.4, 1})
	physicsPlatformModel.SetCastsShadows(true)
	physicsPlatformBody := physics.NewRigidBody(
		physics.WithMass(0),
		physics.WithStatic(true),
		physics.WithActive(true),
		physics.WithParticleRadius(particleRadius),
		physics.WithMeshCollider(true),
	)
	physicsPlatform := game_object.NewGameObject(
		game_object.WithModel(physicsPlatformModel),
		game_object.WithPosition(physicsPlatformX, platformCenterY, 0),
		game_object.WithScale(1, 1, 1),
		game_object.WithRigidBody(physicsPlatformBody),
	)
	physicsPlatformID := sc.AddGameObject(physicsPlatform)

	// Physics fox: dynamic rigid body falling onto the platform.
	physicsRigidBody := physics.NewRigidBody(
		physics.WithMass(physicsFoxMass),
		physics.WithActive(true),
		physics.WithBounce(0),
		physics.WithFriction(0.9),
		physics.WithRollingResistance(0.5),
		physics.WithParticles(physicsFoxParticles),
		physics.WithParticleRadius(particleRadius),
		physics.WithVelocity([3]float32{0, 0, 0}),
	)
	physicsFox := game_object.NewGameObject(
		game_object.WithModel(physicsFoxModel),
		game_object.WithPosition(physicsPlatformX, spawnY, 0),
		game_object.WithScale(1, 1, 1),
		game_object.WithRigidBody(physicsRigidBody),
	)
	// Include the tint material during AddGameObject so its pipeline/provider is
	// GPU-initialized, then restore the active material set.
	physicsFoxModel.SetRenderMaterials(append(append([]material.Material{}, originalPhysicsMats...), tintMatPhysics))
	physicsFoxID := sc.AddGameObject(physicsFox)
	physicsFoxModel.SetRenderMaterials(append([]material.Material{}, originalPhysicsMats...))
	if physicsFoxModel.AnimationCount() > 0 {
		physicsFox.Animator().PlayAnimation(uint32(physicsFox.AnimatorInstanceID()), 0, true)
	}

	// Kinematic platform: box shape only, no rigid body.
	kinematicPlatformModel := buildBoxModel("kinematic_platform", platformHalfX, platformHalfY, platformHalfZ, [4]float32{0.4, 0.35, 0.3, 1})
	kinematicPlatformModel.SetCastsShadows(true)
	kinematicPlatform := game_object.NewGameObject(
		game_object.WithModel(kinematicPlatformModel),
		game_object.WithPosition(kinematicPlatformX, platformCenterY, 0),
		game_object.WithScale(1, 1, 1),
	)
	kinPlatformID := sc.AddGameObject(kinematicPlatform)

	// Kinematic fox: no rigid body, moved entirely by the tick script.
	kinematicFox := game_object.NewGameObject(
		game_object.WithModel(kinematicFoxModel),
		game_object.WithPosition(kinematicPlatformX, spawnY, 0),
		game_object.WithScale(1, 1, 1),
	)
	kinematicFoxModel.SetRenderMaterials(append(append([]material.Material{}, originalKinematicMats...), tintMatKinematic))
	kinFoxID := sc.AddGameObject(kinematicFox)
	kinematicFoxModel.SetRenderMaterials(append([]material.Material{}, originalKinematicMats...))
	if kinematicFoxModel.AnimationCount() > 0 {
		kinematicFox.Animator().PlayAnimation(uint32(kinematicFox.AnimatorInstanceID()), 0, true)
	}

	// Kinematic platform bounding shape (zero local offset → top at y = 0).
	kinPlatformShapeID := col.AddBoundingShape(
		collision.WithShapeType(collision.ShapeTypeBox),
		collision.WithHalfExtents(platformHalfX, platformHalfY, platformHalfZ),
		collision.WithGameObject(kinPlatformID),
		collision.WithTag("kin_platform"),
	)

	// Kinematic fox leg bounding shapes, each bound to a leg bone.
	legShapeIDs := make(map[uint64]struct{})
	for _, boneIdx := range legBoneIndices(kinematicFoxModel) {
		shapeID := col.AddBoundingShape(
			collision.WithShapeType(collision.ShapeTypeBox),
			collision.WithHalfExtents(legHalfX, legHalfY, legHalfZ),
			collision.WithGameObject(kinFoxID),
			collision.WithBone(boneIdx),
			collision.WithTag("kin_fox_leg"),
		)
		legShapeIDs[shapeID] = struct{}{}
	}

	eng.AddScene(0, sc)

	// Contact state machines.
	physicsFoxState := &foxState{phase: foxPhaseFalling}
	kinematicFoxState := &foxState{phase: foxPhaseFalling, y: spawnY}

	physicsContacts := make(map[[2]uint64]struct{})
	var physicsContactsMu sync.Mutex

	unsubCollision, err := eng.OnCollisionEvent(0, func(_ scene.Scene, ev collision.CollisionEvent, phase collision.EventPhase) {
		isPair := (ev.ObjectA == physicsFoxID && ev.ObjectB == physicsPlatformID) ||
			(ev.ObjectA == physicsPlatformID && ev.ObjectB == physicsFoxID)
		if !isPair {
			return
		}
		lo, hi := ev.ObjectA, ev.ObjectB
		if lo > hi {
			lo, hi = hi, lo
		}
		key := [2]uint64{lo, hi}

		var enter, exit bool
		physicsContactsMu.Lock()
		switch phase {
		case collision.EventPhaseEnter:
			if _, ok := physicsContacts[key]; !ok {
				physicsContacts[key] = struct{}{}
				enter = true
			}
		case collision.EventPhaseExit:
			if _, ok := physicsContacts[key]; ok {
				delete(physicsContacts, key)
				exit = true
			}
		}
		physicsContactsMu.Unlock()

		switch {
		case enter:
			physicsFoxState.enterGrounded()
			enableTint(r, physicsFoxModel, originalPhysicsMats, tintMatPhysics)
		case exit:
			physicsFoxState.physicsLeftPlatform()
			disableTint(physicsFoxModel, originalPhysicsMats)
		}
	})
	if err != nil {
		log.Fatalf("Failed to register collision event handler: %v", err)
	}
	defer unsubCollision()

	overlapContacts := make(map[[2]uint64]struct{})
	var overlapContactsMu sync.Mutex

	unsubOverlap, err := eng.OnOverlapEvent(0, func(_ scene.Scene, ev collision.OverlapEvent, phase collision.EventPhase) {
		var legID, otherID uint64
		if _, ok := legShapeIDs[ev.BoundingShapeA]; ok {
			legID, otherID = ev.BoundingShapeA, ev.BoundingShapeB
		} else if _, ok := legShapeIDs[ev.BoundingShapeB]; ok {
			legID, otherID = ev.BoundingShapeB, ev.BoundingShapeA
		} else {
			return
		}
		if otherID != kinPlatformShapeID {
			return
		}
		lo, hi := legID, otherID
		if lo > hi {
			lo, hi = hi, lo
		}
		key := [2]uint64{lo, hi}

		var enter, exit bool
		overlapContactsMu.Lock()
		switch phase {
		case collision.EventPhaseEnter:
			if _, ok := overlapContacts[key]; !ok {
				wasEmpty := len(overlapContacts) == 0
				overlapContacts[key] = struct{}{}
				enter = wasEmpty
			}
		case collision.EventPhaseExit:
			if _, ok := overlapContacts[key]; ok {
				delete(overlapContacts, key)
				exit = len(overlapContacts) == 0
			}
		}
		overlapContactsMu.Unlock()

		switch {
		case enter:
			kinematicFoxState.enterGrounded()
			enableTint(r, kinematicFoxModel, originalKinematicMats, tintMatKinematic)
		case exit:
			kinematicFoxState.kinematicLeftPlatform()
			disableTint(kinematicFoxModel, originalKinematicMats)
		}
	})
	if err != nil {
		log.Fatalf("Failed to register overlap event handler: %v", err)
	}
	defer unsubOverlap()

	// Camera input handling. keyState, dragging, lastX, and lastY are shared
	// between the window callback goroutine and the tick goroutine, so all
	// access is guarded by inputMu.
	var inputMu sync.Mutex
	keyState := make(map[uint32]bool)
	var dragging bool
	var lastX, lastY int32

	// debugKeyHeld is only touched from the tick goroutine. Key-down
	// auto-repeat means keyState[keyC] stays true while held, so edge
	// detection on the previous frame's state turns a hold into one toggle.
	var debugKeyHeld bool

	eng.Window().SetMiddleMouseDownCallback(func(x, y int32) {
		inputMu.Lock()
		dragging = true
		lastX, lastY = x, y
		inputMu.Unlock()
	})
	eng.Window().SetMiddleMouseUpCallback(func(_, _ int32) {
		inputMu.Lock()
		dragging = false
		inputMu.Unlock()
	})
	eng.Window().SetMouseMoveCallback(func(x, y int32) {
		inputMu.Lock()
		if !dragging {
			inputMu.Unlock()
			return
		}
		dx := float32(x - lastX)
		dy := float32(y - lastY)
		lastX, lastY = x, y
		inputMu.Unlock()
		cam.Controller().SetAzimuth(cam.Controller().Azimuth() + dx*cam.Controller().MouseSensitivity())
		cam.Controller().SetElevation(cam.Controller().Elevation() - dy*cam.Controller().MouseSensitivity())
	})
	eng.Window().SetScrollCallback(func(delta float32) {
		cam.Controller().Zoom(delta)
	})
	eng.Window().SetKeyDownCallback(func(keyCode uint32) {
		inputMu.Lock()
		keyState[keyCode] = true
		inputMu.Unlock()
	})
	eng.Window().SetKeyUpCallback(func(keyCode uint32) {
		inputMu.Lock()
		keyState[keyCode] = false
		inputMu.Unlock()
	})

	// Tick: camera key polling plus the two fox state machines.
	eng.SetTickCallback(func(dt float32) {
		inputMu.Lock()
		keyW := keyState[common.KeyW]
		keyS := keyState[common.KeyS]
		keyA := keyState[common.KeyA]
		keyD := keyState[common.KeyD]
		keyQ := keyState[common.KeyQ]
		keyE := keyState[common.KeyE]
		keyC := keyState[common.KeyC]
		inputMu.Unlock()

		if keyC && !debugKeyHeld {
			dd.SetEnabled(!dd.Enabled())
		}
		debugKeyHeld = keyC

		if keyW {
			cam.Controller().PanForward(1)
		}
		if keyS {
			cam.Controller().PanForward(-1)
		}
		if keyA {
			cam.Controller().PanRight(-1)
		}
		if keyD {
			cam.Controller().PanRight(1)
		}
		if keyQ {
			cam.Controller().PanUp(1)
		}
		if keyE {
			cam.Controller().PanUp(-1)
		}

		// Physics fox: after groundedDelay, apply a single upward impulse.
		physicsFoxState.mu.Lock()
		if physicsFoxState.phase == foxPhaseGrounded {
			physicsFoxState.groundTimer += dt
			if physicsFoxState.groundTimer >= groundedDelay {
				physicsFoxState.phase = foxPhaseJumping
				physicsFoxState.groundTimer = 0
				physicsRigidBody.ApplyForce([3]float32{0, jumpForce, 0})
			}
		}
		physicsFoxState.mu.Unlock()

		// Kinematic fox: constant-speed fall, hold while grounded, scripted rise.
		kinematicFoxState.mu.Lock()
		switch kinematicFoxState.phase {
		case foxPhaseGrounded:
			kinematicFoxState.groundTimer += dt
			if kinematicFoxState.groundTimer >= groundedDelay {
				kinematicFoxState.phase = foxPhaseRising
				kinematicFoxState.riseTimer = 0
			}
		case foxPhaseRising:
			kinematicFoxState.y += kinematicRiseSpeed * dt
			kinematicFoxState.riseTimer += dt
			if kinematicFoxState.riseTimer >= riseDuration {
				kinematicFoxState.phase = foxPhaseFalling
			}
		case foxPhaseFalling:
			kinematicFoxState.y -= kinematicFallSpeed * dt
		}
		kinY := kinematicFoxState.y
		kinematicFoxState.mu.Unlock()
		kinematicFox.SetPosition(kinematicPlatformX, kinY, 0)
	})

	fmt.Println("╔══════════════════════════════════════════════════════╗")
	fmt.Println("║  Oxy Engine - Collision                             ║")
	fmt.Println("╠══════════════════════════════════════════════════════╣")
	fmt.Println("║  Camera: WASD=Pan  Q/E=Up/Down  Scroll=Zoom        ║")
	fmt.Println("║          Middle-mouse drag=Orbit                    ║")
	fmt.Println("║  Physics fox (left):    rigid body, falls and jumps ║")
	fmt.Println("║  Kinematic fox (right): scripted fall / rise        ║")
	fmt.Println("║  Red tint marks contact while a fox is grounded.    ║")
	fmt.Println("║  C: toggle collision wireframes                     ║")
	fmt.Println("╚══════════════════════════════════════════════════════╝")

	log.Println("Starting Oxy Engine - Collision")
	eng.Run()
}

// buildDefaultInjectionMap returns the WGSL preprocessor injection map shared by
// the procedural materials, mirroring the constants used by the engine's GPU
// shaders.
//
// Returns:
//   - map[string]string: WGSL injection name → value pairs
func buildDefaultInjectionMap() map[string]string {
	return map[string]string{
		"max_bones":              fmt.Sprintf("%du", uint64(64)),
		"empty_sentinel":         fmt.Sprintf("0x%Xu", uint32(0xFFFFFFFF)),
		"max_ssao_samples":       fmt.Sprintf("%du", uint32(32)),
		"pcf_samples":            fmt.Sprintf("%du", uint32(16)),
		"flag_active":            fmt.Sprintf("%du", physics.PhysicsStateActive),
		"flag_static":            fmt.Sprintf("%du", physics.PhysicsStateStatic),
		"flag_kinematic":         fmt.Sprintf("%du", physics.PhysicsStateKinematic),
		"light_type_directional": fmt.Sprintf("%du", light.LightTypeDirectional),
		"light_type_point":       fmt.Sprintf("%du", light.LightTypePoint),
		"light_type_spot":        fmt.Sprintf("%du", light.LightTypeSpot),
	}
}

// buildTintMaterial creates a translucent red-tint overlay material. The tint
// color is written at runtime through the provider at group index 2.
//
// Parameters:
//   - name: the unique material and pipeline key
//   - injections: the WGSL preprocessor injection map
//
// Returns:
//   - material.Material: the configured tint material
func buildTintMaterial(name string, injections map[string]string) material.Material {
	return material.NewMaterial(
		material.WithName(name),
		material.WithGBufferExcluded(true),
		material.WithPipelineKey(name),
		material.WithPipelineOptions(
			pipelineconfig.WithFragmentShader(pipelineconfig.NewShaderConfig(
				name+"_frag", pipelineconfig.ShaderTypeFragment, "examples/assets/shaders/tint-overlay-frag.wgsl", injections,
			)),
			pipelineconfig.WithBlendEnabled(true),
			pipelineconfig.WithBlendState(&wgpu.BlendState{
				Color: wgpu.BlendComponent{
					SrcFactor: wgpu.BlendFactorSrcAlpha,
					DstFactor: wgpu.BlendFactorOneMinusSrcAlpha,
					Operation: wgpu.BlendOperationAdd,
				},
				Alpha: wgpu.BlendComponent{
					SrcFactor: wgpu.BlendFactorOne,
					DstFactor: wgpu.BlendFactorOneMinusSrcAlpha,
					Operation: wgpu.BlendOperationAdd,
				},
			}),
			pipelineconfig.WithDepthCompare(wgpu.CompareFunctionLessEqual),
			pipelineconfig.WithDepthWriteEnabled(false),
		),
	)
}

// enableTint activates the red contact overlay on a model by appending the tint
// material to the active material list and writing the tint color to its uniform
// buffer.
//
// Parameters:
//   - r: the renderer used to stage the uniform write
//   - m: the model whose materials are updated
//   - original: the model's material list without the overlay
//   - tintMat: the tint overlay material
func enableTint(r renderer.Renderer, m model.Model, original []material.Material, tintMat material.Material) {
	m.SetRenderMaterials(append(append([]material.Material{}, original...), tintMat))
	tint := [4]float32{1.0, 0.0, 0.0, 0.5}
	r.WriteBuffers([]bgp.BufferWrite{{
		Provider: tintMat.Provider(2),
		Binding:  0,
		Offset:   0,
		Data:     common.SliceToBytes(tint[:]),
	}})
}

// disableTint restores a model's original materials, removing the tint overlay.
//
// Parameters:
//   - m: the model whose materials are restored
//   - original: the material list to restore
func disableTint(m model.Model, original []material.Material) {
	m.SetRenderMaterials(append([]material.Material{}, original...))
}

// legBoneIndices returns the skeleton bone indices whose names contain "leg",
// "foot", "toe", "arm", or "hand" (case-insensitive). If no bone matches, every
// bone index is returned so the kinematic contact still has valid shapes. It
// returns nil when the model has no skeleton.
//
// Parameters:
//   - m: the skinned model whose leg bones are collected
//
// Returns:
//   - []int32: the matching bone indices
func legBoneIndices(m model.Model) []int32 {
	if m == nil || m.Skeleton() == nil {
		return nil
	}
	bones := m.Skeleton().Bones
	legs := make([]int32, 0, len(bones))
	for i := range bones {
		name := strings.ToLower(bones[i].Name)
		if strings.Contains(name, "leg") || strings.Contains(name, "foot") || strings.Contains(name, "toe") || strings.Contains(name, "arm") || strings.Contains(name, "hand") {
			legs = append(legs, int32(i))
		}
	}
	if len(legs) == 0 {
		legs = make([]int32, len(bones))
		for i := range bones {
			legs[i] = int32(i)
		}
	}
	return legs
}

// tangentFromNormal computes a tangent vector (with handedness w=1) perpendicular
// to the given normal. Used by procedural geometry builders so the lit fragment
// shader has a valid TBN matrix for normal mapping.
//
// Parameters:
//   - nx, ny, nz: the surface normal components (assumed normalized)
//
// Returns:
//   - [4]float32: tangent xyz with w=1 for bitangent handedness
func tangentFromNormal(nx, ny, nz float32) [4]float32 {
	var ux, uy, uz float32
	if ny > 0.9 || ny < -0.9 {
		ux, uy, uz = 0, 0, 1
	} else {
		ux, uy, uz = 0, 1, 0
	}
	tx := ny*uz - nz*uy
	ty := nz*ux - nx*uz
	tz := nx*uy - ny*ux
	l := float32(math.Sqrt(float64(tx*tx + ty*ty + tz*tz)))
	if l < 1e-6 {
		return [4]float32{1, 0, 0, 1}
	}
	return [4]float32{tx / l, ty / l, tz / l, 1}
}

// buildBoxModel creates an axis-aligned box centered at the origin with the
// given half-extents on each axis and a uniform vertex color. The box has 24
// vertices (4 per face for correct normals) and 36 indices with CCW winding.
//
// Parameters:
//   - name: the unique model name
//   - hx: half-extent along the X axis
//   - hy: half-extent along the Y axis
//   - hz: half-extent along the Z axis
//   - color: RGBA vertex color
//
// Returns:
//   - model.Model: the fully configured Model
func buildBoxModel(name string, hx, hy, hz float32, color [4]float32) model.Model {
	v := func(px, py, pz, nx, ny, nz float32) model.GPUVertex {
		t := tangentFromNormal(nx, ny, nz)
		return model.GPUVertex{
			Position: [3]float32{px, py, pz},
			Normal:   [3]float32{nx, ny, nz},
			Color:    color,
			Tangent:  t,
		}
	}

	verts := []model.GPUVertex{
		// Top face (+Y)
		v(-hx, hy, -hz, 0, 1, 0), v(hx, hy, -hz, 0, 1, 0), v(hx, hy, hz, 0, 1, 0), v(-hx, hy, hz, 0, 1, 0),
		// Bottom face (-Y)
		v(-hx, -hy, -hz, 0, -1, 0), v(hx, -hy, -hz, 0, -1, 0), v(hx, -hy, hz, 0, -1, 0), v(-hx, -hy, hz, 0, -1, 0),
		// Front face (+Z)
		v(-hx, -hy, hz, 0, 0, 1), v(hx, -hy, hz, 0, 0, 1), v(hx, hy, hz, 0, 0, 1), v(-hx, hy, hz, 0, 0, 1),
		// Back face (-Z)
		v(hx, -hy, -hz, 0, 0, -1), v(-hx, -hy, -hz, 0, 0, -1), v(-hx, hy, -hz, 0, 0, -1), v(hx, hy, -hz, 0, 0, -1),
		// Right face (+X)
		v(hx, -hy, hz, 1, 0, 0), v(hx, -hy, -hz, 1, 0, 0), v(hx, hy, -hz, 1, 0, 0), v(hx, hy, hz, 1, 0, 0),
		// Left face (-X)
		v(-hx, -hy, -hz, -1, 0, 0), v(-hx, -hy, hz, -1, 0, 0), v(-hx, hy, hz, -1, 0, 0), v(-hx, hy, -hz, -1, 0, 0),
	}

	indices := []uint32{
		0, 2, 1, 0, 3, 2, // top    CCW from +Y
		4, 5, 6, 4, 6, 7, // bottom CCW from -Y
		8, 9, 10, 8, 10, 11, // front  CCW from +Z
		12, 13, 14, 12, 14, 15, // back   CCW from -Z
		16, 17, 18, 16, 18, 19, // right  CCW from +X
		20, 21, 22, 20, 22, 23, // left   CCW from -X
	}

	br := float32(math.Sqrt(float64(hx*hx + hy*hy + hz*hz)))

	return model.NewModel(
		model.WithName(name),
		model.WithBoundingRadius(br),
		model.WithVertexData(common.SliceToBytes(verts)),
		model.WithIndexData(common.SliceToBytes(indices)),
		model.WithIndexCount(len(indices)),
		model.WithMeshProvider(bgp.NewBindGroupProvider(name+"_mesh")),
		model.WithRenderMaterials(material.NewMaterial(
			material.WithName(name),
			material.WithPipelineKey(name),
		)),
	)
}
