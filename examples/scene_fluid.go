//go:build ignore

// scene_fluid demonstrates the GPU position-based fluid (PBF) pipeline. A
// static open-top box provides the mesh-collider SDF. The box starts about
// half-filled with an at-rest fluid pool seeded on a cubic lattice, and a
// periodic compact droplet burst drops into the pool from above — no
// continuous spout.
package main

import (
	"fmt"
	"log"
	"math"
	"sync"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine"
	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/game_object"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/light"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/taa"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
	"github.com/Carmen-Shannon/oxy-go/engine/window"
)

// gravity is the gravitational acceleration constant (m/s²).
const gravity = -9.81

// particleRadius is the collision particle radius used by the box mesh collider.
// The box carries no DEM particles; the value is retained so the body
// configuration matches the physics demo.
const particleRadius = 0.15

// wallHalfThick is the half-extent of each wall's thin dimension.
// Full wall thickness = 2 × wallHalfThick = 0.90 m.
const wallHalfThick = 0.45

// Container geometry: open-top pool with the inner floor surface at y=0.
const (
	boxW = 20.0 // inner width  (X axis)
	boxH = 6.0  // inner height (Y axis)
	boxD = 16.0 // inner depth  (Z axis)
)

// Fluid tuning: kernel radius and the derived cubic-lattice spacing used to
// seed the initial at-rest pool. The surface cell size halves the kernel
// radius so surface reconstruction smoothing support (±2 cells) matches the
// kernel radius. The remaining constants are the water-behavior tuning knobs:
// viscosity controls ripple decay, restitution controls wall bounce, and
// s_corr/relaxation control stiffness/surface repulsion.
const (
	fluidKernelRadius        = 0.5
	fluidParticleSpacing     = fluidKernelRadius * 0.5
	fluidSurfaceCellSize     = 0.25
	fluidViscosity           = 0.0005
	fluidSurfaceTension      = 50.0 // controls cohesion/surface tension (prevents droplet fragmentation on impact)
	fluidSCorrK              = 0.0001
	fluidRelaxationEpsilon   = 0.000001
	fluidBoundaryRestitution = 0.1
)

func main() {
	// Engine + Window
	eng := engine.NewEngine(
		engine.WithProfiling(true),
		engine.WithTickRate(60),
		engine.WithWindow(window.NewWindow(
			window.WithTitle("Oxy Engine - GPU Fluid Scene"),
			window.WithWidth(1920),
			window.WithHeight(1080),
		)),
	)

	// Renderer
	r := renderer.NewRenderer(
		renderer.BackendTypeWGPU,
		eng.Window(),
		renderer.WithPresentMode(renderer.PresentModeUncapped),
	)

	// Camera
	cam := camera.NewCamera(
		camera.WithFov(float32(45.0*math.Pi/180.0)),
		camera.WithAspect(float32(eng.Window().Width())/float32(eng.Window().Height())),
		camera.WithNear(0.01),
		camera.WithFar(10000),
		camera.WithController(camera.NewCameraController(
			camera.WithRadius(40),
			camera.WithTarget(0, 1.5, 0),
			camera.WithElevation(0.6),
			camera.WithAzimuth(0.8),
			camera.WithPanSpeed(0.15),
			camera.WithRadiusBounds(3, 150),
			camera.WithZoomSpeed(3.0),
			camera.WithMouseSensitivity(0.002),
		)),
	)

	// Physics: sized for a single static box mesh-collider body. No rigid DEM
	// particle pool is allocated; collision comes from the exact triangle/BVH
	// mesh collider. The scene auto-registers the body with the fluid solver as
	// a static SDF.
	ph := physics.NewPhysics(
		physics.WithFixedDt(1.0/60.0),
		physics.WithMaxSubsteps(8),
		physics.WithMaxBodies(8),
		physics.WithMaxParticles(64),
		physics.WithGravity([3]float32{0, gravity, 0}),
	)

	// Fluid: GPU position-based fluid (PBF) solver. Gravity matches the physics
	// handler so fluid and body stepping stay in sync. The derived domain adds
	// kernel-radius overflow headroom around the box's static-collider bounds
	// and the source despawn plane. The box starts about half-filled with an
	// at-rest pool seeded via AddParticles on a cubic lattice at rest density;
	// a single burst source then drops a periodic compact droplet burst into
	// the pool from above. Despawn sits below the box so any fluid that
	// escapes the pool is reclaimed once it passes beneath the floor.
	fl := fluid.NewFluid(
		fluid.WithMaxParticles(200000),
		fluid.WithKernelRadius(fluidKernelRadius),
		fluid.WithRestDensity(1000),
		fluid.WithSolverIterations(7),
		fluid.WithGravity([3]float32{0, gravity, 0}),
		fluid.WithViscosity(fluidViscosity),
		fluid.WithSurfaceTension(fluidSurfaceTension),
		fluid.WithSCorrK(fluidSCorrK),
		fluid.WithRelaxationEpsilon(fluidRelaxationEpsilon),
		fluid.WithBoundaryRestitution(fluidBoundaryRestitution),
		fluid.WithSurfaceCellSize(fluidSurfaceCellSize),
		fluid.WithSurfaceThreshold(0.25),
		// alpha = base fluid opacity; Fresnel raises it toward opaque at grazing angles.
		fluid.WithSurfaceColor([4]float32{0.1, 0.4, 0.75, 0.62}),
		fluid.WithMaxSurfaceVertices(750000),
		fluid.WithSurfaceWave(fluid.SurfaceWaveConfig{
			Min:            [2]float32{-float32(boxW) / 2, -float32(boxD) / 2},
			Max:            [2]float32{float32(boxW) / 2, float32(boxD) / 2},
			Level:          float32(boxH) * 0.5,
			Speed:          5.0,
			Damping:        0.0015,
			CellSize:       0.15625,
			Injection:      0.0005,
			MinImpactSpeed: 1.0,
		}),
		fluid.WithSource(fluid.Source{
			Origin:       [3]float32{0, 8.5, 0},
			Radius:       0.8,
			Rate:         137, // 137 particles per burst matches the 0.8 m rest-density sphere at 0.25 m spacing
			Velocity:     6.0,
			Jitter:       3.0, // 3 second burst interval (burst kind)
			DespawnDepth: 10.0,
			Kind:         fluid.SourceKindBurst,
		}),
	)

	// Seed the initial at-rest pool before the first step so the fresh-slot
	// lifecycle frontier accounts for the seeded particles.
	seeded := seedInitialPool(fl, fluidParticleSpacing)
	fmt.Printf("[Fluid] Seeded %d resting pool particles\n", seeded)

	// Scene
	lightingHandler := light.NewLightingHandler(
		light.WithShadowHandler(light.NewShadowHandler(
			light.WithShadowNearFar(0.1, 1000),
			light.WithShadowMapResolution(4096),
			light.WithShadowInnerRadius(70),
			light.WithShadowNormalBiasScale(3.0),
			light.WithPCFRadius(2.0),
		)),
	)

	sc := scene.NewScene("Fluid Scene", cam, r,
		scene.WithScreenSize(eng.Window().Width(), eng.Window().Height()),
		scene.WithLighting(lightingHandler),
		scene.WithTAAHandler(taa.NewHandler(
			taa.WithTAAHistoryRectificationScale(0.1),
			taa.WithTAAJitterScale(0.6),
		)),
		scene.WithPhysicsHandler(ph),
		scene.WithFluidHandler(fl),
	)

	// Lighting: directional sun light offset from center, angled toward the box.
	sun := light.NewLight(light.LightTypeDirectional,
		light.WithDirection(-0.4, -1.0, -0.3),
		light.WithColor(1.0, 0.95, 0.85),
		light.WithIntensity(1.5),
		light.WithCastsShadows(true),
		light.WithShadowBias(0.002),
		light.WithEnabled(true),
	)
	sc.AddLight(sun)
	if lightingHandler.ContactShadowHandler() != nil {
		lightingHandler.ContactShadowHandler().SetEnabled(true)
	}

	// Dim ambient fill so shadows are visible but not fully black
	sc.SetAmbientColor([3]float32{0.12, 0.12, 0.15})

	// Container (open-top static box). The inner floor surface is at y=0 with
	// walls rising to y=boxH; the box is centered on XZ.
	wallColor := [4]float32{0.3, 0.35, 0.4, 1.0}
	boxModel := buildOpenBoxModel("container",
		float32(boxW)/2, float32(boxH)/2, float32(boxD)/2,
		float32(wallHalfThick), wallColor,
	)
	boxModel.SetCastsShadows(true)

	// Static container body: exact triangle/BVH mesh collider.
	boxBody := physics.NewRigidBody(
		physics.WithMass(0),
		physics.WithStatic(true),
		physics.WithActive(true),
		physics.WithParticleRadius(particleRadius),
		physics.WithMeshCollider(true),
	)

	boxObj := game_object.NewGameObject(
		game_object.WithModel(boxModel),
		game_object.WithPosition(0, 0, 0),
		game_object.WithScale(1, 1, 1),
		game_object.WithRigidBody(boxBody),
	)
	sc.AddGameObject(boxObj)

	eng.AddScene(0, sc)

	setupFluidInput(eng, cam, sc, fl)

	fmt.Println("======================================================")
	fmt.Println("|  Oxy Engine - GPU Fluid Scene                      |")
	fmt.Println("|  Camera: WASD=Pan  Q/E=Up/Down  Scroll=Zoom        |")
	fmt.Println("|          Middle-mouse drag=Orbit                    |")
	fmt.Println("|  P: Toggle scene pause/resume                       |")
	fmt.Println("|  F1: Toggle surface extraction (perf A/B)          |")
	fmt.Println("|  F2: Toggle wave overlay (perf A/B)                |")
	fmt.Println("|  F3: Cycle solver iterations 3/5/7                 |")
	fmt.Println("|  F4: Toggle fluid draw (perf A/B)                  |")
	fmt.Println("|  F5: Toggle adaptive burst solver                  |")
	fmt.Println("|                                                     |")
	fmt.Println("|  Box starts about half-full with resting fluid.     |")
	fmt.Println("|  Droplet bursts impact the pool every 3 s.          |")
	fmt.Println("|  Box mesh collider becomes the fluid SDF.           |")
	fmt.Println("|  Directional sun with shadow-casting surface.       |")
	fmt.Println("======================================================")

	log.Println("Starting Oxy Engine - GPU Fluid Scene")
	eng.Run()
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
	// Choose an up vector that isn't parallel to the normal.
	// If the normal is nearly vertical (|ny| > 0.9), use the Z-axis instead.
	var ux, uy, uz float32
	if ny > 0.9 || ny < -0.9 {
		ux, uy, uz = 0, 0, 1
	} else {
		ux, uy, uz = 0, 1, 0
	}
	// cross(normal, up) gives the tangent direction
	tx := ny*uz - nz*uy
	ty := nz*ux - nx*uz
	tz := nx*uy - ny*ux
	// normalize
	l := float32(math.Sqrt(float64(tx*tx + ty*ty + tz*tz)))
	if l < 1e-6 {
		return [4]float32{1, 0, 0, 1}
	}
	return [4]float32{tx / l, ty / l, tz / l, 1}
}

// buildOpenBoxModel creates an open-top box (floor + 4 walls) as a single mesh.
// Each slab is a watertight 6-face sub-box so VoxelizeMesh ray-casting produces
// correct inside/outside classifications. The inner floor surface sits at y=0,
// walls rise from y=0 to y=2*hy, and the box is centered on XZ.
//
// Parameters:
//   - name: the unique model name
//   - ihx: inner half-width (X axis)
//   - ihy: inner half-height (Y axis, wall height = 2*ihy)
//   - ihz: inner half-depth (Z axis)
//   - wt: wall/floor thickness
//   - color: RGBA vertex color
//
// Returns:
//   - model.Model: the fully configured Model
func buildOpenBoxModel(name string, ihx, ihy, ihz, wt float32, color [4]float32) model.Model {
	var verts []model.GPUVertex
	var indices []uint32

	v := func(px, py, pz, nx, ny, nz float32) model.GPUVertex {
		t := tangentFromNormal(nx, ny, nz)
		return model.GPUVertex{
			Position: [3]float32{px, py, pz},
			Normal:   [3]float32{nx, ny, nz},
			Color:    color,
			Tangent:  t,
		}
	}

	// addBox appends a closed 6-face axis-aligned box at position (cx,cy,cz)
	// with half-extents (hx,hy,hz) to the shared vertex/index slices.
	addBox := func(cx, cy, cz, hx, hy, hz float32) {
		base := uint32(len(verts))
		x0, x1 := cx-hx, cx+hx
		y0, y1 := cy-hy, cy+hy
		z0, z1 := cz-hz, cz+hz

		verts = append(verts,
			// Top face (+Y)
			v(x0, y1, z0, 0, 1, 0), v(x1, y1, z0, 0, 1, 0),
			v(x1, y1, z1, 0, 1, 0), v(x0, y1, z1, 0, 1, 0),
			// Bottom face (-Y)
			v(x0, y0, z0, 0, -1, 0), v(x1, y0, z0, 0, -1, 0),
			v(x1, y0, z1, 0, -1, 0), v(x0, y0, z1, 0, -1, 0),
			// Front face (+Z)
			v(x0, y0, z1, 0, 0, 1), v(x1, y0, z1, 0, 0, 1),
			v(x1, y1, z1, 0, 0, 1), v(x0, y1, z1, 0, 0, 1),
			// Back face (-Z)
			v(x1, y0, z0, 0, 0, -1), v(x0, y0, z0, 0, 0, -1),
			v(x0, y1, z0, 0, 0, -1), v(x1, y1, z0, 0, 0, -1),
			// Right face (+X)
			v(x1, y0, z1, 1, 0, 0), v(x1, y0, z0, 1, 0, 0),
			v(x1, y1, z0, 1, 0, 0), v(x1, y1, z1, 1, 0, 0),
			// Left face (-X)
			v(x0, y0, z0, -1, 0, 0), v(x0, y0, z1, -1, 0, 0),
			v(x0, y1, z1, -1, 0, 0), v(x0, y1, z0, -1, 0, 0),
		)

		// Top face (+Y): winding CCW from above
		b := base + 0
		indices = append(indices, b, b+2, b+1, b, b+3, b+2)
		// Bottom, Front, Back, Right, Left: reversed winding for CCW from
		// their respective outward normals
		for _, off := range [5]uint32{4, 8, 12, 16, 20} {
			b = base + off
			indices = append(indices, b, b+1, b+2, b, b+2, b+3)
		}
	}

	wallH := ihy      // half-height of the walls
	wallCY := wallH   // center Y of the walls (bottom at y=0, top at 2*ihy)
	ohx := ihx + 2*wt // outer half-width including full wall thickness (2×wt per side)
	ohz := ihz + 2*wt // outer half-depth including full wall thickness (2×wt per side)

	// Floor slab — full outer footprint, top surface at y=0
	addBox(0, -wt, 0, ohx, wt, ohz)
	// Left wall (-X)
	addBox(-(ihx + wt), wallCY, 0, wt, wallH, ohz)
	// Right wall (+X)
	addBox(ihx+wt, wallCY, 0, wt, wallH, ohz)
	// Back wall (-Z) — fits between side walls (inner width span)
	addBox(0, wallCY, -(ihz + wt), ihx, wallH, wt)
	// Front wall (+Z) — fits between side walls (inner width span)
	addBox(0, wallCY, ihz+wt, ihx, wallH, wt)

	// Bounding radius: distance from origin to farthest corner
	br := float32(math.Sqrt(float64(ohx*ohx + (2*ihy)*(2*ihy) + ohz*ohz)))

	return model.NewModel(
		model.WithName(name),
		model.WithBoundingRadius(br),
		model.WithBoundingMin([3]float32{-ohx, -2 * wt, -ohz}),
		model.WithBoundingMax([3]float32{ohx, 2 * ihy, ohz}),
		model.WithVertexData(common.SliceToBytes(verts)),
		model.WithIndexData(common.SliceToBytes(indices)),
		model.WithIndexCount(len(indices)),
		model.WithMeshProvider(bind_group_provider.NewBindGroupProvider(name+"_mesh")),
		model.WithRenderMaterials(material.NewMaterial(
			material.WithName(name),
			material.WithPipelineKey(name),
		)),
	)
}

// seedInitialPool fills the box with a cubic lattice of at-rest fluid
// particles up to half the box height. The spacing is the kernel radius
// half-spacing, so the lattice matches rest density.
//
// Parameters:
//   - fl: the fluid to seed
//   - spacing: the cubic-lattice particle spacing in meters
//
// Returns:
//   - int: the number of particles actually added
func seedInitialPool(fl fluid.Fluid, spacing float32) int {
	inset := spacing * 0.5

	xStart := -float32(boxW)/2 + inset
	xEnd := float32(boxW)/2 - inset
	zStart := -float32(boxD)/2 + inset
	zEnd := float32(boxD)/2 - inset
	yStart := inset
	yEnd := float32(boxH) * 0.5

	// Approximate lattice capacity for preallocation.
	nx := int((xEnd-xStart)/spacing) + 1
	ny := int((yEnd-yStart)/spacing) + 1
	nz := int((zEnd-zStart)/spacing) + 1
	if nx < 0 {
		nx = 0
	}
	if ny < 0 {
		ny = 0
	}
	if nz < 0 {
		nz = 0
	}

	particles := make([]fluid.Particle, 0, nx*ny*nz)
	for i := 0; ; i++ {
		x := xStart + float32(i)*spacing
		if x >= xEnd {
			break
		}
		for j := 0; ; j++ {
			y := yStart + float32(j)*spacing
			if y >= yEnd {
				break
			}
			for k := 0; ; k++ {
				z := zStart + float32(k)*spacing
				if z >= zEnd {
					break
				}
				particles = append(particles, fluid.Particle{
					Position:    [3]float32{x, y, z},
					Velocity:    [3]float32{0, 0, 0},
					SourceIndex: 0,
				})
			}
		}
	}

	return fl.AddParticles(particles)
}

// setupFluidInput wires camera controls, the pause/resume hotkey, and the
// A/B profiling hotkeys. Camera pan keys are read through a mutex-protected
// snapshot so key events arriving on the window thread never race the engine
// tick callback.
//
// Parameters:
//   - eng: the engine instance for tick callbacks and input
//   - cam: the camera for orbit/pan/zoom controls
//   - sc: the scene whose lifecycle is toggled by the pause hotkey
//   - fl: the fluid solver toggled by the profiling hotkeys
func setupFluidInput(
	eng engine.Engine,
	cam camera.Camera,
	sc scene.Scene,
	fl fluid.Fluid,
) {
	sceneRunning := func() bool {
		return sc.Lifecycle().State() == lifecycle.LifecycleStateRunning
	}

	keyState := make(map[uint32]bool)
	var inputMu sync.Mutex
	adaptiveEnabled := true

	eng.Window().SetKeyDownCallback(func(keyCode uint32) {
		inputMu.Lock()
		keyState[keyCode] = true
		inputMu.Unlock()

		if keyCode == common.KeyP {
			lc := sc.Lifecycle()
			switch lc.State() {
			case lifecycle.LifecycleStateRunning:
				if err := lc.SetState(lifecycle.LifecycleStatePaused); err != nil {
					fmt.Printf("[Scene] Pause failed: %v\n", err)
				} else {
					fmt.Println("[Scene] Paused")
				}
			case lifecycle.LifecycleStatePaused:
				if err := lc.SetState(lifecycle.LifecycleStateRunning); err != nil {
					fmt.Printf("[Scene] Resume failed: %v\n", err)
				} else {
					fmt.Println("[Scene] Running")
				}
			}
		}

		// A/B profiling toggles: each hotkey flips one fluid stage so the
		// profiler's FPS output can isolate that stage's cost.
		if keyCode == common.KeyF1 {
			if toggle, ok := fl.(interface {
				SetSurfaceExtractionEnabled(bool)
				SurfaceExtractionEnabled() bool
			}); ok {
				enabled := !toggle.SurfaceExtractionEnabled()
				toggle.SetSurfaceExtractionEnabled(enabled)
				state := "OFF"
				if enabled {
					state = "ON"
				}
				fmt.Printf("[Perf] Surface extraction: %s\n", state)
			}
		}
		if keyCode == common.KeyF2 {
			if toggle, ok := fl.(interface {
				SetSurfaceWaveEnabled(bool)
				SurfaceWaveEnabled() bool
			}); ok {
				enabled := !toggle.SurfaceWaveEnabled()
				toggle.SetSurfaceWaveEnabled(enabled)
				state := "OFF"
				if enabled {
					state = "ON"
				}
				fmt.Printf("[Perf] Surface wave overlay: %s\n", state)
			}
		}
		if keyCode == common.KeyF3 {
			if toggle, ok := fl.(interface{ SetSolverIterations(int) }); ok {
				cycle := []int{3, 5, 7}
				cur := fl.SolverIterations()
				next := cycle[0]
				for i, v := range cycle {
					if v == cur {
						next = cycle[(i+1)%len(cycle)]
						break
					}
				}
				toggle.SetSolverIterations(next)
				fmt.Printf("[Perf] Solver iterations (configured): %d\n", next)
			}
		}
		if keyCode == common.KeyF4 {
			if toggle, ok := fl.(interface {
				SetSurfaceDrawEnabled(bool)
				SurfaceDrawEnabled() bool
			}); ok {
				enabled := !toggle.SurfaceDrawEnabled()
				toggle.SetSurfaceDrawEnabled(enabled)
				state := "OFF"
				if enabled {
					state = "ON"
				}
				fmt.Printf("[Perf] Fluid draw: %s\n", state)
			}
		}
		if keyCode == common.KeyF5 {
			if toggle, ok := fl.(interface{ SetAdaptiveSolver(bool) }); ok {
				adaptiveEnabled = !adaptiveEnabled
				toggle.SetAdaptiveSolver(adaptiveEnabled)
				state := "OFF"
				if adaptiveEnabled {
					state = "ON"
				}
				fmt.Printf("[Perf] Adaptive solver: %s\n", state)
			}
		}
	})

	eng.Window().SetKeyUpCallback(func(keyCode uint32) {
		inputMu.Lock()
		keyState[keyCode] = false
		inputMu.Unlock()
	})

	var dragging bool
	var lastX, lastY int32

	eng.Window().SetMiddleMouseDownCallback(func(x, y int32) {
		dragging = true
		lastX, lastY = x, y
	})

	eng.Window().SetMiddleMouseUpCallback(func(_, _ int32) {
		dragging = false
	})

	eng.Window().SetMouseMoveCallback(func(x, y int32) {
		if !dragging {
			return
		}
		if !sceneRunning() {
			lastX, lastY = x, y
			return
		}
		dx := float32(x - lastX)
		dy := float32(y - lastY)
		cam.Controller().SetAzimuth(cam.Controller().Azimuth() + dx*cam.Controller().MouseSensitivity())
		cam.Controller().SetElevation(cam.Controller().Elevation() - dy*cam.Controller().MouseSensitivity())
		lastX, lastY = x, y
	})

	eng.Window().SetScrollCallback(func(delta float32) {
		if !sceneRunning() {
			return
		}
		cam.Controller().Zoom(delta)
	})

	eng.SetTickCallback(func(_ float32) {
		running := sceneRunning()

		inputMu.Lock()
		moveW := keyState[common.KeyW]
		moveS := keyState[common.KeyS]
		moveA := keyState[common.KeyA]
		moveD := keyState[common.KeyD]
		moveQ := keyState[common.KeyQ]
		moveE := keyState[common.KeyE]
		inputMu.Unlock()

		if running {
			if moveW {
				cam.Controller().PanForward(1)
			}
			if moveS {
				cam.Controller().PanForward(-1)
			}
			if moveA {
				cam.Controller().PanRight(-1)
			}
			if moveD {
				cam.Controller().PanRight(1)
			}
			if moveQ {
				cam.Controller().PanUp(1)
			}
			if moveE {
				cam.Controller().PanUp(-1)
			}
		}
	})
}
