//go:build ignore

package main

import (
	"fmt"
	"log"
	"math"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine"
	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/command"
	"github.com/Carmen-Shannon/oxy-go/engine/context"
	"github.com/Carmen-Shannon/oxy-go/engine/game_object"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
	"github.com/Carmen-Shannon/oxy-go/engine/window"
)

// tickScriptInterval is the elapsed tick time, in seconds, between cube
// transform mutations dispatched by the tick-driven script.
const tickScriptInterval = 3.0

func main() {
	eng := engine.NewEngine(
		engine.WithProfiling(true),
		engine.WithTickRate(60),
		engine.WithWindow(window.NewWindow(
			window.WithTitle("Oxy Engine - Scene Scripting POC"),
			window.WithWidth(1920),
			window.WithHeight(1080),
		)),
	)

	r := renderer.NewRenderer(
		renderer.BackendTypeWGPU,
		eng.Window(),
		renderer.WithPresentMode(renderer.PresentModeUncapped),
	)

	cam := camera.NewCamera(
		camera.WithFov(float32(45.0*math.Pi/180.0)),
		camera.WithAspect(float32(eng.Window().Width())/float32(eng.Window().Height())),
		camera.WithNear(0.01),
		camera.WithFar(10000),
		camera.WithController(camera.NewCameraController(
			camera.WithRadius(100),
			camera.WithTarget(0, 0, 0),
			camera.WithElevation(0.3),
			camera.WithAzimuth(0.5),
			camera.WithPanSpeed(1.0),
			camera.WithRadiusBounds(1, 20000),
			camera.WithZoomSpeed(16.0),
			camera.WithMouseSensitivity(0.002),
		)),
	)

	sc := scene.NewScene("Scene Scripting", cam, r)

	cubeVerts, cubeIdx := buildCube()
	cube := game_object.NewGameObject(
		game_object.WithModel(model.NewModel(
			model.WithName("scripted_cube"),
			model.WithBoundingRadius(1.0),
			model.WithVertexData(common.SliceToBytes(cubeVerts)),
			model.WithIndexData(common.SliceToBytes(cubeIdx)),
			model.WithIndexCount(len(cubeIdx)),
			model.WithMeshProvider(bind_group_provider.NewBindGroupProvider(
				"cube_mesh",
			)),
			model.WithRenderMaterials(material.NewMaterial(
				material.WithName("scripted_cube"),
				material.WithPipelineKey("scripted_cube_material"),
				material.WithPipelineOptions(
					pipelineconfig.WithFragmentShader(pipelineconfig.NewShaderConfig(
						"scripted_cube_frag", pipelineconfig.ShaderTypeFragment, "examples/assets/shaders/rainbow-frag.wgsl", nil,
					)),
				),
			)),
		)),
		game_object.WithPosition(0, 0, 0),
		game_object.WithRotationSpeed(2.0, 1.0, 0),
		game_object.WithEphemeral(true),
	)

	cubeID := sc.AddGameObject(cube)

	// The lifecycle hook is registered before AddScene because the command queue
	// is not running yet: AddScene runs its closure inline, so the
	// Registered -> Starting -> Running transitions fire during this call.
	cleanup := sc.Lifecycle().OnTransitionTo(lifecycle.LifecycleStateRunning, lifecycle.Hook(func() error {
		submitAsync(eng, linearCommand(func(ctx context.Context) error {
			s, ok := ctx.Scene(0)
			if !ok || s == nil {
				return nil
			}
			log.Printf("script[lifecycle]: scene state = %v", s.Lifecycle().State())
			c := s.Get(cubeID)
			if c == nil {
				return nil
			}
			c.SetScale(10, 10, 10)
			sx, sy, sz := c.Scale()
			log.Printf("script[lifecycle]: cube %d scale = (%v, %v, %v)", c.ID(), sx, sy, sz)
			return nil
		}))
		return nil
	}))
	defer cleanup()

	eng.AddScene(0, sc)

	var tickAccumulator float32
	eng.SetTickCallback(func(dt float32) {
		tickAccumulator += dt
		if tickAccumulator < tickScriptInterval {
			return
		}
		tickAccumulator = 0
		submitAsync(eng, linearCommand(func(ctx context.Context) error {
			s, ok := ctx.Scene(0)
			if !ok || s == nil {
				return nil
			}
			c := s.Get(cubeID)
			if c == nil {
				return nil
			}
			rx, ry, rz := c.RotationSpeed()
			x, y, z := c.Position()
			c.SetRotationSpeed(rx+0.5, ry+0.25, rz)
			c.SetPosition(x+1, y, z)
			log.Printf("script[tick]: rotation speed = (%v, %v, %v), position = (%v, %v, %v)", rx+0.5, ry+0.25, rz, x+1, y, z)
			return nil
		}))
	})

	eng.Window().SetKeyDownCallback(func(keyCode uint32) {
		switch keyCode {
		case common.Key1:
			submitAsync(eng, linearCommand(func(ctx context.Context) error {
				s, ok := ctx.Scene(0)
				if !ok || s == nil {
					return nil
				}
				c := s.Get(cubeID)
				if c == nil {
					return nil
				}
				sx, _, _ := c.Scale()
				if sx >= 10 {
					c.SetScale(4, 4, 4)
				} else {
					c.SetScale(10, 10, 10)
				}
				nsx, nsy, nsz := c.Scale()
				log.Printf("script[key1]: cube scale = (%v, %v, %v)", nsx, nsy, nsz)
				return nil
			}))
		case common.Key2:
			submitAsync(eng, linearCommand(func(ctx context.Context) error {
				s, ok := ctx.Scene(0)
				if !ok || s == nil {
					return nil
				}
				lc := s.Lifecycle()
				next := lifecycle.LifecycleStatePaused
				if lc.State() == lifecycle.LifecycleStatePaused {
					next = lifecycle.LifecycleStateRunning
				}
				if err := lc.SetState(next); err != nil {
					log.Printf("script[key2]: transition to %v failed: %v", next, err)
					return err
				}
				log.Printf("script[key2]: scene lifecycle state = %v", lc.State())
				return nil
			}))
		case common.Key3:
			submitAsync(eng, command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
				for key, s := range ctx.Scenes() {
					log.Printf("script[key3]: scene %d state = %v snapshot = %v", key, s.Lifecycle().State(), s.Snapshot())
				}
				return nil
			})))
		}
	})

	fmt.Println("╔══════════════════════════════════════════════════════╗")
	fmt.Println("║  Oxy Engine - Scene Scripting POC                   ║")
	fmt.Println("╠══════════════════════════════════════════════════════╣")
	fmt.Println("║  1 = toggle cube scale          (linear command)    ║")
	fmt.Println("║  2 = toggle scene lifecycle     (linear command)    ║")
	fmt.Println("║  3 = log scenes + snapshots     (async command)     ║")
	fmt.Println("║  every ~3s: bump cube transform (linear command)    ║")
	fmt.Println("╚══════════════════════════════════════════════════════╝")

	log.Println("Starting Oxy Engine - Scene Scripting POC")
	eng.Run()
}

// linearCommand builds a linear command that wraps the provided CommandFunc.
//
// Parameters:
//   - fn: the CommandFunc to execute when the command runs
//
// Returns:
//   - command.Command: a new linear command configured with fn
func linearCommand(fn command.CommandFunc) command.Command {
	return command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(fn))
}

// submitAsync dispatches cmd to the engine on a new goroutine so callers never
// block a lifecycle hook, tick callback, or window callback. The command queue's
// Submit performs a blocking channel send, so synchronous submission from those
// contexts can stall the engine loop or deadlock an in-flight lifecycle
// transition.
//
// Parameters:
//   - eng: the engine whose command queue receives the command
//   - cmd: the command to submit
func submitAsync(eng engine.Engine, cmd command.Command) {
	go eng.SubmitCommand(cmd)
}

// buildCube returns 8 vertices with distinct rainbow colors and 36 indices
// forming 12 triangles (2 per face). All outward faces wind counter-clockwise.
//
// Returns:
//   - []model.GPUVertex: the cube vertices with rainbow colors
//   - []uint32: the triangle indices
func buildCube() ([]model.GPUVertex, []uint32) {
	pos := [8][3]float32{
		{-0.5, -0.5, -0.5}, {0.5, -0.5, -0.5},
		{0.5, 0.5, -0.5}, {-0.5, 0.5, -0.5},
		{-0.5, -0.5, 0.5}, {0.5, -0.5, 0.5},
		{0.5, 0.5, 0.5}, {-0.5, 0.5, 0.5},
	}
	col := [8][4]float32{
		{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {1, 1, 0, 1},
		{0, 1, 1, 1}, {1, 0, 1, 1}, {1, 1, 1, 1}, {1, 0.5, 0, 1},
	}

	vertices := make([]model.GPUVertex, 8)
	for i := 0; i < 8; i++ {
		vertices[i] = model.GPUVertex{Position: pos[i], Color: col[i]}
	}

	indices := []uint32{
		4, 5, 6, 4, 6, 7, // Front  (+Z)
		1, 0, 3, 1, 3, 2, // Back   (-Z)
		5, 1, 2, 5, 2, 6, // Right  (+X)
		0, 4, 7, 0, 7, 3, // Left   (-X)
		3, 7, 6, 3, 6, 2, // Top    (+Y)
		0, 1, 5, 0, 5, 4, // Bottom (-Y)
	}

	return vertices, indices
}
