// Package engine provides the main [Engine] interface and orchestration layer for the
// game engine's core loops and window management.
//
// [Engine] coordinates the fixed-rate tick loop, the render loop, and scene lifecycle.
// Scenes are iterated in z-index order each frame through compute, geometry, lighting,
// and composition phases. Instances are created via [NewEngine] using functional options.
package engine

import (
	"maps"
	"time"

	"github.com/Carmen-Shannon/oxy-go/engine/command"
	"github.com/Carmen-Shannon/oxy-go/engine/context"
	"github.com/Carmen-Shannon/oxy-go/engine/queue"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
	"github.com/Carmen-Shannon/oxy-go/engine/window"
)

// Engine is the main entry point for the engine.
// It orchestrates the engine loop, render loop, and window management.
type Engine interface {
	// Window returns the underlying window.
	//
	// Returns:
	//   - window.Window: the window instance
	Window() window.Window

	// EnableProfiler enables performance profiling output to the log.
	EnableProfiler()

	// DisableProfiler disables performance profiling output.
	DisableProfiler()

	// SetTickRate sets the engine tick rate in frames per second.
	// The tick callback will be called at this rate for game logic updates.
	//
	// Parameters:
	//   - fps: target frames per second (defaults to 60 if <= 0)
	SetTickRate(fps float64)

	// SetTickCallback registers the function called each engine tick.
	// Use this for game logic, physics, input processing, and animation updates.
	//
	// Parameters:
	//   - callback: function to call at the configured tick rate, receiving the delta time in seconds
	SetTickCallback(callback func(deltaTime float32))

	// SetRenderFrameLimit sets an optional render frame rate cap in frames per second.
	// Pass 0 to uncap the render loop (default).
	//
	// Parameters:
	//   - fps: maximum render frames per second (0 = uncapped)
	SetRenderFrameLimit(fps float64)

	// AddScene registers a scene at the given z-index key.
	// Scenes are rendered in ascending key order during the render loop.
	//
	// When the engine is not yet running the scene is registered immediately.
	// When the engine is running the add is submitted to the queue's linear lane
	// and applied asynchronously, so a scene added while running is not
	// immediately visible to [Engine.Scenes] or to queue commands issued right
	// after (which can surface "scene N is not registered").
	//
	// Parameters:
	//   - key: the z-index determining render order (lower renders first)
	//   - s: the Scene to register
	AddScene(key int, s scene.Scene)

	// RemoveScene removes the scene at the given z-index key.
	//
	// When the engine is not yet running the scene is removed immediately. When
	// the engine is running the removal is submitted to the queue's linear lane
	// and applied asynchronously, so a scene removed while running is not
	// immediately gone from [Engine.Scenes] or from queue commands issued right
	// after.
	//
	// Parameters:
	//   - key: the z-index of the scene to remove
	RemoveScene(key int)

	// Scene retrieves the scene registered at the given z-index key.
	// Returns nil if no scene exists at that key.
	//
	// Parameters:
	//   - key: the z-index of the scene to retrieve
	//
	// Returns:
	//   - scene.Scene: the scene at the key, or nil if not found
	Scene(key int) scene.Scene

	// Scenes returns a copy of all registered scenes keyed by z-index.
	//
	// Returns:
	//   - map[int]scene.Scene: a copy of the scenes map
	Scenes() map[int]scene.Scene

	// OnCollisionEvent registers a handler for physics contact enter/exit
	// transitions of the scene registered at sceneKey. Handlers run on the
	// render goroutine at the end of a frame after Present, outside all scene
	// locks, and only on frames where a transition occurred. Requires the scene
	// to be configured with scene.WithCollisionEvents().
	//
	// Parameters:
	//   - sceneKey: the z-index key of the target scene
	//   - handler: the notification callback
	//
	// Returns:
	//   - func(): idempotent cleanup closure that unregisters the handler
	//   - error: when the handler is nil, the scene is missing, or it has no physics handler
	OnCollisionEvent(sceneKey int, handler CollisionEventHandler) (unsubscribe func(), err error)

	// OnOverlapEvent registers a handler for CPU bounding-shape overlap
	// enter/exit transitions of the scene registered at sceneKey. Handlers run
	// at the same frame-boundary point as OnCollisionEvent.
	//
	// Parameters:
	//   - sceneKey: the z-index key of the target scene
	//   - handler: the notification callback
	//
	// Returns:
	//   - func(): idempotent cleanup closure that unregisters the handler
	//   - error: when the handler is nil, the scene is missing, or it has no collision handler
	OnOverlapEvent(sceneKey int, handler OverlapEventHandler) (unsubscribe func(), err error)

	// Run starts the main engine loop and blocks until the engine quits.
	// Blocking behavior is build-specific: native builds run the window message
	// loop, while GOOS=js builds wait on the quit channel and then keep the
	// wasm runtime alive after shutdown.
	Run()

	// Quit signals all engine goroutines to stop and shuts down the engine.
	// It calls signalQuit(), which closes the quit channel exactly once via
	// sync.Once and marks the engine not running, causing the loops to exit.
	// Safe to call multiple times; subsequent calls are no-ops.
	Quit()

	// SubmitCommand sends a command to the engine's command queue for execution.
	// The command is routed to the async or linear queue based on its CommandType.
	//
	// Parameters:
	//   - cmd: the command to submit
	SubmitCommand(cmd command.Command)

	// CommandQueue returns the engine's command queue.
	//
	// Returns:
	//   - queue.Queue[command.Command]: the engine's command queue
	CommandQueue() queue.Queue[command.Command]

	// Snapshot returns a JSON-ready map capturing the engine's configuration and
	// attached resources: profiling state, tick and render frame rates, the
	// window snapshot, and snapshots of all registered scenes ordered by
	// z-index. Channels, goroutines, profiler stats, the command queue, context,
	// callbacks, and lifecycle/runtime state are intentionally excluded.
	//
	// Returns:
	//   - map[string]any: the JSON-ready engine snapshot map
	Snapshot() map[string]any
}

var _ Engine = &engine{}

func (e *engine) Quit()            { e.signalQuit() }
func (e *engine) EnableProfiler()  { e.profilingEnabled.Store(true) }
func (e *engine) DisableProfiler() { e.profilingEnabled.Store(false) }

func (e *engine) SetTickCallback(callback func(deltaTime float32)) {
	if callback == nil {
		e.tickCallback.Store(nil)
		return
	}
	c := callback
	e.tickCallback.Store(&c)
}
func (e *engine) Scene(key int) scene.Scene {
	e.sceneMu.RLock()
	defer e.sceneMu.RUnlock()
	return e.scenes[key]
}

func (e *engine) Scenes() map[int]scene.Scene {
	e.sceneMu.RLock()
	defer e.sceneMu.RUnlock()
	return maps.Clone(e.scenes)
}
func (e *engine) Window() window.Window                      { return e.window }
func (e *engine) SubmitCommand(cmd command.Command)          { e.cmdQueue.Submit(cmd) }
func (e *engine) CommandQueue() queue.Queue[command.Command] { return e.cmdQueue }

func (e *engine) AddScene(key int, s scene.Scene) {
	addScene := func(_ context.Context) error {
		e.sceneMu.Lock()
		prev := e.scenes[key]
		e.scenes[key] = s
		e.cmdCtx.SetScenes(e.scenes)
		e.sceneMu.Unlock()

		if prev != nil && prev != s {
			e.dropSceneEventSubscriptions(key)
		}

		e.startSceneLifecycle(s)
		return nil
	}

	if e.queueStarted.Load() {
		e.SubmitCommand(command.NewCommand(command.CommandTypeLinear, command.WithCommandName("AddScene"), command.WithCommandFunc(addScene)))
		return
	}

	_ = addScene(e.cmdCtx)
}

func (e *engine) RemoveScene(key int) {
	removeScene := func(_ context.Context) error {
		e.sceneMu.RLock()
		s := e.scenes[key]
		e.sceneMu.RUnlock()

		if s == nil {
			return nil
		}

		if !e.shutdownSceneLifecycle(s) {
			return nil
		}

		e.sceneMu.Lock()
		if e.scenes[key] == s {
			delete(e.scenes, key)
		}
		e.cmdCtx.SetScenes(e.scenes)
		e.sceneMu.Unlock()

		e.dropSceneEventSubscriptions(key)

		return nil
	}

	if e.queueStarted.Load() {
		e.SubmitCommand(command.NewCommand(command.CommandTypeLinear, command.WithCommandName("RemoveScene"), command.WithCommandFunc(removeScene)))
		return
	}

	_ = removeScene(e.cmdCtx)
}

func (e *engine) Run() {
	e.handle()
	e.runWindowLoop()
	e.signalQuit()
	e.wg.Wait()
}

func (e *engine) SetTickRate(fps float64) {
	if fps <= 0 {
		fps = 60
	}
	newRate := time.Second / time.Duration(fps)

	if e.running.Load() {
		// Send to channel for immediate update in running engine loop
		// Non-blocking send - if channel is full, replace the pending value
		select {
		case e.tickRateChannel <- newRate:
		default:
			// Channel has a pending update, drain and send new value
			select {
			case <-e.tickRateChannel:
			default:
			}
			e.tickRateChannel <- newRate
		}
	} else {
		// Engine not running, just update the field
		e.engineTickRate.Store(int64(newRate))
	}
}

func (e *engine) SetRenderFrameLimit(fps float64) {
	if fps <= 0 {
		e.renderFrameLimit.Store(0)
		return
	}
	e.renderFrameLimit.Store(int64(time.Second / time.Duration(fps)))
}
