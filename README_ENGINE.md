# Engine

The `engine` package is the **main entrypoint** of the oxy-go package. It represents the highest-level instance of the engine itself, containing all render and game logic. The Engine is given a `window.Window` via `WithWindow` and wires its resize/close callbacks, manages scenes by z-index, and drives two concurrent loops — a fixed-rate **tick loop** for game logic and an uncapped (or frame-limited) **render loop** that executes the full GPU frame lifecycle across all `Running` scenes (`Paused` scenes run compute-only phases).

**Package path:** `github.com/Carmen-Shannon/oxy-go/engine`

---

## Architecture

```
Engine (public interface)
 └─ engine (unexported struct)
      ├── window              — GLFW window, message loop, input callbacks
      ├── scenes              — map[int]Scene keyed by z-index (render order)
      ├── tickCallback        — fixed-rate game logic callback
      ├── Profiler            — optional frame timing profiler
      └── goroutines
           ├── handleEngine   — fixed-rate tick loop
           └── handleRender   — uncapped render loop (compute → shadow → cull → draw)
```

The Engine tracks three loop goroutines — `handleEngine`, `handleRender`, and, on native builds, the frame-request pump — on its `WaitGroup` when `Run()` is called. Under `GOOS=js`, `handle()` spawns no producer goroutine: `startRenderProducer()` registers a `requestAnimationFrame` callback loop instead.

1. **handleEngine** — Fires the tick callback at the configured rate (default 60 Hz). Supports dynamic rate changes at runtime via `SetTickRate`. Recovers from panics, logs the error, and signals quit.
2. **handleRender** — Iterates `Running` and `Paused` scenes in ascending z-index order and executes the frame lifecycle: compute dispatch for both states, plus shadow pass, light culling, draw calls, and present for `Running` scenes only. Recovers from panics to avoid crashing the process.

On native builds the window's `ProcessMessages()` blocks on the main thread (required by GLFW/OS) while the engine and render loops run concurrently; under `GOOS=js` the run loop blocks on the quit channel instead (the `requestAnimationFrame` callback calls `signalQuit()` when the window is no longer running, and there is no close-callback wiring).

---

## Constructor

```go
func NewEngine(options ...EngineBuilderOption) Engine
```

Creates a new Engine with sensible defaults and applies each option in order. When a window is provided via `WithWindow()`, wires the window's resize callback (`resizeCallback`) and close callback (`windowCloseCallback`). The resize callback only stores the latest dimensions in a 1-slot channel; `Scene.Resize(width, height)` is invoked by the render goroutine on the next rendered frame, across all registered scenes.

**Defaults:**

| Property           | Default        |
| ------------------ | -------------- |
| Tick Rate          | 60 Hz          |
| Render Frame Limit | Uncapped (`0`) |
| Profiling          | Disabled       |
| Scenes             | Empty map      |

---

## Builder Options

| Option                      | Description                                                        |
| --------------------------- | ------------------------------------------------------------------ |
| `WithProfiling(enabled)`    | Enables or disables performance profiling output.                  |
| `WithTickRate(fps)`         | Sets the engine tick rate in Hz. Values ≤ 0 default to 60.         |
| `WithWindow(w)`             | Sets the engine's Window. The engine never creates a window — it stays nil without this option.   |
| `WithScene(key, s)`         | Registers a scene at the given z-index during construction.        |
| `WithRenderFrameLimit(fps)` | Sets an optional render frame rate cap. Pass 0 to uncap (default). |

---

## Engine Interface

### Lifecycle

| Method   | Description                                                                                                        |
| -------- | ------------------------------------------------------------------------------------------------------------------ |
| `Run()`  | Starts the engine and render goroutines, then blocks until shutdown: natively it blocks on the window message loop and returns after the window closes; under `GOOS=js` it blocks on the quit channel and never returns. |
| `Quit()` | Signals all goroutines to stop. Safe to call multiple times (uses `sync.Once`).                                    |

### Window

| Method                   | Description                             |
| ------------------------ | --------------------------------------- |
| `Window() window.Window` | Returns the underlying window instance. |

### Tick & Render

| Method                        | Description                                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------------------ |
| `SetTickRate(hz)`             | Sets the engine tick rate in Hz. Takes effect immediately if the engine is running (sent via channel). |
| `SetTickCallback(callback)`   | Registers the function called each engine tick. Receives `deltaTime float32` in seconds.               |
| `SetRenderFrameLimit(fps)`    | Sets an optional render frame rate cap. Pass 0 to uncap.                                               |

### Profiling

| Method              | Description                                      |
| ------------------- | ------------------------------------------------ |
| `EnableProfiler()`  | Enables performance profiling output to the log. |
| `DisableProfiler()` | Disables performance profiling output.           |

### Scene Management

| Method                         | Description                                                                                                   |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `AddScene(key, s)`             | Registers a scene at the given z-index. Lower keys render first. Immediate when stopped; queued once running. |
| `RemoveScene(key)`             | Removes the scene at the given z-index. Immediate when stopped; queued once running.                          |
| `Scene(key) scene.Scene`       | Retrieves the scene at the given z-index, or `nil`.                                                           |
| `Scenes() map[int]scene.Scene` | Returns a copy of all registered scenes keyed by z-index.                                                     |

While the engine is stopped, `AddScene`/`RemoveScene` apply synchronously. Once the engine is running, the add/remove is submitted to the command queue's linear lane and applied asynchronously: a scene added while running is not immediately visible to `Scenes()` or to queue commands issued right after (which can surface `scene N is not registered`), and a scene removed while running is not immediately gone from either until the queued operation runs.

---

## Render Loop Frame Lifecycle

Each iteration of `handleRender`, for all `Running` and `Paused` scenes sorted by ascending z-index:

```
Phase A — Compute (animation, physics):
  renderer.SyncGPUTimestamps()
  scene.SyncFrameSlot(renderer.CurrentFrameSlot())    for each Running or Paused scene
  renderer.BeginComputeFrame()
  ── scene.PrepareCompute(dt)                          for each Running or Paused scene
  renderer.EndComputeFrame()

Phase B — Geometry (shadows, lights, G-Buffer):
  renderer.BeginGeometryFrame()
  ── scene.PrepareShadows()                            for each Running scene
  ── scene.PrepareLights()                             for each Running scene
  ── scene.PrepareGBuffer()                            for each Running scene
  renderer.EndGeometryFrame()

Phase C — Compute (light culling, SSAO, contact shadows):
  renderer.BeginComputeFrame()
  ── scene.PrepareLightCulling()                       for each Running scene
  ── scene.PrepareSSAO()                               for each Running scene
  ── scene.PrepareContactShadows()                     for each Running scene
  renderer.EndComputeFrame()

Phase D — HDR lit draw:
  scene.BeginHDRFrame()
  ── scene.DrawCalls()                                 for each Running scene
  renderer.EndFrame()

Phase E — Post-process compute (SSR, luminance, bloom, TAA):
  renderer.BeginComputeFrame()
  ── scene.PrepareSSR()                                for each Running scene
  ── scene.PrepareLuminance(dt)                        for each Running scene
  ── scene.PrepareBloom()                              for each Running scene
  ── scene.PrepareTAA()                                for each Running scene
  renderer.EndComputeFrame()

Phase F — Composition and present:
  scene.AcquireCompositionFrame()
  ── scene.PrepareComposition()                        for each Running scene (if acquire succeeded)
  renderer.FlushFrame()                                batched GPU submit for all phases A–F
  renderer.Present()

Post-frame:
  profiler.Tick()                                      profiling sample (if enabled)
```

Frame rate limiting is not part of `handleRender`: the pacing sleep lives in the render producer — the native frame-request pump (`render_loop_native.go`) or, under `GOOS=js`, the `requestAnimationFrame` callback's `setTimeout` (`render_loop_js.go`).

**Ordering constraints:**

- All command buffers from phases A–F are accumulated and submitted in a single `FlushFrame()` call to minimise `vkQueueSubmit` overhead.
- `PrepareLights()` must be called **after** `PrepareShadows()` because shadow slot assignments must be populated before the light buffer is marshalled.
- `PrepareSSR()` must be called **after** `DrawCalls()` because SSR reads the populated HDR texture.
- `PrepareTAA()` must be called **after** `PrepareBloom()` and before composition (`AcquireCompositionFrame()` / `PrepareComposition()`).

All `Running` scenes sharing the same renderer are rendered within a single render pass, enabling layered compositing by z-index order.

---

## Tick Rate

The engine tick rate controls how frequently the tick callback fires. It defaults to 60 Hz and can be changed at construction time or at runtime:

- **At construction:** `WithTickRate(120)` sets 120 Hz before the engine starts.
- **At runtime:** `SetTickRate(120)` sends the new rate to the engine goroutine via a buffered channel, taking effect on the next tick.

Values ≤ 0 are clamped to the default of 60 Hz.

---

## Shutdown

Shutdown can be triggered in two ways:

1. **Window close** — On native builds, closing the GLFW window (or pressing Escape) invokes the engine's registered close callback (`windowCloseCallback`), which calls `signalQuit()` directly (idempotent via `sync.Once`); `ProcessMessages()` also ends and `Run()` returns after its goroutines stop. The callback is non-blocking — it never submits to the command queue — so the platform event thread cannot stall. Under `GOOS=js` there is no close-callback wiring; the `requestAnimationFrame` callback calls `signalQuit()` when the window is no longer running, and `Run()` never returns.
2. **Programmatic** — Calling `Quit()` closes the quit channel via `sync.Once`, signalling all goroutines to exit.

Panic recovery in the loop goroutines is provided by the shared `recoverGoroutine` helper, used by both `handleEngine` and `handleRender`: it logs the panic and calls `signalQuit()` to shut down gracefully.

---

## Scripting

Scripts are ordinary Go functions matching `command.CommandFunc` (`func(ctx context.Context) error`, where `ctx` is the engine context package `github.com/Carmen-Shannon/oxy-go/engine/context`). There is **no** engine script registry, binding helper, or mutation wrapper catalog: wrap a function with `command.NewCommand(command.CommandTypeLinear, command.WithCommandName(...), command.WithCommandFunc(...))` (use `command.CommandTypeAsync` for the async lane — drained serially on its own goroutine, concurrent only with the linear lane) and submit it via `Engine.SubmitCommand` or `Engine.CommandQueue().Submit`.

Scripts read and mutate world state through the context's scene, GameObject, and Light interfaces (`ctx.Scene`, `ctx.Scenes`, `scene.Get`, `scene.AddGameObject`, `obj.SetEnabled`, `light.SetIntensity`, ...), and use the existing `Snapshot()` methods on those interfaces for read-only views.

Collision events can be polled or pushed: from a tick callback (`SetTickCallback`, a `func(deltaTime float32)`) reach a scene via `Engine.Scene(key)` / `Scenes()` and poll its physics handler through `Scene.PhysicsHandler().TakeCollisionEvents()` (see `README_PHYSICS.md`). Alternatively, register a frame-boundary handler via `Engine.OnCollisionEvent` / `Engine.OnOverlapEvent` (see [Frame-Boundary Collision Events](#frame-boundary-collision-events)). Collision events are opt-in — pass `scene.WithCollisionEvents()` to `NewScene` (disabled by default); without it the scene performs no collision readback and `TakeCollisionEvents()` returns nil. Each `collision.CollisionEvent` (defined in `engine/collision`) carries `ObjectA` / `ObjectB` (GameObject IDs), `Depth`, `Point` (`[3]float32`), and `Normal` (`[3]float32`). The GPU→CPU readback is one frame behind the simulation, so a collision during frame N first appears on the next tick (~1-frame+ latency). Respond by submitting a command asynchronously rather than mutating from the callback:

```go
eng.SetTickCallback(func(deltaTime float32) {
    for _, s := range eng.Scenes() {
        ph := s.PhysicsHandler()
        if ph == nil {
            continue
        }
        for _, ev := range ph.TakeCollisionEvents() {
            go eng.SubmitCommand(command.NewCommand(
                command.CommandTypeLinear,
                command.WithCommandName("on-collision"),
                command.WithCommandFunc(func(ctx context.Context) error {
                    log.Printf("collision %d <-> %d depth=%.4f point=%v normal=%v", ev.ObjectA, ev.ObjectB, ev.Depth, ev.Point, ev.Normal)
                    // mutate world state through ctx.Scene(...) / ctx.Scenes(...)
                    return nil
                }),
            ))
        }
    }
})
```

Bounding-shape overlaps are a second event source on the CPU with **no** GPU readback latency: the scene resolves and tests registered hitbox bounding shapes during `PrepareCompute` every frame, so `TakeOverlapEvents()` returns the same frame's pairs. The handler is opt-in — pass `scene.WithCollisionHandler(collision.NewCollision())` to `NewScene` — and scripts poll it through `Scene.CollisionHandler()` (see `README_COLLISION.md`):

```go
eng.SetTickCallback(func(deltaTime float32) {
    for _, s := range eng.Scenes() {
        ch := s.CollisionHandler()
        if ch == nil {
            continue
        }
        for _, ev := range ch.TakeOverlapEvents() {
            go eng.SubmitCommand(command.NewCommand(
                command.CommandTypeLinear,
                command.WithCommandName("on-overlap"),
                command.WithCommandFunc(func(ctx context.Context) error {
                    log.Printf("overlap %d <-> %d depth=%.4f point=%v normal=%v", ev.BoundingShapeA, ev.BoundingShapeB, ev.Depth, ev.Point, ev.Normal)
                    // mutate world state through ctx.Scene(...) / ctx.Scenes(...)
                    return nil
                }),
            ))
        }
    }
})
```

Lifecycle-bound scripts register directly on existing `lifecycle.Lifecycle` hooks (`OnTransitionTo` / `OnTransitionFrom`). Inside the `lifecycle.Hook`, dispatch asynchronously (e.g. `go e.SubmitCommand(...)`) so the transition lock never blocks on queue capacity; the cleanup returned by the hook registration unregisters it:

```go
import (
    "github.com/Carmen-Shannon/oxy-go/engine/command"
    "github.com/Carmen-Shannon/oxy-go/engine/context"   // engine context, not stdlib context
    "github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
)

// e is an engine.Engine; lc is a lifecycle.Lifecycle.
cleanup := lc.OnTransitionTo(lifecycle.LifecycleStateRunning, func() error {
    cmd := command.NewCommand(
        command.CommandTypeLinear,
        command.WithCommandName("on-running"),
        command.WithCommandFunc(func(ctx context.Context) error {
            if s, ok := ctx.Scene(sceneKey); ok && s != nil {
                // Read/mutate world state through s, its GameObjects, and its Lights.
            }
            return nil
        }),
    )
    go e.SubmitCommand(cmd) // async so the transition lock never blocks on queue capacity
    return nil
})
defer cleanup() // unregisters the hook
```

### Frame-Boundary Collision Events

The engine exposes a frame-boundary event registry (`engine/events.go`) that fans physics- and overlap-transition notifications out to handlers that run safely outside per-frame scene work. This is the recommended path for scripts that want to react to collisions without blocking scene/physics prepare:

```go
func (e Engine) OnCollisionEvent(sceneKey int, handler CollisionEventHandler) (unsubscribe func(), err error)
func (e Engine) OnOverlapEvent(sceneKey int, handler OverlapEventHandler) (unsubscribe func(), err error)

type CollisionEventHandler func(scene.Scene, collision.CollisionEvent, collision.EventPhase)
type OverlapEventHandler func(scene.Scene, collision.OverlapEvent, collision.EventPhase)
```

Behaviour:

- **Frame-boundary dispatch** — handlers run on the render goroutine at the end of a frame after `Present`, outside all scene locks and without the engine event lock held, and only on frames with transitions.
- **Validation** — registration validates the handler, the scene key (unknown scenes error), and the scene's source handler; it returns an error otherwise.
- **Shared subscription** — one underlying subscription per (scene key, event kind) is shared by all engine handlers; each registration returns an independent, idempotent unsubscribe.
- **Scene lifecycle** — `RemoveScene` and `AddScene` replacement drop subscriptions and purge queued notifications; replacing the scene's physics/collision handler rebinds existing registrations at the next dispatch.
- **Panic isolation** — a panicking handler is recovered and logged without stopping later handlers.
- **Polling remains available** — `TakeCollisionEvents` / `TakeOverlapEvents` are unchanged for code that prefers to poll.

### Determinism contract

- **Linear lane** — linear-lane commands apply in submission order.
- **Async lane** — async-lane commands apply in arrival order (non-deterministic across runs).

### Errors

Command errors and recovered panics are reported through `queue.WithErrorHandler` when configured; otherwise the standard logger.

### Limitations

- Submitting a linear command from inside a running linear command can block when the linear lane is full (bounded channels).
- Scene add/remove use the existing `Engine.AddScene` / `Engine.RemoveScene`; engine shutdown uses the existing `Engine.Quit()`.

---

## Files

| File                 | Purpose                                                                                                      |
| -------------------- | ------------------------------------------------------------------------------------------------------------ |
| `engine.go`          | `Engine` interface definition and thin method delegation implementations                                     |
| `engine_impl.go`     | `engine` unexported struct, goroutine loops (`handleEngine`, `handleRender`), internal helpers |
| `engine_builder.go`  | `EngineBuilderOption` type, 5 `With*` builder functions, and `NewEngine` constructor                         |
| `events.go`          | Frame-boundary collision/overlap event registry: `OnCollisionEvent` / `OnOverlapEvent`, handler types, and per-(scene, kind) subscription management |
| `render_loop_native.go` | Native build only. Frame-request producer and window loop: `startRenderProducer()` launches a `wg.Add(1)`-tracked pump goroutine that paces frame requests to the render consumer (sleeps the remaining `renderFrameLimit` budget before the next request; uncapped it pumps as fast as the consumer renders); `runWindowLoop()` blocks on the platform message loop (`window.ProcessMessages()`) until the window closes. |
| `render_loop_js.go`     | `GOOS=js` build only. Browser frame-request producer and window loop: `startRenderProducer()` registers a `requestAnimationFrame` callback loop (one non-blocking frame request per browser frame; below the display refresh it defers the next registration via `setTimeout`; if the window is no longer running it signals quit and stops registering); `runWindowLoop()` blocks until the engine quits, then closes the window and releases the retained frame callback, then blocks forever so `Run()` never returns. |
