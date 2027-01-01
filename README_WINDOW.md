# Window System

The `engine/window` package provides a platform-abstracted windowing layer built on GLFW. It handles window creation, input callbacks (keyboard, mouse, scroll), resize events, and exposes a `wgpu.SurfaceDescriptor` for WebGPU surface creation. The window runs the main message loop; it does not drive the engine's update cycle — the engine ticks on its own ticker goroutine (`handleEngine`) and renders per frame request produced by the native pump or the js `requestAnimationFrame` callback. The engine wires only the window's resize and close callbacks (`SetUpdateCallback` is never set by the engine).

**Package path:** `github.com/Carmen-Shannon/oxy-go/engine/window`

---

## Architecture

```
Window (public interface, embeds common.Delegate[Window])
 └─ window (unexported struct in window_impl.go)
      └── glfwWindow (platform-specific GLFW state)
```

The public `Window` interface is implemented by `window`. The `window` struct holds a `backend platformBackend` field (defined in `window_impl.go`). The `platformBackend` interface exposes four methods — `isRunning()`, `processMessages()`, `surfaceDescriptor()`, and `close()` — that abstract all platform-specific operations. `window_glfw.go` provides the `glfwWindow` concrete implementation of this interface.

---

## Constructor

```go
func NewWindow(options ...WindowBuilderOption) Window
```

Creates a new Window with default configuration, applies each option in order, initializes the underlying GLFW window, and sets the delegation target to itself (`w.Delegate = w`). Panics if the platform window fails to create.

**Defaults:**

| Property   | Default                  |
| ---------- | ------------------------ |
| Title      | `"Default Window Title"` |
| Width      | `1280`                   |
| Height     | `720`                    |
| Min Width  | `600`                    |
| Min Height | `200`                    |
| Max Width  | `1600`                   |
| Max Height | `1200`                   |

---

## Builder Options

| Option                     | Description                                       |
| -------------------------- | ------------------------------------------------- |
| `WithTitle(title)`         | Sets the window title displayed in the title bar. |
| `WithWidth(width)`         | Sets the initial window width in pixels.          |
| `WithHeight(height)`       | Sets the initial window height in pixels.         |
| `WithMinWidth(minWidth)`   | Sets the minimum allowed window width.            |
| `WithMinHeight(minHeight)` | Sets the minimum allowed window height.           |
| `WithMaxWidth(maxWidth)`   | Sets the maximum allowed window width.            |
| `WithMaxHeight(maxHeight)` | Sets the maximum allowed window height.           |

---

## Window Interface

### Delegation

The `Window` interface embeds `common.Delegate[Window]`, exposing `SetDelegate(delegate Window)`. In production code the delegate is set to the instance itself during construction. In test code the delegate can be replaced with a mock.

### Lifecycle

| Method              | Description                                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ProcessMessages()` | Runs the message loop. On native (GLFW) builds it polls GLFW events, calls the update callback, and yields with `runtime.Gosched()` each iteration until the window is closed; under `GOOS=js` it returns immediately (the browser event loop drives it). |
| `IsRunning() bool`  | Returns `true` if the window is still active (not closed).                                                                                                   |
| `Close() error`     | Closes the window. On native (GLFW) builds it destroys the GLFW window and terminates the GLFW library; under `GOOS=js` it detaches DOM event listeners and releases retained `js.Func` values. |

### Dimensions

| Method         | Description                                                                 |
| -------------- | --------------------------------------------------------------------------- |
| `Width() int`  | Current window client area width in pixels (framebuffer size on high-DPI).  |
| `Height() int` | Current window client area height in pixels (framebuffer size on high-DPI). |

### Surface

| Method                                        | Description                                                                                                                                   |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `SurfaceDescriptor() *wgpu.SurfaceDescriptor` | Returns a platform-appropriate WebGPU surface descriptor: on native (GLFW) builds from the GLFW window via `wgpuglfw`, under `GOOS=js` from the canvas (`&wgpu.SurfaceDescriptor{Canvas: ...}`). Returns `nil` if the window is not initialized. |

### Input Callbacks

All callbacks accept a function (or `nil` to disable):

| Method                       | Signature                 | Description                                        |
| ---------------------------- | ------------------------- | -------------------------------------------------- |
| `SetUpdateCallback`          | `func()`                  | Called each message loop iteration.                |
| `SetResizeCallback`          | `func(width, height int)` | Called on window resize with new pixel dimensions. |
| `SetScrollCallback`          | `func(delta float32)`     | Mouse scroll wheel (positive = up/zoom in).        |
| `SetKeyDownCallback`         | `func(keyCode uint32)`    | Key press or repeat.                               |
| `SetKeyUpCallback`           | `func(keyCode uint32)`    | Key release.                                       |
| `SetMiddleMouseDownCallback` | `func(x, y int32)`        | Middle mouse button press with cursor position.    |
| `SetMiddleMouseUpCallback`   | `func(x, y int32)`        | Middle mouse button release with cursor position.  |
| `SetMouseMoveCallback`       | `func(x, y int32)`        | Mouse cursor movement.                             |
| `SetCloseCallback`           | `func()`                  | Called when a window close is requested (native GLFW only: titlebar close or Escape). |

---

## GLFW Platform Layer

The platform layer lives in `window_glfw.go` and handles all GLFW-specific logic:

- **Window creation** — Disables OpenGL context (`glfw.NoAPI`) since WebGPU provides its own graphics API, creates the GLFW window, and registers all input callbacks.
- **High-DPI handling** — Uses `SetFramebufferSizeCallback` and `GetFramebufferSize` for pixel-accurate dimensions. On Retina/HiDPI displays, framebuffer size may differ from the requested window size.
- **Surface descriptor** — Uses the `wgpuglfw` bridge package for per-platform surface creation (Windows HWND, X11, Wayland, macOS Metal).
- **Message loop** — `glfw.PollEvents()` dispatches pending events without blocking.
- **Escape key** — Hardcoded to close the window via `SetShouldClose(true)` and invoke the close callback.
- **Close notification** — The GLFW close callback (`SetCloseCallback`) and the Escape key invoke `notifyClose()`, which calls the registered `Window` close callback.

### Dependencies

| Package                                                                                  | Purpose                            |
| ---------------------------------------------------------------------------------------- | ---------------------------------- |
| [`go-gl/glfw/v3.4/glfw`](https://pkg.go.dev/github.com/go-gl/glfw/v3.4/glfw)             | GLFW bindings for Go               |
| [`Carmen-Shannon/webgpu/wgpu`](https://pkg.go.dev/github.com/Carmen-Shannon/webgpu/wgpu)         | WebGPU types (`SurfaceDescriptor`) |
| [`Carmen-Shannon/webgpu/wgpuglfw`](https://pkg.go.dev/github.com/Carmen-Shannon/webgpu/wgpuglfw) | GLFW → WebGPU surface bridge       |

---

## Usage

```go
win := window.NewWindow(
    window.WithTitle("Oxy Engine"),
    window.WithWidth(1280),
    window.WithHeight(720),
)

win.SetResizeCallback(func(w, h int) {
    renderer.Resize(w, h)
})

win.SetUpdateCallback(func() {
    // raw window-side hook; the engine's tick/render loops do not run here
})

win.ProcessMessages() // native: blocks until the window is closed (under GOOS=js it returns immediately)
```

The Engine does not create the window — callers create it with `window.NewWindow(...)` and pass it via `engine.WithWindow(...)`; `NewEngine` (in `engine/engine_builder.go`, not `engine.go`) wires it into the engine loop. See the examples for full integration.

---

## Files

| File                | Purpose                                                                                      |
| ------------------- | -------------------------------------------------------------------------------------------- |
| `window.go`         | `Window` interface and exported method implementations (callback setters, `ProcessMessages`) |
| `window_impl.go`    | `platformBackend` interface, unexported `window` struct definition                           |
| `window_builder.go` | `WindowBuilderOption` type and 7 builder functions                                           |
| `window_glfw.go`    | GLFW platform layer (native builds only): window creation, input callbacks, surface descriptor, message polling |
| `window_js.go`      | Browser platform layer (`GOOS=js`): canvas window, DOM event handling, immediate-return `processMessages`, Escape sets `running` false, no close-callback wiring |
