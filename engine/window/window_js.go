//go:build js

package window

import (
	"fmt"
	"math"
	"sync"
	"syscall/js"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
)

// jsWindow holds the browser-specific window state for GOOS=js GOARCH=wasm builds.
// The HTML canvas element doubles as both the window surface and the WebGPU surface.
// See https://pkg.go.dev/syscall/js for the browser interop package used here.
type jsWindow struct {
	parent  *window
	canvas  js.Value
	running bool
	// listeners records each registered event listener (target, type, and the
	// js.Func wrapping its callback) so close can detach and release all of them.
	listeners []listenerRecord
	// resizeObserver tracks the canvas element's own laid-out size so an embedded
	// viewport resizes with its container rather than with the whole window.
	resizeObserver   js.Value
	resizeObserverFn js.Func
	// eventQueue serializes engine callbacks on a dedicated goroutine so DOM
	// listeners can return to JavaScript immediately. A js.FuncOf callback
	// blocks the browser event loop until it returns, so running engine work
	// inline would deadlock any async browser API (e.g. fetch) it awaits.
	eventMu    sync.Mutex
	eventCond  *sync.Cond
	eventQueue []func()
}

// listenerRecord pairs a registered js.Func with the DOM event it was attached to.
type listenerRecord struct {
	target    js.Value
	eventType string
	fn        js.Func
}

// compile-time check that jsWindow satisfies the platformBackend contract.
var _ platformBackend = &jsWindow{}

// once guards the lazy initialization of the browserKeyCodes table.
var once sync.Once

// browserKeyCodes maps DOM KeyboardEvent.code strings to the engine's GLFW-compatible
// virtual key codes defined in the common package.
// See https://developer.mozilla.org/docs/Web/API/KeyboardEvent/code
var browserKeyCodes map[string]uint32

// initKeyCodes builds the code-to-keycode mapping table on first use.
func initKeyCodes() {
	browserKeyCodes = map[string]uint32{
		"KeyW":         common.KeyW,
		"KeyA":         common.KeyA,
		"KeyS":         common.KeyS,
		"KeyD":         common.KeyD,
		"KeyQ":         common.KeyQ,
		"KeyE":         common.KeyE,
		"KeyB":         common.KeyB,
		"KeyC":         common.KeyC,
		"KeyF":         common.KeyF,
		"KeyG":         common.KeyG,
		"KeyH":         common.KeyH,
		"KeyI":         common.KeyI,
		"KeyJ":         common.KeyJ,
		"KeyK":         common.KeyK,
		"KeyL":         common.KeyL,
		"KeyM":         common.KeyM,
		"KeyN":         common.KeyN,
		"KeyO":         common.KeyO,
		"KeyP":         common.KeyP,
		"KeyR":         common.KeyR,
		"KeyT":         common.KeyT,
		"KeyU":         common.KeyU,
		"KeyV":         common.KeyV,
		"KeyX":         common.KeyX,
		"KeyY":         common.KeyY,
		"KeyZ":         common.KeyZ,
		"Space":        common.KeySpace,
		"Escape":       common.KeyEsc,
		"Tab":          common.KeyTab,
		"Backspace":    common.KeyBackspace,
		"ArrowRight":   common.KeyRight,
		"ArrowLeft":    common.KeyLeft,
		"ArrowDown":    common.KeyDown,
		"ArrowUp":      common.KeyUp,
		"ShiftLeft":    common.KeyLeftShift,
		"ControlLeft":  common.KeyLeftCtrl,
		"AltLeft":      common.KeyLeftAlt,
		"ShiftRight":   common.KeyRightShift,
		"ControlRight": common.KeyRightCtrl,
		"AltRight":     common.KeyRightAlt,
		"Digit0":       common.Key0,
		"Digit1":       common.Key1,
		"Digit2":       common.Key2,
		"Digit3":       common.Key3,
		"Digit4":       common.Key4,
		"Digit5":       common.Key5,
		"Digit6":       common.Key6,
		"Digit7":       common.Key7,
		"Digit8":       common.Key8,
		"Digit9":       common.Key9,
		"F1":           common.KeyF1,
		"F2":           common.KeyF2,
		"F3":           common.KeyF3,
		"F4":           common.KeyF4,
		"F5":           common.KeyF5,
		"F6":           common.KeyF6,
		"F7":           common.KeyF7,
		"F8":           common.KeyF8,
		"F9":           common.KeyF9,
		"F10":          common.KeyF10,
		"F11":          common.KeyF11,
		"F12":          common.KeyF12,
	}
}

// newPlatformWindow creates the browser canvas window with input callbacks and
// returns it as a platformBackend.
//
// The canvas element with id "oxy" must already exist in the document: the host
// page owns the viewport and the engine only binds to it. A missing element is
// reported as an error rather than silently creating a fallback canvas.
//
// Parameters:
//   - w: *window the window implementation receiving event callbacks
//
// Returns:
//   - platformBackend: the browser backend driving the canvas surface
//   - error: error if the "oxy" canvas element is missing
func newPlatformWindow(w *window) (platformBackend, error) {
	once.Do(initKeyCodes)

	document := js.Global().Get("document")
	canvas := document.Call("getElementById", "oxy")
	if !canvas.Truthy() {
		return nil, fmt.Errorf("no <canvas id=\"oxy\"> element found in the document; add one before starting the wasm module")
	}

	jw := &jsWindow{
		parent:  w,
		canvas:  canvas,
		running: true,
	}

	jw.eventCond = sync.NewCond(&jw.eventMu)
	go jw.runEvents()

	// applyCanvasSize synchronizes the canvas drawing buffer with the element's
	// laid-out CSS size multiplied by the device pixel ratio. It runs once at
	// startup and then on every ResizeObserver notification, so an embedded
	// viewport tracks its own container instead of the whole window.
	applyCanvasSize := func() {
		rect := canvas.Call("getBoundingClientRect")
		dpr := js.Global().Get("devicePixelRatio")
		scale := 1.0
		if dpr.Truthy() {
			scale = dpr.Float()
		}

		width := int(math.Round(rect.Get("width").Float() * scale))
		height := int(math.Round(rect.Get("height").Float() * scale))
		if width <= 0 || height <= 0 {
			return
		}

		canvas.Set("width", width)
		canvas.Set("height", height)

		w.width = width
		w.height = height
		if cb := w.onResize; cb != nil {
			jw.dispatch(func() { cb(width, height) })
		}
	}

	applyCanvasSize()

	jw.resizeObserverFn = js.FuncOf(func(_ js.Value, _ []js.Value) any {
		applyCanvasSize()
		return nil
	})
	jw.resizeObserver = js.Global().Get("ResizeObserver").New(jw.resizeObserverFn)
	jw.resizeObserver.Call("observe", canvas)

	addListener := func(target js.Value, eventType string, fn js.Func) {
		target.Call("addEventListener", eventType, fn)
		jw.listeners = append(jw.listeners, listenerRecord{
			target:    target,
			eventType: eventType,
			fn:        fn,
		})
	}

	addListener(canvas, "keydown", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		code := event.Get("code").String()
		key := keyCodeFor(code)

		if key == common.KeyEsc {
			jw.running = false
		}
		if keyNeedsPreventDefault(code) {
			event.Call("preventDefault")
		}
		if cb := w.onKeyDown; cb != nil {
			jw.dispatch(func() { cb(key) })
		}
		return nil
	}))

	addListener(canvas, "keyup", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		code := event.Get("code").String()
		if keyNeedsPreventDefault(code) {
			event.Call("preventDefault")
		}
		if cb := w.onKeyUp; cb != nil {
			key := keyCodeFor(code)
			jw.dispatch(func() { cb(key) })
		}
		return nil
	}))

	addListener(canvas, "wheel", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		// Browser wheel deltas depend on deltaMode and browser:
		//   0 = pixels (Chrome: ±100 per notch), 1 = lines (Firefox: ±3 per notch),
		//   2 = pages. The engine's onScroll contract follows GLFW semantics of
		//   ~±1 per notch, so normalize to that scale before forwarding.
		//   Browser deltaY is negative when scrolling up; onScroll positive means
		//   up (GLFW semantics), so negate.
		deltaY := event.Get("deltaY").Float()
		var delta float64
		switch event.Get("deltaMode").Int() {
		case 0: // DOM_DELTA_PIXEL
			delta = deltaY / 100
		case 1: // DOM_DELTA_LINE
			delta = deltaY / 3
		default: // DOM_DELTA_PAGE
			delta = deltaY
		}
		if cb := w.onScroll; cb != nil {
			d := float32(-delta)
			jw.dispatch(func() { cb(d) })
		}
		event.Call("preventDefault")
		return nil
	}))

	addListener(canvas, "mousedown", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		canvas.Call("focus")
		if event.Get("button").Int() == 1 {
			x, y := canvasRelativeCoords(canvas, event)
			if cb := w.onMiddleMouseDown; cb != nil {
				jw.dispatch(func() { cb(x, y) })
			}
			// Block the browser's middle-click autoscroll behavior.
			event.Call("preventDefault")
		}
		return nil
	}))

	addListener(canvas, "mouseup", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		if event.Get("button").Int() == 1 {
			x, y := canvasRelativeCoords(canvas, event)
			if cb := w.onMiddleMouseUp; cb != nil {
				jw.dispatch(func() { cb(x, y) })
			}
			event.Call("preventDefault")
		}
		return nil
	}))

	addListener(canvas, "mousemove", js.FuncOf(func(_ js.Value, args []js.Value) any {
		event := args[0]
		if cb := w.onMouseMove; cb != nil {
			x, y := canvasRelativeCoords(canvas, event)
			jw.dispatch(func() { cb(x, y) })
		}
		return nil
	}))

	return jw, nil
}

// dispatch queues fn for serial execution on the window's event goroutine.
//
// Parameters:
//   - fn: the callback to run on the event goroutine
func (jw *jsWindow) dispatch(fn func()) {
	jw.eventMu.Lock()
	jw.eventQueue = append(jw.eventQueue, fn)
	jw.eventCond.Signal()
	jw.eventMu.Unlock()
}

// runEvents executes queued engine callbacks serially, preserving DOM event order.
func (jw *jsWindow) runEvents() {
	for {
		jw.eventMu.Lock()
		for len(jw.eventQueue) == 0 {
			jw.eventCond.Wait()
		}
		fn := jw.eventQueue[0]
		jw.eventQueue[0] = nil
		jw.eventQueue = jw.eventQueue[1:]
		jw.eventMu.Unlock()
		fn()
	}
}

// isRunning reports whether the browser window is still running.
//
// Returns:
//   - bool: true while the window has not been closed
func (jw *jsWindow) isRunning() bool {
	return jw.running
}

// processMessages returns false because the browser drives its own event loop.
// There are no queued window messages to poll on the web platform; returning
// false makes ProcessMessages return immediately instead of spinning. The
// requestAnimationFrame-driven loop is a separate blocker and out of scope here.
//
// Returns:
//   - bool: always false on the browser
func (jw *jsWindow) processMessages() bool {
	return false
}

// surfaceDescriptor returns the WebGPU surface descriptor for the browser canvas.
// See https://pkg.go.dev/github.com/Carmen-Shannon/webgpu/wgpu#SurfaceDescriptor
//
// Returns:
//   - *wgpu.SurfaceDescriptor: descriptor carrying the HTML canvas element
func (jw *jsWindow) surfaceDescriptor() *wgpu.SurfaceDescriptor {
	return &wgpu.SurfaceDescriptor{
		Canvas: jw.canvas,
	}
}

// close tears down the browser window by detaching every registered event
// listener and releasing all retained js.Func values.
//
// Returns:
//   - error: error if one occurs (always nil on the browser)
func (jw *jsWindow) close() error {
	jw.running = false

	if jw.resizeObserver.Truthy() {
		jw.resizeObserver.Call("disconnect")
	}
	jw.resizeObserverFn.Release()

	for _, rec := range jw.listeners {
		rec.target.Call("removeEventListener", rec.eventType, rec.fn)
	}
	for _, rec := range jw.listeners {
		rec.fn.Release()
	}
	jw.listeners = nil

	return nil
}

// canvasRelativeCoords converts an event's client-space position into
// canvas-relative integer coordinates for the engine callbacks.
//
// Parameters:
//   - canvas: js.Value the canvas element to compute coordinates against
//   - event: js.Value the mouse event carrying clientX and clientY
//
// Returns:
//   - int32: x coordinate relative to the canvas left edge
//   - int32: y coordinate relative to the canvas top edge
func canvasRelativeCoords(canvas js.Value, event js.Value) (int32, int32) {
	rect := canvas.Call("getBoundingClientRect")
	x := event.Get("clientX").Float() - rect.Get("left").Float()
	y := event.Get("clientY").Float() - rect.Get("top").Float()
	return int32(x), int32(y)
}

// keyCodeFor looks up the engine virtual key code for a DOM KeyboardEvent.code
// string, returning 0 for codes the engine does not consume.
//
// Parameters:
//   - code: string the KeyboardEvent.code value to map
//
// Returns:
//   - uint32: the GLFW-compatible virtual key code, or 0 if unmapped
func keyCodeFor(code string) uint32 {
	if key, ok := browserKeyCodes[code]; ok {
		return key
	}
	return 0
}

// keyNeedsPreventDefault reports whether a key event should suppress the
// browser's default action (page scroll, tab focus, fullscreen, back navigation).
//
// Parameters:
//   - code: string the KeyboardEvent.code value to check
//
// Returns:
//   - bool: true when the default browser action must be prevented
func keyNeedsPreventDefault(code string) bool {
	switch code {
	case "Space", "Tab", "Escape",
		"ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp",
		"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12":
		return true
	}
	return false
}
