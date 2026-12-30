package window

import (
	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
)

// platformBackend abstracts the platform-specific windowing operations.
// Implemented by glfwWindow for production; replaced by a fake in tests.
type platformBackend interface {
	isRunning() bool
	processMessages() bool
	surfaceDescriptor() *wgpu.SurfaceDescriptor
	close() error
}

// window is the implementation of the Window interface.
// Holds window configuration, GLFW state, and event callbacks.
type window struct {
	common.DelegateImpl[Window]

	// title is the window title displayed in the title bar.
	title string

	// maxWidth is the maximum allowed window width during resize.
	maxWidth int

	// maxHeight is the maximum allowed window height during resize.
	maxHeight int

	// minWidth is the minimum allowed window width during resize.
	minWidth int

	// minHeight is the minimum allowed window height during resize.
	minHeight int

	// width is the current window client area width in pixels.
	width int

	// height is the current window client area height in pixels.
	height int

	// initialWidth is the window client area width at creation time.
	initialWidth int

	// initialHeight is the window client area height at creation time.
	initialHeight int

	// backend is the platform-specific windowing backend.
	backend platformBackend

	// onUpdate is called each iteration of the message loop (if set).
	onUpdate func()

	// onResize is called when the window is resized.
	onResize func(width, height int)

	// onScroll is called for mouse wheel events.
	// Positive delta = scroll up (zoom in), negative = scroll down (zoom out).
	onScroll func(delta float32)

	// onKeyDown is called when a key is pressed.
	onKeyDown func(keyCode uint32)

	// onKeyUp is called when a key is released.
	onKeyUp func(keyCode uint32)

	// onMiddleMouseDown is called when the middle mouse button is pressed.
	onMiddleMouseDown func(x, y int32)

	// onMiddleMouseUp is called when the middle mouse button is released.
	onMiddleMouseUp func(x, y int32)

	// onMouseMove is called when the mouse moves within the window.
	onMouseMove func(x, y int32)

	// onClose is called when a window close is requested.
	onClose func()
}

func (w *window) Snapshot() map[string]any {
	callbacks := map[string]bool{
		"hasUpdateCallback":          w.onUpdate != nil,
		"hasResizeCallback":          w.onResize != nil,
		"hasScrollCallback":          w.onScroll != nil,
		"hasKeyDownCallback":         w.onKeyDown != nil,
		"hasKeyUpCallback":           w.onKeyUp != nil,
		"hasMiddleMouseDownCallback": w.onMiddleMouseDown != nil,
		"hasMiddleMouseUpCallback":   w.onMiddleMouseUp != nil,
		"hasMouseMoveCallback":       w.onMouseMove != nil,
		"hasCloseCallback":           w.onClose != nil,
	}

	return map[string]any{
		"title":         w.title,
		"width":         w.width,
		"height":        w.height,
		"initialWidth":  w.initialWidth,
		"initialHeight": w.initialHeight,
		"minWidth":      w.minWidth,
		"minHeight":     w.minHeight,
		"maxWidth":      w.maxWidth,
		"maxHeight":     w.maxHeight,
		"callbacks":     callbacks,
	}
}

// notifyClose invokes the onClose callback if one is registered.
func (w *window) notifyClose() {
	if w.onClose != nil {
		w.onClose()
	}
}
