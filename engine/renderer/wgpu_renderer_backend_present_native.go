//go:build !js

package renderer

import "github.com/Carmen-Shannon/webgpu/wgpu"

// Native builds render directly into the swapchain, whose sRGB format lets the
// GPU encode linear values to sRGB on write. No present pass is needed, so the
// js present hooks are no-ops. See wgpu_renderer_backend_present_js.go for the
// browser implementation.

// presentState exists on native builds only so the shared backend struct's
// presentState field has a type to reference. It is never instantiated on
// native builds: jsPresentCleanup keeps the field nil and the remaining js
// present hooks are no-ops.
type presentState struct{}

func (b *wgpuRendererBackendImpl) jsPresentConfigure(width, height int) {}

func (b *wgpuRendererBackendImpl) jsPresentTargets(swapchainView *wgpu.TextureView) (*wgpu.TextureView, *wgpu.TextureView) {
	return swapchainView, nil
}

func (b *wgpuRendererBackendImpl) jsPresentPass(encoder *wgpu.CommandEncoder, canvasView *wgpu.TextureView) {
}

func (b *wgpuRendererBackendImpl) jsPresentCleanup() {
	b.presentState = nil
}
