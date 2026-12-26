//go:build js

package renderer

import (
	_ "embed"

	"github.com/Carmen-Shannon/webgpu/wgpu"
)

// presentState holds the browser-only offscreen render target and fullscreen
// present pipeline. Browsers (Chrome, Firefox) do not support sRGB canvas
// context formats, so the GPU cannot encode linear values to sRGB on write the
// way native wgpu-native surfaces do. The frame renders into the offscreen
// target and a final fullscreen pass encodes linear -> sRGB while writing to
// the canvas. Nil on native builds (see wgpu_renderer_backend_present_native.go).
type presentState struct {
	offscreenView *wgpu.TextureView
	bindGroup     *wgpu.BindGroup
	pipeline      *wgpu.RenderPipeline
	width         int
	height        int
}

//go:embed assets/present-vert.wgsl
var presentVertexWGSL string

//go:embed assets/present-frag.wgsl
var presentFragmentWGSL string

// jsPresentConfigure builds or rebuilds the offscreen target and present
// pipeline for the given surface size. Called from ConfigureSurface at startup
// and on every resize. Caller holds b.mu.
func (b *wgpuRendererBackendImpl) jsPresentConfigure(width, height int) {
	if b.presentState != nil && b.presentState.width == width && b.presentState.height == height {
		return
	}

	format := *b.surfaceFormat

	offscreenTex := b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label:     "Present Offscreen Target",
		Usage:     wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding,
		Dimension: wgpu.TextureDimension2D,
		Size: wgpu.Extent3D{
			Width:              uint32(width),
			Height:             uint32(height),
			DepthOrArrayLayers: 1,
		},
		Format:        format,
		MipLevelCount: 1,
		SampleCount:   1,
	})
	offscreenView := offscreenTex.CreateView(nil)

	layout := b.device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{
		Label: "Present Bind Group Layout",
		Entries: []wgpu.BindGroupLayoutEntry{
			{
				Binding:    0,
				Visibility: wgpu.ShaderStageFragment,
				Texture: wgpu.TextureBindingLayout{
					SampleType:    wgpu.TextureSampleTypeFloat,
					ViewDimension: wgpu.TextureViewDimension2D,
					Multisampled:  false,
				},
			},
		},
	})

	// Firefox's wgpu-core exclusive-pipeline optimization rejects bind groups
	// whose layout object differs from the pipeline's. Share the same layout
	// object via an explicit pipeline layout, matching RegisterRenderPipeline.
	pipelineLayout := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            "Present Pipeline Layout",
		BindGroupLayouts: []*wgpu.BindGroupLayout{layout},
	})

	bindGroup := b.device.CreateBindGroup(&wgpu.BindGroupDescriptor{
		Label:  "Present Bind Group",
		Layout: layout,
		Entries: []wgpu.BindGroupEntry{
			{Binding: 0, TextureView: offscreenView},
		},
	})

	vs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label:      "Present Vertex Shader",
		WGSLSource: &wgpu.ShaderSourceWGSL{Code: presentVertexWGSL},
	})
	fs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label:      "Present Fragment Shader",
		WGSLSource: &wgpu.ShaderSourceWGSL{Code: presentFragmentWGSL},
	})

	pipeline := b.device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Label:  "Present Pipeline",
		Layout: pipelineLayout,
		Vertex: wgpu.VertexState{
			Module:     vs,
			EntryPoint: "vs_main",
		},
		Fragment: &wgpu.FragmentState{
			Module:     fs,
			EntryPoint: "fs_main",
			Targets: []wgpu.ColorTargetState{
				{Format: format, WriteMask: wgpu.ColorWriteMaskAll},
			},
		},
		Primitive: wgpu.PrimitiveState{
			Topology:  wgpu.PrimitiveTopologyTriangleList,
			FrontFace: wgpu.FrontFaceCCW,
			CullMode:  wgpu.CullModeNone,
		},
		Multisample: wgpu.MultisampleState{
			Count: 1,
			Mask:  0xFFFFFFFF,
		},
	})

	b.presentState = &presentState{
		offscreenView: offscreenView,
		bindGroup:     bindGroup,
		pipeline:      pipeline,
		width:         width,
		height:        height,
	}
}

// jsPresentTargets returns the attachment view the frame should render into
// and the canvas view the present pass will encode into. On browser builds the
// attachment is the offscreen target; the canvas view is stashed for the pass.
func (b *wgpuRendererBackendImpl) jsPresentTargets(swapchainView *wgpu.TextureView) (*wgpu.TextureView, *wgpu.TextureView) {
	if b.presentState == nil {
		return swapchainView, nil
	}
	return b.presentState.offscreenView, swapchainView
}

// jsPresentPass appends the fullscreen linear -> sRGB encode pass to the given
// command encoder, reading the offscreen target and writing the canvas view.
// Runs inside the same command encoder as the frame so FlushFrame keeps
// submitting a single batched buffer. Caller holds b.mu.
func (b *wgpuRendererBackendImpl) jsPresentPass(encoder *wgpu.CommandEncoder, canvasView *wgpu.TextureView) {
	if b.presentState == nil || canvasView == nil {
		return
	}

	pass := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{
			{
				View:       canvasView,
				LoadOp:     wgpu.LoadOpClear,
				StoreOp:    wgpu.StoreOpStore,
				ClearValue: wgpu.Color{R: 0.0, G: 0.0, B: 0.0, A: 1.0},
			},
		},
	})
	pass.SetPipeline(b.presentState.pipeline)
	pass.SetBindGroup(0, b.presentState.bindGroup, nil)
	pass.Draw(3, 1, 0, 0)
	pass.End()
}

// jsPresentCleanup drops per-frame canvas view references. wgpu js releases are
// no-ops; clearing the fields keeps state tidy between frames.
func (b *wgpuRendererBackendImpl) jsPresentCleanup() {
	b.framePresentView = nil
	b.compositionPresentView = nil
}
