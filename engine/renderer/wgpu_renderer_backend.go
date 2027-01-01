package renderer

import (
	"errors"
	"fmt"
	"runtime"
	"sort"
	"sync"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
)

type wgpuRendererBackendImpl struct {
	mu     *sync.Mutex
	device *wgpu.Device
	queue  *wgpu.Queue

	instance *wgpu.Instance
	adapter  *wgpu.Adapter
	surface  *wgpu.Surface

	surfaceFormat        *wgpu.TextureFormat
	renderTargetFormat   *wgpu.TextureFormat // defaults to surfaceFormat; overridden to RGBA16Float when composition is active
	msaaTextureView      *wgpu.TextureView
	depthTextureView     *wgpu.TextureView
	renderPassDescriptor *wgpu.RenderPassDescriptor

	presentMode wgpu.PresentMode // defaults to PresentModeImmediate (Uncapped)
	sampleCount MSAASampleCount  // MSAA sample count for the main render pass

	// Frame state for batched rendering across multiple draw calls
	frameEncoder *wgpu.CommandEncoder
	framePass    *wgpu.RenderPassEncoder
	frameSurface *wgpu.Texture
	frameView    *wgpu.TextureView

	// HDR frame attachment views retained so the fluid refraction snapshot can
	// end the opaque HDR pass, copy HDR color/depth, and resume the pass with
	// LoadOpLoad.
	hdrColorView   *wgpu.TextureView
	hdrResolveView *wgpu.TextureView
	hdrDepthView   *wgpu.TextureView
	hdrSampleCount uint32

	// Fluid refraction fallback views: 1×1 color and depth textures bound when
	// the resolution-sized fluid refraction snapshots are not yet available.
	fluidFallbackColorTex  *wgpu.Texture
	fluidFallbackColorView *wgpu.TextureView
	fluidFallbackDepthTex  *wgpu.Texture
	fluidFallbackDepthView *wgpu.TextureView

	// Compute frame state for batching all compute dispatches into a single GPU submission.
	// computeFrameDepth tracks nested Begin/End pairs so that multiple Prepare* methods
	// can share a single encoder when the engine wraps them in an outer Begin/End.
	computeFrameEncoder *wgpu.CommandEncoder
	computeFrameDepth   int

	// Geometry pre-pass state for merging shadow and G-Buffer render passes
	// into a single command encoder and GPU submission. geometryFrameDepth
	// tracks nested Begin/End pairs so BeginShadowFrame and BeginGBufferFrame
	// can share the encoder when wrapped in an outer BeginGeometryFrame.
	geometryFrameEncoder *wgpu.CommandEncoder
	geometryFrameDepth   int

	// Shadow pass state for rendering depth-only passes from a light's perspective.
	// Shadow passes use their own command encoder, a Depth32Float texture (no color),
	// sample count 1 (no MSAA), and front-face culling to reduce self-shadowing.
	// When a geometry frame is active, shadowFrameEncoder aliases geometryFrameEncoder.
	shadowFrameEncoder *wgpu.CommandEncoder
	shadowPass         *wgpu.RenderPassEncoder

	// G-Buffer pass state for rendering the geometry pre-pass that outputs
	// normals and albedo to multiple render targets (MRT).
	// The G-Buffer pass uses its own command encoder, sample count 1, and
	// produces textures consumed by screen-space effects (SSAO, SSR).
	// When a geometry frame is active, gbufferFrameEncoder aliases geometryFrameEncoder.
	gbufferFrameEncoder *wgpu.CommandEncoder
	gbufferPass         *wgpu.RenderPassEncoder
	gbufferNormView     *wgpu.TextureView
	gbufferAlbedoView   *wgpu.TextureView
	gbufferDepthView    *wgpu.TextureView

	// Composition pass state for the fullscreen tone mapping / compositing pass
	// that reads the HDR lit texture and optional SSR texture, then renders the
	// final LDR result to the swapchain.
	compositionFrameEncoder *wgpu.CommandEncoder
	compositionPass         *wgpu.RenderPassEncoder
	compositionSurface      *wgpu.Texture
	compositionView         *wgpu.TextureView

	// Browser (js/wasm) present pass state: the frame renders into an offscreen
	// target and a fullscreen linear->sRGB pass encodes it to the canvas before
	// present. presentState is nil on native builds; framePresentView and
	// compositionPresentView hold the per-frame canvas views to encode into.
	presentState           *presentState
	framePresentView       *wgpu.TextureView
	compositionPresentView *wgpu.TextureView

	pendingCommandBuffers []*wgpu.CommandBuffer

	maxTextureDimension2D uint32

	// GPU timestamp query state. timestampEnabled is false when the adapter does not
	// support FeatureNameTimestampQuery; all timestamp code is gated behind this flag.
	timestampQuerySet      *wgpu.QuerySet
	timestampResolveBuffer *wgpu.Buffer
	timestampSlotCount     int
	timestampEnabled       bool

	// computeFrameCount tracks the current invocation of BeginComputeFrame within a
	// frame, reset to 0 in FlushFrame. Used to route WriteTimestamp to the correct slot.
	computeFrameCount int

	// isHDRFrame is set true by BeginHDRFrame and false by BeginFrame so that
	// EndFrame knows whether to write the HDR end timestamp (slot 7).
	isHDRFrame bool

	// Frames-in-flight control
	frameInFlightCount int
	currentFrameSlot   int
	slotSubmitIndex    [2]wgpu.SubmissionIndex
	slotSubmitValid    [2]bool

	// gpuSerializedProfiling, when true, causes each End*Frame call to submit its command
	// buffer immediately and poll for GPU completion. Allows the CPU profiler to measure
	// actual GPU execution time. For diagnostic use only.
	gpuSerializedProfiling bool
}

type wgpuRendererBackend interface {
	// ConfigureSurface is a wrapper for boilerplate logic required when calling ConfigureSurface on a surface.
	// This is required when the surface size changes, such as when the window is resized.
	//
	// Parameters:
	//   - width: the new width of the surface in pixels
	//   - height: the new height of the surface in pixels
	ConfigureSurface(width, height int)

	// SetPresentMode sets the surface present mode which controls how frames are delivered to the display.
	//
	// Parameters:
	//   - mode: the PresentMode to use (VSync, Uncapped, or TripleBuffered)
	SetPresentMode(mode PresentMode)

	// BeginComputeFrame creates a single command encoder for batching all compute dispatches
	// within a frame into one GPU submission. Must be paired with EndComputeFrame after all
	// DispatchComputeBatch calls for the frame.
	BeginComputeFrame()

	// EndComputeFrame finishes the batched compute command encoder and submits the resulting
	// command buffer to the GPU queue. Must be called after BeginComputeFrame and all
	// DispatchComputeBatch calls for the frame.
	EndComputeFrame()

	// DispatchComputeBatch encodes all entries into a single compute pass.
	DispatchComputeBatch(dispatches []ComputeDispatchEntry)

	// RegisterRenderPipeline is a high-level function that creates a render pipeline based on the provided pipeline.
	// It handles creating the shader module, pipeline layout, and render pipeline based on the pipeline's configuration.
	//
	// Parameters:
	//   - p: the pipeline object containing the source code and configuration for the pipeline
	//
	// Returns:
	//   - error: an error if the pipeline could not be created, otherwise nil
	RegisterRenderPipeline(p pipeline.Pipeline) error

	// RegisterComputePipeline is a high-level function that creates a compute pipeline based on the provided pipeline.
	// It handles creating the shader module and compute pipeline based on the pipeline's configuration.
	//
	// Parameters:
	//   - p: the pipeline object containing the source code and configuration for the pipeline
	//
	// Returns:
	//   - error: an error if the pipeline could not be created, otherwise nil
	RegisterComputePipeline(p pipeline.Pipeline) error

	// InitMeshBuffers inits the vertex and index buffers for a mesh based on the provided vertex and index data, and stores them on the given BindGroupProvider.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created vertex and index buffers on
	//   - vertexData: the raw vertex data bytes to upload to the GPU
	//   - indexData: the raw index data bytes to upload to the GPU
	//   - indexCount: the number of indices represented in the indexData, used for draw calls
	//
	// Returns:
	//   - error: an error if the buffers could not be created or initialized, otherwise nil
	InitMeshBuffers(provider bind_group_provider.BindGroupProvider, vertexData, indexData []byte, indexCount int) error

	// InitBindGroup is a high-level function that creates GPU buffers and a bind group based on a BindGroupProvider's layout entries.
	// It handles creating the necessary GPU resources and storing them back on the provider for later use.
	// Any previous bind-group handle on the provider is released and replaced; buffers, textures, samplers,
	// and the bind group layout are retained.
	//
	// Parameters:
	//   - provider: the BindGroupProvider describing the layout entries and storage for the bind group
	//   - descriptor: the BindGroupLayoutDescriptor describing the layout of the bind group
	//   - bufferUsageOverrides: a map of binding indices to buffer usage flags, allowing customization of buffer usage
	//   - bufferSizeOverrides: a map of binding indices to buffer sizes, allowing customization of buffer sizes
	//
	// Returns:
	//   - error: an error if the bind group could not be initialized, otherwise nil
	InitBindGroup(provider bind_group_provider.BindGroupProvider, descriptor wgpu.BindGroupLayoutDescriptor, bufferUsageOverrides map[int]wgpu.BufferUsage, bufferSizeOverrides map[int]uint64) error

	// InitTextureView creates a GPU texture and texture view based on the provided staging data, and stores the view on the given BindGroupProvider.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created texture view on
	//   - bindingKey: the integer key identifying the bind group layout entry for this texture
	//   - stagingData: the TextureStagingData containing the raw texture data and metadata for creating the texture
	//
	// Returns:
	//   - error: an error if the texture view could not be created or initialized, otherwise nil
	InitTextureView(provider bind_group_provider.BindGroupProvider, bindingKey int, stagingData common.TextureStagingData) error

	// InitSampler creates a GPU sampler based on the provided staging data, and stores it on the given BindGroupProvider.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created sampler on
	//   - bindingKey: the integer key identifying the bind group layout entry for this sampler
	//   - stagingData: the SamplerStagingData containing the configuration for creating the sampler
	//
	// Returns:
	//   - error: an error if the sampler could not be created or initialized, otherwise nil
	InitSampler(provider bind_group_provider.BindGroupProvider, bindingKey int, samplerStagingData common.SamplerStagingData) error

	// CreateBuffer creates a GPU buffer with the specified label, size, and usage flags.
	// This is a low-level operation for creating buffers outside of BindGroupProviders,
	// such as staging buffers for GPU→CPU readback.
	//
	// Parameters:
	//   - label: a debug label for the buffer
	//   - size: the buffer size in bytes
	//   - usage: the buffer usage flags (e.g. MapRead | CopyDst for staging)
	//
	// Returns:
	//   - *wgpu.Buffer: the created GPU buffer
	CreateBuffer(label string, size uint64, usage wgpu.BufferUsage) *wgpu.Buffer

	// WriteRawBuffer writes data directly to a GPU buffer at the given byte offset
	// using the device queue. This bypasses the BindGroupProvider lookup and is
	// useful for updating standalone buffers not yet associated with any provider.
	//
	// Parameters:
	//   - buf: the GPU buffer to write to
	//   - offset: byte offset within the buffer
	//   - data: the raw bytes to upload
	WriteRawBuffer(buf *wgpu.Buffer, offset uint64, data []byte)

	// CopyBufferToBuffer encodes a buffer-to-buffer copy on the current compute frame encoder.
	// Must be called between BeginComputeFrame and EndComputeFrame, outside of any compute pass.
	//
	// Parameters:
	//   - src: the source buffer to copy from
	//   - dst: the destination buffer to copy to
	//   - srcOffset: byte offset in the source buffer
	//   - dstOffset: byte offset in the destination buffer
	//   - size: the number of bytes to copy
	CopyBufferToBuffer(src, dst *wgpu.Buffer, srcOffset, dstOffset, size uint64)

	// ReadMappedBuffer synchronously maps a buffer for reading, copies the data into a new
	// byte slice, and unmaps the buffer. Blocks via Device.Poll until the mapping completes.
	// The buffer must have been created with BufferUsageMapRead and the GPU work that wrote
	// to it must have been submitted before this call.
	//
	// Parameters:
	//   - buf: the buffer to map and read (must have MapRead usage)
	//   - offset: byte offset to start reading from
	//   - size: number of bytes to read
	//
	// Returns:
	//   - []byte: a copy of the mapped buffer data
	//   - error: an error if mapping fails
	ReadMappedBuffer(buf *wgpu.Buffer, offset, size uint64) ([]byte, error)

	// WriteBuffers writes all staged buffer writes to the GPU queue.
	// Each BufferWrite targets a specific buffer on a BindGroupProvider at a given binding and offset.
	//
	// Parameters:
	//   - writes: a slice of BufferWrite structs describing the data to write
	WriteBuffers(writes []bind_group_provider.BufferWrite)

	// WriteTexture queues a data upload to a GPU texture region. Wraps
	// wgpu.Queue.WriteTexture for raw texture writes (e.g. noise data).
	//
	// Parameters:
	//   - tex: the destination texture
	//   - data: the raw byte data to write
	//   - width: the width of the region in texels
	//   - height: the height of the region in texels
	//   - bytesPerRow: the stride in bytes between consecutive rows
	WriteTexture(tex *wgpu.Texture, data []byte, width, height, bytesPerRow uint32)

	// BeginFrame acquires the next swapchain texture, creates a command encoder, and begins
	// the main render pass. Must be paired with EndFrame after all DrawCall invocations.
	//
	// Returns:
	//   - error: an error if the swapchain texture could not be acquired
	BeginFrame() error

	// DrawCall encodes a single instanced draw command within the current render pass started by BeginFrame.
	// Multiple DrawCall invocations can be made between BeginFrame and EndFrame.
	//
	// Parameters:
	//   - p: the cached Pipeline containing the render pipeline to use
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - instanceCount: the number of instances to draw
	//   - bindGroups: a slice of BindGroupProviders whose BindGroups will be set on the render pass
	DrawCall(p pipeline.Pipeline, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider)

	// DrawCallIndirect encodes a single indirect instanced draw command within the current render pass.
	// The instance count is read from the indirectBuffer on the GPU, allowing the compute shader to
	// control how many instances are drawn without CPU readback.
	//
	// Parameters:
	//   - p: the cached Pipeline containing the render pipeline to use
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - indirectBuffer: the GPU buffer containing DrawIndexedIndirect arguments (20 bytes)
	//   - bindGroups: a slice of BindGroupProviders whose BindGroups will be set on the render pass
	DrawCallIndirect(p pipeline.Pipeline, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider)

	// EndFrame ends the current render pass and submits the command buffer to the GPU.
	// Does not present the surface — call Present() after EndFrame to display the frame.
	// Must be called after BeginFrame and all DrawCall invocations.
	EndFrame()

	// Present presents the surface to the display and releases the swapchain texture.
	// Must be called once per frame after EndFrame.
	Present()

	// BeginGeometryFrame opens a shared command encoder that merges shadow and G-Buffer
	// render passes into a single GPU submission, reducing per-frame driver overhead.
	// Uses reference counting so nested Begin/End pairs are safe. Must be paired with
	// EndGeometryFrame after all shadow and G-Buffer passes.
	BeginGeometryFrame()

	// EndGeometryFrame decrements the geometry frame reference count and, when it
	// reaches zero, finishes the shared command encoder and submits the resulting
	// command buffer to the GPU queue.
	EndGeometryFrame()

	// BeginShadowFrame creates a command encoder for batching all shadow depth passes
	// within a frame. Must be paired with EndShadowFrame after all shadow passes.
	// When a geometry frame is active, the shadow encoder aliases the shared geometry
	// encoder and EndShadowFrame becomes a no-op.
	BeginShadowFrame()

	// ShadowDrawCall encodes a single instanced draw command within the current shadow pass.
	//
	// Parameters:
	//   - p: the cached shadow Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - instanceCount: the number of instances to draw
	//   - bindGroups: bind group providers for the shadow pass (shadow uniform + instance buffer)
	ShadowDrawCall(p pipeline.Pipeline, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider)

	// ShadowDrawCallIndirect encodes a single indirect instanced draw command within the
	// current shadow pass. The instance count is read from the indirectBuffer on the GPU.
	//
	// Parameters:
	//   - p: the cached shadow Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - indirectBuffer: the GPU buffer containing DrawIndexedIndirect arguments
	//   - bindGroups: bind group providers for the shadow pass
	ShadowDrawCallIndirect(p pipeline.Pipeline, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider)

	// EndShadowFrame finishes the shadow command encoder and submits to the GPU queue.
	// When a geometry frame is active, this is a no-op (the geometry frame handles submission).
	EndShadowFrame()

	// CreateShadowDepthTexture creates a Depth32Float shadow atlas texture and its
	// texture view for depth-only shadow rendering. No color attachment or scratch
	// texture is needed — PCF samples directly from the depth map.
	//
	// Parameters:
	//   - width: atlas width in texels (cascadeCount × resolution)
	//   - height: atlas height in texels (resolution)
	//
	// Returns:
	//   - depthView: texture view for the shadow depth atlas
	//   - depthTex: the underlying depth atlas texture
	CreateShadowDepthTexture(width, height int) (depthView *wgpu.TextureView, depthTex *wgpu.Texture)

	// CreateComparisonSampler creates a sampler_comparison for PCF shadow lookups.
	// Uses LessEqual compare function with ClampToEdge addressing.
	//
	// Returns:
	//   - *wgpu.Sampler: the comparison sampler
	CreateComparisonSampler() *wgpu.Sampler

	// CreateLinearSampler creates a standard linear filtering sampler for
	// post-processing passes (SSAO, SSR, composition).
	//
	// Returns:
	//   - *wgpu.Sampler: the linear sampler
	CreateLinearSampler() *wgpu.Sampler

	// RegisterShadowDepthPipeline creates a depth-only render pipeline for shadow map
	// generation. There is no fragment shader and no color target.
	// The hardware rasterizer writes depth directly to the Depth32Float attachment.
	// Includes hardware depth bias to reduce shadow acne.
	//
	// Parameters:
	//   - p: the pipeline object containing only the shadow vertex shader
	//
	// Returns:
	//   - error: an error if pipeline creation fails
	RegisterShadowDepthPipeline(p pipeline.Pipeline) error

	// BeginShadowAtlasPass opens a single depth-only render pass targeting the full
	// atlas texture, clearing depth to 1.0 via LoadOpClear. All tiles for this atlas
	// share one render pass encoder.
	BeginShadowAtlasPass(depthView *wgpu.TextureView)

	// SetShadowViewport sets the viewport and scissor rect on the currently-open
	// shadow atlas render pass, constraining rasterization to the specified tile region.
	SetShadowViewport(x, y, width, height uint32)

	// EndShadowAtlasPass closes the shadow atlas render pass opened by BeginShadowAtlasPass.
	EndShadowAtlasPass()

	// BeginGBufferFrame creates a command encoder for batching G-Buffer geometry
	// pre-pass draw calls into a single GPU submission. Must be paired with
	// EndGBufferFrame after all G-Buffer passes. When a geometry frame is active,
	// the G-Buffer encoder aliases the shared geometry encoder and EndGBufferFrame
	// becomes a no-op.
	BeginGBufferFrame()

	// BeginGBufferPass starts an MRT render pass targeting the G-Buffer textures:
	// normal (RGBA16Float), albedo (RGBA8Unorm), and depth (Depth24Plus).
	// World-space position is reconstructed from depth at read time by compute
	// shaders, so no position MRT is needed. Must be called between
	// BeginGBufferFrame and EndGBufferFrame.
	//
	// Parameters:
	//   - normView: texture view for the normal MRT attachment
	//   - albedoView: texture view for the albedo MRT attachment
	//   - depthView: texture view for the depth-stencil attachment
	BeginGBufferPass(normView, albedoView, depthView *wgpu.TextureView)

	// GBufferDrawCall encodes a single instanced draw command within the current
	// G-Buffer MRT render pass.
	//
	// Parameters:
	//   - p: the cached G-Buffer Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - instanceCount: the number of instances to draw
	//   - bindGroups: bind group providers for the G-Buffer pass
	GBufferDrawCall(p pipeline.Pipeline, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider)

	// GBufferDrawCallIndirect encodes a single indirect instanced draw command within
	// the current G-Buffer MRT render pass. The instance count is read from the
	// indirectBuffer on the GPU.
	//
	// Parameters:
	//   - p: the cached G-Buffer Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - indirectBuffer: the GPU buffer containing DrawIndexedIndirect arguments
	//   - bindGroups: bind group providers for the G-Buffer pass
	GBufferDrawCallIndirect(p pipeline.Pipeline, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider)

	// EndGBufferPass ends the current G-Buffer MRT render pass.
	EndGBufferPass()

	// EndGBufferFrame finishes the G-Buffer command encoder and submits to the GPU queue.
	// When a geometry frame is active, this is a no-op (the geometry frame handles submission).
	EndGBufferFrame()

	// CreateGBufferTextures creates the GPU textures required for the G-Buffer
	// geometry pre-pass: an RGBA16Float normal texture, an RGBA8Unorm albedo
	// texture, and a Depth24Plus depth texture. World-space position is
	// reconstructed from depth at read time. Color textures also have
	// TextureBinding for downstream read access.
	//
	// Parameters:
	//   - width: texture width in pixels
	//   - height: texture height in pixels
	//
	// Returns:
	//   - normView: texture view for the normal texture
	//   - normTex: the underlying normal texture
	//   - albedoView: texture view for the albedo texture
	//   - albedoTex: the underlying albedo texture
	//   - depthView: texture view for the depth texture
	//   - depthTex: the underlying depth texture
	CreateGBufferTextures(width, height int) (normView *wgpu.TextureView, normTex *wgpu.Texture, albedoView *wgpu.TextureView, albedoTex *wgpu.Texture, depthView *wgpu.TextureView, depthTex *wgpu.Texture)

	// RegisterGBufferPipeline creates a render pipeline for the G-Buffer geometry
	// pre-pass. The pipeline writes to three MRT color targets (RGBA16Float,
	// RGBA16Float, RGBA8Unorm) and a Depth24Plus depth-stencil, with sample count 1.
	//
	// Parameters:
	//   - p: the pipeline object containing the G-Buffer vertex and fragment shaders
	//
	// Returns:
	//   - error: an error if pipeline creation fails
	RegisterGBufferPipeline(p pipeline.Pipeline) error

	// CreateSSAOTextures creates the GPU textures required for screen-space
	// ambient occlusion: a raw R32Float occlusion texture, a blurred R32Float
	// output texture, and a scratch R32Float intermediate texture for the
	// separable bilateral blur. R32Float is used because R8Unorm does not
	// support StorageBinding in WebGPU.
	//
	// Parameters:
	//   - width: texture width in pixels (screen resolution)
	//   - height: texture height in pixels (screen resolution)
	//
	// Returns:
	//   - rawView: texture view for the raw SSAO texture
	//   - rawTex: the underlying raw SSAO texture
	//   - blurredView: texture view for the blurred SSAO texture
	//   - blurredTex: the underlying blurred SSAO texture
	//   - scratchView: texture view for the scratch blur texture
	//   - scratchTex: the underlying scratch blur texture
	CreateSSAOTextures(width, height int) (rawView *wgpu.TextureView, rawTex *wgpu.Texture, blurredView *wgpu.TextureView, blurredTex *wgpu.Texture, scratchView *wgpu.TextureView, scratchTex *wgpu.Texture)

	// BeginHDRFrame creates a command encoder and begins a render pass targeting an
	// offscreen RGBA16Float HDR texture instead of the swapchain. When MSAA is active,
	// colorView is the multi-sampled texture and resolveView is the single-sample HDR
	// resolve target. When MSAA is off, colorView is the HDR texture directly and
	// resolveView should be nil. Uses the main frame state (frameEncoder/framePass)
	// so that DrawCall and DrawCallIndirect work without modification. EndFrame submits
	// the resulting command buffer.
	//
	// Parameters:
	//   - colorView: the render target texture view (MSAA or HDR)
	//   - resolveView: the HDR resolve target (nil when MSAA is off)
	//   - depthView: the depth-stencil attachment texture view
	//   - sampleCount: the MSAA sample count (1 when disabled)
	BeginHDRFrame(colorView, resolveView, depthView *wgpu.TextureView, sampleCount uint32)

	// CreateCompositionTextures creates the GPU textures required for the HDR
	// composition pipeline: an RGBA16Float HDR texture (resolve target / direct
	// render target), an optional MSAA texture when sampleCount > 1, and a
	// Depth24Plus depth texture matching the sample count.
	//
	// Parameters:
	//   - width: texture width in pixels
	//   - height: texture height in pixels
	//   - sampleCount: the MSAA sample count (1 when disabled)
	//
	// Returns:
	//   - hdrView: texture view for the HDR texture
	//   - hdrTex: the underlying HDR texture
	//   - msaaView: texture view for the MSAA texture (nil when sampleCount <= 1)
	//   - msaaTex: the underlying MSAA texture (nil when sampleCount <= 1)
	//   - depthView: texture view for the depth texture
	//   - depthTex: the underlying depth texture
	CreateCompositionTextures(width, height int, sampleCount uint32) (hdrView *wgpu.TextureView, hdrTex *wgpu.Texture, msaaView *wgpu.TextureView, msaaTex *wgpu.Texture, depthView *wgpu.TextureView, depthTex *wgpu.Texture)

	// CreateSSRTextures creates the GPU texture required for screen-space
	// reflection output: an RGBA16Float texture with StorageBinding for
	// compute writes and TextureBinding for composition fragment reads.
	//
	// Parameters:
	//   - width: texture width in pixels
	//   - height: texture height in pixels
	//
	// Returns:
	//   - ssrView: texture view for the SSR output texture
	//   - ssrTex: the underlying SSR output texture
	CreateSSRTextures(width, height int) (ssrView *wgpu.TextureView, ssrTex *wgpu.Texture)

	// CreateContactShadowTextures creates the GPU texture required for contact
	// shadow output.
	//
	// Parameters:
	//   - width: texture width in pixels
	//   - height: texture height in pixels
	//
	// Returns:
	//   - csView: texture view for the contact shadow output texture
	//   - csTex: the underlying contact shadow output texture
	CreateContactShadowTextures(width, height int) (csView *wgpu.TextureView, csTex *wgpu.Texture)

	// CreateTAATextures creates two full-resolution RGBA16Float textures for TAA
	// ping-pong history/resolve. Each texture has TextureBinding and StorageBinding
	// usage so it can serve as either a sampled history input or a storage write
	// target in alternating frames.
	//
	// Parameters:
	//   - width:  texture width in texels (should match screen width)
	//   - height: texture height in texels (should match screen height)
	//
	// Returns:
	//   - view0: texture view for texture 0
	//   - tex0:  texture 0
	//   - view1: texture view for texture 1
	//   - tex1:  texture 1
	CreateTAATextures(width, height int) (view0 *wgpu.TextureView, tex0 *wgpu.Texture, view1 *wgpu.TextureView, tex1 *wgpu.Texture)

	// CreateSharpenTexture creates a single full-resolution RGBA16Float texture for the
	// CAS post-TAA sharpening pass. Usage: TextureBinding | StorageBinding.
	//
	// Parameters:
	//   - width:  texture width in texels
	//   - height: texture height in texels
	//
	// Returns:
	//   - view: texture view
	//   - tex:  texture
	CreateSharpenTexture(width, height int) (view *wgpu.TextureView, tex *wgpu.Texture)

	// CreateHiZTextures creates the R32Float Hi-Z depth pyramid texture with a
	// full mip chain, plus per-mip read and storage texture views. The full-chain
	// view is used by the SSR compute shader, per-mip read views are downsample
	// inputs, and per-mip storage views are downsample outputs.
	//
	// Parameters:
	//   - width: texture width in pixels (should match G-Buffer depth width)
	//   - height: texture height in pixels (should match G-Buffer depth height)
	//
	// Returns:
	//   - hizView: full mip chain texture view for SSR reads
	//   - hizTex: the underlying Hi-Z texture
	//   - mipReadViews: per-mip texture views for downsample input (texture_2d)
	//   - mipStorageViews: per-mip storage texture views for downsample output (texture_storage_2d)
	//   - mipCount: the number of mip levels generated
	CreateHiZTextures(width, height int) (hizView *wgpu.TextureView, hizTex *wgpu.Texture, mipReadViews []*wgpu.TextureView, mipStorageViews []*wgpu.TextureView, mipCount int)

	// CreateBloomTextures creates two RGBA16Float mip chain textures for bloom
	// processing — a downsample chain and an upsample chain — each with per-mip
	// read views and storage views. The mip count is capped at 6.
	//
	// Parameters:
	//   - width: the width for mip 0 (should be half screen width)
	//   - height: the height for mip 0 (should be half screen height)
	//
	// Returns:
	//   - downTex: the downsample chain texture
	//   - downReadViews: per-mip read views for the downsample chain
	//   - downStorageViews: per-mip storage views for the downsample chain
	//   - upTex: the upsample chain texture
	//   - upReadViews: per-mip read views for the upsample chain
	//   - upStorageViews: per-mip storage views for the upsample chain
	//   - upMip0View: mip 0 read view of the upsample chain (final bloom output)
	//   - mipCount: the number of mip levels created
	//   - err: error if texture creation fails
	CreateBloomTextures(width, height int) (
		downTex *wgpu.Texture,
		downReadViews []*wgpu.TextureView,
		downStorageViews []*wgpu.TextureView,
		upTex *wgpu.Texture,
		upReadViews []*wgpu.TextureView,
		upStorageViews []*wgpu.TextureView,
		upMip0View *wgpu.TextureView,
		mipCount int,
		err error,
	)

	// RegisterCompositionPipeline creates a render pipeline for the fullscreen
	// composition / tone mapping pass. The pipeline uses a full-screen triangle
	// (no vertex buffers), targets the swapchain format, and has no depth-stencil.
	//
	// Parameters:
	//   - p: the pipeline containing vertex and fragment shaders for composition
	//
	// Returns:
	//   - error: an error if pipeline creation fails
	RegisterCompositionPipeline(p pipeline.Pipeline) error

	// BeginCompositionFrame acquires the swapchain texture and creates a command
	// encoder for the composition pass. Must be paired with EndCompositionFrame.
	//
	// Returns:
	//   - error: an error if the swapchain texture could not be acquired
	BeginCompositionFrame() error

	// BeginCompositionPass starts a render pass targeting the swapchain for
	// the fullscreen composition draw. Must be called between
	// BeginCompositionFrame and EndCompositionFrame.
	BeginCompositionPass()

	// CompositionDrawCall encodes a fullscreen triangle draw command within the
	// current composition render pass. No vertex or index buffers are used; the
	// vertex shader generates positions from vertex_index.
	//
	// Parameters:
	//   - p: the cached composition Pipeline
	//   - bindGroups: bind group providers for the composition pass
	CompositionDrawCall(p pipeline.Pipeline, bindGroups []bind_group_provider.BindGroupProvider)

	// EndCompositionPass ends the current composition render pass.
	EndCompositionPass()

	// EndCompositionFrame finishes the composition command encoder and submits
	// to the GPU queue. The swapchain texture remains held until Present is called.
	EndCompositionFrame()

	// SampleCount returns the MSAA sample count for the main render pass.
	//
	// Returns:
	//   - uint32: the MSAA sample count (1 when disabled)
	SampleCount() uint32

	// MaxTextureDimension2D returns the maximum 2D texture dimension the device was
	// created with. This is queried from the adapter at device-creation time and
	// raised to the adapter's reported limit when higher than the WebGPU default.
	//
	// Returns:
	//   - uint32: the maximum texture width or height in texels
	MaxTextureDimension2D() uint32

	// SetRenderTargetFormat overrides the color target format used when creating
	// render pipelines. Defaults to the swapchain surface format. Set to
	// RGBA16Float when composition (HDR tone mapping) is active so that the
	// lit render pass targets the offscreen HDR texture instead of the swapchain.
	//
	// Parameters:
	//   - format: the wgpu.TextureFormat to use for render pipeline color targets
	SetRenderTargetFormat(format wgpu.TextureFormat)

	// FlushFrame submits all accumulated per-frame command buffers to the GPU in a
	// single queue submission, releases each command buffer, and clears the pending
	// slice. It stores the returned SubmissionIndex for the current frame slot,
	// advances the slot, and returns the index so callers can observe it.
	FlushFrame() wgpu.SubmissionIndex

	// WaitIdle blocks until all in-flight GPU work has completed.
	// Must be called before releasing GPU resources (e.g., on window resize).
	WaitIdle()

	// GPUTimings always returns nil. GPU timestamp readback via MapAsync is permanently
	// disabled due to a library-level bug in github.com/Carmen-Shannon/webgpu.
	GPUTimings() map[string]float64

	// SyncGPUTimestamps is retained for interface compatibility. It waits for the prior
	// occupant of the current frame slot to complete via a scoped Device.Poll targeted at
	// that slot's SubmissionIndex. This avoids a full GPU drain while still ensuring the
	// slot's resources are safe to reuse; it is a no-op when no submission has been
	// recorded for the slot yet. GPU timestamp readback via MapAsync is permanently
	// disabled due to a library-level bug in github.com/Carmen-Shannon/webgpu.
	SyncGPUTimestamps()

	// CurrentFrameSlot returns the index of the frame slot currently being encoded (0 or 1).
	CurrentFrameSlot() int
}

var _ RendererBackend = &wgpuRendererBackendImpl{}

func (b *wgpuRendererBackendImpl) SampleCount() uint32 {
	return uint32(b.sampleCount)
}

func (b *wgpuRendererBackendImpl) MaxTextureDimension2D() uint32 {
	return b.maxTextureDimension2D
}

func (b *wgpuRendererBackendImpl) SetRenderTargetFormat(format wgpu.TextureFormat) {
	b.mu.Lock()
	defer b.mu.Unlock()
	f := format
	b.renderTargetFormat = &f
}

func newWGPURendererBackend(surfaceDescriptor *wgpu.SurfaceDescriptor, forceFallbackAdapter bool, sampleCount MSAASampleCount, gpuSerializedProfiling bool) wgpuRendererBackend {
	runtime.LockOSThread()
	w := &wgpuRendererBackendImpl{
		mu:                     &sync.Mutex{},
		instance:               wgpu.CreateInstance(nil),
		presentMode:            wgpu.PresentModeImmediate,
		sampleCount:            sampleCount,
		frameInFlightCount:     2,
		gpuSerializedProfiling: gpuSerializedProfiling,
	}
	w.surface = w.instance.CreateSurface(surfaceDescriptor)

	a, err := w.instance.RequestAdapter(&wgpu.RequestAdapterOptions{
		ForceFallbackAdapter: forceFallbackAdapter,
		CompatibleSurface:    w.surface,
	})
	if err != nil {
		panic(err)
	}
	w.adapter = a

	adapterLimits := a.GetLimits()

	// Start from the WebGPU spec default limits and raise MaxBindGroups to 8
	// so the lit fragment shader's 6 bind groups (0–5) are allowed.
	// DefaultLimits fills every field with the undefined sentinel
	// (wgpu.LimitU32Undefined), which resolves to the WebGPU default only after
	// RequestDevice. Comparisons against the sentinel alone therefore never
	// trigger, so each raise below also checks for the sentinel explicitly.
	// Raise MaxTextureDimension2D to the adapter's reported maximum so large
	// CSM shadow atlases are permitted on capable hardware.
	// Raise MaxStorageBuffersPerShaderStage to the adapter's reported maximum:
	// the unified physics_buffers bind group layout includes the collision
	// contact counter and contact record buffers, which can exceed the WebGPU
	// default of 8 storage buffers per shader stage.
	limits := wgpu.DefaultLimits()
	limits.MaxBindGroups = 8
	if adapterLimits.MaxTextureDimension2D > limits.MaxTextureDimension2D ||
		limits.MaxTextureDimension2D == wgpu.LimitU32Undefined {
		limits.MaxTextureDimension2D = adapterLimits.MaxTextureDimension2D
	}

	// Request the adapter's higher storage-buffer maximum instead of leaving the
	// default sentinel value (see the note about DefaultLimits above).
	if adapterLimits.MaxStorageBuffersPerShaderStage > limits.MaxStorageBuffersPerShaderStage ||
		limits.MaxStorageBuffersPerShaderStage == wgpu.LimitU32Undefined {
		limits.MaxStorageBuffersPerShaderStage = adapterLimits.MaxStorageBuffersPerShaderStage
	}

	requiredFeatures := []wgpu.FeatureName{
		wgpu.FeatureNameFloat32Filterable,
	}
	if w.sampleCount > 4 {
		requiredFeatures = append(requiredFeatures, wgpu.NativeFeatureTextureAdapterSpecificFormatFeatures)
	}
	timestampSupported := a.HasFeature(wgpu.FeatureNameTimestampQuery)
	if timestampSupported {
		requiredFeatures = append(requiredFeatures, wgpu.FeatureNameTimestampQuery)
	}

	d, err := a.RequestDevice(&wgpu.DeviceDescriptor{
		Label:            "Main Device",
		RequiredFeatures: requiredFeatures,
		RequiredLimits:   &limits,
	})
	if err != nil {
		panic(err)
	}
	w.device = d
	w.queue = d.GetQueue()
	w.maxTextureDimension2D = limits.MaxTextureDimension2D

	if timestampSupported {
		const slotCount = 12
		w.timestampQuerySet = w.device.CreateQuerySet(&wgpu.QuerySetDescriptor{
			Label: "Timestamp Query Set",
			Type:  wgpu.QueryTypeTimestamp,
			Count: slotCount,
		})
		w.timestampResolveBuffer = w.device.CreateBuffer(&wgpu.BufferDescriptor{
			Label: "Timestamp Resolve Buffer",
			Size:  slotCount * 8,
			Usage: wgpu.BufferUsageQueryResolve | wgpu.BufferUsageCopySrc,
		})
		w.timestampSlotCount = slotCount
		w.timestampEnabled = true
	}

	return w
}

func (b *wgpuRendererBackendImpl) ConfigureSurface(width, height int) {
	b.mu.Lock()
	defer b.mu.Unlock()

	capabilities := b.surface.GetCapabilities(b.adapter)
	b.surfaceFormat = &capabilities.Formats[0]
	if b.renderTargetFormat == nil {
		b.renderTargetFormat = b.surfaceFormat
	}

	b.surface.Configure(b.device, &wgpu.SurfaceConfiguration{
		Usage:                      wgpu.TextureUsageRenderAttachment,
		Format:                     *b.surfaceFormat,
		Width:                      uint32(width),
		Height:                     uint32(height),
		PresentMode:                b.presentMode,
		AlphaMode:                  capabilities.AlphaModes[0],
		DesiredMaximumFrameLatency: 3,
	})

	count := uint32(b.sampleCount)
	msaaEnabled := count > 1

	if msaaEnabled {
		// Create the MSAA texture that the render pass draws into; the resolved
		// result is written to the swapchain view as the ResolveTarget.
		msaaTexture := b.device.CreateTexture(&wgpu.TextureDescriptor{
			Label: "MSAA Texture",
			Size: wgpu.Extent3D{
				Width:              uint32(width),
				Height:             uint32(height),
				DepthOrArrayLayers: 1,
			},
			MipLevelCount: 1,
			SampleCount:   count,
			Dimension:     wgpu.TextureDimension2D,
			Format:        *b.surfaceFormat,
			Usage:         wgpu.TextureUsageRenderAttachment,
		})
		if b.msaaTextureView != nil {
			b.msaaTextureView.Release()
		}
		b.msaaTextureView = msaaTexture.CreateView(nil)
	} else {
		// No MSAA — the render pass draws directly to the swapchain view.
		if b.msaaTextureView != nil {
			b.msaaTextureView.Release()
		}
		b.msaaTextureView = nil
	}

	// Depth texture sample count must match the color attachment.
	depthTexture := b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "Depth Texture",
		Size: wgpu.Extent3D{
			Width:              uint32(width),
			Height:             uint32(height),
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   count,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatDepth24Plus,
		Usage:         wgpu.TextureUsageRenderAttachment,
	})
	if b.depthTextureView != nil {
		b.depthTextureView.Release()
	}
	b.depthTextureView = depthTexture.CreateView(nil)

	// Build the cached render pass descriptor for the main render target.
	// When MSAA is enabled, View is the MSAA texture and ResolveTarget is
	// set per-frame to the swapchain view. When disabled, View is set
	// per-frame to the swapchain view and ResolveTarget remains nil.
	storeOp := wgpu.StoreOpStore
	if msaaEnabled {
		storeOp = wgpu.StoreOpDiscard // Don't store MSAA data, just resolve
	}
	b.renderPassDescriptor = &wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{
			{
				View:          b.msaaTextureView, // nil when MSAA is off; set in BeginFrame
				ResolveTarget: nil,               // set per-frame when MSAA is on
				LoadOp:        wgpu.LoadOpClear,
				StoreOp:       storeOp,
				ClearValue: wgpu.Color{
					R: 0.1, G: 0.1, B: 0.1, A: 1.0,
				},
			},
		},
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View:            b.depthTextureView, // Persistent until resize
			DepthLoadOp:     wgpu.LoadOpClear,
			DepthStoreOp:    wgpu.StoreOpDiscard, // Depth not needed after resolving
			DepthClearValue: 1.0,
		},
	}

	// Browser builds allocate the offscreen present target and encode pipeline.
	b.jsPresentConfigure(width, height)
}

func (b *wgpuRendererBackendImpl) SetPresentMode(mode PresentMode) {
	b.mu.Lock()
	defer b.mu.Unlock()

	switch mode {
	case PresentModeVSync:
		b.presentMode = wgpu.PresentModeFifo
	case PresentModeMailbox:
		b.presentMode = wgpu.PresentModeMailbox
	case PresentModeUncapped:
		fallthrough
	default:
		b.presentMode = wgpu.PresentModeImmediate
	}
}

func (b *wgpuRendererBackendImpl) CreateBuffer(label string, size uint64, usage wgpu.BufferUsage) *wgpu.Buffer {
	b.mu.Lock()
	defer b.mu.Unlock()

	return b.device.CreateBuffer(&wgpu.BufferDescriptor{
		Label: label,
		Size:  size,
		Usage: usage,
	})
}

func (b *wgpuRendererBackendImpl) CopyBufferToBuffer(src, dst *wgpu.Buffer, srcOffset, dstOffset, size uint64) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.computeFrameEncoder == nil {
		return
	}
	b.computeFrameEncoder.CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size)
}

func (b *wgpuRendererBackendImpl) ReadMappedBuffer(buf *wgpu.Buffer, offset, size uint64) ([]byte, error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	done := make(chan wgpu.MapAsyncStatus, 1)
	if err := buf.TryMapAsync(wgpu.MapModeRead, offset, size, func(status wgpu.MapAsyncStatus) {
		done <- status
	}); err != nil {
		return nil, err
	}
	b.device.Poll(true, nil)
	status := <-done
	if status != wgpu.MapAsyncStatusSuccess {
		return nil, fmt.Errorf("buffer map failed with status %d", status)
	}

	mapped := buf.GetMappedRange(uint(offset), uint(size))
	result := make([]byte, len(mapped))
	copy(result, mapped)
	buf.Unmap()
	return result, nil
}

func (b *wgpuRendererBackendImpl) BeginComputeFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	b.computeFrameDepth++
	if b.computeFrameDepth > 1 {
		return
	}

	b.computeFrameCount++
	b.computeFrameEncoder = b.device.CreateCommandEncoder(nil)
}

func (b *wgpuRendererBackendImpl) EndComputeFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.computeFrameEncoder == nil {
		b.computeFrameDepth = 0
		return
	}

	b.computeFrameDepth--
	if b.computeFrameDepth > 0 {
		return
	}
	b.computeFrameDepth = 0

	commandBuffer := b.computeFrameEncoder.Finish(nil)

	if b.gpuSerializedProfiling {
		idx := b.queue.Submit(commandBuffer)
		commandBuffer.Release()
		b.computeFrameEncoder.Release()
		b.computeFrameEncoder = nil
		idxU64 := uint64(idx)
		b.device.Poll(true, &idxU64)
		return
	}

	b.pendingCommandBuffers = append(b.pendingCommandBuffers, commandBuffer)
	b.computeFrameEncoder.Release()
	b.computeFrameEncoder = nil
}

func (b *wgpuRendererBackendImpl) DispatchComputeBatch(dispatches []ComputeDispatchEntry) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.computeFrameEncoder == nil || len(dispatches) == 0 {
		return
	}

	pass := b.computeFrameEncoder.BeginComputePass(nil)
	var lastKey string
	for _, d := range dispatches {
		if len(d.Providers) == 0 {
			continue
		}
		if d.Pipeline.PipelineKey() != lastKey {
			computePipeline := d.Pipeline.Pipeline().(*wgpu.ComputePipeline)
			pass.SetPipeline(computePipeline)
			lastKey = d.Pipeline.PipelineKey()
		}
		for _, gp := range d.Providers {
			if gp.Provider == nil || gp.Provider.BindGroup() == nil {
				continue
			}
			pass.SetBindGroup(gp.Group, gp.Provider.BindGroup(), nil)
		}
		if d.IndirectBuffer != nil {
			pass.DispatchWorkgroupsIndirect(d.IndirectBuffer, d.IndirectOffset)
		} else {
			pass.DispatchWorkgroups(d.WorkGroupCount[0], d.WorkGroupCount[1], d.WorkGroupCount[2])
		}
	}
	pass.End()
}

func (b *wgpuRendererBackendImpl) RegisterRenderPipeline(p pipeline.Pipeline) error {
	if p.Shader(shader.ShaderTypeVertex) == nil || p.Shader(shader.ShaderTypeFragment) == nil {
		return errors.New("both vertex and fragment shaders must be set to create a render pipeline")
	}

	vertexShader := p.Shader(shader.ShaderTypeVertex)
	fragmentShader := p.Shader(shader.ShaderTypeFragment)

	vs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: vertexShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: vertexShader.Source(),
		},
	})
	fs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: fragmentShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: fragmentShader.Source(),
		},
	})

	merged := mergeBindGroupLayouts(vertexShader.BindGroupLayoutDescriptors(), fragmentShader.BindGroupLayoutDescriptors())
	// Apply any explicit per-group layout overrides from the pipeline so shared
	// bind groups (such as the camera group) match their actual layout.
	for g := range merged {
		if desc, ok := p.BindGroupLayoutOverride(g); ok {
			merged[g] = desc
		}
	}
	maxGroup := -1
	for g := range merged {
		if g > maxGroup {
			maxGroup = g
		}
	}
	bindGroupLayouts := make([]*wgpu.BindGroupLayout, maxGroup+1)
	for g, desc := range merged {
		layout := b.device.CreateBindGroupLayout(&desc)
		bindGroupLayouts[g] = layout
	}

	pipelineLayout := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            p.PipelineKey(),
		BindGroupLayouts: bindGroupLayouts,
	})

	vertexLayouts := make([]wgpu.VertexBufferLayout, 0, len(vertexShader.VertexLayouts()))
	for i := range vertexShader.VertexLayouts() {
		vertexLayouts = append(vertexLayouts, vertexShader.VertexLayout(i)...)
	}

	created := b.device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Label:  p.PipelineKey() + " Render Pipeline",
		Layout: pipelineLayout,
		Vertex: wgpu.VertexState{
			Module:     vs,
			EntryPoint: vertexShader.EntryPoint(),
			Buffers:    vertexLayouts,
		},
		Fragment: &wgpu.FragmentState{
			Module:     fs,
			EntryPoint: fragmentShader.EntryPoint(),
			Targets: []wgpu.ColorTargetState{
				func() wgpu.ColorTargetState {
					state := wgpu.ColorTargetState{
						Format:    *b.renderTargetFormat,
						WriteMask: p.WriteMask(),
					}
					if p.BlendEnabled() {
						state.Blend = p.BlendState()
					}
					return state
				}(),
			},
		},
		Primitive: wgpu.PrimitiveState{
			Topology:  p.Topology(),
			FrontFace: p.FrontFace(),
			CullMode:  p.CullMode(),
		},
		Multisample: wgpu.MultisampleState{
			Count: uint32(b.sampleCount),
			Mask:  0xFFFFFFFF,
		},
		DepthStencil: func() *wgpu.DepthStencilState {
			depthCompare := p.DepthCompare()
			if depthCompare == wgpu.CompareFunctionUndefined {
				depthCompare = wgpu.CompareFunctionLess
				if !p.DepthTestEnabled() {
					depthCompare = wgpu.CompareFunctionAlways
				}
			}
			var depthWriteEnabled wgpu.OptionalBool
			if p.DepthWriteEnabled() {
				depthWriteEnabled = wgpu.OptionalBoolTrue
			} else {
				depthWriteEnabled = wgpu.OptionalBoolFalse
			}
			return &wgpu.DepthStencilState{
				Format:              wgpu.TextureFormatDepth24Plus,
				DepthWriteEnabled:   depthWriteEnabled,
				DepthCompare:        depthCompare,
				DepthBias:           p.DepthBias(),
				DepthBiasSlopeScale: p.DepthBiasSlopeScale(),
				StencilFront: wgpu.StencilFaceState{
					Compare: wgpu.CompareFunctionAlways,
				},
				StencilBack: wgpu.StencilFaceState{
					Compare: wgpu.CompareFunctionAlways,
				},
			}
		}(),
	})

	p.SetRenderPipeline(created)

	return nil
}

func (b *wgpuRendererBackendImpl) RegisterComputePipeline(p pipeline.Pipeline) error {
	if p.Shader(shader.ShaderTypeCompute) == nil {
		return errors.New("compute shader must be set to create a compute pipeline")
	}

	computeShader := p.Shader(shader.ShaderTypeCompute)
	s := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: computeShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: computeShader.Source(),
		},
	})

	descriptors := computeShader.BindGroupLayoutDescriptors()
	maxGroup := -1
	for g := range descriptors {
		if g > maxGroup {
			maxGroup = g
		}
	}
	bindGroupLayouts := make([]*wgpu.BindGroupLayout, maxGroup+1)
	for g, desc := range descriptors {
		bgl := b.device.CreateBindGroupLayout(&desc)
		bindGroupLayouts[g] = bgl
	}

	layout := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            p.PipelineKey(),
		BindGroupLayouts: bindGroupLayouts,
	})

	created := b.device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{
		Label:  p.PipelineKey() + " Compute Pipeline",
		Layout: layout,
		Compute: wgpu.ProgrammableStageDescriptor{
			Module:     s,
			EntryPoint: computeShader.EntryPoint(),
		},
	})

	p.SetComputePipeline(created)

	return nil
}

func (b *wgpuRendererBackendImpl) InitMeshBuffers(provider bind_group_provider.BindGroupProvider, vertexData, indexData []byte, indexCount int) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if len(vertexData) > 0 {
		buf := b.device.CreateBuffer(&wgpu.BufferDescriptor{
			Label:            provider.Label() + " Vertex Buffer",
			Size:             uint64(len(vertexData)),
			Usage:            wgpu.BufferUsageVertex | wgpu.BufferUsageCopyDst,
			MappedAtCreation: false,
		})
		b.queue.WriteBuffer(buf, 0, vertexData)
		provider.SetVertexBuffer(buf)
	}

	if len(indexData) > 0 {
		buf := b.device.CreateBuffer(&wgpu.BufferDescriptor{
			Label:            provider.Label() + " Index Buffer",
			Size:             uint64(len(indexData)),
			Usage:            wgpu.BufferUsageIndex | wgpu.BufferUsageCopyDst,
			MappedAtCreation: false,
		})
		b.queue.WriteBuffer(buf, 0, indexData)
		provider.SetIndexBuffer(buf)
	}

	provider.SetIndexCount(indexCount)

	return nil
}

func (b *wgpuRendererBackendImpl) InitBindGroup(provider bind_group_provider.BindGroupProvider, descriptor wgpu.BindGroupLayoutDescriptor, bufferUsageOverrides map[int]wgpu.BufferUsage, bufferSizeOverrides map[int]uint64) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if len(descriptor.Entries) == 0 {
		return nil
	}

	layout := provider.BindGroupLayout()
	if layout == nil {
		layout = b.device.CreateBindGroupLayout(&descriptor)
		provider.SetBindGroupLayout(layout)
	}

	bindGroupEntries := make([]wgpu.BindGroupEntry, len(descriptor.Entries))
	for i, entry := range descriptor.Entries {
		binding := int(entry.Binding)

		isTexture := entry.Texture.SampleType != wgpu.TextureSampleTypeBindingNotUsed
		isStorageTexture := entry.StorageTexture.Access != 0
		isSampler := entry.Sampler.Type != wgpu.SamplerBindingTypeBindingNotUsed

		if isTexture || isStorageTexture {
			tv := provider.TextureView(binding)
			if tv == nil {
				return fmt.Errorf("texture binding %d has no texture view — call InitTextureView first", binding)
			}
			bindGroupEntries[i] = wgpu.BindGroupEntry{
				Binding:     entry.Binding,
				TextureView: tv,
			}
		} else if isSampler {
			samp := provider.Sampler(binding)
			if samp == nil {
				return fmt.Errorf("sampler binding %d has no sampler — call InitSampler first", binding)
			}
			bindGroupEntries[i] = wgpu.BindGroupEntry{
				Binding: entry.Binding,
				Sampler: samp,
			}
		} else {
			// Buffer binding — create if not already present
			var usage wgpu.BufferUsage
			switch entry.Buffer.Type {
			case wgpu.BufferBindingTypeUniform:
				usage = wgpu.BufferUsageUniform | wgpu.BufferUsageCopyDst
			case wgpu.BufferBindingTypeStorage:
				usage = wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst
			case wgpu.BufferBindingTypeReadOnlyStorage:
				usage = wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst
			}
			if overrideUsage, ok := bufferUsageOverrides[binding]; ok {
				usage |= overrideUsage
			}

			buf := provider.Buffer(binding)
			if buf == nil {
				bufSize := entry.Buffer.MinBindingSize
				if overrideSize, ok := bufferSizeOverrides[binding]; ok {
					bufSize = overrideSize
				}
				buf = b.device.CreateBuffer(&wgpu.BufferDescriptor{
					Label: provider.Label() + " Buffer",
					Size:  bufSize,
					Usage: usage,
				})
				provider.SetBuffer(binding, buf)
			}
			bindGroupEntries[i] = wgpu.BindGroupEntry{
				Binding: entry.Binding,
				Buffer:  buf,
				Offset:  0,
				Size:    wgpu.WholeSize,
			}
		}
	}

	bindGroup := b.device.CreateBindGroup(&wgpu.BindGroupDescriptor{
		Label:   provider.Label() + " Bind Group",
		Layout:  layout,
		Entries: bindGroupEntries,
	})
	oldBindGroup := provider.BindGroup()
	provider.SetBindGroup(bindGroup)
	if oldBindGroup != nil && oldBindGroup != bindGroup {
		oldBindGroup.Release()
	}

	return nil
}

func (b *wgpuRendererBackendImpl) InitTextureView(provider bind_group_provider.BindGroupProvider, bindingKey int, stagingData common.TextureStagingData) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if stagingData.Depth {
		tex := b.device.CreateTexture(&wgpu.TextureDescriptor{
			Label:         provider.Label() + " Depth Texture",
			Usage:         wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopyDst,
			Dimension:     wgpu.TextureDimension2D,
			Size:          wgpu.Extent3D{Width: stagingData.Width, Height: stagingData.Height, DepthOrArrayLayers: 1},
			Format:        wgpu.TextureFormatDepth32Float,
			MipLevelCount: 1,
			SampleCount:   1,
		})
		provider.SetTextureView(bindingKey, tex.CreateView(nil))
		return nil
	}

	maxDim := stagingData.Width
	if stagingData.Height > maxDim {
		maxDim = stagingData.Height
	}
	mipLevelCount := uint32(1)
	for dim := maxDim; dim > 1; dim /= 2 {
		mipLevelCount++
	}

	format := wgpu.TextureFormatRGBA8UnormSrgb
	if stagingData.Linear {
		format = wgpu.TextureFormatRGBA8Unorm
	}

	tex := b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label:     provider.Label() + " Texture",
		Usage:     wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopyDst,
		Dimension: wgpu.TextureDimension2D,
		Size: wgpu.Extent3D{
			Width:              stagingData.Width,
			Height:             stagingData.Height,
			DepthOrArrayLayers: 1,
		},
		Format:        format,
		MipLevelCount: mipLevelCount,
		SampleCount:   1,
	})

	levelPixels := stagingData.Pixels
	levelWidth := stagingData.Width
	levelHeight := stagingData.Height

	for level := uint32(0); level < mipLevelCount; level++ {
		b.queue.WriteTexture(
			&wgpu.TexelCopyTextureInfo{
				Texture:  tex,
				MipLevel: level,
				Origin:   wgpu.Origin3D{},
				Aspect:   wgpu.TextureAspectAll,
			},
			levelPixels,
			&wgpu.TexelCopyBufferLayout{
				Offset:       0,
				BytesPerRow:  levelWidth * 4,
				RowsPerImage: levelHeight,
			},
			&wgpu.Extent3D{
				Width:              levelWidth,
				Height:             levelHeight,
				DepthOrArrayLayers: 1,
			},
		)

		if level+1 == mipLevelCount {
			break
		}

		nextWidth := levelWidth / 2
		if nextWidth == 0 {
			nextWidth = 1
		}
		nextHeight := levelHeight / 2
		if nextHeight == 0 {
			nextHeight = 1
		}

		nextPixels := make([]byte, nextWidth*nextHeight*4)
		for y := uint32(0); y < nextHeight; y++ {
			for x := uint32(0); x < nextWidth; x++ {
				var r uint32
				var g uint32
				var bl uint32
				var a uint32
				var sampleCount uint32

				for oy := uint32(0); oy < 2; oy++ {
					sy := y*2 + oy
					if sy >= levelHeight {
						continue
					}
					for ox := uint32(0); ox < 2; ox++ {
						sx := x*2 + ox
						if sx >= levelWidth {
							continue
						}

						srcIdx := (sy*levelWidth + sx) * 4
						r += uint32(levelPixels[srcIdx])
						g += uint32(levelPixels[srcIdx+1])
						bl += uint32(levelPixels[srcIdx+2])
						a += uint32(levelPixels[srcIdx+3])
						sampleCount++
					}
				}

				dstIdx := (y*nextWidth + x) * 4
				nextPixels[dstIdx] = byte(r / sampleCount)
				nextPixels[dstIdx+1] = byte(g / sampleCount)
				nextPixels[dstIdx+2] = byte(bl / sampleCount)
				nextPixels[dstIdx+3] = byte(a / sampleCount)
			}
		}

		levelPixels = nextPixels
		levelWidth = nextWidth
		levelHeight = nextHeight
	}

	view := tex.CreateView(nil)
	provider.SetTextureView(bindingKey, view)

	return nil
}

func (b *wgpuRendererBackendImpl) InitSampler(provider bind_group_provider.BindGroupProvider, bindingKey int, samplerStagingData common.SamplerStagingData) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	samp := b.device.CreateSampler(&wgpu.SamplerDescriptor{
		Label:         provider.Label() + " Sampler",
		AddressModeU:  common.Coalesce(samplerStagingData.AddressModeU, wgpu.AddressModeRepeat),
		AddressModeV:  common.Coalesce(samplerStagingData.AddressModeV, wgpu.AddressModeRepeat),
		AddressModeW:  common.Coalesce(samplerStagingData.AddressModeW, wgpu.AddressModeRepeat),
		MagFilter:     common.Coalesce(samplerStagingData.MagFilter, wgpu.FilterModeLinear),
		MinFilter:     common.Coalesce(samplerStagingData.MinFilter, wgpu.FilterModeLinear),
		MipmapFilter:  common.Coalesce(samplerStagingData.MipmapFilter, wgpu.MipmapFilterModeLinear),
		LodMinClamp:   common.Coalesce(samplerStagingData.LodMinClamp, 0.0),
		LodMaxClamp:   common.Coalesce(samplerStagingData.LodMaxClamp, 32.0),
		MaxAnisotropy: common.Coalesce(samplerStagingData.MaxAnisotropy, 1),
		Compare:       samplerStagingData.Compare,
	})
	provider.SetSampler(bindingKey, samp)

	return nil
}

func (b *wgpuRendererBackendImpl) WriteBuffers(writes []bind_group_provider.BufferWrite) {
	b.mu.Lock()
	defer b.mu.Unlock()

	for _, w := range writes {
		buf := w.Provider.Buffer(w.Binding)
		if buf == nil {
			continue
		}
		b.queue.WriteBuffer(buf, w.Offset, w.Data)
	}
}

func (b *wgpuRendererBackendImpl) WriteRawBuffer(buf *wgpu.Buffer, offset uint64, data []byte) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if buf == nil {
		return
	}
	b.queue.WriteBuffer(buf, offset, data)
}

func (b *wgpuRendererBackendImpl) WriteTexture(tex *wgpu.Texture, data []byte, width, height, bytesPerRow uint32) {
	b.mu.Lock()
	defer b.mu.Unlock()

	b.queue.WriteTexture(
		&wgpu.TexelCopyTextureInfo{
			Texture:  tex,
			MipLevel: 0,
			Origin:   wgpu.Origin3D{},
			Aspect:   wgpu.TextureAspectAll,
		},
		data,
		&wgpu.TexelCopyBufferLayout{
			Offset:       0,
			BytesPerRow:  bytesPerRow,
			RowsPerImage: height,
		},
		&wgpu.Extent3D{
			Width:              width,
			Height:             height,
			DepthOrArrayLayers: 1,
		},
	)
}

func (b *wgpuRendererBackendImpl) BeginFrame() error {
	b.mu.Lock()
	defer b.mu.Unlock()

	// Defensive: if a previous frame's surface texture is still held, avoid
	// attempting to acquire another one. This prevents wgpu-native validation
	// errors like "Surface image is already acquired" when frames overlap.
	if b.frameSurface != nil {
		return fmt.Errorf("previous frame surface not yet presented")
	}

	surfaceTexture := b.surface.GetCurrentTexture()
	swapchainView := surfaceTexture.Texture.CreateView(nil)
	encoder := b.device.CreateCommandEncoder(nil)

	// Browser builds render into an offscreen target and append a linear->sRGB
	// encode pass in EndFrame; native builds render into the swapchain view.
	view, canvasView := b.jsPresentTargets(swapchainView)

	// When MSAA is enabled, the MSAA texture is the color attachment View and
	// the view is the ResolveTarget. When MSAA is off, the view is the color
	// attachment View directly and ResolveTarget is nil.
	if b.sampleCount > 1 {
		b.renderPassDescriptor.ColorAttachments[0].ResolveTarget = view
	} else {
		b.renderPassDescriptor.ColorAttachments[0].View = view
	}
	pass := encoder.BeginRenderPass(b.renderPassDescriptor)

	b.frameEncoder = encoder
	b.framePass = pass
	b.frameSurface = surfaceTexture.Texture
	b.frameView = view
	b.framePresentView = canvasView
	b.isHDRFrame = false

	return nil
}

func (b *wgpuRendererBackendImpl) DrawCall(
	p pipeline.Pipeline,
	meshProvider bind_group_provider.BindGroupProvider,
	instanceCount uint32,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.framePass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.framePass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	b.framePass.SetVertexBuffer(0, meshProvider.VertexBuffer(), 0, wgpu.WholeSize)
	b.framePass.SetIndexBuffer(meshProvider.IndexBuffer(), wgpu.IndexFormatUint32, 0, wgpu.WholeSize)
	b.framePass.DrawIndexed(uint32(meshProvider.IndexCount()), instanceCount, 0, 0, 0)
}

func (b *wgpuRendererBackendImpl) DrawCallIndirect(
	p pipeline.Pipeline,
	meshProvider bind_group_provider.BindGroupProvider,
	indirectBuffer *wgpu.Buffer,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.framePass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.framePass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	b.framePass.SetVertexBuffer(0, meshProvider.VertexBuffer(), 0, wgpu.WholeSize)
	b.framePass.SetIndexBuffer(meshProvider.IndexBuffer(), wgpu.IndexFormatUint32, 0, wgpu.WholeSize)
	b.framePass.DrawIndexedIndirect(indirectBuffer, 0)
}

func (b *wgpuRendererBackendImpl) EndFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	b.framePass.End()

	// Browser builds append the linear->sRGB encode pass before finishing.
	b.jsPresentPass(b.frameEncoder, b.framePresentView)

	commandBuffer := b.frameEncoder.Finish(nil)

	if b.gpuSerializedProfiling {
		idx := b.queue.Submit(commandBuffer)
		commandBuffer.Release()
		b.frameEncoder.Release()
		b.frameEncoder = nil
		b.framePass = nil
		idxU64 := uint64(idx)
		b.device.Poll(true, &idxU64)
		return
	}

	b.pendingCommandBuffers = append(b.pendingCommandBuffers, commandBuffer)
	b.frameEncoder.Release()
	b.frameEncoder = nil
	b.framePass = nil
}

func (b *wgpuRendererBackendImpl) Present() {
	b.mu.Lock()
	defer b.mu.Unlock()

	// Determine which surface texture is held: the normal frame path
	// (BeginFrame) stores it in frameSurface, while the composition path
	// (BeginCompositionFrame) stores it in compositionSurface.
	hasSurface := b.frameSurface != nil || b.compositionSurface != nil
	if !hasSurface {
		return
	}

	b.jsPresentCleanup()
	b.surface.Present()

	// Release normal frame state.
	if b.frameView != nil {
		b.frameView.Release()
		b.frameView = nil
	}
	if b.frameSurface != nil {
		b.frameSurface.Release()
		b.frameSurface = nil
	}

	// Release composition frame state.
	if b.compositionView != nil {
		b.compositionView.Release()
		b.compositionView = nil
	}
	if b.compositionSurface != nil {
		b.compositionSurface.Release()
		b.compositionSurface = nil
	}
}

func (b *wgpuRendererBackendImpl) BeginGeometryFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	b.geometryFrameDepth++
	if b.geometryFrameDepth > 1 {
		return
	}

	b.geometryFrameEncoder = b.device.CreateCommandEncoder(nil)
}

func (b *wgpuRendererBackendImpl) EndGeometryFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.geometryFrameDepth <= 0 {
		return
	}

	b.geometryFrameDepth--
	if b.geometryFrameDepth > 0 {
		return
	}

	if b.geometryFrameEncoder == nil {
		return
	}

	commandBuffer := b.geometryFrameEncoder.Finish(nil)

	if b.gpuSerializedProfiling {
		idx := b.queue.Submit(commandBuffer)
		commandBuffer.Release()
		b.geometryFrameEncoder.Release()
		b.geometryFrameEncoder = nil
		idxU64 := uint64(idx)
		b.device.Poll(true, &idxU64)
		return
	}

	b.pendingCommandBuffers = append(b.pendingCommandBuffers, commandBuffer)
	b.geometryFrameEncoder.Release()
	b.geometryFrameEncoder = nil
}

func (b *wgpuRendererBackendImpl) BeginShadowFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	// When a geometry frame is active, alias the shared encoder instead of creating a new one.
	if b.geometryFrameEncoder != nil {
		b.shadowFrameEncoder = b.geometryFrameEncoder
		return
	}

	b.shadowFrameEncoder = b.device.CreateCommandEncoder(nil)
}

func (b *wgpuRendererBackendImpl) ShadowDrawCall(
	p pipeline.Pipeline,
	meshProvider bind_group_provider.BindGroupProvider,
	instanceCount uint32,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.shadowPass == nil {
		return
	}

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.shadowPass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.shadowPass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	b.shadowPass.SetVertexBuffer(0, meshProvider.VertexBuffer(), 0, wgpu.WholeSize)
	b.shadowPass.SetIndexBuffer(meshProvider.IndexBuffer(), wgpu.IndexFormatUint32, 0, wgpu.WholeSize)
	b.shadowPass.DrawIndexed(uint32(meshProvider.IndexCount()), instanceCount, 0, 0, 0)
}

func (b *wgpuRendererBackendImpl) ShadowDrawCallIndirect(
	p pipeline.Pipeline,
	meshProvider bind_group_provider.BindGroupProvider,
	indirectBuffer *wgpu.Buffer,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.shadowPass == nil {
		return
	}

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.shadowPass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.shadowPass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	b.shadowPass.SetVertexBuffer(0, meshProvider.VertexBuffer(), 0, wgpu.WholeSize)
	b.shadowPass.SetIndexBuffer(meshProvider.IndexBuffer(), wgpu.IndexFormatUint32, 0, wgpu.WholeSize)
	b.shadowPass.DrawIndexedIndirect(indirectBuffer, 0)
}

func (b *wgpuRendererBackendImpl) EndShadowFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.shadowFrameEncoder == nil {
		return
	}

	// When a geometry frame is active, just clear the alias; the geometry frame handles submission.
	if b.geometryFrameEncoder != nil {
		b.shadowFrameEncoder = nil
		return
	}

	commandBuffer := b.shadowFrameEncoder.Finish(nil)
	b.queue.Submit(commandBuffer)
	commandBuffer.Release()
	b.shadowFrameEncoder.Release()
	b.shadowFrameEncoder = nil
}

func (b *wgpuRendererBackendImpl) CreateShadowDepthTexture(width, height int) (
	depthView *wgpu.TextureView, depthTex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	depthTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "Shadow Depth Atlas",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatDepth32Float,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding,
	})

	return depthTex.CreateView(nil), depthTex
}

func (b *wgpuRendererBackendImpl) CreateComparisonSampler() *wgpu.Sampler {
	b.mu.Lock()
	defer b.mu.Unlock()

	return b.device.CreateSampler(&wgpu.SamplerDescriptor{
		Label:         "Shadow Comparison Sampler",
		AddressModeU:  wgpu.AddressModeClampToEdge,
		AddressModeV:  wgpu.AddressModeClampToEdge,
		AddressModeW:  wgpu.AddressModeClampToEdge,
		MagFilter:     wgpu.FilterModeLinear,
		MinFilter:     wgpu.FilterModeLinear,
		MipmapFilter:  wgpu.MipmapFilterModeNearest,
		MaxAnisotropy: 1,
		Compare:       wgpu.CompareFunctionLessEqual,
	})
}

func (b *wgpuRendererBackendImpl) CreateLinearSampler() *wgpu.Sampler {
	b.mu.Lock()
	defer b.mu.Unlock()

	return b.device.CreateSampler(&wgpu.SamplerDescriptor{
		Label:         "Linear Sampler",
		AddressModeU:  wgpu.AddressModeClampToEdge,
		AddressModeV:  wgpu.AddressModeClampToEdge,
		AddressModeW:  wgpu.AddressModeClampToEdge,
		MagFilter:     wgpu.FilterModeLinear,
		MinFilter:     wgpu.FilterModeLinear,
		MipmapFilter:  wgpu.MipmapFilterModeNearest,
		MaxAnisotropy: 1,
	})
}

func (b *wgpuRendererBackendImpl) RegisterShadowDepthPipeline(p pipeline.Pipeline) error {
	vertexShader := p.Shader(shader.ShaderTypeVertex)
	if vertexShader == nil {
		return errors.New("vertex shader must be set to create a shadow depth pipeline")
	}

	vs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: vertexShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: vertexShader.Source(),
		},
	})

	mergedDescriptors := mergeBindGroupLayouts(
		vertexShader.BindGroupLayoutDescriptors(),
		nil,
	)

	maxGroup := -1
	for g := range mergedDescriptors {
		if g > maxGroup {
			maxGroup = g
		}
	}
	bindGroupLayouts := make([]*wgpu.BindGroupLayout, maxGroup+1)
	for g, desc := range mergedDescriptors {
		layout := b.device.CreateBindGroupLayout(&desc)
		bindGroupLayouts[g] = layout
	}

	pipelineLayout := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            p.PipelineKey(),
		BindGroupLayouts: bindGroupLayouts,
	})

	vertexLayouts := make([]wgpu.VertexBufferLayout, 0, len(vertexShader.VertexLayouts()))
	for i := range vertexShader.VertexLayouts() {
		vertexLayouts = append(vertexLayouts, vertexShader.VertexLayout(i)...)
	}

	created := b.device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Label:  p.PipelineKey() + " Shadow Depth Pipeline",
		Layout: pipelineLayout,
		Vertex: wgpu.VertexState{
			Module:     vs,
			EntryPoint: vertexShader.EntryPoint(),
			Buffers:    vertexLayouts,
		},
		Primitive: wgpu.PrimitiveState{
			Topology:  wgpu.PrimitiveTopologyTriangleList,
			FrontFace: wgpu.FrontFaceCCW,
			CullMode:  p.CullMode(),
		},
		Multisample: wgpu.MultisampleState{
			Count: 1,
			Mask:  0xFFFFFFFF,
		},
		DepthStencil: &wgpu.DepthStencilState{
			Format:              wgpu.TextureFormatDepth32Float,
			DepthWriteEnabled:   wgpu.OptionalBoolTrue,
			DepthCompare:        wgpu.CompareFunctionLess,
			DepthBias:           2,
			DepthBiasSlopeScale: 2.0,
			StencilFront: wgpu.StencilFaceState{
				Compare: wgpu.CompareFunctionAlways,
			},
			StencilBack: wgpu.StencilFaceState{
				Compare: wgpu.CompareFunctionAlways,
			},
		},
	})

	p.SetRenderPipeline(created)
	return nil
}

func (b *wgpuRendererBackendImpl) BeginShadowAtlasPass(depthView *wgpu.TextureView) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.shadowFrameEncoder == nil {
		return
	}

	pass := b.shadowFrameEncoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View:            depthView,
			DepthLoadOp:     wgpu.LoadOpClear,
			DepthStoreOp:    wgpu.StoreOpStore,
			DepthClearValue: 1.0,
		},
	})
	b.shadowPass = pass
}

func (b *wgpuRendererBackendImpl) SetShadowViewport(x, y, width, height uint32) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.shadowPass == nil {
		return
	}
	b.shadowPass.SetViewport(float32(x), float32(y), float32(width), float32(height), 0.0, 1.0)
	b.shadowPass.SetScissorRect(x, y, width, height)
}

func (b *wgpuRendererBackendImpl) EndShadowAtlasPass() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.shadowPass == nil {
		return
	}
	b.shadowPass.End()
	b.shadowPass = nil
}

func (b *wgpuRendererBackendImpl) BeginGBufferFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	// When a geometry frame is active, alias the shared encoder instead of creating a new one.
	if b.geometryFrameEncoder != nil {
		b.gbufferFrameEncoder = b.geometryFrameEncoder
		return
	}

	encoder := b.device.CreateCommandEncoder(nil)
	b.gbufferFrameEncoder = encoder
}

func (b *wgpuRendererBackendImpl) BeginGBufferPass(normView, albedoView, depthView *wgpu.TextureView) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.gbufferFrameEncoder == nil {
		return
	}

	pass := b.gbufferFrameEncoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{
			{
				View:       normView,
				LoadOp:     wgpu.LoadOpClear,
				StoreOp:    wgpu.StoreOpStore,
				ClearValue: wgpu.Color{R: 0.5, G: 0.5, B: 1.0, A: 0.0},
			},
			{
				View:       albedoView,
				LoadOp:     wgpu.LoadOpClear,
				StoreOp:    wgpu.StoreOpStore,
				ClearValue: wgpu.Color{R: 0.0, G: 0.0, B: 0.0, A: 0.0},
			},
		},
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View:            depthView,
			DepthLoadOp:     wgpu.LoadOpClear,
			DepthStoreOp:    wgpu.StoreOpStore,
			DepthClearValue: 1.0,
		},
	})
	b.gbufferPass = pass
	b.gbufferNormView = normView
	b.gbufferAlbedoView = albedoView
	b.gbufferDepthView = depthView
}

func (b *wgpuRendererBackendImpl) GBufferDrawCall(
	p pipeline.Pipeline,
	meshProvider bind_group_provider.BindGroupProvider,
	instanceCount uint32,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.gbufferPass == nil {
		return
	}

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.gbufferPass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.gbufferPass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	b.gbufferPass.SetVertexBuffer(0, meshProvider.VertexBuffer(), 0, wgpu.WholeSize)
	b.gbufferPass.SetIndexBuffer(meshProvider.IndexBuffer(), wgpu.IndexFormatUint32, 0, wgpu.WholeSize)
	b.gbufferPass.DrawIndexed(uint32(meshProvider.IndexCount()), instanceCount, 0, 0, 0)
}

func (b *wgpuRendererBackendImpl) GBufferDrawCallIndirect(
	p pipeline.Pipeline,
	meshProvider bind_group_provider.BindGroupProvider,
	indirectBuffer *wgpu.Buffer,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.gbufferPass == nil {
		return
	}

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.gbufferPass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.gbufferPass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	b.gbufferPass.SetVertexBuffer(0, meshProvider.VertexBuffer(), 0, wgpu.WholeSize)
	b.gbufferPass.SetIndexBuffer(meshProvider.IndexBuffer(), wgpu.IndexFormatUint32, 0, wgpu.WholeSize)
	b.gbufferPass.DrawIndexedIndirect(indirectBuffer, 0)
}

func (b *wgpuRendererBackendImpl) EndGBufferPass() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.gbufferPass == nil {
		return
	}

	b.gbufferPass.End()
	b.gbufferPass = nil
}

func (b *wgpuRendererBackendImpl) EndGBufferFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.gbufferFrameEncoder == nil {
		return
	}

	// When a geometry frame is active, just clear the alias; the geometry frame handles submission.
	if b.geometryFrameEncoder != nil {
		b.gbufferFrameEncoder = nil
		return
	}

	commandBuffer := b.gbufferFrameEncoder.Finish(nil)

	b.queue.Submit(commandBuffer)
	commandBuffer.Release()
	b.gbufferFrameEncoder.Release()
	b.gbufferFrameEncoder = nil
}

func (b *wgpuRendererBackendImpl) CreateGBufferTextures(width, height int) (
	normView *wgpu.TextureView, normTex *wgpu.Texture,
	albedoView *wgpu.TextureView, albedoTex *wgpu.Texture,
	depthView *wgpu.TextureView, depthTex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	// Normal MRT: RGBA16Float for packed normals [0,1] XYZ + roughness W.
	normTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "GBuffer Normal Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatRGBA16Float,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding,
	})

	normView = normTex.CreateView(nil)

	// Albedo MRT: RGBA8Unorm for albedo RGB + metallic A.
	albedoTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "GBuffer Albedo Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatRGBA8Unorm,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding,
	})

	albedoView = albedoTex.CreateView(nil)

	// Depth for hardware z-testing during the G-Buffer pass.
	// TextureBinding is required so SSR and SSAO compute shaders can sample it.
	depthTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "GBuffer Depth Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatDepth24Plus,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopySrc,
	})

	depthView = depthTex.CreateView(nil)

	return normView, normTex, albedoView, albedoTex, depthView, depthTex
}

// SnapshotGBufferDepth ends the current G-buffer pass, copies the opaque
// single-sample G-buffer depth texture, and resumes the pass with LoadOpLoad.
// It is called before the fluid G-buffer draw so the refraction depth snapshot
// excludes the fluid surface while the SSR/SSAO G-buffer still includes it.
func (b *wgpuRendererBackendImpl) SnapshotGBufferDepth(srcDepth, dstDepth *wgpu.Texture, width, height uint32) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.gbufferPass == nil || b.gbufferFrameEncoder == nil ||
		b.gbufferNormView == nil || b.gbufferAlbedoView == nil || b.gbufferDepthView == nil ||
		srcDepth == nil || dstDepth == nil || width == 0 || height == 0 {
		return
	}

	// End the G-buffer pass so the opaque depth can be copied before the fluid
	// G-buffer draw overwrites it, then resume with LoadOpLoad.
	b.gbufferPass.End()

	copySize := wgpu.Extent3D{Width: width, Height: height, DepthOrArrayLayers: 1}
	b.gbufferFrameEncoder.CopyTextureToTexture(
		&wgpu.TexelCopyTextureInfo{Texture: srcDepth, MipLevel: 0, Origin: wgpu.Origin3D{}, Aspect: wgpu.TextureAspectDepthOnly},
		&wgpu.TexelCopyTextureInfo{Texture: dstDepth, MipLevel: 0, Origin: wgpu.Origin3D{}, Aspect: wgpu.TextureAspectDepthOnly},
		&copySize,
	)

	b.gbufferPass = b.gbufferFrameEncoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{
			{
				View:       b.gbufferNormView,
				LoadOp:     wgpu.LoadOpLoad,
				StoreOp:    wgpu.StoreOpStore,
				ClearValue: wgpu.Color{R: 0.5, G: 0.5, B: 1.0, A: 0.0},
			},
			{
				View:       b.gbufferAlbedoView,
				LoadOp:     wgpu.LoadOpLoad,
				StoreOp:    wgpu.StoreOpStore,
				ClearValue: wgpu.Color{R: 0.0, G: 0.0, B: 0.0, A: 0.0},
			},
		},
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View:            b.gbufferDepthView,
			DepthLoadOp:     wgpu.LoadOpLoad,
			DepthStoreOp:    wgpu.StoreOpStore,
			DepthClearValue: 1.0,
		},
	})
}

func (b *wgpuRendererBackendImpl) RegisterGBufferPipeline(p pipeline.Pipeline) error {
	vertexShader := p.Shader(shader.ShaderTypeVertex)
	if vertexShader == nil {
		return errors.New("vertex shader must be set to create a G-Buffer pipeline")
	}

	fragmentShader := p.Shader(shader.ShaderTypeFragment)
	if fragmentShader == nil {
		return errors.New("fragment shader must be set to create a G-Buffer pipeline")
	}

	vs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: vertexShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: vertexShader.Source(),
		},
	})

	fs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: fragmentShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: fragmentShader.Source(),
		},
	})

	mergedDescriptors := mergeBindGroupLayouts(
		vertexShader.BindGroupLayoutDescriptors(),
		fragmentShader.BindGroupLayoutDescriptors(),
	)

	maxGroup := -1
	for g := range mergedDescriptors {
		if g > maxGroup {
			maxGroup = g
		}
	}
	bindGroupLayouts := make([]*wgpu.BindGroupLayout, maxGroup+1)
	for g, desc := range mergedDescriptors {
		layout := b.device.CreateBindGroupLayout(&desc)
		bindGroupLayouts[g] = layout
	}

	pipelineLayout := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            p.PipelineKey(),
		BindGroupLayouts: bindGroupLayouts,
	})

	vertexLayouts := make([]wgpu.VertexBufferLayout, 0, len(vertexShader.VertexLayouts()))
	for i := range vertexShader.VertexLayouts() {
		vertexLayouts = append(vertexLayouts, vertexShader.VertexLayout(i)...)
	}

	created := b.device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Label:  p.PipelineKey() + " GBuffer Pipeline",
		Layout: pipelineLayout,
		Vertex: wgpu.VertexState{
			Module:     vs,
			EntryPoint: vertexShader.EntryPoint(),
			Buffers:    vertexLayouts,
		},
		Fragment: &wgpu.FragmentState{
			Module:     fs,
			EntryPoint: fragmentShader.EntryPoint(),
			Targets: []wgpu.ColorTargetState{
				{
					Format:    wgpu.TextureFormatRGBA16Float,
					WriteMask: wgpu.ColorWriteMaskAll,
				},
				{
					Format:    wgpu.TextureFormatRGBA8Unorm,
					WriteMask: wgpu.ColorWriteMaskAll,
				},
			},
		},
		Primitive: wgpu.PrimitiveState{
			Topology:  wgpu.PrimitiveTopologyTriangleList,
			FrontFace: wgpu.FrontFaceCCW,
			CullMode:  p.CullMode(),
		},
		Multisample: wgpu.MultisampleState{
			Count: 1,
			Mask:  0xFFFFFFFF,
		},
		DepthStencil: &wgpu.DepthStencilState{
			Format:            wgpu.TextureFormatDepth24Plus,
			DepthWriteEnabled: wgpu.OptionalBoolTrue,
			DepthCompare:      wgpu.CompareFunctionLess,
			StencilFront: wgpu.StencilFaceState{
				Compare: wgpu.CompareFunctionAlways,
			},
			StencilBack: wgpu.StencilFaceState{
				Compare: wgpu.CompareFunctionAlways,
			},
		},
	})

	p.SetRenderPipeline(created)
	return nil
}

func (b *wgpuRendererBackendImpl) CreateSSAOTextures(width, height int) (
	rawView *wgpu.TextureView, rawTex *wgpu.Texture,
	blurredView *wgpu.TextureView, blurredTex *wgpu.Texture,
	scratchView *wgpu.TextureView, scratchTex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	// Raw SSAO output: R32Float, written by the SSAO compute shader.
	// StorageBinding for compute writes, TextureBinding for blur reads.
	// R32Float is used instead of R8Unorm because R8Unorm does not support StorageBinding.
	rawTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "SSAO Raw Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatR32Float,
		Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
	})

	rawView = rawTex.CreateView(nil)

	// Blurred SSAO output: R32Float, bound to the lit fragment shader.
	// R32Float is used instead of R8Unorm because R8Unorm does not support StorageBinding.
	blurredTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "SSAO Blurred Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatR32Float,
		Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
	})

	blurredView = blurredTex.CreateView(nil)

	// Scratch texture for the separable bilateral blur intermediate step.
	// R32Float is used instead of R8Unorm because R8Unorm does not support StorageBinding.
	scratchTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "SSAO Scratch Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatR32Float,
		Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
	})

	scratchView = scratchTex.CreateView(nil)
	return rawView, rawTex, blurredView, blurredTex, scratchView, scratchTex
}

func (b *wgpuRendererBackendImpl) BeginHDRFrame(colorView, resolveView, depthView *wgpu.TextureView, sampleCount uint32) {
	b.mu.Lock()
	defer b.mu.Unlock()

	// Retain the HDR attachments so SnapshotHDRTextures can end the pass,
	// copy color/depth, and resume the pass with LoadOpLoad mid-frame.
	b.hdrColorView = colorView
	b.hdrResolveView = resolveView
	b.hdrDepthView = depthView
	b.hdrSampleCount = sampleCount

	encoder := b.device.CreateCommandEncoder(nil)

	colorAttachment := wgpu.RenderPassColorAttachment{
		View:       colorView,
		LoadOp:     wgpu.LoadOpClear,
		StoreOp:    wgpu.StoreOpStore,
		ClearValue: b.renderPassDescriptor.ColorAttachments[0].ClearValue,
	}
	if sampleCount > 1 && resolveView != nil {
		colorAttachment.ResolveTarget = resolveView
	}

	pass := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{colorAttachment},
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View:            depthView,
			DepthLoadOp:     wgpu.LoadOpClear,
			DepthStoreOp:    wgpu.StoreOpStore,
			DepthClearValue: 1.0,
		},
	})

	b.frameEncoder = encoder
	b.framePass = pass
	b.isHDRFrame = true
}

// SnapshotHDRTextures ends the current HDR render pass, copies the HDR color
// texture, and resumes the HDR pass with LoadOpLoad. This is an optional
// capability used by the scene's fluid refraction path so the fluid surface
// can sample the opaque HDR color from before it was drawn.
func (b *wgpuRendererBackendImpl) SnapshotHDRTextures(
	srcColor, dstColor *wgpu.Texture,
	width, height uint32,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if !b.isHDRFrame || b.framePass == nil || b.frameEncoder == nil ||
		b.hdrColorView == nil || b.hdrDepthView == nil ||
		srcColor == nil || dstColor == nil ||
		width == 0 || height == 0 {
		return
	}

	// Resolve/end the opaque HDR pass so the snapshot can copy the current
	// color before the translucent fluid draws sample it.
	b.framePass.End()

	copySize := wgpu.Extent3D{Width: width, Height: height, DepthOrArrayLayers: 1}
	b.frameEncoder.CopyTextureToTexture(
		&wgpu.TexelCopyTextureInfo{
			Texture:  srcColor,
			MipLevel: 0,
			Origin:   wgpu.Origin3D{},
			Aspect:   wgpu.TextureAspectAll,
		},
		&wgpu.TexelCopyTextureInfo{
			Texture:  dstColor,
			MipLevel: 0,
			Origin:   wgpu.Origin3D{},
			Aspect:   wgpu.TextureAspectAll,
		},
		&copySize,
	)

	// Resume the HDR pass on the same encoder with LoadOpLoad so subsequent
	// fluid draws continue into the same HDR color and depth attachments.
	colorAttachment := wgpu.RenderPassColorAttachment{
		View:       b.hdrColorView,
		LoadOp:     wgpu.LoadOpLoad,
		StoreOp:    wgpu.StoreOpStore,
		ClearValue: b.renderPassDescriptor.ColorAttachments[0].ClearValue,
	}
	if b.hdrSampleCount > 1 && b.hdrResolveView != nil {
		colorAttachment.ResolveTarget = b.hdrResolveView
	}
	b.framePass = b.frameEncoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{colorAttachment},
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View:            b.hdrDepthView,
			DepthLoadOp:     wgpu.LoadOpLoad,
			DepthStoreOp:    wgpu.StoreOpStore,
			DepthClearValue: 1.0,
		},
	})
}

// FluidFallbackColorView returns a cached 1×1 white RGBA8Unorm texture view
// used as a fluid refraction color fallback when the resolution-sized
// snapshot is not yet available. The texture is created lazily on first use.
//
// Returns:
//   - the cached 1×1 fallback color texture view
func (b *wgpuRendererBackendImpl) FluidFallbackColorView() *wgpu.TextureView {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.fluidFallbackColorView != nil {
		return b.fluidFallbackColorView
	}
	tex := b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label:         "Fluid Refraction Fallback Color",
		Usage:         wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopyDst,
		Dimension:     wgpu.TextureDimension2D,
		Size:          wgpu.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
		Format:        wgpu.TextureFormatRGBA8Unorm,
		MipLevelCount: 1,
		SampleCount:   1,
	})
	b.queue.WriteTexture(
		&wgpu.TexelCopyTextureInfo{Texture: tex, MipLevel: 0, Origin: wgpu.Origin3D{}, Aspect: wgpu.TextureAspectAll},
		[]byte{255, 255, 255, 255},
		&wgpu.TexelCopyBufferLayout{Offset: 0, BytesPerRow: 4, RowsPerImage: 1},
		&wgpu.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
	)
	b.fluidFallbackColorTex = tex
	b.fluidFallbackColorView = tex.CreateView(nil)
	return b.fluidFallbackColorView
}

// FluidFallbackDepthView returns a cached 1×1 Depth32Float texture view used
// as a fluid refraction depth fallback when the resolution-sized snapshot is
// not yet available. The texture is created lazily on first use.
//
// Returns:
//   - the cached 1×1 fallback depth texture view
func (b *wgpuRendererBackendImpl) FluidFallbackDepthView() *wgpu.TextureView {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.fluidFallbackDepthView != nil {
		return b.fluidFallbackDepthView
	}
	tex := b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label:         "Fluid Refraction Fallback Depth",
		Usage:         wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopyDst,
		Dimension:     wgpu.TextureDimension2D,
		Size:          wgpu.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
		Format:        wgpu.TextureFormatDepth32Float,
		MipLevelCount: 1,
		SampleCount:   1,
	})
	b.fluidFallbackDepthTex = tex
	b.fluidFallbackDepthView = tex.CreateView(nil)
	return b.fluidFallbackDepthView
}

func (b *wgpuRendererBackendImpl) CreateCompositionTextures(width, height int, sampleCount uint32) (
	hdrView *wgpu.TextureView, hdrTex *wgpu.Texture,
	msaaView *wgpu.TextureView, msaaTex *wgpu.Texture,
	depthView *wgpu.TextureView, depthTex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	// RGBA16Float HDR texture: resolve target when MSAA is active, direct
	// render target otherwise. TextureBinding for downstream SSR compute
	// and the composition fragment reads.
	hdrTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "Composition HDR Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatRGBA16Float,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopySrc | wgpu.TextureUsageCopyDst,
	})

	hdrView = hdrTex.CreateView(nil)

	// MSAA texture: only created when sampleCount > 1, used as the View in
	// the HDR render pass with the HDR texture as ResolveTarget.
	if sampleCount > 1 {
		msaaTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
			Label: "Composition MSAA Texture",
			Size: wgpu.Extent3D{
				Width:              w,
				Height:             h,
				DepthOrArrayLayers: 1,
			},
			MipLevelCount: 1,
			SampleCount:   sampleCount,
			Dimension:     wgpu.TextureDimension2D,
			Format:        wgpu.TextureFormatRGBA16Float,
			Usage:         wgpu.TextureUsageRenderAttachment,
		})

		msaaView = msaaTex.CreateView(nil)
	}

	// Depth texture matching the MSAA sample count of the lit pass.
	depthTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "Composition Depth Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   sampleCount,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatDepth24Plus,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopySrc | wgpu.TextureUsageCopyDst,
	})

	depthView = depthTex.CreateView(nil)

	return hdrView, hdrTex, msaaView, msaaTex, depthView, depthTex
}

func (b *wgpuRendererBackendImpl) CreateSSRTextures(width, height int) (
	ssrView *wgpu.TextureView, ssrTex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	// RGBA16Float SSR output: written by the SSR compute shader (StorageBinding),
	// read by the composition fragment shader (TextureBinding).
	ssrTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "SSR Output Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatRGBA16Float,
		Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
	})

	return ssrTex.CreateView(nil), ssrTex
}

func (b *wgpuRendererBackendImpl) CreateContactShadowTextures(width, height int) (
	csView *wgpu.TextureView, csTex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	csTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "Contact Shadow Output Texture",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatR32Float,
		Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
	})

	return csTex.CreateView(nil), csTex
}

func (b *wgpuRendererBackendImpl) CreateTAATextures(width, height int) (
	view0 *wgpu.TextureView, tex0 *wgpu.Texture,
	view1 *wgpu.TextureView, tex1 *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	createOne := func(label string) (*wgpu.TextureView, *wgpu.Texture) {
		t := b.device.CreateTexture(&wgpu.TextureDescriptor{
			Label: label,
			Size: wgpu.Extent3D{
				Width:              uint32(width),
				Height:             uint32(height),
				DepthOrArrayLayers: 1,
			},
			MipLevelCount: 1,
			SampleCount:   1,
			Dimension:     wgpu.TextureDimension2D,
			Format:        wgpu.TextureFormatRGBA16Float,
			Usage:         wgpu.TextureUsageTextureBinding | wgpu.TextureUsageStorageBinding,
		})
		v := t.CreateView(nil)
		return v, t
	}

	view0, tex0 = createOne("taa_texture_0")
	view1, tex1 = createOne("taa_texture_1")
	return view0, tex0, view1, tex1
}

func (b *wgpuRendererBackendImpl) CreateSharpenTexture(width, height int) (
	view *wgpu.TextureView, tex *wgpu.Texture,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	t := b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "taa_sharpen_texture",
		Size: wgpu.Extent3D{
			Width:              uint32(width),
			Height:             uint32(height),
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatRGBA16Float,
		Usage:         wgpu.TextureUsageTextureBinding | wgpu.TextureUsageStorageBinding,
	})
	v := t.CreateView(nil)
	return v, t
}

func (b *wgpuRendererBackendImpl) CreateHiZTextures(width, height int) (
	hizView *wgpu.TextureView, hizTex *wgpu.Texture,
	mipReadViews []*wgpu.TextureView, mipStorageViews []*wgpu.TextureView,
	mipCount int,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w := uint32(width)
	h := uint32(height)

	// Compute full mip chain count: floor(log2(max(w,h))) + 1.
	maxDim := w
	if h > maxDim {
		maxDim = h
	}
	mipCount = 1
	for d := maxDim; d > 1; d >>= 1 {
		mipCount++
	}

	// R32Float Hi-Z pyramid: written by the Hi-Z init+downsample compute shaders
	// (StorageBinding per mip), read by the SSR compute shader (TextureBinding).
	hizTex = b.device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "Hi-Z Depth Pyramid",
		Size: wgpu.Extent3D{
			Width:              w,
			Height:             h,
			DepthOrArrayLayers: 1,
		},
		MipLevelCount: uint32(mipCount),
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        wgpu.TextureFormatR32Float,
		Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
	})

	// Full mip chain view for SSR shader reads.
	hizView = hizTex.CreateView(nil)

	// Per-mip read views (texture_2d<f32>) for downsample input.
	mipReadViews = make([]*wgpu.TextureView, mipCount)
	for i := 0; i < mipCount; i++ {
		view := hizTex.CreateView(&wgpu.TextureViewDescriptor{
			Label:           fmt.Sprintf("Hi-Z Mip %d Read", i),
			Format:          wgpu.TextureFormatR32Float,
			Dimension:       wgpu.TextureViewDimension2D,
			BaseMipLevel:    uint32(i),
			MipLevelCount:   1,
			BaseArrayLayer:  0,
			ArrayLayerCount: 1,
		})
		mipReadViews[i] = view
	}

	// Per-mip storage views (texture_storage_2d<r32float, write>) for downsample output.
	mipStorageViews = make([]*wgpu.TextureView, mipCount)
	for i := 0; i < mipCount; i++ {
		view := hizTex.CreateView(&wgpu.TextureViewDescriptor{
			Label:           fmt.Sprintf("Hi-Z Mip %d Storage", i),
			Format:          wgpu.TextureFormatR32Float,
			Dimension:       wgpu.TextureViewDimension2D,
			BaseMipLevel:    uint32(i),
			MipLevelCount:   1,
			BaseArrayLayer:  0,
			ArrayLayerCount: 1,
		})
		mipStorageViews[i] = view
	}

	return hizView, hizTex, mipReadViews, mipStorageViews, mipCount
}

func (b *wgpuRendererBackendImpl) CreateBloomTextures(width, height int) (
	downTex *wgpu.Texture,
	downReadViews []*wgpu.TextureView,
	downStorageViews []*wgpu.TextureView,
	upTex *wgpu.Texture,
	upReadViews []*wgpu.TextureView,
	upStorageViews []*wgpu.TextureView,
	upMip0View *wgpu.TextureView,
	mipCount int,
	err error,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	w, h := uint32(width), uint32(height)
	if w == 0 || h == 0 {
		return nil, nil, nil, nil, nil, nil, nil, 0, fmt.Errorf("bloom texture dimensions must be non-zero")
	}

	// Compute mip count, capped at 6.
	mipCount = 1
	{
		maxDim := w
		if h > maxDim {
			maxDim = h
		}
		for maxDim >>= 1; maxDim > 0; maxDim >>= 1 {
			mipCount++
		}
	}
	if mipCount > 6 {
		mipCount = 6
	}

	// createChain creates a single RGBA16Float mip chain texture with per-mip
	// read views (texture_2d<f32>) and storage views (texture_storage_2d<rgba16float, write>).
	createChain := func(label string) (*wgpu.Texture, []*wgpu.TextureView, []*wgpu.TextureView) {
		tex := b.device.CreateTexture(&wgpu.TextureDescriptor{
			Label: label,
			Size: wgpu.Extent3D{
				Width:              w,
				Height:             h,
				DepthOrArrayLayers: 1,
			},
			MipLevelCount: uint32(mipCount),
			SampleCount:   1,
			Dimension:     wgpu.TextureDimension2D,
			Format:        wgpu.TextureFormatRGBA16Float,
			Usage:         wgpu.TextureUsageStorageBinding | wgpu.TextureUsageTextureBinding,
		})

		rv := make([]*wgpu.TextureView, mipCount)
		sv := make([]*wgpu.TextureView, mipCount)
		for i := 0; i < mipCount; i++ {
			readView := tex.CreateView(&wgpu.TextureViewDescriptor{
				Label:           fmt.Sprintf("%s Mip %d Read", label, i),
				Format:          wgpu.TextureFormatRGBA16Float,
				Dimension:       wgpu.TextureViewDimension2D,
				BaseMipLevel:    uint32(i),
				MipLevelCount:   1,
				BaseArrayLayer:  0,
				ArrayLayerCount: 1,
			})
			rv[i] = readView

			storageView := tex.CreateView(&wgpu.TextureViewDescriptor{
				Label:           fmt.Sprintf("%s Mip %d Storage", label, i),
				Format:          wgpu.TextureFormatRGBA16Float,
				Dimension:       wgpu.TextureViewDimension2D,
				BaseMipLevel:    uint32(i),
				MipLevelCount:   1,
				BaseArrayLayer:  0,
				ArrayLayerCount: 1,
			})
			sv[i] = storageView
		}
		return tex, rv, sv
	}

	downTex, downReadViews, downStorageViews = createChain("Bloom Down")

	upTex, upReadViews, upStorageViews = createChain("Bloom Up")
	upMip0View = upReadViews[0]

	return downTex, downReadViews, downStorageViews, upTex, upReadViews, upStorageViews, upMip0View, mipCount, nil
}

func (b *wgpuRendererBackendImpl) RegisterCompositionPipeline(p pipeline.Pipeline) error {
	vertexShader := p.Shader(shader.ShaderTypeVertex)
	if vertexShader == nil {
		return errors.New("vertex shader must be set to create a composition pipeline")
	}

	fragmentShader := p.Shader(shader.ShaderTypeFragment)
	if fragmentShader == nil {
		return errors.New("fragment shader must be set to create a composition pipeline")
	}

	vs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: vertexShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: vertexShader.Source(),
		},
	})

	fs := b.device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: fragmentShader.Key(),
		WGSLSource: &wgpu.ShaderSourceWGSL{
			Code: fragmentShader.Source(),
		},
	})

	mergedDescriptors := mergeBindGroupLayouts(
		vertexShader.BindGroupLayoutDescriptors(),
		fragmentShader.BindGroupLayoutDescriptors(),
	)

	maxGroup := -1
	for g := range mergedDescriptors {
		if g > maxGroup {
			maxGroup = g
		}
	}
	bindGroupLayouts := make([]*wgpu.BindGroupLayout, maxGroup+1)
	for g, desc := range mergedDescriptors {
		layout := b.device.CreateBindGroupLayout(&desc)
		bindGroupLayouts[g] = layout
	}

	pipelineLayout := b.device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		Label:            p.PipelineKey(),
		BindGroupLayouts: bindGroupLayouts,
	})

	// Full-screen triangle: no vertex buffers needed. The vertex shader
	// generates positions and UVs from the built-in vertex_index.
	created := b.device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Label:  p.PipelineKey() + " Composition Pipeline",
		Layout: pipelineLayout,
		Vertex: wgpu.VertexState{
			Module:     vs,
			EntryPoint: vertexShader.EntryPoint(),
		},
		Fragment: &wgpu.FragmentState{
			Module:     fs,
			EntryPoint: fragmentShader.EntryPoint(),
			Targets: []wgpu.ColorTargetState{
				{
					Format:    *b.surfaceFormat,
					WriteMask: wgpu.ColorWriteMaskAll,
				},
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

	p.SetRenderPipeline(created)
	return nil
}

func (b *wgpuRendererBackendImpl) BeginCompositionFrame() error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.compositionSurface != nil {
		return fmt.Errorf("previous composition frame surface not yet presented")
	}

	surfaceTexture := b.surface.GetCurrentTexture()
	swapchainView := surfaceTexture.Texture.CreateView(nil)
	encoder := b.device.CreateCommandEncoder(nil)

	// Browser builds render composition into the offscreen target and append
	// the linear->sRGB encode pass in EndCompositionFrame.
	view, canvasView := b.jsPresentTargets(swapchainView)

	b.compositionFrameEncoder = encoder
	b.compositionSurface = surfaceTexture.Texture
	b.compositionView = view
	b.compositionPresentView = canvasView
	return nil
}

func (b *wgpuRendererBackendImpl) BeginCompositionPass() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.compositionFrameEncoder == nil {
		return
	}

	pass := b.compositionFrameEncoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{
			{
				View:       b.compositionView,
				LoadOp:     wgpu.LoadOpClear,
				StoreOp:    wgpu.StoreOpStore,
				ClearValue: wgpu.Color{R: 0.0, G: 0.0, B: 0.0, A: 1.0},
			},
		},
	})
	b.compositionPass = pass
}

func (b *wgpuRendererBackendImpl) CompositionDrawCall(
	p pipeline.Pipeline,
	bindGroups []bind_group_provider.BindGroupProvider,
) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.compositionPass == nil {
		return
	}

	renderPipeline := p.Pipeline().(*wgpu.RenderPipeline)
	b.compositionPass.SetPipeline(renderPipeline)

	for i, bg := range bindGroups {
		b.compositionPass.SetBindGroup(uint32(i), bg.BindGroup(), nil)
	}

	// Full-screen triangle: 3 vertices, 1 instance, no vertex/index buffers.
	b.compositionPass.Draw(3, 1, 0, 0)
}

func (b *wgpuRendererBackendImpl) EndCompositionPass() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.compositionPass == nil {
		return
	}

	b.compositionPass.End()
	b.compositionPass = nil
}

func (b *wgpuRendererBackendImpl) EndCompositionFrame() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.compositionFrameEncoder == nil {
		return
	}

	if b.timestampEnabled {
		b.compositionFrameEncoder.ResolveQuerySet(b.timestampQuerySet, 0, uint32(b.timestampSlotCount), b.timestampResolveBuffer, 0)
	}

	// Browser builds append the linear->sRGB encode pass before finishing.
	b.jsPresentPass(b.compositionFrameEncoder, b.compositionPresentView)

	commandBuffer := b.compositionFrameEncoder.Finish(nil)

	b.pendingCommandBuffers = append(b.pendingCommandBuffers, commandBuffer)
	b.compositionFrameEncoder.Release()
	b.compositionFrameEncoder = nil
}

func (b *wgpuRendererBackendImpl) FlushFrame() wgpu.SubmissionIndex {
	b.mu.Lock()
	defer b.mu.Unlock()

	if len(b.pendingCommandBuffers) == 0 {
		b.currentFrameSlot = (b.currentFrameSlot + 1) % b.frameInFlightCount
		return wgpu.SubmissionIndex(0)
	}

	idx := b.queue.Submit(b.pendingCommandBuffers...)
	for _, cb := range b.pendingCommandBuffers {
		cb.Release()
	}
	b.pendingCommandBuffers = b.pendingCommandBuffers[:0]
	b.computeFrameCount = 0

	b.slotSubmitIndex[b.currentFrameSlot] = idx
	b.slotSubmitValid[b.currentFrameSlot] = true
	b.currentFrameSlot = (b.currentFrameSlot + 1) % b.frameInFlightCount

	return idx
}

func (b *wgpuRendererBackendImpl) WaitIdle() {
	b.device.Poll(true, nil)
	b.slotSubmitValid = [2]bool{}
}

func (b *wgpuRendererBackendImpl) GPUTimings() map[string]float64 {
	return nil
}

func (b *wgpuRendererBackendImpl) SyncGPUTimestamps() {
	slot := b.currentFrameSlot
	if !b.slotSubmitValid[slot] {
		return
	}
	index := uint64(b.slotSubmitIndex[slot])
	b.device.Poll(true, &index)
}

func (b *wgpuRendererBackendImpl) CurrentFrameSlot() int {
	return b.currentFrameSlot
}

// mergeBindGroupLayouts merges the bind group layout descriptors from a vertex and fragment shader
// into a unified set of descriptors suitable for a render pipeline layout.
//
// For each group index present in either shader:
//   - Entries with the same binding number have their Visibility flags ORed together
//   - Entries unique to one shader are included with their original visibility
//
// Parameters:
//   - vertexLayouts: bind group layout descriptors from the vertex shader
//   - fragmentLayouts: bind group layout descriptors from the fragment shader
//
// Returns:
//   - map[int]wgpu.BindGroupLayoutDescriptor: the merged descriptors keyed by group index
func mergeBindGroupLayouts(
	vertexLayouts, fragmentLayouts map[int]wgpu.BindGroupLayoutDescriptor,
) map[int]wgpu.BindGroupLayoutDescriptor {
	merged := make(map[int]wgpu.BindGroupLayoutDescriptor)

	// collect all group indices from both maps
	groupIndices := make(map[int]bool)
	for g := range vertexLayouts {
		groupIndices[g] = true
	}
	for g := range fragmentLayouts {
		groupIndices[g] = true
	}

	for g := range groupIndices {
		vDesc, hasV := vertexLayouts[g]
		fDesc, hasF := fragmentLayouts[g]

		switch {
		case hasV && !hasF:
			// group only in vertex shader — use as-is
			merged[g] = vDesc
		case hasF && !hasV:
			// group only in fragment shader — use as-is
			merged[g] = fDesc
		default:
			// group in both — merge entries by binding number
			entryMap := make(map[uint32]wgpu.BindGroupLayoutEntry)
			for _, e := range vDesc.Entries {
				entryMap[e.Binding] = e
			}
			for _, e := range fDesc.Entries {
				if existing, ok := entryMap[e.Binding]; ok {
					// same binding in both stages — OR the visibility
					existing.Visibility |= e.Visibility
					entryMap[e.Binding] = existing
				} else {
					entryMap[e.Binding] = e
				}
			}

			// flatten back to a sorted slice
			entries := make([]wgpu.BindGroupLayoutEntry, 0, len(entryMap))
			for _, e := range entryMap {
				entries = append(entries, e)
			}
			// sort by binding for deterministic layout
			sort.Slice(entries, func(i, j int) bool {
				return entries[i].Binding < entries[j].Binding
			})

			merged[g] = wgpu.BindGroupLayoutDescriptor{
				Label:   vDesc.Label, // or generate a composite label
				Entries: entries,
			}
		}
	}

	return merged
}
