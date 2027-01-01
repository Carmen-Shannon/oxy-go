// Package renderer defines the high-level rendering orchestration layer built on top of a renderer backend.
//
// The package centers on [Renderer], which coordinates pipeline and material caching,
// bind group and GPU buffer/texture initialization, and per-frame pass orchestration
// across compute, geometry/shadow, gbuffer, and composition stages.
package renderer

import (
	"fmt"
	"maps"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
)

// ComputeGroupProvider pairs a WGSL group index with the BindGroupProvider that
// supplies the bind group for that group slot in a compute dispatch.
type ComputeGroupProvider struct {
	Group    uint32
	Provider bind_group_provider.BindGroupProvider
}

// ComputeDispatch groups a compute pipeline key, an ordered list of group providers,
// and the workgroup dispatch dimensions for use with DispatchComputeBatch.
type ComputeDispatch struct {
	PipelineKey    string
	Providers      []ComputeGroupProvider
	WorkGroupCount [3]uint32
	// IndirectBuffer, when non-nil, causes the backend to perform an indirect
	// workgroup dispatch using the workgroup counts stored at IndirectOffset.
	IndirectBuffer *wgpu.Buffer
	// IndirectOffset is the byte offset into IndirectBuffer where the indirect
	// dispatch workgroup counts are stored. When IndirectBuffer is nil, the
	// backend dispatches directly using WorkGroupCount.
	IndirectOffset uint64
}

// ComputeDispatchEntry is the resolved form of ComputeDispatch used between
// the renderer impl and the backend — the pipeline key has been resolved to a Pipeline object.
type ComputeDispatchEntry struct {
	Pipeline       pipeline.Pipeline
	Providers      []ComputeGroupProvider
	WorkGroupCount [3]uint32
	// IndirectBuffer, when non-nil, causes the backend to perform an indirect
	// workgroup dispatch using the workgroup counts stored at IndirectOffset.
	IndirectBuffer *wgpu.Buffer
	// IndirectOffset is the byte offset into IndirectBuffer where the indirect
	// dispatch workgroup counts are stored. When IndirectBuffer is nil, the
	// backend dispatches directly using WorkGroupCount.
	IndirectOffset uint64
}

// Renderer defines the interface for the rendering system.
//
// This is a high-level API designed to simplify rendering tasks into a streamlined and idiomatic flow.
// The Renderer manages a cache of shaders and pipelines, allowing for easy retrieval and management of these resources.
// The Renderer also implements a backend which allows for multiple backend API implementations to exist.
type Renderer interface {
	common.Delegate[Renderer]

	// Pipeline retrieves the cached Pipeline associated with the given key.
	// If the Pipeline does not exist, this will return nil.
	//
	// Parameters:
	//   - key: the unique identifier for the Pipeline to retrieve
	//
	// Returns:
	//   - pipeline.Pipeline: the Pipeline associated with the key, or nil if not found
	Pipeline(key string) pipeline.Pipeline

	// Pipelines retrieves the entire cache of Pipelines.
	//
	// Returns:
	//   - map[string]pipeline.Pipeline: a map of pipeline keys to their corresponding Pipeline objects
	Pipelines() map[string]pipeline.Pipeline

	// RegisterPipelines registers one or more pipelines by creating the corresponding GPU
	// pipeline objects (render or compute) via the backend, then caching them by PipelineKey.
	// Pipelines whose keys are already registered are skipped to avoid duplicate GPU resource creation.
	//
	// Parameters:
	//   - pipelines: the Pipelines to register
	//
	// Returns:
	//   - error: an error if pipeline creation fails
	RegisterPipelines(pipelines ...pipeline.Pipeline) error

	// SetPipeline adds or updates a Pipeline in the cache with the given key.
	//
	// Parameters:
	//   - key: the unique identifier for the Pipeline to add or update in the cache
	//   - p: the Pipeline to add or update in the cache
	SetPipeline(key string, p pipeline.Pipeline)

	// SetPipelines replaces the entire pipeline cache with the provided map of Pipelines.
	//
	// Parameters:
	//   - pipelines: a map of pipeline keys to their corresponding Pipeline objects to set as the new cache
	SetPipelines(pipelines map[string]pipeline.Pipeline)

	// Resize configures the underlying backend to handle a new surface size.
	// This should be called when re-sizing the window or when the surface size should change.
	//
	// Parameters:
	//   - width: the new width of the surface in pixels
	//   - height: the new height of the surface in pixels
	Resize(width, height int)

	// InitMeshBuffers creates GPU vertex and index buffers from raw byte data and stores them
	// on the given BindGroupProvider for later use in draw calls.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created buffers on
	//   - vertexData: the raw vertex data bytes to upload to the GPU
	//   - indexData: the raw index data bytes to upload to the GPU
	//   - indexCount: the number of indices, used for draw calls
	//
	// Returns:
	//   - error: an error if buffer creation fails
	InitMeshBuffers(provider bind_group_provider.BindGroupProvider, vertexData, indexData []byte, indexCount int) error

	// InitBindGroup creates GPU buffers and a bind group from a layout descriptor and stores them
	// on the given BindGroupProvider. Textures and samplers must be initialized via InitTextureView
	// and InitSampler before calling this method. Buffer usage and size can be overridden per binding.
	// Any previous bind-group handle on the provider is released and replaced; buffers, textures,
	// samplers, and the bind group layout are retained.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created bind group on
	//   - descriptor: the layout descriptor defining the bind group entries
	//   - bufferUsageOverrides: additional buffer usage flags to OR into the derived usage, keyed by binding index (nil safe)
	//   - bufferSizeOverrides: custom buffer sizes to use instead of MinBindingSize, keyed by binding index (nil safe)
	//
	// Returns:
	//   - error: an error if bind group creation fails
	InitBindGroup(provider bind_group_provider.BindGroupProvider, descriptor wgpu.BindGroupLayoutDescriptor, bufferUsageOverrides map[int]wgpu.BufferUsage, bufferSizeOverrides map[int]uint64) error

	// InitTextureView creates a GPU texture from staging data and stores the resulting texture view
	// on the given BindGroupProvider at the specified binding index. Must be called before InitBindGroup
	// for any texture bindings.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created texture view on
	//   - bindingKey: the binding index for this texture
	//   - stagingData: the pixel data and dimensions for the texture
	//
	// Returns:
	//   - error: an error if texture creation fails
	InitTextureView(provider bind_group_provider.BindGroupProvider, bindingKey int, stagingData common.TextureStagingData) error

	// InitSampler creates a GPU sampler from staging data and stores it on the given BindGroupProvider
	// at the specified binding index. Must be called before InitBindGroup for any sampler bindings.
	//
	// Parameters:
	//   - provider: the BindGroupProvider to store the created sampler on
	//   - bindingKey: the binding index for this sampler
	//   - samplerStagingData: the sampler configuration
	//
	// Returns:
	//   - error: an error if sampler creation fails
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

	// WriteRawBuffer writes data directly to a GPU buffer at the given byte offset
	// using the device queue. This bypasses the BindGroupProvider lookup and is
	// useful for updating standalone buffers not yet associated with any provider.
	//
	// Parameters:
	//   - buf: the GPU buffer to write to
	//   - offset: byte offset within the buffer
	//   - data: the raw bytes to upload
	WriteRawBuffer(buf *wgpu.Buffer, offset uint64, data []byte)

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

	// BeginComputeFrame creates a single command encoder for batching all compute dispatches
	// within a frame into one GPU submission. Must be paired with EndComputeFrame after all
	// DispatchComputeBatch calls for the frame.
	BeginComputeFrame()

	// EndComputeFrame finishes the batched compute command encoder and submits the resulting
	// command buffer to the GPU queue. Must be called after BeginComputeFrame and all
	// DispatchComputeBatch calls for the frame.
	EndComputeFrame()

	// DispatchComputeBatch encodes all dispatches in the slice into a single compute pass.
	// Within the pass, SetPipeline is called only when the PipelineKey changes between
	// consecutive entries, reducing pass-boundary overhead. All dispatches must be within
	// an open BeginComputeFrame/EndComputeFrame block.
	//
	// Parameters:
	//   - dispatches: ordered slice of ComputeDispatch entries to encode
	DispatchComputeBatch(dispatches []ComputeDispatch)

	// BeginFrame acquires the swapchain texture and begins the main render pass.
	// Must be paired with EndFrame after all DrawCall invocations within a single frame.
	//
	// Returns:
	//   - error: an error if the swapchain texture could not be acquired
	BeginFrame() error

	// DrawCall encodes a single instanced draw command within the current render pass.
	// Multiple DrawCall invocations can be made between BeginFrame and EndFrame.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached render Pipeline to use
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - instanceCount: the number of instances to draw
	//   - bindGroups: a slice of BindGroupProviders whose BindGroups will be set on the render pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	DrawCall(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider) error

	// DrawCallIndirect encodes a single indirect instanced draw command within the current render pass.
	// The instance count is read from the indirectBuffer on the GPU, allowing the compute shader to
	// control how many instances are drawn without CPU readback.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached render Pipeline to use
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - indirectBuffer: the GPU buffer containing DrawIndexedIndirect arguments (20 bytes)
	//   - bindGroups: a slice of BindGroupProviders whose BindGroups will be set on the render pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	DrawCallIndirect(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider) error

	// EndFrame ends the current render pass and submits the command buffer to the GPU.
	// Does not present the surface — call Present() after EndFrame to display the frame.
	// Must be called after BeginFrame and all DrawCall invocations within a single frame.
	EndFrame()

	// Present presents the surface to the display and releases the swapchain texture.
	// Must be called once per frame after EndFrame.
	Present()

	// SetPresentMode sets the surface present mode which controls how frames are delivered to the display.
	// A call to Resize is required after changing this for the new mode to take effect.
	//
	// Parameters:
	//   - mode: the PresentMode to use (VSync, Uncapped, or TripleBuffered)
	SetPresentMode(mode PresentMode)

	// BeginGeometryFrame opens a shared command encoder that merges shadow and G-Buffer
	// render passes into a single GPU submission, reducing per-frame driver overhead.
	// Uses reference counting so nested Begin/End pairs are safe. Must be paired with
	// EndGeometryFrame after all shadow and G-Buffer passes.
	BeginGeometryFrame()

	// EndGeometryFrame decrements the geometry frame reference count and, when it
	// reaches zero, finishes the shared command encoder and submits the resulting
	// command buffer to the GPU queue.
	EndGeometryFrame()

	// BeginShadowFrame creates a command encoder for batching shadow depth passes.
	// Must be paired with EndShadowFrame. When a geometry frame is active, the
	// shadow encoder aliases the shared geometry encoder.
	BeginShadowFrame()

	// ShadowDrawCall encodes a single instanced draw command within the current shadow pass.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached shadow Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - instanceCount: the number of instances to draw
	//   - bindGroups: bind group providers for the shadow pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	ShadowDrawCall(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider) error

	// ShadowDrawCallIndirect encodes a single indirect instanced draw command within the
	// current shadow pass. The instance count is read from the indirectBuffer on the GPU.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached shadow Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - indirectBuffer: the GPU buffer containing DrawIndexedIndirect arguments
	//   - bindGroups: bind group providers for the shadow pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	ShadowDrawCallIndirect(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider) error

	// EndShadowFrame finishes the shadow command encoder and submits to the GPU queue.
	EndShadowFrame()

	// CreateShadowDepthTexture creates a Depth32Float shadow atlas texture for
	// depth-only shadow rendering.
	//
	// Parameters:
	//   - width: the width of the shadow atlas in pixels
	//   - height: the height of the shadow atlas in pixels
	//
	// Returns:
	//   - depthView: the texture view for the depth attachment
	//   - depthTex: the underlying depth texture
	CreateShadowDepthTexture(width, height int) (depthView *wgpu.TextureView, depthTex *wgpu.Texture)

	// CreateComparisonSampler creates a comparison sampler for PCF shadow lookups.
	//
	// Returns:
	//   - *wgpu.Sampler: the created comparison sampler
	CreateComparisonSampler() *wgpu.Sampler

	// CreateLinearSampler creates a standard linear filtering sampler for
	// post-processing passes (SSAO, SSR, composition).
	//
	// Returns:
	//   - *wgpu.Sampler: the created linear sampler
	CreateLinearSampler() *wgpu.Sampler

	// RegisterShadowDepthPipeline creates a depth-only render pipeline for shadow maps.
	RegisterShadowDepthPipeline(p pipeline.Pipeline) error

	// BeginShadowAtlasPass opens a single depth-only render pass targeting the full
	// atlas texture, clearing depth to 1.0 via LoadOpClear. All tiles for this atlas
	// share one render pass encoder. Must be called after BeginShadowFrame and before
	// any SetShadowViewport or ShadowDrawCall* calls for this atlas.
	// Close the pass with EndShadowAtlasPass when all tiles are complete.
	BeginShadowAtlasPass(depthView *wgpu.TextureView)

	// SetShadowViewport sets the viewport and scissor rect on the currently-open
	// shadow atlas render pass, constraining rasterization to the specified tile region.
	// Must be called before issuing ShadowDrawCall*/ShadowDrawCallIndirect for each tile.
	// Parameters x, y are the tile origin in texels; width, height are the tile dimensions.
	SetShadowViewport(x, y, width, height uint32)

	// EndShadowAtlasPass closes the shadow atlas render pass opened by BeginShadowAtlasPass.
	// Must be called after all tiles for this atlas have been drawn.
	EndShadowAtlasPass()

	// BeginGBufferFrame creates a command encoder for batching G-Buffer geometry
	// pre-pass draw calls. Must be paired with EndGBufferFrame.
	BeginGBufferFrame()

	// GBufferDrawCall encodes a single instanced draw command within the current
	// G-Buffer MRT render pass.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached G-Buffer Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - instanceCount: the number of instances to draw
	//   - bindGroups: bind group providers for the G-Buffer pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	GBufferDrawCall(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider) error

	// GBufferDrawCallIndirect encodes a single indirect instanced draw command within
	// the current G-Buffer MRT render pass. The instance count is read from the
	// indirectBuffer on the GPU.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached G-Buffer Pipeline
	//   - meshProvider: the BindGroupProvider holding vertex and index buffers
	//   - indirectBuffer: the GPU buffer containing DrawIndexedIndirect arguments
	//   - bindGroups: bind group providers for the G-Buffer pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	GBufferDrawCallIndirect(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider) error

	// EndGBufferPass ends the current G-Buffer MRT render pass.
	EndGBufferPass()

	// EndGBufferFrame finishes the G-Buffer command encoder and submits to the GPU queue.
	EndGBufferFrame()

	// BeginGBufferPass starts an MRT render pass targeting the G-Buffer textures.
	// Must be called between BeginGBufferFrame and EndGBufferFrame.
	//
	// Parameters:
	//   - normView: texture view for the normal MRT attachment
	//   - albedoView: texture view for the albedo MRT attachment
	//   - depthView: texture view for the depth-stencil attachment
	BeginGBufferPass(normView, albedoView, depthView *wgpu.TextureView)

	// CreateGBufferTextures creates the GPU textures required for the G-Buffer
	// geometry pre-pass.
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

	// RegisterGBufferPipeline registers a render pipeline for the G-Buffer
	// geometry pre-pass with MRT color targets and caches it.
	//
	// Parameters:
	//   - p: the pipeline object containing the G-Buffer vertex and fragment shaders
	//
	// Returns:
	//   - error: an error if pipeline creation fails
	RegisterGBufferPipeline(p pipeline.Pipeline) error

	// CreateSSAOTextures creates the GPU textures required for screen-space
	// ambient occlusion.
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
	// resolve target. Uses the main frame state so that DrawCall and EndFrame work
	// without modification.
	//
	// Parameters:
	//   - colorView: the render target texture view (MSAA or HDR)
	//   - resolveView: the HDR resolve target (nil when MSAA is off)
	//   - depthView: the depth-stencil attachment texture view
	//   - sampleCount: the MSAA sample count (1 when disabled)
	BeginHDRFrame(colorView, resolveView, depthView *wgpu.TextureView, sampleCount uint32)

	// CreateCompositionTextures creates the GPU textures required for the HDR
	// composition pipeline: an RGBA16Float HDR texture, an optional MSAA texture,
	// and a Depth24Plus depth texture.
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
	// reflection output.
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
	// Not ping-ponged — CAS writes a fresh sharpened frame every frame.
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
	// full mip chain, plus per-mip read and storage texture views.
	//
	// Parameters:
	//   - width: texture width in pixels (should match G-Buffer depth width)
	//   - height: texture height in pixels (should match G-Buffer depth height)
	//
	// Returns:
	//   - hizView: full mip chain texture view for SSR reads
	//   - hizTex: the underlying Hi-Z texture
	//   - mipReadViews: per-mip texture views for downsample input
	//   - mipStorageViews: per-mip storage texture views for downsample output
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

	// RegisterCompositionPipeline registers a render pipeline for the fullscreen
	// composition / tone mapping pass and caches it by PipelineKey.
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
	// the fullscreen composition draw.
	BeginCompositionPass()

	// CompositionDrawCall encodes a fullscreen triangle draw command within the
	// current composition render pass.
	//
	// Parameters:
	//   - pipelineKey: the unique identifier for the cached composition Pipeline
	//   - bindGroups: bind group providers for the composition pass
	//
	// Returns:
	//   - error: an error if the pipeline is not found
	CompositionDrawCall(pipelineKey string, bindGroups []bind_group_provider.BindGroupProvider) error

	// EndCompositionPass ends the current composition render pass.
	EndCompositionPass()

	// EndCompositionFrame finishes the composition command encoder and submits
	// to the GPU queue.
	EndCompositionFrame()

	// FlushFrame submits all accumulated per-frame command buffers to the GPU in a
	// single queue submission, releases each command buffer, and clears the pending
	// slice. It stores the returned SubmissionIndex for the current frame slot,
	// advances the slot, and returns the index so callers can observe it.
	FlushFrame() wgpu.SubmissionIndex

	// WaitIdle blocks until all in-flight GPU work has completed.
	// Must be called before releasing GPU resources (e.g., on window resize).
	WaitIdle()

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

	// SetInjections sets the injection map used for WGSL shader pre-processing.
	// Values in the map are injected into shaders that use @oxy:inject annotations.
	//
	// Parameters:
	//   - injections: map of injection keys to WGSL-formatted values.
	SetInjections(injections map[string]string)

	// GPUTimings returns the GPU execution time in milliseconds for each render phase
	// from the previous frame, keyed by phase label (e.g. "GPU_Compute1", "GPU_Geometry").
	// Always returns nil — GPU timestamp readback via MapAsync is permanently disabled due to
	// a library-level bug in github.com/Carmen-Shannon/webgpu.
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

	// Snapshot returns a JSON-ready map capturing the renderer's configuration —
	// backend type, resolved present mode, MSAA sample count, software renderer
	// forcing, GPU serialized profiling, and shader injections. The pipeline
	// cache, backend GPU handles, and runtime frame state are intentionally
	// excluded.
	//
	// Returns:
	//   - map[string]any: the JSON-ready renderer snapshot map
	Snapshot() map[string]any
}

var _ Renderer = &renderer{}

func (r *renderer) Resize(width, height int) { r.backend.ConfigureSurface(width, height) }
func (r *renderer) SetPresentMode(mode PresentMode) {
	r.presentMode = mode
	r.backend.SetPresentMode(mode)
}
func (r *renderer) Pipelines() map[string]pipeline.Pipeline             { return r.pipelineCache }
func (r *renderer) SetPipelines(pipelines map[string]pipeline.Pipeline) { r.pipelineCache = pipelines }
func (r *renderer) BeginComputeFrame()                                  { r.backend.BeginComputeFrame() }
func (r *renderer) EndComputeFrame()                                    { r.backend.EndComputeFrame() }
func (r *renderer) BeginFrame() error                                   { return r.backend.BeginFrame() }
func (r *renderer) EndFrame()                                           { r.backend.EndFrame() }
func (r *renderer) Present()                                            { r.backend.Present() }
func (r *renderer) BeginGeometryFrame()                                 { r.backend.BeginGeometryFrame() }
func (r *renderer) EndGeometryFrame()                                   { r.backend.EndGeometryFrame() }
func (r *renderer) BeginShadowFrame()                                   { r.backend.BeginShadowFrame() }
func (r *renderer) EndShadowFrame()                                     { r.backend.EndShadowFrame() }
func (r *renderer) EndGBufferPass()                                     { r.backend.EndGBufferPass() }
func (r *renderer) EndGBufferFrame()                                    { r.backend.EndGBufferFrame() }
func (r *renderer) BeginCompositionFrame() error                        { return r.backend.BeginCompositionFrame() }
func (r *renderer) BeginCompositionPass()                               { r.backend.BeginCompositionPass() }
func (r *renderer) EndCompositionPass()                                 { r.backend.EndCompositionPass() }
func (r *renderer) EndCompositionFrame()                                { r.backend.EndCompositionFrame() }
func (r *renderer) FlushFrame() wgpu.SubmissionIndex                    { return r.backend.FlushFrame() }
func (r *renderer) WaitIdle()                                           { r.backend.WaitIdle() }
func (r *renderer) SampleCount() uint32                                 { return r.backend.SampleCount() }
func (r *renderer) MaxTextureDimension2D() uint32                       { return r.backend.MaxTextureDimension2D() }
func (r *renderer) SetInjections(injections map[string]string)          { r.injections = injections }
func (r *renderer) GPUTimings() map[string]float64                      { return r.backend.GPUTimings() }
func (r *renderer) SyncGPUTimestamps()                                  { r.backend.SyncGPUTimestamps() }
func (r *renderer) CurrentFrameSlot() int                               { return r.backend.CurrentFrameSlot() }
func (r *renderer) BeginGBufferFrame()                                  { r.backend.BeginGBufferFrame() }

func (r *renderer) Pipeline(key string) pipeline.Pipeline {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.pipelineCache[key]
}

func (r *renderer) RegisterPipelines(pipelines ...pipeline.Pipeline) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, p := range pipelines {
		key := p.PipelineKey()
		if _, exists := r.pipelineCache[key]; exists {
			continue
		}
		switch p.Type() {
		case pipeline.PipelineTypeCompute:
			if err := r.backend.RegisterComputePipeline(p); err != nil {
				return err
			}
		case pipeline.PipelineTypeRender:
			if err := r.backend.RegisterRenderPipeline(p); err != nil {
				return err
			}
		}
		r.pipelineCache[key] = p
	}
	return nil
}

func (r *renderer) SetPipeline(key string, p pipeline.Pipeline) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.pipelineCache[key] = p
}

func (r *renderer) InitMeshBuffers(provider bind_group_provider.BindGroupProvider, vertexData, indexData []byte, indexCount int) error {
	return r.backend.InitMeshBuffers(provider, vertexData, indexData, indexCount)
}

func (r *renderer) InitBindGroup(provider bind_group_provider.BindGroupProvider, descriptor wgpu.BindGroupLayoutDescriptor, bufferUsageOverrides map[int]wgpu.BufferUsage, bufferSizeOverrides map[int]uint64) error {
	return r.backend.InitBindGroup(provider, descriptor, bufferUsageOverrides, bufferSizeOverrides)
}

func (r *renderer) InitTextureView(provider bind_group_provider.BindGroupProvider, bindingKey int, stagingData common.TextureStagingData) error {
	return r.backend.InitTextureView(provider, bindingKey, stagingData)
}

func (r *renderer) InitSampler(provider bind_group_provider.BindGroupProvider, bindingKey int, samplerStagingData common.SamplerStagingData) error {
	return r.backend.InitSampler(provider, bindingKey, samplerStagingData)
}

func (r *renderer) CreateBuffer(label string, size uint64, usage wgpu.BufferUsage) *wgpu.Buffer {
	return r.backend.CreateBuffer(label, size, usage)
}

func (r *renderer) CopyBufferToBuffer(src, dst *wgpu.Buffer, srcOffset, dstOffset, size uint64) {
	r.backend.CopyBufferToBuffer(src, dst, srcOffset, dstOffset, size)
}

func (r *renderer) ReadMappedBuffer(buf *wgpu.Buffer, offset, size uint64) ([]byte, error) {
	return r.backend.ReadMappedBuffer(buf, offset, size)
}

func (r *renderer) WriteBuffers(writes []bind_group_provider.BufferWrite) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.backend.WriteBuffers(writes)
}

func (r *renderer) WriteRawBuffer(buf *wgpu.Buffer, offset uint64, data []byte) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.backend.WriteRawBuffer(buf, offset, data)
}

func (r *renderer) WriteTexture(tex *wgpu.Texture, data []byte, width, height, bytesPerRow uint32) {
	r.backend.WriteTexture(tex, data, width, height, bytesPerRow)
}

func (r *renderer) DispatchComputeBatch(dispatches []ComputeDispatch) {
	r.mu.Lock()
	entries := make([]ComputeDispatchEntry, 0, len(dispatches))
	for _, d := range dispatches {
		p, exists := r.pipelineCache[d.PipelineKey]
		if !exists {
			continue
		}
		entries = append(entries, ComputeDispatchEntry{
			Pipeline:       p,
			Providers:      d.Providers,
			WorkGroupCount: d.WorkGroupCount,
			IndirectBuffer: d.IndirectBuffer,
			IndirectOffset: d.IndirectOffset,
		})
	}
	r.mu.Unlock()

	r.backend.DispatchComputeBatch(entries)
}

func (r *renderer) DrawCall(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("render pipeline %q not found in cache", pipelineKey)
	}

	r.backend.DrawCall(p, meshProvider, instanceCount, bindGroups)
	return nil
}

func (r *renderer) DrawCallIndirect(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("render pipeline %q not found in cache", pipelineKey)
	}

	r.backend.DrawCallIndirect(p, meshProvider, indirectBuffer, bindGroups)
	return nil
}

func (r *renderer) ShadowDrawCall(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("shadow pipeline %q not found in cache", pipelineKey)
	}

	r.backend.ShadowDrawCall(p, meshProvider, instanceCount, bindGroups)
	return nil
}

func (r *renderer) ShadowDrawCallIndirect(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("shadow pipeline %q not found in cache", pipelineKey)
	}

	r.backend.ShadowDrawCallIndirect(p, meshProvider, indirectBuffer, bindGroups)
	return nil
}

func (r *renderer) CreateShadowDepthTexture(width, height int) (depthView *wgpu.TextureView, depthTex *wgpu.Texture) {
	return r.backend.CreateShadowDepthTexture(width, height)
}

func (r *renderer) CreateComparisonSampler() *wgpu.Sampler {
	return r.backend.CreateComparisonSampler()
}
func (r *renderer) CreateLinearSampler() *wgpu.Sampler {
	return r.backend.CreateLinearSampler()
}

func (r *renderer) RegisterShadowDepthPipeline(p pipeline.Pipeline) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	key := p.PipelineKey()
	if _, exists := r.pipelineCache[key]; exists {
		return nil
	}

	if err := r.backend.RegisterShadowDepthPipeline(p); err != nil {
		return err
	}
	r.pipelineCache[key] = p
	return nil
}

func (r *renderer) BeginShadowAtlasPass(depthView *wgpu.TextureView) {
	r.backend.BeginShadowAtlasPass(depthView)
}

func (r *renderer) SetShadowViewport(x, y, width, height uint32) {
	r.backend.SetShadowViewport(x, y, width, height)
}

func (r *renderer) EndShadowAtlasPass() {
	r.backend.EndShadowAtlasPass()
}

func (r *renderer) GBufferDrawCall(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, instanceCount uint32, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("gbuffer pipeline %q not found in cache", pipelineKey)
	}

	r.backend.GBufferDrawCall(p, meshProvider, instanceCount, bindGroups)
	return nil
}

func (r *renderer) GBufferDrawCallIndirect(pipelineKey string, meshProvider bind_group_provider.BindGroupProvider, indirectBuffer *wgpu.Buffer, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("gbuffer pipeline %q not found in cache", pipelineKey)
	}

	r.backend.GBufferDrawCallIndirect(p, meshProvider, indirectBuffer, bindGroups)
	return nil
}

func (r *renderer) BeginGBufferPass(normView, albedoView, depthView *wgpu.TextureView) {
	r.backend.BeginGBufferPass(normView, albedoView, depthView)
}

func (r *renderer) CreateGBufferTextures(width, height int) (normView *wgpu.TextureView, normTex *wgpu.Texture, albedoView *wgpu.TextureView, albedoTex *wgpu.Texture, depthView *wgpu.TextureView, depthTex *wgpu.Texture) {
	return r.backend.CreateGBufferTextures(width, height)
}

func (r *renderer) RegisterGBufferPipeline(p pipeline.Pipeline) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	key := p.PipelineKey()
	if _, exists := r.pipelineCache[key]; exists {
		return nil
	}

	if err := r.backend.RegisterGBufferPipeline(p); err != nil {
		return err
	}
	r.pipelineCache[key] = p
	return nil
}

func (r *renderer) CreateSSAOTextures(width, height int) (rawView *wgpu.TextureView, rawTex *wgpu.Texture, blurredView *wgpu.TextureView, blurredTex *wgpu.Texture, scratchView *wgpu.TextureView, scratchTex *wgpu.Texture) {
	return r.backend.CreateSSAOTextures(width, height)
}

func (r *renderer) BeginHDRFrame(colorView, resolveView, depthView *wgpu.TextureView, sampleCount uint32) {
	r.backend.BeginHDRFrame(colorView, resolveView, depthView, sampleCount)
}

func (r *renderer) CreateCompositionTextures(width, height int, sampleCount uint32) (hdrView *wgpu.TextureView, hdrTex *wgpu.Texture, msaaView *wgpu.TextureView, msaaTex *wgpu.Texture, depthView *wgpu.TextureView, depthTex *wgpu.Texture) {
	return r.backend.CreateCompositionTextures(width, height, sampleCount)
}

// SnapshotHDRTextures ends the current HDR render pass, copies the HDR color
// texture, and resumes the HDR pass with LoadOpLoad. It is an optional
// capability used by the scene's fluid refraction path; backends that do not
// implement it are ignored.
func (r *renderer) SnapshotHDRTextures(srcColor, dstColor *wgpu.Texture, width, height uint32) {
	if snap, ok := r.backend.(interface {
		SnapshotHDRTextures(*wgpu.Texture, *wgpu.Texture, uint32, uint32)
	}); ok {
		snap.SnapshotHDRTextures(srcColor, dstColor, width, height)
	}
}

// SnapshotGBufferDepth ends the current G-buffer pass, copies the opaque
// single-sample G-buffer depth texture, and resumes the pass with LoadOpLoad.
// It is an optional capability used by the scene's fluid refraction path;
// backends that do not implement it are ignored.
func (r *renderer) SnapshotGBufferDepth(srcDepth, dstDepth *wgpu.Texture, width, height uint32) {
	if snap, ok := r.backend.(interface {
		SnapshotGBufferDepth(*wgpu.Texture, *wgpu.Texture, uint32, uint32)
	}); ok {
		snap.SnapshotGBufferDepth(srcDepth, dstDepth, width, height)
	}
}

// FluidFallbackColorView returns the backend's lazy 1×1 fluid refraction color
// fallback view, or nil when the backend does not implement the optional
// capability (e.g. mock backends in tests).
//
// Returns:
//   - the 1×1 fallback color texture view, or nil if unsupported
func (r *renderer) FluidFallbackColorView() *wgpu.TextureView {
	if fb, ok := r.backend.(interface{ FluidFallbackColorView() *wgpu.TextureView }); ok {
		return fb.FluidFallbackColorView()
	}
	return nil
}

// FluidFallbackDepthView returns the backend's lazy 1×1 fluid refraction depth
// fallback view, or nil when the backend does not implement the optional
// capability (e.g. mock backends in tests).
//
// Returns:
//   - the 1×1 fallback depth texture view, or nil if unsupported
func (r *renderer) FluidFallbackDepthView() *wgpu.TextureView {
	if fb, ok := r.backend.(interface{ FluidFallbackDepthView() *wgpu.TextureView }); ok {
		return fb.FluidFallbackDepthView()
	}
	return nil
}

func (r *renderer) CreateSSRTextures(width, height int) (ssrView *wgpu.TextureView, ssrTex *wgpu.Texture) {
	return r.backend.CreateSSRTextures(width, height)
}

func (r *renderer) CreateContactShadowTextures(width, height int) (csView *wgpu.TextureView, csTex *wgpu.Texture) {
	return r.backend.CreateContactShadowTextures(width, height)
}

func (r *renderer) CreateTAATextures(width, height int) (view0 *wgpu.TextureView, tex0 *wgpu.Texture, view1 *wgpu.TextureView, tex1 *wgpu.Texture) {
	return r.backend.CreateTAATextures(width, height)
}

func (r *renderer) CreateSharpenTexture(width, height int) (view *wgpu.TextureView, tex *wgpu.Texture) {
	return r.backend.CreateSharpenTexture(width, height)
}

func (r *renderer) CreateHiZTextures(width, height int) (hizView *wgpu.TextureView, hizTex *wgpu.Texture, mipReadViews []*wgpu.TextureView, mipStorageViews []*wgpu.TextureView, mipCount int) {
	return r.backend.CreateHiZTextures(width, height)
}

func (r *renderer) CreateBloomTextures(width, height int) (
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
	return r.backend.CreateBloomTextures(width, height)
}

func (r *renderer) RegisterCompositionPipeline(p pipeline.Pipeline) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	key := p.PipelineKey()
	if _, exists := r.pipelineCache[key]; exists {
		return nil
	}

	if err := r.backend.RegisterCompositionPipeline(p); err != nil {
		return err
	}
	r.pipelineCache[key] = p
	return nil
}

func (r *renderer) CompositionDrawCall(pipelineKey string, bindGroups []bind_group_provider.BindGroupProvider) error {
	r.mu.Lock()
	p, exists := r.pipelineCache[pipelineKey]
	r.mu.Unlock()

	if !exists {
		return fmt.Errorf("composition pipeline %q not found in cache", pipelineKey)
	}

	r.backend.CompositionDrawCall(p, bindGroups)
	return nil
}

func (r *renderer) SetRenderTargetFormat(format wgpu.TextureFormat) {
	r.backend.SetRenderTargetFormat(format)
}

func (r *renderer) Snapshot() map[string]any {
	injections := make(map[string]string, len(r.injections))
	maps.Copy(injections, r.injections)

	return map[string]any{
		"backend":                backendTypeString(r.backendType),
		"presentMode":            presentModeString(r.presentMode),
		"msaaSampleCount":        uint32(r.msaa),
		"forceSoftwareRenderer":  r.forceFallbackAdapter,
		"gpuSerializedProfiling": r.gpuSerializedProfiling,
		"shaderInjections":       injections,
	}
}
