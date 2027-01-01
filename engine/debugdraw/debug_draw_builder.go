package debugdraw

import (
	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	bgp "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
)

// DebugDrawOption is a functional option for configuring a debugDrawImpl.
type DebugDrawOption func(d *debugDrawImpl)

// WithDepthTestEnabled sets whether debug wireframes are depth-tested against
// scene geometry. Defaults to true, so wireframes are occluded by geometry;
// false renders the wireframe through geometry (x-ray).
//
// Parameters:
//   - enabled: true to depth-test wireframes against scene geometry, false to render through it
//
// Returns:
//   - DebugDrawOption: a function that applies the depth-test option
func WithDepthTestEnabled(enabled bool) DebugDrawOption {
	return func(d *debugDrawImpl) {
		d.depthTestEnabled = enabled
	}
}

// WithInitialVertexCapacity sets the initial number of line vertices the GPU
// vertex and index buffers are sized to hold. Defaults to 4096 vertices.
//
// Parameters:
//   - capacity: the initial vertex capacity; values <= 0 fall back to the default
//
// Returns:
//   - DebugDrawOption: a function that applies the initial capacity option
func WithInitialVertexCapacity(capacity int) DebugDrawOption {
	return func(d *debugDrawImpl) {
		d.capacity = capacity
	}
}

// NewDebugDraw creates a DebugDraw backed by the given renderer. It builds the
// wireframe line pipeline, the self-contained camera bind group, and the mesh
// buffers used to upload queued line vertices. The wireframe pipeline is
// registered lazily on the first Render call so it is compiled against the
// render target format current at first use (for example the HDR format set
// when scene composition is initialized) rather than the swapchain format
// present at construction time. Panics when r is nil or when any bind group
// initialization step fails.
//
// Parameters:
//   - r: the renderer used to allocate GPU resources and issue draw calls
//   - options: variadic list of DebugDrawOption functions to configure the drawer
//
// Returns:
//   - DebugDraw: a new configured DebugDraw instance
func NewDebugDraw(r renderer.Renderer, options ...DebugDrawOption) DebugDraw {
	if r == nil {
		panic("debugdraw: renderer must not be nil")
	}

	d := &debugDrawImpl{
		r:                r,
		depthTestEnabled: true,
	}
	for _, opt := range options {
		opt(d)
	}
	if d.depthTestEnabled {
		d.pipelineKey = pipelineKeyDepth
	} else {
		d.pipelineKey = pipelineKeyXray
	}
	if d.capacity <= 0 {
		d.capacity = defaultVertexCapacity
	}
	d.vertices = make([]model.GPUVertex, 0, d.capacity)

	vertShader := shader.NewShader("_debugdraw_wireframe_vert", shader.ShaderTypeVertex, "engine/debugdraw/assets/wireframe-vert.wgsl")
	fragShader := shader.NewShader("_debugdraw_wireframe_frag", shader.ShaderTypeFragment, "engine/debugdraw/assets/wireframe-frag.wgsl")

	pipelineOpts := []pipeline.PipelineBuilderOption{
		pipeline.WithVertexShader(vertShader),
		pipeline.WithFragmentShader(fragShader),
		pipeline.WithTopology(wgpu.PrimitiveTopologyLineList),
		pipeline.WithCullMode(wgpu.CullModeNone),
		pipeline.WithDepthWriteEnabled(false),
		pipeline.WithDepthTestEnabled(d.depthTestEnabled),
	}
	if d.depthTestEnabled {
		pipelineOpts = append(pipelineOpts, pipeline.WithDepthCompare(wgpu.CompareFunctionLessEqual))
	}
	d.pipeline = pipeline.NewPipeline(d.pipelineKey, pipeline.PipelineTypeRender, pipelineOpts...)

	d.cameraProvider = bgp.NewBindGroupProvider("_debugdraw_wireframe_camera")
	if err := r.InitBindGroup(d.cameraProvider, vertShader.BindGroupLayoutDescriptor(0), nil, nil); err != nil {
		panic("debugdraw: failed to initialize camera bind group: " + err.Error())
	}

	vertexBuffer := r.CreateBuffer(
		"_debugdraw_wireframe_vertex_buffer",
		uint64(d.capacity*model.StaticVertexStride),
		wgpu.BufferUsageVertex|wgpu.BufferUsageCopyDst,
	)
	indexBuffer := r.CreateBuffer(
		"_debugdraw_wireframe_index_buffer",
		uint64(d.capacity*4),
		wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst,
	)
	d.writeIdentityIndices(indexBuffer, d.capacity)

	d.meshProvider = bgp.NewBindGroupProvider(
		"_debugdraw_wireframe_mesh",
		bgp.WithVertexBuffer(vertexBuffer),
		bgp.WithIndexBuffer(indexBuffer),
		bgp.WithIndexCount(0),
	)

	d.Delegate = d
	return d
}
