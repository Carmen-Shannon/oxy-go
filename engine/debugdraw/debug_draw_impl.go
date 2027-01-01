package debugdraw

import (
	"errors"
	"math"
	"sync"
	"sync/atomic"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer"
	bgp "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
)

const (
	// defaultVertexCapacity is the default number of line vertices the GPU
	// vertex and index buffers are sized to hold.
	defaultVertexCapacity = 4096

	// sphereCircleSegments is the number of line segments per sphere great circle.
	sphereCircleSegments = 24

	// boxVertexCount is the number of line vertices appended per box (12 edges x 2 vertices).
	boxVertexCount = 24

	// sphereVertexCount is the number of line vertices appended per sphere
	// (3 circles x sphereCircleSegments x 2 vertices).
	sphereVertexCount = sphereCircleSegments * 3 * 2
)

const (
	circlePlaneXY = iota
	circlePlaneXZ
	circlePlaneYZ
)

const (
	// pipelineKeyDepth is the pipeline key for depth-tested wireframe primitives.
	pipelineKeyDepth = "_debugdraw_wireframe_depth"

	// pipelineKeyXray is the pipeline key for x-ray wireframe primitives rendered
	// without depth testing.
	pipelineKeyXray = "_debugdraw_wireframe_xray"
)

// errDrawerReleased is returned by Render once the drawer has been released.
var errDrawerReleased = errors.New("debugdraw: drawer released")

// debugDrawImpl is the implementation of the DebugDraw interface.
type debugDrawImpl struct {
	common.DelegateImpl[DebugDraw]

	r                  renderer.Renderer
	pipelineKey        string
	pipeline           pipeline.Pipeline
	pipelineMu         sync.Mutex
	pipelineRegistered bool
	cameraProvider     bgp.BindGroupProvider
	meshProvider       bgp.BindGroupProvider
	depthTestEnabled   bool
	capacity           int
	vertices           []model.GPUVertex
	enabled            atomic.Bool
	released           atomic.Bool
}

// ensureCapacity grows the GPU vertex and index buffers until they can hold at
// least needed vertices, then rewires the mesh provider to the new buffers.
func (d *debugDrawImpl) ensureCapacity(needed int) {
	if needed <= d.capacity {
		return
	}

	newCapacity := d.capacity
	for newCapacity < needed {
		newCapacity *= 2
	}

	oldVertexBuffer := d.meshProvider.VertexBuffer()
	oldIndexBuffer := d.meshProvider.IndexBuffer()

	newVertexBuffer := d.r.CreateBuffer(
		"_debugdraw_wireframe_vertex_buffer",
		uint64(newCapacity*model.StaticVertexStride),
		wgpu.BufferUsageVertex|wgpu.BufferUsageCopyDst,
	)
	newIndexBuffer := d.r.CreateBuffer(
		"_debugdraw_wireframe_index_buffer",
		uint64(newCapacity*4),
		wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst,
	)
	d.writeIdentityIndices(newIndexBuffer, newCapacity)

	d.meshProvider.SetVertexBuffer(newVertexBuffer)
	d.meshProvider.SetIndexBuffer(newIndexBuffer)
	d.capacity = newCapacity

	if oldVertexBuffer != nil {
		oldVertexBuffer.Release()
	}
	if oldIndexBuffer != nil {
		oldIndexBuffer.Release()
	}
}

// writeIdentityIndices fills buf with the identity index sequence 0,1,2,...,count-1.
func (d *debugDrawImpl) writeIdentityIndices(buf *wgpu.Buffer, count int) {
	indices := make([]uint32, count)
	for i := range indices {
		indices[i] = uint32(i)
	}
	d.r.WriteRawBuffer(buf, 0, common.SliceToBytes(indices))
}

// appendCircle appends one great circle of the wireframe sphere. plane selects
// the circle plane: XY, XZ or YZ.
func (d *debugDrawImpl) appendCircle(center [3]float32, radius float32, color [4]float32, plane int) {
	for i := 0; i < sphereCircleSegments; i++ {
		angle0 := 2 * math.Pi * float64(i) / sphereCircleSegments
		angle1 := 2 * math.Pi * float64(i+1) / sphereCircleSegments
		p0 := circlePoint(center, radius, plane, float32(math.Cos(angle0)), float32(math.Sin(angle0)))
		p1 := circlePoint(center, radius, plane, float32(math.Cos(angle1)), float32(math.Sin(angle1)))
		d.vertices = append(d.vertices,
			model.GPUVertex{Position: p0, Color: color},
			model.GPUVertex{Position: p1, Color: color},
		)
	}
}

// circlePoint maps an angle to a point on the selected great circle plane.
func circlePoint(center [3]float32, radius float32, plane int, c, s float32) [3]float32 {
	switch plane {
	case circlePlaneXZ:
		return [3]float32{center[0] + c*radius, center[1], center[2] + s*radius}
	case circlePlaneYZ:
		return [3]float32{center[0], center[1] + c*radius, center[2] + s*radius}
	default:
		return [3]float32{center[0] + c*radius, center[1] + s*radius, center[2]}
	}
}
