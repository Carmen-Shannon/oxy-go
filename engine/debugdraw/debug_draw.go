// Package debugdraw provides the [DebugDraw] interface for rendering transient
// debug wireframe primitives in a single batched line-list draw call.
//
// DebugDraw queues wireframe boxes and spheres between [DebugDraw.BeginFrame]
// and [DebugDraw.Render]. Render uploads the queued line vertices for a camera
// view-projection matrix and issues one batched draw call, making the drawer a
// self-contained overlay for visualising bounding shapes without touching scene
// geometry. Instances are created via [NewDebugDraw] using functional options
// and allocate GPU resources through [github.com/Carmen-Shannon/webgpu/wgpu].
package debugdraw

import (
	"fmt"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	bgp "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// DebugDraw renders transient debug wireframe primitives into a scene's frame.
// Primitives are queued between BeginFrame and Render; Render uploads the
// queued line vertices and issues one batched line-list draw call.
type DebugDraw interface {
	common.Delegate[DebugDraw]

	// Enabled reports whether debug primitives are queued and rendered.
	//
	// Returns:
	//   - bool: true when debug drawing is enabled
	Enabled() bool

	// SetEnabled turns debug rendering on or off. A disabled drawer skips
	// queueing, upload and draw work entirely. Safe to call from any goroutine.
	//
	// Parameters:
	//   - enabled: true to enable debug rendering, false to disable it
	SetEnabled(enabled bool)

	// BeginFrame clears the queued primitives so a new frame can be built.
	BeginFrame()

	// DrawBox queues a wireframe box. basis[i] is the world-space direction of
	// local axis i, and halfExtents[i] scales that axis. Twelve edges (24 line
	// vertices) are appended using color.
	//
	// Parameters:
	//   - center: the box centre in world space
	//   - basis: the orthonormal world-space axes of the box
	//   - halfExtents: the half size along each local axis
	//   - color: the RGBA line color
	DrawBox(center [3]float32, basis [3][3]float32, halfExtents [3]float32, color [4]float32)

	// DrawSphere queues a wireframe sphere drawn as three orthogonal great
	// circles in the XY, XZ and YZ planes.
	//
	// Parameters:
	//   - center: the sphere centre in world space
	//   - radius: the sphere radius
	//   - color: the RGBA line color
	DrawSphere(center [3]float32, radius float32, color [4]float32)

	// Render uploads the queued line vertices for the given camera
	// view-projection matrix and issues the batched debug draw call.
	//
	// Parameters:
	//   - viewProjection: the combined camera view-projection matrix (column-major)
	//
	// Returns:
	//   - error: an error if the drawer has been released or the draw call fails
	Render(viewProjection [16]float32) error

	// Release frees every GPU resource owned by the drawer. The drawer is
	// unusable afterwards: DrawBox, DrawSphere and BeginFrame become no-ops
	// and Render returns an error.
	Release()

	// Snapshot returns a JSON-serializable view of the drawer's state.
	//
	// Returns:
	//   - map[string]any: a JSON-serializable view of the drawer's state
	Snapshot() map[string]any
}

var _ DebugDraw = &debugDrawImpl{}

// Enabled reports whether debug primitives are queued and rendered.
func (d *debugDrawImpl) Enabled() bool {
	return d.enabled.Load()
}

// SetEnabled turns debug rendering on or off.
func (d *debugDrawImpl) SetEnabled(enabled bool) {
	d.enabled.Store(enabled)
}

// BeginFrame clears the queued primitives so a new frame can be built. It is
// a no-op once the drawer has been released.
func (d *debugDrawImpl) BeginFrame() {
	if d.released.Load() {
		return
	}
	d.vertices = d.vertices[:0]
}

// DrawBox queues a wireframe box. It is a no-op once the drawer has been released.
func (d *debugDrawImpl) DrawBox(center [3]float32, basis [3][3]float32, halfExtents [3]float32, color [4]float32) {
	if !d.enabled.Load() || d.released.Load() {
		return
	}
	needed := len(d.vertices) + boxVertexCount
	if needed > d.capacity {
		d.ensureCapacity(needed)
	}

	var corners [8][3]float32
	for i := 0; i < 8; i++ {
		c := center
		for axis := 0; axis < 3; axis++ {
			sign := float32(1.0)
			if i&(1<<axis) == 0 {
				sign = -1.0
			}
			scale := sign * halfExtents[axis]
			c[0] += basis[axis][0] * scale
			c[1] += basis[axis][1] * scale
			c[2] += basis[axis][2] * scale
		}
		corners[i] = c
	}

	for a := 0; a < 8; a++ {
		for b := a + 1; b < 8; b++ {
			diff := a ^ b
			if diff != 0 && diff&(diff-1) == 0 {
				d.vertices = append(d.vertices,
					model.GPUVertex{Position: corners[a], Color: color},
					model.GPUVertex{Position: corners[b], Color: color},
				)
			}
		}
	}
}

// DrawSphere queues a wireframe sphere drawn as three orthogonal great circles.
// It is a no-op once the drawer has been released.
func (d *debugDrawImpl) DrawSphere(center [3]float32, radius float32, color [4]float32) {
	if !d.enabled.Load() || d.released.Load() {
		return
	}
	needed := len(d.vertices) + sphereVertexCount
	if needed > d.capacity {
		d.ensureCapacity(needed)
	}
	d.appendCircle(center, radius, color, circlePlaneXY)
	d.appendCircle(center, radius, color, circlePlaneXZ)
	d.appendCircle(center, radius, color, circlePlaneYZ)
}

// Render uploads the queued line vertices for the given camera view-projection
// matrix and issues the batched debug draw call. The wireframe pipeline is
// registered lazily on the first non-empty Render call so it is compiled
// against the render target format current at first use. It returns an error
// once the drawer has been released, when pipeline registration fails, or when
// the draw call fails.
func (d *debugDrawImpl) Render(viewProjection [16]float32) error {
	if d.released.Load() {
		return errDrawerReleased
	}
	if !d.enabled.Load() || len(d.vertices) == 0 {
		d.meshProvider.SetIndexCount(0)
		return nil
	}

	if err := d.registerPipeline(); err != nil {
		return err
	}

	d.r.WriteRawBuffer(d.meshProvider.VertexBuffer(), 0, common.SliceToBytes(d.vertices))
	d.meshProvider.SetIndexCount(len(d.vertices))

	cam := camera.GPUCameraUniform{ViewProj: viewProjection}
	d.r.WriteBuffers([]bgp.BufferWrite{{
		Provider: d.cameraProvider,
		Binding:  0,
		Offset:   0,
		Data:     cam.Marshal(),
	}})

	return d.r.DrawCall(d.pipelineKey, d.meshProvider, 1, []bgp.BindGroupProvider{d.cameraProvider})
}

// registerPipeline registers the wireframe pipeline with the renderer exactly
// once. Registration is deferred to the first Render call so the pipeline is
// compiled against the render target format current at first use, which by then
// reflects the scene's final format (for example the HDR color attachment set
// when scene composition is initialized). A failed registration is reported to
// the caller and does not mark the pipeline registered, so a later frame can
// retry.
//
// Returns:
//   - error: an error if the pipeline could not be registered with the renderer
func (d *debugDrawImpl) registerPipeline() error {
	d.pipelineMu.Lock()
	defer d.pipelineMu.Unlock()
	if d.pipelineRegistered {
		return nil
	}
	if err := d.r.RegisterPipelines(d.pipeline); err != nil {
		return fmt.Errorf("debugdraw: register wireframe pipeline: %w", err)
	}
	d.pipelineRegistered = true
	return nil
}

// isPipelineRegistered reports whether the wireframe pipeline has been
// registered with the renderer.
//
// Returns:
//   - bool: true when the wireframe pipeline has been registered with the renderer
func (d *debugDrawImpl) isPipelineRegistered() bool {
	d.pipelineMu.Lock()
	defer d.pipelineMu.Unlock()
	return d.pipelineRegistered
}

// Release frees every GPU resource owned by the drawer and marks it as
// released so subsequent draw calls become no-ops or return an error.
func (d *debugDrawImpl) Release() {
	if d.released.Swap(true) {
		return
	}
	if d.meshProvider != nil {
		d.meshProvider.Release()
		d.meshProvider = nil
	}
	if d.cameraProvider != nil {
		d.cameraProvider.Release()
		d.cameraProvider = nil
	}
}

// Snapshot returns a JSON-serializable view of the drawer's state.
func (d *debugDrawImpl) Snapshot() map[string]any {
	return map[string]any{
		"enabled":            d.enabled.Load(),
		"pipelineKey":        d.pipelineKey,
		"pipelineRegistered": d.isPipelineRegistered(),
		"vertexCapacity":     d.capacity,
		"queuedVertexCount":  len(d.vertices),
		"depthTestEnabled":   d.depthTestEnabled,
	}
}
