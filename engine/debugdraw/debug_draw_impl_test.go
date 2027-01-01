package debugdraw

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/Carmen-Shannon/webgpu/wgpu"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/model"
	bgp "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	renderermocks "github.com/Carmen-Shannon/oxy-go/engine/renderer/mocks"
)

func TestDebugDrawImpl(t *testing.T) {
	suite.Run(t, new(debugDrawImplTest))
}

type debugDrawImplTest struct {
	suite.Suite
}

func (suite *debugDrawImplTest) TestDrawBox() {
	suite.Run("queues 24 vertices with every corner appearing three times", func() {
		d := newGeometryDrawer(1024)
		color := [4]float32{0.5, 0.6, 0.7, 1}
		d.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, color)

		suite.Len(d.vertices, boxVertexCount)
		for _, v := range d.vertices {
			suite.Equal(color, v.Color)
		}

		corners := [][3]float32{
			{0, 1, 2},
			{0, 1, 4},
			{0, 3, 2},
			{0, 3, 4},
			{2, 1, 2},
			{2, 1, 4},
			{2, 3, 2},
			{2, 3, 4},
		}
		for _, corner := range corners {
			suite.Equal(3, countCorner(d.vertices, corner))
		}
	})

	suite.Run("first edges radiate from the all-negative corner", func() {
		d := newGeometryDrawer(1024)
		d.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})

		suite.True(inDelta3([3]float32{0, 1, 2}, d.vertices[0].Position, 1e-6))
		suite.True(inDelta3([3]float32{2, 1, 2}, d.vertices[1].Position, 1e-6))
		suite.True(inDelta3([3]float32{0, 1, 2}, d.vertices[2].Position, 1e-6))
		suite.True(inDelta3([3]float32{0, 3, 2}, d.vertices[3].Position, 1e-6))
		suite.True(inDelta3([3]float32{0, 1, 2}, d.vertices[4].Position, 1e-6))
		suite.True(inDelta3([3]float32{0, 1, 4}, d.vertices[5].Position, 1e-6))
	})
}

func (suite *debugDrawImplTest) TestDrawSphere() {
	suite.Run("queues 144 vertices with the given color", func() {
		d := newGeometryDrawer(1024)
		color := [4]float32{0.1, 0.2, 0.3, 1}
		d.DrawSphere([3]float32{1, 2, 3}, 4, color)

		suite.Len(d.vertices, sphereVertexCount)
		for _, v := range d.vertices {
			suite.Equal(color, v.Color)
		}
	})

	suite.Run("first xy circle point sits on the circle at the given radius", func() {
		d := newGeometryDrawer(1024)
		d.DrawSphere([3]float32{1, 2, 3}, 4, [4]float32{1, 1, 1, 1})

		suite.True(inDelta3([3]float32{5, 2, 3}, d.vertices[0].Position, 1e-6))
	})

	suite.Run("xz circle start point shares x with the xy start point", func() {
		d := newGeometryDrawer(1024)
		d.DrawSphere([3]float32{1, 2, 3}, 4, [4]float32{1, 1, 1, 1})

		suite.True(inDelta3([3]float32{5, 2, 3}, d.vertices[sphereCircleSegments*2].Position, 1e-6))
	})

	suite.Run("yz circle start point offsets the y axis by the radius", func() {
		d := newGeometryDrawer(1024)
		d.DrawSphere([3]float32{1, 2, 3}, 4, [4]float32{1, 1, 1, 1})

		suite.True(inDelta3([3]float32{1, 6, 3}, d.vertices[sphereCircleSegments*4].Position, 1e-6))
	})

	suite.Run("quarter turn on the xy circle reaches the positive y axis", func() {
		d := newGeometryDrawer(1024)
		d.DrawSphere([3]float32{1, 2, 3}, 4, [4]float32{1, 1, 1, 1})

		suite.True(inDelta3([3]float32{1, 6, 3}, d.vertices[12].Position, 1e-6))
	})
}

func (suite *debugDrawImplTest) TestCirclePoint() {
	suite.Run("xy plane maps cosine and sine to x and y", func() {
		suite.True(inDelta3([3]float32{3, 4, 5}, circlePoint([3]float32{1, 2, 5}, 2, circlePlaneXY, 1, 1), 1e-6))
	})

	suite.Run("xz plane maps cosine and sine to x and z", func() {
		suite.True(inDelta3([3]float32{3, 2, 7}, circlePoint([3]float32{1, 2, 5}, 2, circlePlaneXZ, 1, 1), 1e-6))
	})

	suite.Run("yz plane maps cosine and sine to y and z", func() {
		suite.True(inDelta3([3]float32{1, 4, 7}, circlePoint([3]float32{1, 2, 5}, 2, circlePlaneYZ, 1, 1), 1e-6))
	})

	suite.Run("unknown plane falls back to xy", func() {
		suite.True(inDelta3([3]float32{3, 4, 5}, circlePoint([3]float32{1, 2, 5}, 2, 99, 1, 1), 1e-6))
	})
}

func (suite *debugDrawImplTest) TestDrawPrimitivesWhenDisabled() {
	suite.Run("disabled drawer queues nothing", func() {
		d := newGeometryDrawer(1024)
		d.enabled.Store(false)
		d.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
		d.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})
		suite.Len(d.vertices, 0)
	})
}

func (suite *debugDrawImplTest) TestDrawPrimitivesWhenReleased() {
	suite.Run("released drawer queues nothing", func() {
		d := newGeometryDrawer(1024)
		d.released.Store(true)
		d.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
		d.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})
		suite.Len(d.vertices, 0)
	})
}

func (suite *debugDrawImplTest) TestBeginFrameWhenReleased() {
	suite.Run("begin frame is a no-op after release", func() {
		d := newGeometryDrawer(1024)
		d.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
		suite.Len(d.vertices, boxVertexCount)

		d.released.Store(true)
		d.BeginFrame()

		suite.Len(d.vertices, boxVertexCount)
	})
}

func (suite *debugDrawImplTest) TestRenderReleased() {
	suite.Run("render returns the released error", func() {
		d := &debugDrawImpl{}
		d.enabled.Store(true)
		d.released.Store(true)

		err := d.Render([16]float32{})
		suite.ErrorIs(err, errDrawerReleased)
	})
}

func (suite *debugDrawImplTest) TestRenderSetsIndexCountZero() {
	suite.Run("render sets index count to zero while disabled", func() {
		d := &debugDrawImpl{meshProvider: bgp.NewBindGroupProvider("test")}
		d.meshProvider.SetIndexCount(99)

		suite.NoError(d.Render([16]float32{}))
		suite.Equal(0, d.meshProvider.IndexCount())
	})

	suite.Run("render sets index count to zero with an empty queue", func() {
		d := &debugDrawImpl{meshProvider: bgp.NewBindGroupProvider("test")}
		d.enabled.Store(true)
		d.meshProvider.SetIndexCount(99)

		suite.NoError(d.Render([16]float32{}))
		suite.Equal(0, d.meshProvider.IndexCount())
	})
}

func (suite *debugDrawImplTest) TestEnsureCapacity() {
	suite.Run("does nothing when capacity is sufficient", func() {
		r := renderermocks.NewMockRenderer(suite.T())
		d := &debugDrawImpl{r: r, capacity: 64}

		d.ensureCapacity(64)

		suite.Equal(64, d.capacity)
		r.AssertNotCalled(suite.T(), "CreateBuffer")
	})

	suite.Run("grows to the next power of two and rewires the mesh provider", func() {
		r := renderermocks.NewMockRenderer(suite.T())
		oldVB := &wgpu.Buffer{}
		oldIB := &wgpu.Buffer{}
		newVB := &wgpu.Buffer{}
		newIB := &wgpu.Buffer{}

		mesh := bgp.NewBindGroupProvider("test",
			bgp.WithVertexBuffer(oldVB),
			bgp.WithIndexBuffer(oldIB),
			bgp.WithIndexCount(0),
		)
		d := &debugDrawImpl{
			r:            r,
			meshProvider: mesh,
			capacity:     8,
			vertices:     make([]model.GPUVertex, 0, 8),
		}

		r.EXPECT().CreateBuffer(
			"_debugdraw_wireframe_vertex_buffer",
			uint64(32*model.StaticVertexStride),
			wgpu.BufferUsageVertex|wgpu.BufferUsageCopyDst,
		).Return(newVB).Once()
		r.EXPECT().CreateBuffer(
			"_debugdraw_wireframe_index_buffer",
			uint64(32*4),
			wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst,
		).Return(newIB).Once()
		r.EXPECT().WriteRawBuffer(newIB, uint64(0), mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {
				suite.Len(data, 32*4)
				for i := 0; i < 32; i++ {
					suite.Equal(uint32(i), binary.LittleEndian.Uint32(data[i*4:]))
				}
			},
		).Once()

		d.ensureCapacity(24)

		suite.Equal(32, d.capacity)
		suite.Same(newVB, mesh.VertexBuffer())
		suite.Same(newIB, mesh.IndexBuffer())
	})
}

// identityBasis is the world-space basis of an unrotated box.
var identityBasis = [3][3]float32{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}

// newGeometryDrawer builds an enabled debugDrawImpl with no renderer and the
// given capacity for queueing-only geometry tests.
func newGeometryDrawer(capacity int) *debugDrawImpl {
	d := &debugDrawImpl{
		capacity: capacity,
		vertices: make([]model.GPUVertex, 0, capacity),
	}
	d.enabled.Store(true)
	return d
}

// inDelta3 reports whether two float32 triples match component-wise within
// the given epsilon.
func inDelta3(a, b [3]float32, epsilon float64) bool {
	return math.Abs(float64(a[0]-b[0])) <= epsilon &&
		math.Abs(float64(a[1]-b[1])) <= epsilon &&
		math.Abs(float64(a[2]-b[2])) <= epsilon
}

// countCorner returns how many queued vertices match target within the
// default epsilon.
func countCorner(vertices []model.GPUVertex, target [3]float32) int {
	n := 0
	for _, v := range vertices {
		if inDelta3(v.Position, target, 1e-6) {
			n++
		}
	}
	return n
}
