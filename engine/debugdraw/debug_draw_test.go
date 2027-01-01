package debugdraw_test

import (
	"errors"
	"os"
	"testing"

	"github.com/Carmen-Shannon/webgpu/wgpu"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/camera"
	"github.com/Carmen-Shannon/oxy-go/engine/debugdraw"
	bgp "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	renderermocks "github.com/Carmen-Shannon/oxy-go/engine/renderer/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipeline"
)

func TestDebugDraw(t *testing.T) {
	suite.Run(t, new(debugDrawTest))
}

type debugDrawTest struct {
	suite.Suite
}

func (suite *debugDrawTest) SetupSuite() {
	for {
		if _, err := os.Stat("go.mod"); err == nil {
			break
		}
		if err := os.Chdir(".."); err != nil {
			suite.T().Fatalf("failed to locate module root: %v", err)
		}
	}
}

func (suite *debugDrawTest) TestNewDebugDraw() {
	suite.Run("panics when renderer is nil", func() {
		suite.Panics(func() { debugdraw.NewDebugDraw(nil) })
	})

	suite.Run("returns a non-nil drawer for a valid renderer", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		suite.NotNil(dd)
	})

	suite.Run("does not register the pipeline during construction", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		debugdraw.NewDebugDraw(r)
		r.AssertNotCalled(suite.T(), "RegisterPipelines")
	})

	suite.Run("defaults to the depth-tested pipeline key", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		snap := dd.Snapshot()
		suite.Equal("_debugdraw_wireframe_depth", snap["pipelineKey"])
		suite.Equal(true, snap["depthTestEnabled"])
	})

	suite.Run("x-ray option selects the x-ray pipeline key", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r, debugdraw.WithDepthTestEnabled(false))
		snap := dd.Snapshot()
		suite.Equal("_debugdraw_wireframe_xray", snap["pipelineKey"])
		suite.Equal(false, snap["depthTestEnabled"])
	})

	suite.Run("defaults to a vertex capacity of 4096", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		suite.Equal(4096, dd.Snapshot()["vertexCapacity"])
	})

	suite.Run("honors a custom initial vertex capacity", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r, debugdraw.WithInitialVertexCapacity(32))
		suite.Equal(32, dd.Snapshot()["vertexCapacity"])
	})

	suite.Run("non-positive initial capacity falls back to the default", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r, debugdraw.WithInitialVertexCapacity(0))
		suite.Equal(4096, dd.Snapshot()["vertexCapacity"])
	})

	suite.Run("panics when camera bind group init fails", func() {
		r := renderermocks.NewMockRenderer(suite.T())
		r.EXPECT().InitBindGroup(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(errors.New("bind boom"))
		suite.Panics(func() { debugdraw.NewDebugDraw(r) })
	})
}

func (suite *debugDrawTest) TestEnabled() {
	suite.Run("defaults to disabled", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		suite.False(dd.Enabled())
	})

	suite.Run("SetEnabled toggles the enabled state", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		suite.True(dd.Enabled())
		dd.SetEnabled(false)
		suite.False(dd.Enabled())
	})
}

func (suite *debugDrawTest) TestDisabledDrawer() {
	suite.Run("queues nothing while disabled", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
		dd.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})
		suite.Equal(0, dd.Snapshot()["queuedVertexCount"])
	})

	suite.Run("render performs no upload or draw while disabled", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
		suite.NoError(dd.Render([16]float32{}))
		r.AssertNotCalled(suite.T(), "DrawCall")
	})
}

func (suite *debugDrawTest) TestBeginFrame() {
	suite.Run("clears previously queued vertices", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)
		suite.Equal(24, dd.Snapshot()["queuedVertexCount"])
		dd.BeginFrame()
		suite.Equal(0, dd.Snapshot()["queuedVertexCount"])
	})
}

func (suite *debugDrawTest) TestDrawPrimitiveCounts() {
	suite.Run("draw box queues 24 vertices", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)
		suite.Equal(24, dd.Snapshot()["queuedVertexCount"])
	})

	suite.Run("draw sphere queues 144 vertices", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		dd.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})
		suite.Equal(144, dd.Snapshot()["queuedVertexCount"])
	})

	suite.Run("multiple primitives accumulate", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)
		dd.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})
		suite.Equal(168, dd.Snapshot()["queuedVertexCount"])
	})
}

func (suite *debugDrawTest) TestDrawPrimitivesGrowCapacity() {
	suite.Run("draw box grows a small initial capacity and still queues the geometry", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {},
		)
		dd := debugdraw.NewDebugDraw(r, debugdraw.WithInitialVertexCapacity(8))
		dd.SetEnabled(true)
		drawTestBox(dd)

		snap := dd.Snapshot()
		suite.Equal(32, snap["vertexCapacity"])
		suite.Equal(24, snap["queuedVertexCount"])
	})

	suite.Run("draw sphere grows a small initial capacity and still queues the geometry", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {},
		)
		dd := debugdraw.NewDebugDraw(r, debugdraw.WithInitialVertexCapacity(8))
		dd.SetEnabled(true)
		dd.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})

		snap := dd.Snapshot()
		suite.Equal(256, snap["vertexCapacity"])
		suite.Equal(144, snap["queuedVertexCount"])
	})
}

func (suite *debugDrawTest) TestRender() {
	suite.Run("uploads vertices sets index count writes camera uniform and draws", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		var uploads [][]byte
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {
				uploads = append(uploads, data)
			},
		)
		var writes []bgp.BufferWrite
		r.EXPECT().WriteBuffers(mock.Anything).RunAndReturn(
			func(ws []bgp.BufferWrite) {
				writes = append(writes, ws...)
			},
		)
		r.EXPECT().RegisterPipelines(mock.Anything).Return(nil).Once()
		r.EXPECT().DrawCall("_debugdraw_wireframe_depth", mock.Anything, uint32(1), mock.Anything).RunAndReturn(
			func(pipelineKey string, meshProvider bgp.BindGroupProvider, instanceCount uint32, bindGroups []bgp.BindGroupProvider) error {
				suite.Equal(24, meshProvider.IndexCount())
				suite.Len(bindGroups, 1)
				suite.NotNil(bindGroups[0])
				return nil
			},
		).Once()

		vp := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1}
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)

		suite.NoError(dd.Render(vp))

		suite.Len(uploads, 2)
		suite.Len(uploads[0], 4096*4)
		suite.Len(uploads[1], 24*64)

		suite.Len(writes, 1)
		suite.Equal(0, writes[0].Binding)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Equal(144, len(writes[0].Data))
		expectedUniform := camera.GPUCameraUniform{ViewProj: vp}
		suite.Equal(expectedUniform.Marshal(), writes[0].Data)
		suite.NotNil(writes[0].Provider)
	})

	suite.Run("render with an empty queue does not register or draw", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		suite.NoError(dd.Render([16]float32{}))
		r.AssertNotCalled(suite.T(), "RegisterPipelines")
		r.AssertNotCalled(suite.T(), "DrawCall")
	})

	suite.Run("propagates a draw call error", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {},
		)
		r.EXPECT().WriteBuffers(mock.Anything)
		r.EXPECT().RegisterPipelines(mock.Anything).Return(nil).Once()
		r.EXPECT().DrawCall(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(errors.New("draw boom")).Once()

		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)

		err := dd.Render([16]float32{})
		suite.Error(err)
		suite.Contains(err.Error(), "draw boom")
	})
}

func (suite *debugDrawTest) TestLazyPipelineRegistration() {
	suite.Run("registers the pipeline exactly once across two renders", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {},
		)
		r.EXPECT().WriteBuffers(mock.Anything).Times(2)
		r.EXPECT().RegisterPipelines(mock.Anything).Return(nil).Once()
		r.EXPECT().DrawCall(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(nil).Times(2)

		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)

		suite.NoError(dd.Render([16]float32{}))
		suite.NoError(dd.Render([16]float32{}))
	})

	suite.Run("registration failure is returned and retried on the next render", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
			func(buf *wgpu.Buffer, offset uint64, data []byte) {},
		)
		r.EXPECT().WriteBuffers(mock.Anything).Once()
		r.EXPECT().DrawCall(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(nil).Once()

		registerCalls := 0
		r.EXPECT().RegisterPipelines(mock.Anything).RunAndReturn(
			func(pipelines ...pipeline.Pipeline) error {
				registerCalls++
				if registerCalls == 1 {
					return errors.New("register boom")
				}
				return nil
			},
		).Times(2)

		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)

		err := dd.Render([16]float32{})
		suite.Error(err)
		suite.Contains(err.Error(), "debugdraw: register wireframe pipeline")
		suite.Contains(err.Error(), "register boom")

		suite.NoError(dd.Render([16]float32{}))
		suite.Equal(2, registerCalls)
	})
}

func (suite *debugDrawTest) TestRelease() {
	suite.Run("release is idempotent", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		suite.NotPanics(func() {
			dd.Release()
			dd.Release()
		})
	})

	suite.Run("render returns the released error after release", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)
		dd.Release()

		err := dd.Render([16]float32{})
		suite.Error(err)
		suite.Contains(err.Error(), "drawer released")
	})

	suite.Run("draw and begin frame become no-ops after release", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r)
		dd.SetEnabled(true)
		drawTestBox(dd)
		dd.Release()
		before := dd.Snapshot()["queuedVertexCount"]

		dd.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
		dd.DrawSphere([3]float32{1, 2, 3}, 2, [4]float32{1, 1, 1, 1})
		dd.BeginFrame()

		suite.Equal(before, dd.Snapshot()["queuedVertexCount"])
	})
}

func (suite *debugDrawTest) TestSnapshot() {
	suite.Run("reports the expected keys and values", func() {
		r, _ := newTestDrawerRenderer(suite.T())
		r.EXPECT().WriteRawBuffer(mock.Anything, mock.Anything, mock.Anything).Once()
		dd := debugdraw.NewDebugDraw(r, debugdraw.WithInitialVertexCapacity(64))
		dd.SetEnabled(true)
		drawTestBox(dd)

		snap := dd.Snapshot()
		suite.Len(snap, 6)
		suite.Equal(true, snap["enabled"])
		suite.Equal("_debugdraw_wireframe_depth", snap["pipelineKey"])
		suite.Equal(false, snap["pipelineRegistered"])
		suite.Equal(64, snap["vertexCapacity"])
		suite.Equal(24, snap["queuedVertexCount"])
		suite.Equal(true, snap["depthTestEnabled"])
	})
}

// identityBasis is the world-space basis of an unrotated box.
var identityBasis = [3][3]float32{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}

// newTestDrawerRenderer wires a MockRenderer for NewDebugDraw: camera bind
// group init succeeds and each CreateBuffer call hands back a fresh buffer,
// recorded in created. Construction's identity-index WriteRawBuffer and any
// per-test renderer interactions are the caller's responsibility.
func newTestDrawerRenderer(t *testing.T) (*renderermocks.MockRenderer, *[]*wgpu.Buffer) {
	r := renderermocks.NewMockRenderer(t)
	created := &[]*wgpu.Buffer{}
	r.EXPECT().InitBindGroup(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(nil)
	r.EXPECT().CreateBuffer(mock.Anything, mock.Anything, mock.Anything).RunAndReturn(
		func(label string, size uint64, usage wgpu.BufferUsage) *wgpu.Buffer {
			b := &wgpu.Buffer{}
			*created = append(*created, b)
			return b
		},
	)
	return r, created
}

// drawTestBox queues one unit box at (1,2,3) with an identity basis and an
// opaque white color.
func drawTestBox(dd debugdraw.DebugDraw) {
	dd.DrawBox([3]float32{1, 2, 3}, identityBasis, [3]float32{1, 1, 1}, [4]float32{1, 1, 1, 1})
}
