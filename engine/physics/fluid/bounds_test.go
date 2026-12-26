package fluid_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

func TestRunBoundsTests(t *testing.T) {
	suite.Run(t, new(boundsTest))
}

type boundsTest struct {
	suite.Suite
}

func (suite *boundsTest) TestHeightmapSample() {
	suite.Run("valid grid returns exact height at grid points", func() {
		hm := newLinearHeightmap()

		h, ok := hm.Sample(0, 0)
		suite.True(ok)
		suite.InDelta(0.0, float64(h), 1e-6)

		h, ok = hm.Sample(1, 1)
		suite.True(ok)
		suite.InDelta(3.0, float64(h), 1e-6)

		h, ok = hm.Sample(2, 2)
		suite.True(ok)
		suite.InDelta(6.0, float64(h), 1e-6)
	})

	suite.Run("bilinear interpolation at a fractional point", func() {
		hm := newLinearHeightmap()
		h, ok := hm.Sample(1.5, 0.5)
		suite.True(ok)
		suite.InDelta(2.5, float64(h), 1e-6)
	})

	suite.Run("x below the origin returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Sample(-0.1, 0)
		suite.False(ok)
	})

	suite.Run("z below the origin returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Sample(0, -0.1)
		suite.False(ok)
	})

	suite.Run("x beyond the extent returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Sample(3.0, 0)
		suite.False(ok)
	})

	suite.Run("z beyond the extent returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Sample(0, 3.0)
		suite.False(ok)
	})

	suite.Run("zero cell size returns not ok", func() {
		hm := newLinearHeightmap()
		hm.CellSize = 0
		_, ok := hm.Sample(0, 0)
		suite.False(ok)
	})

	suite.Run("width below two returns not ok", func() {
		hm := newLinearHeightmap()
		hm.Width = 1
		_, ok := hm.Sample(0, 0)
		suite.False(ok)
	})

	suite.Run("height below two returns not ok", func() {
		hm := newLinearHeightmap()
		hm.Height = 1
		_, ok := hm.Sample(0, 0)
		suite.False(ok)
	})

	suite.Run("wrong slice length returns not ok", func() {
		hm := newLinearHeightmap()
		hm.Heights = hm.Heights[:8]
		_, ok := hm.Sample(0, 0)
		suite.False(ok)
	})
}

func (suite *boundsTest) TestHeightmapNormal() {
	suite.Run("interior normal on linear grid matches normalized minus one one minus two", func() {
		hm := newLinearHeightmap()
		n, ok := hm.Normal(1, 1)
		suite.True(ok)

		// The normal chain involves a sqrt, so use a wider 1e-5 tolerance.
		suite.InDelta(-0.4082483, float64(n[0]), 1e-5)
		suite.InDelta(0.4082483, float64(n[1]), 1e-5)
		suite.InDelta(-0.8164966, float64(n[2]), 1e-5)
	})

	suite.Run("x out of bounds returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Normal(3.0, 1)
		suite.False(ok)
	})

	suite.Run("z out of bounds returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Normal(1, 3.0)
		suite.False(ok)
	})

	suite.Run("x below the origin returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Normal(-0.1, 1)
		suite.False(ok)
	})

	suite.Run("z below the origin returns not ok", func() {
		hm := newLinearHeightmap()
		_, ok := hm.Normal(1, -0.1)
		suite.False(ok)
	})

	suite.Run("invalid heightmap returns not ok", func() {
		hm := newLinearHeightmap()
		hm.CellSize = 0
		_, ok := hm.Normal(1, 1)
		suite.False(ok)
	})

	suite.Run("edge normal on flat heightmap stays finite and up-facing", func() {
		hm := fluid.Heightmap{
			OriginX:  0,
			OriginZ:  0,
			CellSize: 1,
			Width:    3,
			Height:   3,
			Heights:  make([]float32, 9),
		}
		n, ok := hm.Normal(0, 0)
		suite.True(ok)

		suite.InDelta(0.0, float64(n[0]), 1e-6)
		suite.InDelta(1.0, float64(n[1]), 1e-6)
		suite.InDelta(0.0, float64(n[2]), 1e-6)
		for i := 0; i < 3; i++ {
			suite.False(math.IsNaN(float64(n[i])))
			suite.False(math.IsInf(float64(n[i]), 0))
		}
	})

	suite.Run("far corner normal on flat heightmap stays finite and up-facing", func() {
		hm := fluid.Heightmap{
			OriginX:  0,
			OriginZ:  0,
			CellSize: 1,
			Width:    3,
			Height:   3,
			Heights:  make([]float32, 9),
		}
		n, ok := hm.Normal(2, 2)
		suite.True(ok)

		suite.InDelta(0.0, float64(n[0]), 1e-6)
		suite.InDelta(1.0, float64(n[1]), 1e-6)
		suite.InDelta(0.0, float64(n[2]), 1e-6)
		for i := 0; i < 3; i++ {
			suite.False(math.IsNaN(float64(n[i])))
			suite.False(math.IsInf(float64(n[i]), 0))
		}
	})
}

func (suite *boundsTest) TestWithHeightmap() {
	suite.Run("valid heightmap sets sample count to width times height", func() {
		fl := fluid.NewFluid(fluid.WithHeightmap(newLinearHeightmap()))
		suite.Equal(9, fl.HeightmapSampleCount())
	})

	suite.Run("staged heightmap samples are little-endian f32 in row-major order", func() {
		fl := fluid.NewFluid(fluid.WithHeightmap(newLinearHeightmap()))
		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingHeightmap)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint64(0), w.Offset)
		suite.Len(w.Data, 9*4)
		suite.Equal(float32(0), readFloat32(w.Data, 0))
		suite.Equal(float32(1), readFloat32(w.Data, 4))
		suite.Equal(float32(2), readFloat32(w.Data, 8))
		suite.Equal(float32(2), readFloat32(w.Data, 12))
		suite.Equal(float32(3), readFloat32(w.Data, 16))
	})

	suite.Run("staged heightmap params write matches origin and dims layout", func() {
		fl := fluid.NewFluid(fluid.WithHeightmap(newLinearHeightmap()))
		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingHeightmapParams)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint64(0), w.Offset)
		suite.Len(w.Data, 32)

		p := decodeHeightmapParams(w.Data)
		suite.InDelta(0.0, float64(p.Origin[0]), 1e-6)
		suite.InDelta(0.0, float64(p.Origin[1]), 1e-6)
		suite.InDelta(1.0, float64(p.Origin[2]), 1e-6)
		suite.InDelta(0.0, float64(p.Origin[3]), 1e-6)
		suite.Equal(uint32(3), p.Dims[0])
		suite.Equal(uint32(3), p.Dims[1])
		suite.Equal(uint32(9), p.Dims[2])
		suite.Equal(uint32(0), p.Dims[3])
	})

	suite.Run("with heightmap deep copies the input heights", func() {
		heights := []float32{0, 1, 2, 2, 3, 4, 4, 5, 6}
		hm := fluid.Heightmap{OriginX: 0, OriginZ: 0, CellSize: 1, Width: 3, Height: 3, Heights: heights}
		fl := fluid.NewFluid(fluid.WithHeightmap(hm))

		heights[0] = 99

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingHeightmap)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(float32(0), readFloat32(w.Data, 0))
	})

	suite.Run("invalid heightmap leaves sample count zero and stages no heightmap writes", func() {
		hm := fluid.Heightmap{OriginX: 0, OriginZ: 0, CellSize: 1, Width: 1, Height: 3, Heights: make([]float32, 3)}
		fl := fluid.NewFluid(fluid.WithHeightmap(hm))
		suite.Equal(0, fl.HeightmapSampleCount())

		_, ok := findWrite(fl.StagedWriteData(), fluid.BindingHeightmap)
		suite.False(ok)
		_, ok = findWrite(fl.StagedWriteData(), fluid.BindingHeightmapParams)
		suite.False(ok)
	})

	suite.Run("absent heightmap leaves sample count zero and stages no heightmap writes", func() {
		fl := fluid.NewFluid()
		suite.Equal(0, fl.HeightmapSampleCount())

		_, ok := findWrite(fl.StagedWriteData(), fluid.BindingHeightmap)
		suite.False(ok)
		_, ok = findWrite(fl.StagedWriteData(), fluid.BindingHeightmapParams)
		suite.False(ok)
	})
}

func (suite *boundsTest) TestDomainDerivation() {
	suite.Run("step with a non-flat heightmap derives the domain from heightmap bounds", func() {
		fl := fluid.NewFluid(fluid.WithHeightmap(newLinearHeightmap()))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-0.6, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-0.6, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-0.6, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(6.6, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[2]), 1e-6)
	})

	suite.Run("explicit domain overrides derived heightmap bounds", func() {
		fl := fluid.NewFluid(
			fluid.WithHeightmap(newLinearHeightmap()),
			fluid.WithDomain([3]float32{-5, -5, -5}, [3]float32{5, 5, 5}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-5.0, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-5.0, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-5.0, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(5.0, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(5.0, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(5.0, float64(g.DomainMax[2]), 1e-6)
	})

	suite.Run("static collider and heightmap bounds merge into the derived domain", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(1.0),
			fluid.WithStaticCollider(cube),
			fluid.WithHeightmap(newLinearHeightmap()),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-2.6, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(6.6, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[2]), 1e-6)
	})

	suite.Run("step derives y minimum from a heightmap whose first sample is not the minimum", func() {
		hm := fluid.Heightmap{
			OriginX:  0,
			OriginZ:  0,
			CellSize: 1,
			Width:    3,
			Height:   3,
			Heights:  []float32{5, 5, 5, 5, 1, 5, 5, 5, 5},
		}
		fl := fluid.NewFluid(fluid.WithHeightmap(hm))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-0.6, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(0.4, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-0.6, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(5.6, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[2]), 1e-6)
	})

	suite.Run("source spawn volume and despawn plane extend the derived domain", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(1.0),
			fluid.WithStaticCollider(cube),
			fluid.WithSource(fluid.Source{
				Origin:       [3]float32{0, 5, 0},
				Radius:       0.5,
				Jitter:       0.1,
				DespawnDepth: 10,
			}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-2.6, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-5.6, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(5.7, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[2]), 1e-6)
	})
}

func (suite *boundsTest) TestStaticSDF() {
	suite.Run("baking a closed cube stages samples and params writes", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddStaticCollider(cube, identityMatrix())
		suite.NoError(err)
		suite.True(fl.StaticSDFSampleCount() > 0)

		writes := fl.StagedWriteData()

		w, ok := findWrite(writes, fluid.BindingStaticSDF)
		suite.True(ok)
		if ok {
			suite.Equal(uint64(0), w.Offset)
			suite.Len(w.Data, fl.StaticSDFSampleCount()*4)
		}

		pw, ok := findWrite(writes, fluid.BindingStaticSDFParams)
		suite.True(ok)
		if ok {
			suite.Equal(uint64(0), pw.Offset)
			suite.Len(pw.Data, 32)
			p := decodeSDFParams(pw.Data)
			suite.Equal(uint32(fl.StaticSDFSampleCount()), p.GridDims[3])
			suite.InDelta(1.0, float64(p.GridOrigin[3]), 1e-6)
		}
	})

	suite.Run("derived domain wraps the cube aabb with kernel-radius headroom", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-2.6, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[2]), 1e-6)
	})

	suite.Run("sdf sample at the cube center is negative", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))

		sample := sdfSample(fl.StagedWriteData(), [3]float32{0, 0, 0})
		suite.True(sample < 0)
	})

	suite.Run("sdf sample at an outer empty margin cell is positive", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))

		sample := sdfSample(fl.StagedWriteData(), [3]float32{-2.9, -2.9, -2.9})
		suite.True(sample > 0)
	})

	suite.Run("translated model matrix shifts the derived domain", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		trans := identityMatrix()
		trans[12] = 5.0

		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(cube, trans))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(2.4, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(-2.6, float64(g.DomainMin[2]), 1e-6)
		suite.InDelta(7.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[2]), 1e-6)
	})

	suite.Run("sdf sample at the translated cube center is negative", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		trans := identityMatrix()
		trans[12] = 5.0

		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(cube, trans))

		sample := sdfSample(fl.StagedWriteData(), [3]float32{5, 0, 0})
		suite.True(sample < 0)
	})

	suite.Run("nil model returns an error and leaves state unchanged", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddStaticCollider(nil, identityMatrix())
		suite.Error(err)
		suite.Equal(0, fl.StaticSDFSampleCount())
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("max sdf samples too small returns an error without changing state", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0), fluid.WithMaxStaticSDFSamples(100))
		err := fl.AddStaticCollider(cube, identityMatrix())
		suite.Error(err)
		suite.Equal(0, fl.StaticSDFSampleCount())
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("non-positive static sdf cell size option is ignored", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(0),
			fluid.WithStaticSDFCellSize(-1),
		)
		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))
		suite.True(fl.StaticSDFSampleCount() > 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingStaticSDFParams)
		suite.True(ok)
		if ok {
			suite.InDelta(0.3, float64(decodeSDFParams(w.Data).GridOrigin[3]), 1e-6)
		}
	})

	suite.Run("non-positive max static sdf samples option is ignored", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(1.0),
			fluid.WithMaxStaticSDFSamples(0),
			fluid.WithMaxStaticSDFSamples(-1),
		)
		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))
		suite.True(fl.StaticSDFSampleCount() > 0)
	})

	suite.Run("model with no vertex data returns an error", func() {
		mdl := model.NewModel(model.WithIndexData(cubeIndices(0)), model.WithIndexCount(36), model.WithSkinned(false))
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddStaticCollider(mdl, identityMatrix())
		suite.Error(err)
		suite.Equal(0, fl.StaticSDFSampleCount())
	})

	suite.Run("model with no index data returns an error", func() {
		mdl := model.NewModel(model.WithVertexData(cubeVertices(64, [3]float32{-2, -2, -2}, [3]float32{2, 2, 2})), model.WithSkinned(false))
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddStaticCollider(mdl, identityMatrix())
		suite.Error(err)
		suite.Equal(0, fl.StaticSDFSampleCount())
	})

	suite.Run("model with all indices out of range returns an error", func() {
		mdl := model.NewModel(
			model.WithVertexData(cubeVertices(64, [3]float32{-2, -2, -2}, [3]float32{2, 2, 2})),
			model.WithIndexData(cubeIndices(8)),
			model.WithIndexCount(36),
			model.WithSkinned(false),
		)
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddStaticCollider(mdl, identityMatrix())
		suite.Error(err)
		suite.Equal(0, fl.StaticSDFSampleCount())
	})

	suite.Run("skinned cube bakes successfully", func() {
		mdl := model.NewModel(
			model.WithVertexData(cubeVertices(96, [3]float32{-2, -2, -2}, [3]float32{2, 2, 2})),
			model.WithIndexData(cubeIndices(0)),
			model.WithIndexCount(36),
			model.WithSkinned(true),
		)
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(mdl, identityMatrix()))
		suite.True(fl.StaticSDFSampleCount() > 0)
	})

	suite.Run("static collider builder option bakes a valid cube without panic", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(1.0),
			fluid.WithStaticCollider(cube),
		)
		suite.True(fl.StaticSDFSampleCount() > 0)
	})

	suite.Run("static collider builder option panics when the collider cannot bake", func() {
		suite.Panics(func() {
			fluid.NewFluid(fluid.WithStaticCollider(nil))
		})
	})

	suite.Run("open single-triangle mesh keeps samples outside its aabb positive", func() {
		mdl := buildTriangleModel()
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(0.5))
		suite.NoError(fl.AddStaticCollider(mdl, identityMatrix()))

		writes := fl.StagedWriteData()
		suite.NotEmpty(writes)

		suite.True(sdfSample(writes, [3]float32{1.0, 0, 0}) > 0)
		suite.True(sdfSample(writes, [3]float32{-1.0, 0, 0}) > 0)
	})

	suite.Run("touching floor and wall cubes keep solid cells negative near the seam", func() {
		mdl := buildTouchingCubesModel()
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(0.25))
		err := fl.AddStaticCollider(mdl, identityMatrix())
		suite.NoError(err)
		suite.True(fl.StaticSDFSampleCount() > 0)

		writes := fl.StagedWriteData()
		suite.NotEmpty(writes)

		sample := sdfSample(writes, [3]float32{-0.75, 0.125, 0})
		suite.True(sample < 0)

		floorSample := sdfSample(writes, [3]float32{0.75, -0.5, 0})
		suite.True(floorSample < 0)
	})

	suite.Run("model with fewer bytes than the vertex stride returns an error", func() {
		mdl := model.NewModel(
			model.WithVertexData(make([]byte, 16)),
			model.WithIndexData(cubeIndices(0)),
			model.WithIndexCount(36),
			model.WithSkinned(false),
		)
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddStaticCollider(mdl, identityMatrix())
		suite.Error(err)
		suite.Equal(0, fl.StaticSDFSampleCount())
	})

	suite.Run("index count larger than the index buffer truncates silently", func() {
		mdl := model.NewModel(
			model.WithVertexData(cubeVertices(64, [3]float32{-2, -2, -2}, [3]float32{2, 2, 2})),
			model.WithIndexData(cubeIndices(0)[:12]),
			model.WithIndexCount(36),
			model.WithSkinned(false),
		)
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(mdl, identityMatrix()))
		suite.True(fl.StaticSDFSampleCount() > 0)
	})

	suite.Run("degenerate triangles are skipped", func() {
		verts := [4][3]float32{
			{0, 0, 0},
			{1, 0, 0},
			{2, 0, 0},
			{0, 1, 0},
		}
		buf := make([]byte, 4*64)
		for i, v := range verts {
			off := i * 64
			binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(v[0]))
			binary.LittleEndian.PutUint32(buf[off+4:], math.Float32bits(v[1]))
			binary.LittleEndian.PutUint32(buf[off+8:], math.Float32bits(v[2]))
		}
		idx := make([]byte, 0, 6*4)
		for _, i := range [6]uint32{0, 1, 2, 0, 1, 3} {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], i)
			idx = append(idx, b[:]...)
		}
		mdl := model.NewModel(
			model.WithVertexData(buf),
			model.WithIndexData(idx),
			model.WithIndexCount(6),
			model.WithSkinned(false),
		)
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(0.5))
		suite.NoError(fl.AddStaticCollider(mdl, identityMatrix()))
		suite.True(fl.StaticSDFSampleCount() > 0)
	})

	suite.Run("triangle with a later vertex below the first merges the minimum bound", func() {
		verts := [3][3]float32{
			{0, 0, 0},
			{-1, 0, 0},
			{0, 1, 0},
		}
		buf := make([]byte, 3*64)
		for i, v := range verts {
			off := i * 64
			binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(v[0]))
			binary.LittleEndian.PutUint32(buf[off+4:], math.Float32bits(v[1]))
			binary.LittleEndian.PutUint32(buf[off+8:], math.Float32bits(v[2]))
		}
		idx := make([]byte, 0, 12)
		for _, i := range [3]uint32{0, 1, 2} {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], i)
			idx = append(idx, b[:]...)
		}
		mdl := model.NewModel(
			model.WithVertexData(buf),
			model.WithIndexData(idx),
			model.WithIndexCount(3),
			model.WithSkinned(false),
		)
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(mdl, identityMatrix()))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-1.6, float64(g.DomainMin[0]), 1e-6)
	})

	suite.Run("adding a second static collider merges bounds across colliders", func() {
		cubeA := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		cubeB := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		transB := identityMatrix()
		transB[12] = 5.0
		transB[13] = -3.0

		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddStaticCollider(cubeA, identityMatrix()))
		suite.NoError(fl.AddStaticCollider(cubeB, transB))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(-2.6, float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(-5.6, float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(7.6, float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(2.6, float64(g.DomainMax[1]), 1e-6)
	})
}

func (suite *boundsTest) TestSources() {
	suite.Run("max sources reflects the builder option", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(8))
		suite.Equal(8, fl.MaxSources())
	})

	suite.Run("default max sources is 16", func() {
		fl := fluid.NewFluid()
		suite.Equal(16, fl.MaxSources())
	})

	suite.Run("non-positive max sources values are ignored", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(0), fluid.WithMaxSources(-3))
		suite.Equal(16, fl.MaxSources())
	})

	suite.Run("non-positive despawn depth option is ignored", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(1), fluid.WithDespawnDepth(0), fluid.WithDespawnDepth(-5))
		fl.AddSource(fluid.Source{DespawnDepth: 0})

		writes := fl.StagedWriteData()
		suite.Len(writes, 1)
		// The default depth of 10 remains in effect because non-positive options are ignored.
		suite.InDelta(10.0, float64(decodeSource(writes[0].Data).Params[3]), 1e-6)
	})

	suite.Run("add source returns sequential indices and stages 48-byte writes at index offsets", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(4))
		i0 := fl.AddSource(fluid.Source{
			Origin: [3]float32{1, 2, 3}, Radius: 0.5, Rate: 10, Velocity: 2, Jitter: 0.25, DespawnDepth: 4, Kind: 1,
		})
		i1 := fl.AddSource(fluid.Source{
			Origin: [3]float32{4, 5, 6}, Radius: 1.0, Rate: 20, Velocity: 3, Jitter: 0.5, DespawnDepth: 8, Kind: 2,
		})
		suite.Equal(0, i0)
		suite.Equal(1, i1)

		writes := fl.StagedWriteData()
		suite.Len(writes, 2)

		suite.Equal(fluid.BindingSources, writes[0].Binding)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Len(writes[0].Data, 48)
		suite.Equal(fluid.BindingSources, writes[1].Binding)
		suite.Equal(uint64(48), writes[1].Offset)
		suite.Len(writes[1].Data, 48)

		s0 := decodeSource(writes[0].Data)
		suite.InDelta(1.0, float64(s0.Origin[0]), 1e-6)
		suite.InDelta(2.0, float64(s0.Origin[1]), 1e-6)
		suite.InDelta(3.0, float64(s0.Origin[2]), 1e-6)
		suite.InDelta(0.5, float64(s0.Origin[3]), 1e-6)
		suite.InDelta(10.0, float64(s0.Params[0]), 1e-6)
		suite.InDelta(2.0, float64(s0.Params[1]), 1e-6)
		suite.InDelta(0.25, float64(s0.Params[2]), 1e-6)
		suite.InDelta(4.0, float64(s0.Params[3]), 1e-6)
		suite.Equal(uint32(1), s0.Meta[0])
		suite.Equal(uint32(0), s0.Meta[1])
		suite.Equal(uint32(0), s0.Meta[2])
		suite.Equal(uint32(0), s0.Meta[3])

		s1 := decodeSource(writes[1].Data)
		suite.InDelta(4.0, float64(s1.Origin[0]), 1e-6)
		suite.InDelta(5.0, float64(s1.Origin[1]), 1e-6)
		suite.InDelta(6.0, float64(s1.Origin[2]), 1e-6)
		suite.InDelta(1.0, float64(s1.Origin[3]), 1e-6)
		suite.InDelta(20.0, float64(s1.Params[0]), 1e-6)
		suite.InDelta(3.0, float64(s1.Params[1]), 1e-6)
		suite.InDelta(0.5, float64(s1.Params[2]), 1e-6)
		suite.InDelta(8.0, float64(s1.Params[3]), 1e-6)
		suite.Equal(uint32(2), s1.Meta[0])
		suite.Equal(uint32(1), s1.Meta[1])
	})

	suite.Run("zero despawn depth falls back to the configured default", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(1), fluid.WithDespawnDepth(10))
		idx := fl.AddSource(fluid.Source{DespawnDepth: 0})
		suite.Equal(0, idx)

		writes := fl.StagedWriteData()
		suite.Len(writes, 1)
		suite.InDelta(10.0, float64(decodeSource(writes[0].Data).Params[3]), 1e-6)
	})

	suite.Run("negative despawn depth falls back to the configured default", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(1), fluid.WithDespawnDepth(10))
		idx := fl.AddSource(fluid.Source{DespawnDepth: -2})
		suite.Equal(0, idx)

		writes := fl.StagedWriteData()
		suite.Len(writes, 1)
		suite.InDelta(10.0, float64(decodeSource(writes[0].Data).Params[3]), 1e-6)
	})

	suite.Run("explicit despawn depth is preserved", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(1), fluid.WithDespawnDepth(10))
		idx := fl.AddSource(fluid.Source{DespawnDepth: 4})
		suite.Equal(0, idx)

		writes := fl.StagedWriteData()
		suite.Len(writes, 1)
		suite.InDelta(4.0, float64(decodeSource(writes[0].Data).Params[3]), 1e-6)
	})

	suite.Run("capacity overflow returns minus one and stages no write", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(1))
		suite.Equal(0, fl.AddSource(fluid.Source{}))
		fl.StagedWriteData()

		suite.Equal(-1, fl.AddSource(fluid.Source{}))
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("with source queues sources deterministically and stages their writes", func() {
		fl := fluid.NewFluid(
			fluid.WithMaxSources(2),
			fluid.WithSource(fluid.Source{Origin: [3]float32{1, 0, 0}, Kind: 1}),
			fluid.WithSource(fluid.Source{Origin: [3]float32{2, 0, 0}, Kind: 2}),
		)
		writes := fl.StagedWriteData()
		suite.Len(writes, 2)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Equal(uint64(48), writes[1].Offset)

		s0 := decodeSource(writes[0].Data)
		s1 := decodeSource(writes[1].Data)
		suite.Equal(uint32(1), s0.Meta[0])
		suite.Equal(uint32(0), s0.Meta[1])
		suite.Equal(uint32(2), s1.Meta[0])
		suite.Equal(uint32(1), s1.Meta[1])
	})

	suite.Run("step globals source count equals the number of queued sources", func() {
		fl := fluid.NewFluid(
			fluid.WithMaxSources(2),
			fluid.WithSource(fluid.Source{}),
			fluid.WithSource(fluid.Source{}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint32(2), decodeGlobals(w.Data).SourceCount)
	})
}

// newLinearHeightmap returns a 3x3 heightmap anchored at the origin with unit
// cell size and heights equal to x + 2z, producing a non-flat linear surface.
func newLinearHeightmap() fluid.Heightmap {
	hm := fluid.Heightmap{OriginX: 0, OriginZ: 0, CellSize: 1, Width: 3, Height: 3}
	hm.Heights = make([]float32, 9)
	for z := 0; z < 3; z++ {
		for x := 0; x < 3; x++ {
			hm.Heights[z*3+x] = float32(x) + 2*float32(z)
		}
	}
	return hm
}

// buildCubeModel builds a closed axis-aligned cube model spanning min..max with
// 8 static (64-byte) vertices and 12 outward-facing triangles.
func buildCubeModel(min, max [3]float32) model.Model {
	return model.NewModel(
		model.WithVertexData(cubeVertices(64, min, max)),
		model.WithIndexData(cubeIndices(0)),
		model.WithIndexCount(36),
		model.WithSkinned(false),
	)
}

// buildTouchingCubesModel builds a single closed model from two touching
// axis-aligned cubes that share a horizontal face: a floor slab spanning
// x in [-1,1], y in [-1,0], z in [-1,1] and a wall slab spanning
// x in [-1,-0.5], y in [0,1], z in [-1,1]. The shared floor-wall seam is the
// geometry where a point inside the wall just above the seam used to be
// misclassified as empty by the nearest-triangle normal (the floor top face
// is closer and points away).
func buildTouchingCubesModel() model.Model {
	floorMin := [3]float32{-1, -1, -1}
	floorMax := [3]float32{1, 0, 1}
	wallMin := [3]float32{-1, 0, -1}
	wallMax := [3]float32{-0.5, 1, 1}

	verts := append(cubeVertices(64, floorMin, floorMax), cubeVertices(64, wallMin, wallMax)...)
	idx := append(cubeIndices(0), cubeIndices(8)...)

	return model.NewModel(
		model.WithVertexData(verts),
		model.WithIndexData(idx),
		model.WithIndexCount(72),
		model.WithSkinned(false),
	)
}

// buildTriangleModel builds an open (non-watertight) single-triangle model
// lying in the YZ plane at x=0 with a 64-byte static vertex stride (position
// at bytes 0..12). Its AABB is x=0, y in [-1,1], z in [-1,1].
func buildTriangleModel() model.Model {
	verts := [3][3]float32{
		{0, -1, -1},
		{0, 1, -1},
		{0, 0, 1},
	}

	buf := make([]byte, 3*64)
	for i, v := range verts {
		off := i * 64
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(v[0]))
		binary.LittleEndian.PutUint32(buf[off+4:], math.Float32bits(v[1]))
		binary.LittleEndian.PutUint32(buf[off+8:], math.Float32bits(v[2]))
	}

	idx := make([]byte, 0, 3*4)
	for _, i := range [3]uint32{0, 1, 2} {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], i)
		idx = append(idx, b[:]...)
	}

	return model.NewModel(
		model.WithVertexData(buf),
		model.WithIndexData(idx),
		model.WithIndexCount(3),
		model.WithSkinned(false),
	)
}

// cubeVertices builds the little-endian vertex buffer for the cube corners
// spanning min..max using the given stride (64 for static, 96 for skinned).
// Position xyz sits at byte offset 0 within each record; remaining bytes stay
// zero.
func cubeVertices(stride int, min, max [3]float32) []byte {
	corners := [8][3]float32{
		{min[0], min[1], min[2]},
		{max[0], min[1], min[2]},
		{max[0], max[1], min[2]},
		{min[0], max[1], min[2]},
		{min[0], min[1], max[2]},
		{max[0], min[1], max[2]},
		{max[0], max[1], max[2]},
		{min[0], max[1], max[2]},
	}

	buf := make([]byte, 8*stride)
	for i, c := range corners {
		off := i * stride
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(c[0]))
		binary.LittleEndian.PutUint32(buf[off+4:], math.Float32bits(c[1]))
		binary.LittleEndian.PutUint32(buf[off+8:], math.Float32bits(c[2]))
	}
	return buf
}

// cubeIndices builds the little-endian uint32 index buffer for the 12 cube
// triangles (36 indices), offset by the given base index.
func cubeIndices(base uint32) []byte {
	triangles := [12][3]uint32{
		{0, 2, 1}, {0, 3, 2},
		{4, 5, 6}, {4, 6, 7},
		{0, 1, 5}, {0, 5, 4},
		{3, 6, 2}, {3, 7, 6},
		{0, 4, 7}, {0, 7, 3},
		{1, 2, 6}, {1, 6, 5},
	}
	idxBuf := make([]byte, 0, 36*4)
	for _, tri := range triangles {
		for _, i := range tri {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], base+i)
			idxBuf = append(idxBuf, b[:]...)
		}
	}
	return idxBuf
}

// identityMatrix returns a column-major 4x4 identity matrix.
func identityMatrix() [16]float32 {
	return [16]float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}
}

// decodeSDFParams deserializes a 32-byte GPUFluidSDFParams buffer using the
// same little-endian field layout as GPUFluidSDFParams.Marshal.
func decodeSDFParams(data []byte) fluid.GPUFluidSDFParams {
	return fluid.GPUFluidSDFParams{
		GridOrigin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		GridDims: [4]uint32{
			readUint32(data, 16), readUint32(data, 20), readUint32(data, 24), readUint32(data, 28),
		},
	}
}

// decodeHeightmapParams deserializes a 32-byte GPUFluidHeightmapParams buffer
// using the same little-endian field layout as GPUFluidHeightmapParams.Marshal.
func decodeHeightmapParams(data []byte) fluid.GPUFluidHeightmapParams {
	return fluid.GPUFluidHeightmapParams{
		Origin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		Dims: [4]uint32{
			readUint32(data, 16), readUint32(data, 20), readUint32(data, 24), readUint32(data, 28),
		},
	}
}

// decodeSource deserializes a 48-byte GPUFluidSource buffer using the same
// little-endian field layout as GPUFluidSource.Marshal.
func decodeSource(data []byte) fluid.GPUFluidSource {
	return fluid.GPUFluidSource{
		Origin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		Params: [4]float32{
			readFloat32(data, 16), readFloat32(data, 20), readFloat32(data, 24), readFloat32(data, 28),
		},
		Meta: [4]uint32{
			readUint32(data, 32), readUint32(data, 36), readUint32(data, 40), readUint32(data, 44),
		},
	}
}

// sdfCellIndex returns the SDF grid cell indices containing the world-space
// point, clamped to valid cell coordinates. Cell centers sit at
// origin + (i+0.5)*cell.
func sdfCellIndex(origin [3]float32, cellSize float32, dims [3]uint32, p [3]float32) [3]int {
	var out [3]int
	for i := 0; i < 3; i++ {
		idx := int(math.Floor(float64((p[i] - origin[i]) / cellSize)))
		if idx < 0 {
			idx = 0
		}
		if idx >= int(dims[i]) {
			idx = int(dims[i]) - 1
		}
		out[i] = idx
	}
	return out
}

// sdfSample reads the staged SDF sample at the cell nearest the given
// world-space point, using the staged SDF params to locate the cell.
func sdfSample(writes []bind_group_provider.BufferWrite, p [3]float32) float32 {
	sw, ok := findWrite(writes, fluid.BindingStaticSDF)
	if !ok {
		return float32(math.NaN())
	}
	pw, ok := findWrite(writes, fluid.BindingStaticSDFParams)
	if !ok {
		return float32(math.NaN())
	}

	params := decodeSDFParams(pw.Data)
	dims := [3]uint32{params.GridDims[0], params.GridDims[1], params.GridDims[2]}
	origin := [3]float32{params.GridOrigin[0], params.GridOrigin[1], params.GridOrigin[2]}
	cell := sdfCellIndex(origin, params.GridOrigin[3], dims, p)

	nx := int(dims[0])
	ny := int(dims[1])
	idx := cell[0] + nx*(cell[1]+ny*cell[2])
	return readFloat32(sw.Data, idx*4)
}
