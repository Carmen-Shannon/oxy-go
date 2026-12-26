package fluid_test

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
)

type fluidTest struct {
	suite.Suite
	fl fluid.Fluid
}

func TestRunFluidTests(t *testing.T) {
	suite.Run(t, new(fluidTest))
}

func (suite *fluidTest) SetupTest() {
	suite.fl = fluid.NewFluid()
}

func (suite *fluidTest) TestBuffers() {
	suite.Run("primary buffer provider is non-nil", func() {
		suite.NotNil(suite.fl.Buffers())
	})

	suite.Run("known stage bind group providers are non-nil", func() {
		stages := []string{
			"grid_clear", "grid_count", "grid_scan", "grid_block_offsets",
			"grid_finalize", "grid_scatter", "predict", "density",
			"correct", "apply_correct", "velocity", "boundary", "despawn",
			"spawn", "coupling", "surface_density", "surface_mesh",
		}
		for _, stage := range stages {
			suite.NotNil(suite.fl.Bgp(stage))
		}
	})

	suite.Run("unknown stage bind group provider is nil", func() {
		suite.Nil(suite.fl.Bgp("does_not_exist"))
	})
}

func (suite *fluidTest) TestPipelineKey() {
	suite.Run("unregistered stage returns an empty pipeline key", func() {
		suite.Equal("", suite.fl.PipelineKey("density"))
	})

	suite.Run("set then retrieve returns the stored key", func() {
		suite.fl.SetPipelineKey("density", "density_main")
		suite.Equal("density_main", suite.fl.PipelineKey("density"))
	})

	suite.Run("overwriting a stage replaces the previous key", func() {
		suite.fl.SetPipelineKey("density", "density_v1")
		suite.fl.SetPipelineKey("density", "density_v2")
		suite.Equal("density_v2", suite.fl.PipelineKey("density"))
	})
}

func (suite *fluidTest) TestAddParticles() {
	suite.Run("empty particle slice adds zero and stages no writes", func() {
		added := suite.fl.AddParticles(nil)
		suite.Equal(0, added)
		suite.Equal(0, suite.fl.ParticleCount())
		suite.Empty(suite.fl.StagedWriteData())
	})

	suite.Run("seeds particles up to capacity and updates particle count", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(3))
		added := fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
		})
		suite.Equal(2, added)
		suite.Equal(2, fl.ParticleCount())
	})

	suite.Run("staged write targets the particle binding with contiguous layout", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(1))
		added := fl.AddParticles([]fluid.Particle{
			{
				Position: [3]float32{1.0, 2.0, 3.0},
				Velocity: [3]float32{0.1, 0.2, 0.3},
			},
		})
		suite.Equal(1, added)

		writes := fl.StagedWriteData()
		suite.Len(writes, 2)

		w := writes[0]
		suite.Equal(fl.Buffers().Label(), w.Provider.Label())
		suite.Equal(fluid.BindingParticles, w.Binding)
		suite.Equal(uint64(0), w.Offset)
		suite.Len(w.Data, 64)

		// position vec4 (xyz = position, w = 0)
		suite.Equal(float32(1.0), readFloat32(w.Data, 0))
		suite.Equal(float32(2.0), readFloat32(w.Data, 4))
		suite.Equal(float32(3.0), readFloat32(w.Data, 8))
		suite.Equal(float32(0.0), readFloat32(w.Data, 12))
		// velocity vec4 (xyz = velocity, w = 0)
		suite.Equal(float32(0.1), readFloat32(w.Data, 16))
		suite.Equal(float32(0.2), readFloat32(w.Data, 20))
		suite.Equal(float32(0.3), readFloat32(w.Data, 24))
		suite.Equal(float32(0.0), readFloat32(w.Data, 28))
		// prev_position vec4 (xyz = position, w = 1.0 live)
		suite.Equal(float32(1.0), readFloat32(w.Data, 32))
		suite.Equal(float32(2.0), readFloat32(w.Data, 36))
		suite.Equal(float32(3.0), readFloat32(w.Data, 40))
		suite.Equal(float32(1.0), readFloat32(w.Data, 44))
		// vorticity vec4 (all zero)
		suite.Equal(float32(0.0), readFloat32(w.Data, 48))
		suite.Equal(float32(0.0), readFloat32(w.Data, 52))
		suite.Equal(float32(0.0), readFloat32(w.Data, 56))
		suite.Equal(float32(0.0), readFloat32(w.Data, 60))

		lw := writes[1]
		suite.Equal(fl.Buffers().Label(), lw.Provider.Label())
		suite.Equal(fluid.BindingLifecycleCounters, lw.Binding)
		suite.Equal(uint64(4), lw.Offset)
		suite.Len(lw.Data, 4)
		suite.Equal(uint32(1), readUint32(lw.Data, 0))
	})

	suite.Run("source index packs as raw uint32 bits into vorticity w", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(1))
		added := fl.AddParticles([]fluid.Particle{
			{
				Position:    [3]float32{1.0, 2.0, 3.0},
				SourceIndex: 7,
			},
		})
		suite.Equal(1, added)

		writes := fl.StagedWriteData()
		suite.Len(writes, 2)
		suite.Len(writes[0].Data, 64)

		// bytes 60..63 hold the raw SourceIndex bits, bitcast as f32 (not 7.0).
		suite.Equal(uint32(7), binary.LittleEndian.Uint32(writes[0].Data[60:64]))
		suite.NotEqual(math.Float32bits(float32(7.0)), binary.LittleEndian.Uint32(writes[0].Data[60:64]))
	})

	suite.Run("multiple add calls use cumulative offsets", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(5))
		fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
		})
		fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{3, 0, 0}},
		})

		writes := fl.StagedWriteData()
		suite.Len(writes, 4)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Len(writes[0].Data, 128)
		suite.Equal(fluid.BindingLifecycleCounters, writes[1].Binding)
		suite.Equal(uint64(4), writes[1].Offset)
		suite.Equal(uint32(2), readUint32(writes[1].Data, 0))
		suite.Equal(uint64(128), writes[2].Offset)
		suite.Len(writes[2].Data, 64)
		suite.Equal(fluid.BindingLifecycleCounters, writes[3].Binding)
		suite.Equal(uint64(4), writes[3].Offset)
		suite.Equal(uint32(3), readUint32(writes[3].Data, 0))
	})

	suite.Run("over-capacity call adds only remaining capacity", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(3))
		added := fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
			{Position: [3]float32{3, 0, 0}},
			{Position: [3]float32{4, 0, 0}},
			{Position: [3]float32{5, 0, 0}},
		})
		suite.Equal(3, added)
		suite.Equal(3, fl.ParticleCount())

		writes := fl.StagedWriteData()
		suite.Len(writes, 2)
		suite.Len(writes[0].Data, 192)
		suite.Equal(fluid.BindingLifecycleCounters, writes[1].Binding)
		suite.Equal(uint64(4), writes[1].Offset)
		suite.Equal(uint32(3), readUint32(writes[1].Data, 0))
	})

	suite.Run("subsequent call over capacity adds zero and stages no writes", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(3))
		fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
			{Position: [3]float32{3, 0, 0}},
		})
		fl.StagedWriteData()

		added := fl.AddParticles([]fluid.Particle{{Position: [3]float32{4, 0, 0}}})
		suite.Equal(0, added)
		suite.Equal(3, fl.ParticleCount())
		suite.Empty(fl.StagedWriteData())
	})
}

func (suite *fluidTest) TestStagedWriteData() {
	suite.Run("drain returns staged writes and clears the internal buffer", func() {
		suite.fl.AddParticles([]fluid.Particle{{Position: [3]float32{1, 2, 3}}})
		writes := suite.fl.StagedWriteData()
		suite.Len(writes, 2)
		suite.Len(writes[0].Data, 64)
		suite.Empty(suite.fl.StagedWriteData())
	})

	suite.Run("returned writes preserve expected entries", func() {
		fl := fluid.NewFluid()
		fl.AddParticles([]fluid.Particle{{Position: [3]float32{4, 5, 6}}})
		writes := fl.StagedWriteData()
		suite.Len(writes, 2)

		w := writes[0]
		suite.Equal(fl.Buffers().Label(), w.Provider.Label())
		suite.Equal(fluid.BindingParticles, w.Binding)
		suite.Equal(uint64(0), w.Offset)
		suite.Equal(float32(4.0), readFloat32(w.Data, 0))
		suite.Equal(float32(5.0), readFloat32(w.Data, 4))
		suite.Equal(float32(6.0), readFloat32(w.Data, 8))
	})
}

func (suite *fluidTest) TestStep() {
	suite.Run("stages particle, lifecycle, globals, grid params, surface params, and capacity writes in order", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(4))
		fl.AddParticles([]fluid.Particle{{Position: [3]float32{1, 0, 0}}})
		fl.Step(1.0/60.0, 0)

		writes := fl.StagedWriteData()
		suite.Len(writes, 6)

		suite.Equal(fluid.BindingParticles, writes[0].Binding)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Len(writes[0].Data, 64)

		suite.Equal(fluid.BindingLifecycleCounters, writes[1].Binding)
		suite.Equal(uint64(4), writes[1].Offset)
		suite.Len(writes[1].Data, 4)
		suite.Equal(uint32(1), readUint32(writes[1].Data, 0))

		suite.Equal(fluid.BindingGlobals, writes[2].Binding)
		suite.Equal(uint64(0), writes[2].Offset)
		suite.Len(writes[2].Data, 96)

		suite.Equal(fluid.BindingGridParams, writes[3].Binding)
		suite.Equal(uint64(0), writes[3].Offset)
		suite.Len(writes[3].Data, 32)

		suite.Equal(fluid.BindingSurfaceParams, writes[4].Binding)
		suite.Equal(uint64(0), writes[4].Offset)
		suite.Len(writes[4].Data, 48)

		suite.Equal(fluid.BindingLifecycleCounters, writes[5].Binding)
		suite.Equal(uint64(12), writes[5].Offset)
		suite.Len(writes[5].Data, 4)
		suite.Equal(uint32(4), readUint32(writes[5].Data, 0))
	})

	suite.Run("globals reflect builder options and defaults", func() {
		fl := fluid.NewFluid(
			fluid.WithMaxParticles(50),
			fluid.WithKernelRadius(0.4),
			fluid.WithRestDensity(1200),
			fluid.WithSolverIterations(5),
			fluid.WithGravity([3]float32{0, -3.0, 1.5}),
			fluid.WithDomain([3]float32{-2, -1, -3}, [3]float32{2, 3, 1}),
			fluid.WithMaxGridCells(512),
		)
		fl.Step(1.0/30.0, 2)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)

		suite.InDelta(float64(1.0/30.0), float64(g.DeltaTime), 1e-6)
		suite.InDelta(float64(0.4), float64(g.KernelRadius), 1e-6)
		suite.InDelta(float64(1200), float64(g.RestDensity), 1e-6)
		suite.Equal(uint32(5), g.SolverIterations)
		suite.InDelta(float64(0.0001), float64(g.SCorrK), 1e-6)
		suite.InDelta(float64(9.6), float64(g.ParticleMass), 1e-4)
		suite.Equal(uint32(0), g.ParticleCount)
		suite.Equal(uint32(512), g.MaxGridCells)
		suite.InDelta(float64(0.000001), float64(g.RelaxationEpsilon), 1e-8)
		suite.InDelta(float64(0.5), float64(g.SurfaceThreshold), 1e-6)
		suite.Equal(uint32(0), g.SourceCount)
		suite.Equal(uint32(0), g.BodySDFCount)
		suite.Equal(float32(0.0), g.Gravity[0])
		suite.InDelta(float64(-3.0), float64(g.Gravity[1]), 1e-6)
		suite.InDelta(float64(1.5), float64(g.Gravity[2]), 1e-6)
		suite.Equal(float32(0.0), g.Gravity[3])
		suite.InDelta(float64(-2), float64(g.DomainMin[0]), 1e-6)
		suite.InDelta(float64(-1), float64(g.DomainMin[1]), 1e-6)
		suite.InDelta(float64(-3), float64(g.DomainMin[2]), 1e-6)
		suite.Equal(float32(0.0), g.DomainMin[3])
		suite.InDelta(float64(2), float64(g.DomainMax[0]), 1e-6)
		suite.InDelta(float64(3), float64(g.DomainMax[1]), 1e-6)
		suite.InDelta(float64(1), float64(g.DomainMax[2]), 1e-6)
		suite.Equal(float32(0.0), g.DomainMax[3])
	})

	suite.Run("particle count in globals reflects seeded particles", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(8))
		fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
			{Position: [3]float32{3, 0, 0}},
		})
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint32(3), decodeGlobals(w.Data).ParticleCount)
	})

	suite.Run("source count in globals reflects registered sources", func() {
		fl := fluid.NewFluid(fluid.WithMaxSources(4))
		fl.AddSource(fluid.Source{})
		fl.AddSource(fluid.Source{})
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint32(2), decodeGlobals(w.Data).SourceCount)
	})

	suite.Run("particle count in globals equals max particles when a source is active", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(16))
		fl.AddSource(fluid.Source{})
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint32(16), decodeGlobals(w.Data).ParticleCount)
	})

	suite.Run("body sdf count in globals increments after adding a dynamic body", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint32(1), decodeGlobals(w.Data).BodySDFCount)
	})

	suite.Run("zero fixed dt falls back to 1/60", func() {
		fl := fluid.NewFluid()
		fl.Step(0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.InDelta(float64(1.0/60.0), float64(decodeGlobals(w.Data).DeltaTime), 1e-6)
	})

	suite.Run("negative fixed dt falls back to 1/60", func() {
		fl := fluid.NewFluid()
		fl.Step(-0.5, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.InDelta(float64(1.0/60.0), float64(decodeGlobals(w.Data).DeltaTime), 1e-6)
	})

	suite.Run("solver iterations of one is preserved in globals", func() {
		fl := fluid.NewFluid(fluid.WithSolverIterations(1))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint32(1), decodeGlobals(w.Data).SolverIterations)
	})

	suite.Run("grid params derive from domain and kernel radius", func() {
		fl := fluid.NewFluid()
		suite.Equal(uint32(0), fl.GridCellCount())

		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGridParams)
		suite.True(ok)
		if !ok {
			return
		}
		gp := decodeGridParams(w.Data)

		suite.InDelta(float64(-10), float64(gp.GridOrigin[0]), 1e-6)
		suite.InDelta(float64(-10), float64(gp.GridOrigin[1]), 1e-6)
		suite.InDelta(float64(-10), float64(gp.GridOrigin[2]), 1e-6)
		suite.InDelta(float64(0.6), float64(gp.GridOrigin[3]), 1e-6)
		suite.Equal(uint32(34), gp.GridDims[0])
		suite.Equal(uint32(34), gp.GridDims[1])
		suite.Equal(uint32(34), gp.GridDims[2])
		suite.Equal(uint32(34*34*34), gp.GridDims[3])
		suite.Equal(uint32(34*34*34), fl.GridCellCount())
	})

	suite.Run("grid scales to stay within max grid cells", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{0, 0, 0}, [3]float32{10, 10, 10}),
			fluid.WithMaxGridCells(8),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGridParams)
		suite.True(ok)
		if !ok {
			return
		}
		gp := decodeGridParams(w.Data)

		cellSize := float64(gp.GridOrigin[3])
		suite.True(cellSize > 0.6)

		extent := 10.0
		var product uint32 = 1
		for i := 0; i < 3; i++ {
			dim := uint32(math.Ceil(extent / cellSize))
			if dim < 1 {
				dim = 1
			}
			suite.Equal(dim, gp.GridDims[i])
			product *= dim
		}
		suite.Equal(product, gp.GridDims[3])
		suite.True(uint64(product) <= 8)
		suite.Equal(gp.GridDims[3], fl.GridCellCount())
	})

	suite.Run("invalid domain is sanitized to kernel radius extent", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{-1, 0, 0}, [3]float32{-2, 1, 1}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGridParams)
		suite.True(ok)
		if !ok {
			return
		}
		gp := decodeGridParams(w.Data)

		suite.InDelta(float64(-1), float64(gp.GridOrigin[0]), 1e-6)
		suite.InDelta(float64(0.6), float64(gp.GridOrigin[3]), 1e-6)
		suite.Equal(uint32(1), gp.GridDims[0])
		suite.Equal(uint32(2), gp.GridDims[1])
		suite.Equal(uint32(2), gp.GridDims[2])
		suite.Equal(uint32(4), gp.GridDims[3])
		suite.Equal(uint32(4), fl.GridCellCount())
	})

	suite.Run("nan domain extent is sanitized to kernel radius extent", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{0, 0, 0}, [3]float32{float32(math.NaN()), 1, 1}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGridParams)
		suite.True(ok)
		if !ok {
			return
		}
		gp := decodeGridParams(w.Data)

		suite.InDelta(float64(0), float64(gp.GridOrigin[0]), 1e-6)
		suite.InDelta(float64(0.6), float64(gp.GridOrigin[3]), 1e-6)
		suite.Equal(uint32(1), gp.GridDims[0])
		suite.Equal(uint32(2), gp.GridDims[1])
		suite.Equal(uint32(2), gp.GridDims[2])
		suite.Equal(uint32(4), gp.GridDims[3])
		suite.Equal(uint32(4), fl.GridCellCount())
	})

	suite.Run("zero and positive substeps stage identical writes", func() {
		a := fluid.NewFluid()
		b := fluid.NewFluid()
		a.Step(1.0/60.0, 0)
		b.Step(1.0/60.0, 5)

		wa := a.StagedWriteData()
		wb := b.StagedWriteData()
		suite.Len(wa, 4)
		suite.Len(wb, 4)

		for i := range wa {
			suite.Equal(wa[i].Binding, wb[i].Binding)
			suite.Equal(wa[i].Offset, wb[i].Offset)
			suite.Equal(wa[i].Data, wb[i].Data)
		}
	})

	suite.Run("non-zero tuning coefficients stage the tuning params write", func() {
		fl := fluid.NewFluid(
			fluid.WithViscosity(0.1),
			fluid.WithBoundaryRestitution(0.5),
			fluid.WithSurfaceTension(0.2),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingFluidTuningParams)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint64(0), w.Offset)
		suite.Len(w.Data, 16)
		suite.InDelta(0.1, float64(readFloat32(w.Data, 0)), 1e-6)
		suite.InDelta(0.5, float64(readFloat32(w.Data, 4)), 1e-6)
		suite.InDelta(0.2, float64(readFloat32(w.Data, 8)), 1e-6)
	})

	suite.Run("wave enabled steps stage and rotate the surface wave params write", func() {
		fl := fluid.NewFluid(fluid.WithSurfaceWave(fluid.SurfaceWaveConfig{
			Min: [2]float32{1, 2}, Max: [2]float32{5, 8}, Level: 3,
			Speed: 7, Damping: 0.01, CellSize: 1, Injection: 0.002, MinImpactSpeed: 2,
		}))
		fl.Step(1.0/30.0, 2)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingSurfaceWaveParams)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint64(0), w.Offset)
		suite.Len(w.Data, 64)

		suite.InDelta(1, float64(readFloat32(w.Data, 0)), 1e-6)
		suite.InDelta(2, float64(readFloat32(w.Data, 4)), 1e-6)
		suite.InDelta(1, float64(readFloat32(w.Data, 8)), 1e-6)
		suite.InDelta(3, float64(readFloat32(w.Data, 12)), 1e-6)
		suite.Equal(uint32(4), readUint32(w.Data, 16))
		suite.Equal(uint32(6), readUint32(w.Data, 20))
		suite.Equal(uint32(2), readUint32(w.Data, 24))
		suite.Equal(uint32(0), readUint32(w.Data, 28))
		suite.InDelta(7, float64(readFloat32(w.Data, 32)), 1e-6)
		suite.InDelta(0.01, float64(readFloat32(w.Data, 36)), 1e-6)
		suite.InDelta(1.0/30.0, float64(readFloat32(w.Data, 40)), 1e-6)
		suite.InDelta(1, float64(readFloat32(w.Data, 44)), 1e-6)
	})
}

func (suite *fluidTest) TestAccessors() {
	suite.Run("defaults match builder defaults", func() {
		suite.Equal(200000, suite.fl.MaxParticles())
		suite.Equal(1<<20, suite.fl.MaxGridCells())
		suite.Equal(3, suite.fl.SolverIterations())
		suite.Equal(0, suite.fl.ParticleCount())
	})

	suite.Run("custom options override defaults", func() {
		fl := fluid.NewFluid(
			fluid.WithMaxParticles(10),
			fluid.WithMaxGridCells(64),
			fluid.WithSolverIterations(7),
		)
		suite.Equal(10, fl.MaxParticles())
		suite.Equal(64, fl.MaxGridCells())
		suite.Equal(7, fl.SolverIterations())
	})

	suite.Run("non-positive option values are ignored", func() {
		fl := fluid.NewFluid(
			fluid.WithMaxParticles(0),
			fluid.WithMaxParticles(-5),
			fluid.WithKernelRadius(0),
			fluid.WithKernelRadius(-1),
			fluid.WithRestDensity(0),
			fluid.WithRestDensity(-2),
			fluid.WithSolverIterations(0),
			fluid.WithSolverIterations(-3),
			fluid.WithMaxGridCells(0),
			fluid.WithMaxGridCells(-9),
		)
		suite.Equal(200000, fl.MaxParticles())
		suite.Equal(1<<20, fl.MaxGridCells())
		suite.Equal(3, fl.SolverIterations())

		fl.Step(1.0/60.0, 0)
		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		g := decodeGlobals(w.Data)
		suite.InDelta(float64(0.6), float64(g.KernelRadius), 1e-6)
		suite.InDelta(float64(1000), float64(g.RestDensity), 1e-6)
	})

	suite.Run("max fluid bodies defaults to 32", func() {
		suite.Equal(32, suite.fl.MaxFluidBodies())
	})

	suite.Run("max fluid bodies option overrides the default", func() {
		fl := fluid.NewFluid(fluid.WithMaxFluidBodies(5))
		suite.Equal(5, fl.MaxFluidBodies())
	})

	suite.Run("non-positive max fluid bodies values are ignored", func() {
		fl := fluid.NewFluid(fluid.WithMaxFluidBodies(0), fluid.WithMaxFluidBodies(-7))
		suite.Equal(32, fl.MaxFluidBodies())
	})

	suite.Run("body sdf atlas sample count defaults to zero", func() {
		suite.Equal(0, suite.fl.BodySDFAtlasSampleCount())
	})

	suite.Run("simulation particle count defaults to zero", func() {
		suite.Equal(uint32(0), suite.fl.SimulationParticleCount())
	})

	suite.Run("simulation particle count equals seeded count with no sources", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(8))
		fl.AddParticles([]fluid.Particle{
			{Position: [3]float32{1, 0, 0}},
			{Position: [3]float32{2, 0, 0}},
			{Position: [3]float32{3, 0, 0}},
		})
		suite.Equal(uint32(3), fl.SimulationParticleCount())
	})

	suite.Run("simulation particle count equals max particles once a source is added", func() {
		fl := fluid.NewFluid(fluid.WithMaxParticles(8))
		fl.AddSource(fluid.Source{})
		suite.Equal(uint32(8), fl.SimulationParticleCount())
	})

	suite.Run("max surface vertices defaults to 250000", func() {
		suite.Equal(250000, suite.fl.MaxSurfaceVertices())
	})

	suite.Run("max surface vertices option overrides the default", func() {
		fl := fluid.NewFluid(fluid.WithMaxSurfaceVertices(1024))
		suite.Equal(1024, fl.MaxSurfaceVertices())
	})

	suite.Run("non-positive max surface vertices values are ignored", func() {
		fl := fluid.NewFluid(
			fluid.WithMaxSurfaceVertices(0),
			fluid.WithMaxSurfaceVertices(-10),
		)
		suite.Equal(250000, fl.MaxSurfaceVertices())
	})

	suite.Run("surface mesh provider is non-nil", func() {
		suite.NotNil(suite.fl.SurfaceMeshProvider())
	})
}

func (suite *fluidTest) TestSurfaceParams() {
	suite.Run("surface cell and node counts derive from a small explicit domain", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{0, 0, 0}, [3]float32{2, 2, 2}),
			fluid.WithSurfaceCellSize(1.0),
		)
		suite.Equal(64, fl.SurfaceCellCount())
		suite.Equal(125, fl.SurfaceNodeCount())
	})

	suite.Run("step stages surface params with origin dims and color", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{0, 0, 0}, [3]float32{2, 2, 2}),
			fluid.WithSurfaceCellSize(1.0),
			fluid.WithSurfaceColor([4]float32{0.1, 0.2, 0.3, 0.4}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingSurfaceParams)
		suite.True(ok)
		if !ok {
			return
		}
		suite.Equal(uint64(0), w.Offset)
		suite.Len(w.Data, 48)

		sp := decodeSurfaceParams(w.Data)
		suite.InDelta(-1.0, float64(sp.Origin[0]), 1e-6)
		suite.InDelta(-1.0, float64(sp.Origin[1]), 1e-6)
		suite.InDelta(-1.0, float64(sp.Origin[2]), 1e-6)
		suite.InDelta(1.0, float64(sp.Origin[3]), 1e-6)
		suite.Equal(uint32(4), sp.Dims[0])
		suite.Equal(uint32(4), sp.Dims[1])
		suite.Equal(uint32(4), sp.Dims[2])
		suite.Equal(uint32(64), sp.Dims[3])
		suite.InDelta(0.1, float64(sp.Color[0]), 1e-6)
		suite.InDelta(0.2, float64(sp.Color[1]), 1e-6)
		suite.InDelta(0.3, float64(sp.Color[2]), 1e-6)
		suite.InDelta(0.4, float64(sp.Color[3]), 1e-6)
	})

	suite.Run("surface threshold option is reflected in globals at offset 36", func() {
		fl := fluid.NewFluid(fluid.WithSurfaceThreshold(0.7))
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.InDelta(0.7, float64(readFloat32(w.Data, 36)), 1e-6)
	})

	suite.Run("non-positive surface threshold values are ignored", func() {
		fl := fluid.NewFluid(
			fluid.WithSurfaceThreshold(0),
			fluid.WithSurfaceThreshold(-1),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingGlobals)
		suite.True(ok)
		if !ok {
			return
		}
		suite.InDelta(0.5, float64(decodeGlobals(w.Data).SurfaceThreshold), 1e-6)
	})

	suite.Run("non-positive surface cell size option falls back to half the kernel radius", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{0, 0, 0}, [3]float32{2, 2, 2}),
			fluid.WithSurfaceCellSize(0),
			fluid.WithSurfaceCellSize(-1),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingSurfaceParams)
		suite.True(ok)
		if !ok {
			return
		}
		// kernelRadius defaults to 0.6, so the fallback cell size is 0.3.
		suite.InDelta(0.3, float64(decodeSurfaceParams(w.Data).Origin[3]), 1e-6)
	})

	suite.Run("surface color option is reflected in staged surface params", func() {
		fl := fluid.NewFluid(
			fluid.WithDomain([3]float32{0, 0, 0}, [3]float32{2, 2, 2}),
			fluid.WithSurfaceCellSize(1.0),
			fluid.WithSurfaceColor([4]float32{0.9, 0.8, 0.7, 0.6}),
		)
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingSurfaceParams)
		suite.True(ok)
		if !ok {
			return
		}
		sp := decodeSurfaceParams(w.Data)
		suite.InDelta(0.9, float64(sp.Color[0]), 1e-6)
		suite.InDelta(0.8, float64(sp.Color[1]), 1e-6)
		suite.InDelta(0.7, float64(sp.Color[2]), 1e-6)
		suite.InDelta(0.6, float64(sp.Color[3]), 1e-6)
	})

	suite.Run("surface counts update after add static collider changes the auto domain", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithSurfaceCellSize(1.0),
			fluid.WithStaticSDFCellSize(1.0),
		)
		suite.Equal(10648, fl.SurfaceCellCount())
		suite.Equal(12167, fl.SurfaceNodeCount())

		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))
		suite.Equal(512, fl.SurfaceCellCount())
		suite.Equal(729, fl.SurfaceNodeCount())
	})

	suite.Run("next step stages surface params matching the collider domain", func() {
		cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})
		fl := fluid.NewFluid(
			fluid.WithSurfaceCellSize(1.0),
			fluid.WithStaticSDFCellSize(1.0),
		)
		suite.NoError(fl.AddStaticCollider(cube, identityMatrix()))
		fl.StagedWriteData()
		fl.Step(1.0/60.0, 0)

		w, ok := findWrite(fl.StagedWriteData(), fluid.BindingSurfaceParams)
		suite.True(ok)
		if !ok {
			return
		}
		sp := decodeSurfaceParams(w.Data)
		suite.InDelta(-3.6, float64(sp.Origin[0]), 1e-6)
		suite.InDelta(-3.6, float64(sp.Origin[1]), 1e-6)
		suite.InDelta(-3.6, float64(sp.Origin[2]), 1e-6)
		suite.InDelta(1.0, float64(sp.Origin[3]), 1e-6)
		suite.Equal(uint32(8), sp.Dims[0])
		suite.Equal(uint32(8), sp.Dims[1])
		suite.Equal(uint32(8), sp.Dims[2])
		suite.Equal(uint32(512), sp.Dims[3])
	})
}

func (suite *fluidTest) TestAddDynamicBody() {
	cube := buildCubeModel([3]float32{-2, -2, -2}, [3]float32{2, 2, 2})

	suite.Run("returns nil and accessors reflect the registered body", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddDynamicBody(cube, identityMatrix(), 0)
		suite.NoError(err)
		suite.Equal(32, fl.MaxFluidBodies())
		suite.Equal(216, fl.BodySDFAtlasSampleCount())
	})

	suite.Run("stages header and atlas writes for the registered body", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))

		writes := fl.StagedWriteData()
		suite.Len(writes, 2)

		hw := writes[0]
		suite.Equal(fluid.BindingBodySDFHeaders, hw.Binding)
		suite.Equal(uint64(0), hw.Offset)
		suite.Len(hw.Data, 48)

		h := decodeBodySDFHeader(hw.Data)
		suite.Equal(uint32(0), h.BodyIndex)
		suite.InDelta(-3.0, float64(h.Origin[0]), 1e-6)
		suite.InDelta(-3.0, float64(h.Origin[1]), 1e-6)
		suite.InDelta(-3.0, float64(h.Origin[2]), 1e-6)
		suite.InDelta(1.0, float64(h.Origin[3]), 1e-6)
		suite.Equal(uint32(6), h.Dims[0])
		suite.Equal(uint32(6), h.Dims[1])
		suite.Equal(uint32(6), h.Dims[2])
		suite.Equal(uint32(216), h.Dims[3])
		suite.Equal(uint32(0), h.SampleOffset)
		suite.Equal(uint32(0), h.Pad0)
		suite.Equal(uint32(0), h.Pad1)

		aw := writes[1]
		suite.Equal(fluid.BindingBodySDFAtlas, aw.Binding)
		suite.Equal(uint64(0), aw.Offset)
		suite.Len(aw.Data, 216*4)
	})

	suite.Run("body sdf sample at the cube center is negative", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))

		sample := bodySDFSample(fl.StagedWriteData(), [3]float32{0, 0, 0})
		suite.True(sample < 0)
	})

	suite.Run("body sdf sample at an outer empty margin cell is positive", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))

		sample := bodySDFSample(fl.StagedWriteData(), [3]float32{-2.9, -2.9, -2.9})
		suite.True(sample > 0)
	})

	suite.Run("second body appends its header at offset 48 and atlas after the first", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))
		firstSamples := fl.BodySDFAtlasSampleCount()
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 1))

		writes := fl.StagedWriteData()
		suite.Len(writes, 4)

		suite.Equal(fluid.BindingBodySDFHeaders, writes[0].Binding)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Equal(fluid.BindingBodySDFAtlas, writes[1].Binding)
		suite.Equal(uint64(0), writes[1].Offset)

		suite.Equal(fluid.BindingBodySDFHeaders, writes[2].Binding)
		suite.Equal(uint64(48), writes[2].Offset)
		suite.Len(writes[2].Data, 48)

		h2 := decodeBodySDFHeader(writes[2].Data)
		suite.Equal(uint32(1), h2.BodyIndex)
		suite.Equal(uint32(firstSamples), h2.SampleOffset)

		suite.Equal(fluid.BindingBodySDFAtlas, writes[3].Binding)
		suite.Equal(uint64(firstSamples)*4, writes[3].Offset)
		suite.Len(writes[3].Data, firstSamples*4)
		suite.Equal(2*firstSamples, fl.BodySDFAtlasSampleCount())
	})

	suite.Run("duplicate body index returns an error without changing counts", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))
		before := fl.BodySDFAtlasSampleCount()
		fl.StagedWriteData()

		err := fl.AddDynamicBody(cube, identityMatrix(), 0)
		suite.Error(err)
		suite.Equal(before, fl.BodySDFAtlasSampleCount())
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("nil model returns an error and leaves state unchanged", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddDynamicBody(nil, identityMatrix(), 0)
		suite.Error(err)
		suite.Equal(0, fl.BodySDFAtlasSampleCount())
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("negative body index returns an error and leaves state unchanged", func() {
		fl := fluid.NewFluid(fluid.WithStaticSDFCellSize(1.0))
		err := fl.AddDynamicBody(cube, identityMatrix(), -1)
		suite.Error(err)
		suite.Equal(0, fl.BodySDFAtlasSampleCount())
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("capacity overflow with one body errors on the second distinct body", func() {
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(1.0),
			fluid.WithMaxFluidBodies(1),
		)
		suite.NoError(fl.AddDynamicBody(cube, identityMatrix(), 0))
		before := fl.BodySDFAtlasSampleCount()
		fl.StagedWriteData()

		err := fl.AddDynamicBody(cube, identityMatrix(), 1)
		suite.Error(err)
		suite.Equal(before, fl.BodySDFAtlasSampleCount())
		suite.Empty(fl.StagedWriteData())
	})

	suite.Run("max static sdf samples too small returns an error without changing state", func() {
		fl := fluid.NewFluid(
			fluid.WithStaticSDFCellSize(1.0),
			fluid.WithMaxStaticSDFSamples(100),
		)
		err := fl.AddDynamicBody(cube, identityMatrix(), 0)
		suite.Error(err)
		suite.Equal(0, fl.BodySDFAtlasSampleCount())
		suite.Empty(fl.StagedWriteData())
	})
}

// findWrite returns the first staged buffer write targeting the given binding
// index, along with whether such a write was found.
func findWrite(writes []bind_group_provider.BufferWrite, binding int) (bind_group_provider.BufferWrite, bool) {
	for _, w := range writes {
		if w.Binding == binding {
			return w, true
		}
	}
	return bind_group_provider.BufferWrite{}, false
}

// decodeGlobals deserializes a 96-byte GPUFluidGlobals buffer using the same
// little-endian field layout as GPUFluidGlobals.Marshal.
func decodeGlobals(data []byte) fluid.GPUFluidGlobals {
	return fluid.GPUFluidGlobals{
		DeltaTime:         readFloat32(data, 0),
		KernelRadius:      readFloat32(data, 4),
		RestDensity:       readFloat32(data, 8),
		SolverIterations:  readUint32(data, 12),
		SCorrK:            readFloat32(data, 16),
		ParticleMass:      readFloat32(data, 20),
		ParticleCount:     readUint32(data, 24),
		MaxGridCells:      readUint32(data, 28),
		RelaxationEpsilon: readFloat32(data, 32),
		SurfaceThreshold:  readFloat32(data, 36),
		SourceCount:       readUint32(data, 40),
		BodySDFCount:      readUint32(data, 44),
		Gravity: [4]float32{
			readFloat32(data, 48), readFloat32(data, 52), readFloat32(data, 56), readFloat32(data, 60),
		},
		DomainMin: [4]float32{
			readFloat32(data, 64), readFloat32(data, 68), readFloat32(data, 72), readFloat32(data, 76),
		},
		DomainMax: [4]float32{
			readFloat32(data, 80), readFloat32(data, 84), readFloat32(data, 88), readFloat32(data, 92),
		},
	}
}

// decodeGridParams deserializes a 32-byte GPUFluidGridParams buffer using the
// same little-endian field layout as GPUFluidGridParams.Marshal.
func decodeGridParams(data []byte) fluid.GPUFluidGridParams {
	return fluid.GPUFluidGridParams{
		GridOrigin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		GridDims: [4]uint32{
			readUint32(data, 16), readUint32(data, 20), readUint32(data, 24), readUint32(data, 28),
		},
	}
}

// decodeSurfaceParams deserializes a 48-byte GPUFluidSurfaceParams buffer using
// the same little-endian field layout as GPUFluidSurfaceParams.Marshal.
func decodeSurfaceParams(data []byte) fluid.GPUFluidSurfaceParams {
	return fluid.GPUFluidSurfaceParams{
		Origin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		Dims: [4]uint32{
			readUint32(data, 16), readUint32(data, 20), readUint32(data, 24), readUint32(data, 28),
		},
		Color: [4]float32{
			readFloat32(data, 32), readFloat32(data, 36), readFloat32(data, 40), readFloat32(data, 44),
		},
	}
}

// readFloat32 decodes a little-endian float32 from the buffer at the given
// byte offset.
func readFloat32(data []byte, off int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(data[off:]))
}

// readUint32 decodes a little-endian uint32 from the buffer at the given byte
// offset.
func readUint32(data []byte, off int) uint32 {
	return binary.LittleEndian.Uint32(data[off:])
}

// decodeBodySDFHeader deserializes a 48-byte GPUFluidBodySDFHeader buffer using
// the same little-endian field layout as GPUFluidBodySDFHeader.Marshal.
func decodeBodySDFHeader(data []byte) fluid.GPUFluidBodySDFHeader {
	return fluid.GPUFluidBodySDFHeader{
		Origin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		Dims: [4]uint32{
			readUint32(data, 16), readUint32(data, 20), readUint32(data, 24), readUint32(data, 28),
		},
		BodyIndex:    readUint32(data, 32),
		Pad0:         readUint32(data, 36),
		SampleOffset: readUint32(data, 40),
		Pad1:         readUint32(data, 44),
	}
}

// bodySDFSample reads the staged body SDF atlas sample at the cell nearest the
// given world-space point, using the staged body SDF header to locate the cell.
func bodySDFSample(writes []bind_group_provider.BufferWrite, p [3]float32) float32 {
	aw, ok := findWrite(writes, fluid.BindingBodySDFAtlas)
	if !ok {
		return float32(math.NaN())
	}
	hw, ok := findWrite(writes, fluid.BindingBodySDFHeaders)
	if !ok {
		return float32(math.NaN())
	}

	h := decodeBodySDFHeader(hw.Data)
	dims := [3]uint32{h.Dims[0], h.Dims[1], h.Dims[2]}
	origin := [3]float32{h.Origin[0], h.Origin[1], h.Origin[2]}
	cell := sdfCellIndex(origin, h.Origin[3], dims, p)

	nx := int(dims[0])
	ny := int(dims[1])
	idx := cell[0] + nx*(cell[1]+ny*cell[2])
	return readFloat32(aw.Data, idx*4)
}

// TestPreprocessAndStorageBufferLimits loads every fluid compute-stage shader through
// shader.NewShader using the scene-equivalent injection map and verifies each one
// preprocesses without panic and keeps its storage-buffer count within the WebGPU
// per-shader-stage limit.
func (suite *fluidTest) TestPreprocessAndStorageBufferLimits() {
	suite.Run("fluid-spawn preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-spawn.wgsl"))
	})

	suite.Run("fluid-predict preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-predict.wgsl"))
	})

	suite.Run("fluid-grid-clear preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-grid-clear.wgsl"))
	})

	suite.Run("fluid-grid-count preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-grid-count.wgsl"))
	})

	suite.Run("fluid-grid-scan preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-grid-scan.wgsl"))
	})

	suite.Run("fluid-grid-block-offsets preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-grid-block-offsets.wgsl"))
	})

	suite.Run("fluid-grid-finalize preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-grid-finalize.wgsl"))
	})

	suite.Run("fluid-grid-scatter preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-grid-scatter.wgsl"))
	})

	suite.Run("fluid-density preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-density.wgsl"))
	})

	suite.Run("fluid-correct preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-correct.wgsl"))
	})

	suite.Run("fluid-apply-correct preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-apply-correct.wgsl"))
	})

	suite.Run("fluid-velocity preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-velocity.wgsl"))
	})

	suite.Run("fluid-boundary preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-boundary.wgsl"))
	})

	suite.Run("fluid-despawn preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-despawn.wgsl"))
	})

	suite.Run("fluid-coupling preprocesses and injects the body flag constants", func() {
		s := suite.loadFluidShader("fluid-coupling.wgsl")
		suite.assertFluidShaderCommon(s)
		suite.Contains(s.Source(), "const FLAG_STATIC: u32 = 2u;")
		suite.Contains(s.Source(), "const FLAG_KINEMATIC: u32 = 4u;")
		suite.Contains(s.Source(), "const BODY_IDX_MASK: u32 = 0xFFFFFFu;")
	})

	suite.Run("fluid-surface-density preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-surface-density.wgsl"))
	})

	suite.Run("fluid-surface-mesh preprocesses and respects the storage buffer limit", func() {
		suite.assertFluidShaderCommon(suite.loadFluidShader("fluid-surface-mesh.wgsl"))
	})

	suite.Run("fluid-surface-smooth preprocesses and respects the storage buffer limit", func() {
		s := suite.loadFluidShader("fluid-surface-smooth.wgsl")
		suite.assertFluidShaderCommon(s)
		var has9, has10, has20, has21, has29 bool
		for _, entry := range s.BindGroupLayoutDescriptor(0).Entries {
			if entry.Binding == 9 {
				has9 = true
			}
			if entry.Binding == 10 {
				has10 = true
			}
			if entry.Binding == 20 {
				has20 = true
			}
			if entry.Binding == 21 {
				has21 = true
			}
			if entry.Binding == 29 {
				has29 = true
			}
		}
		suite.True(has9)
		suite.True(has10)
		suite.True(has20)
		suite.True(has21)
		suite.True(has29)
	})

	suite.Run("fluid-surface-gradient preprocesses and respects the storage buffer limit", func() {
		s := suite.loadFluidShader("fluid-surface-gradient.wgsl")
		suite.assertFluidShaderCommon(s)
		var has29, has28 bool
		for _, entry := range s.BindGroupLayoutDescriptor(0).Entries {
			if entry.Binding == 29 {
				has29 = true
			}
			if entry.Binding == 28 {
				has28 = true
			}
		}
		suite.True(has29)
		suite.True(has28)
	})

	suite.Run("fluid-dispatch-args preprocesses and respects the storage buffer limit", func() {
		s := suite.loadFluidShader("fluid-dispatch-args.wgsl")
		suite.assertFluidShaderCommon(s)
		var has15, has25 bool
		for _, entry := range s.BindGroupLayoutDescriptor(0).Entries {
			if entry.Binding == 15 {
				has15 = true
			}
			if entry.Binding == 25 {
				has25 = true
			}
		}
		suite.True(has15)
		suite.True(has25)
	})

	suite.Run("fluid-neighbor-build preprocesses and respects the storage buffer limit", func() {
		s := suite.loadFluidShader("fluid-neighbor-build.wgsl")
		suite.assertFluidShaderCommon(s)
		var has26, has27 bool
		for _, entry := range s.BindGroupLayoutDescriptor(0).Entries {
			if entry.Binding == 26 {
				has26 = true
			}
			if entry.Binding == 27 {
				has27 = true
			}
		}
		suite.True(has26)
		suite.True(has27)
		suite.Contains(s.Source(), "NEIGHBOR_CAP: u32 = 64u")
	})
}

// loadFluidShader loads the named fluid compute shader from the fluid assets directory
// through shader.NewShader with the scene-equivalent injection map, asserting the load
// does not panic.
func (suite *fluidTest) loadFluidShader(name string) shader.Shader {
	path := filepath.Join("assets", name)
	key := strings.TrimSuffix(name, ".wgsl")
	var s shader.Shader
	suite.Require().NotPanics(func() {
		s = shader.NewShader(key, shader.ShaderTypeCompute, path, shader.WithInjections(fluidInjections()))
	})
	return s
}

// assertFluidShaderCommon performs the checks shared by every fluid compute shader:
// compute type, non-empty source, no leftover @oxy: annotations, a non-empty bind group
// descriptor, and a storage-buffer count within the WebGPU per-stage limit of 8.
func (suite *fluidTest) assertFluidShaderCommon(s shader.Shader) {
	suite.Equal(shader.ShaderTypeCompute, s.ShaderType())
	suite.NotEmpty(s.Source())
	suite.NotContains(s.Source(), "@oxy:")

	desc := s.BindGroupLayoutDescriptor(0)
	suite.NotEmpty(desc.Entries)
	suite.LessOrEqual(fluidStorageBufferCount(desc), 8)
}

// fluidInjections returns the scene-equivalent injection map used when loading fluid
// compute shaders. fluid-coupling.wgsl requires all three keys; shaders that do not
// reference them ignore the extra entries.
func fluidInjections() map[string]string {
	return map[string]string{
		"flag_static":    "2u",
		"flag_kinematic": "4u",
		"body_idx_mask":  "0xFFFFFFu",
	}
}

// fluidStorageBufferCount returns the number of storage-buffer bindings in the given bind
// group layout descriptor, counting both read-write and read-only storage buffers. It
// encodes the WebGPU max_storage_buffers_per_shader_stage limit of 8 that caused a runtime
// panic when the scene merged all fluid bindings into one union bind group layout.
func fluidStorageBufferCount(desc wgpu.BindGroupLayoutDescriptor) int {
	count := 0
	for _, entry := range desc.Entries {
		if entry.Buffer.Type == wgpu.BufferBindingTypeStorage || entry.Buffer.Type == wgpu.BufferBindingTypeReadOnlyStorage {
			count++
		}
	}
	return count
}
