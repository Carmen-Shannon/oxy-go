package fluid_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
)

type fluidFieldTest struct {
	suite.Suite
}

func TestRunFluidFieldTests(t *testing.T) {
	suite.Run(t, new(fluidFieldTest))
}

func (suite *fluidFieldTest) TestDefaults() {
	ff := fluid.NewFluidField()

	suite.Run("cell counts match builder defaults", func() {
		suite.Equal(256, ff.CellsX())
		suite.Equal(256, ff.CellsZ())
		suite.Equal(65536, ff.CellCount())
	})

	suite.Run("render cell counts match builder defaults", func() {
		suite.Equal(128, ff.RenderCellsX())
		suite.Equal(128, ff.RenderCellsZ())
	})

	suite.Run("render vertex and index counts derive from render cells", func() {
		suite.Equal(16641, ff.RenderVertexCount())
		suite.Equal(98304, ff.RenderIndexCount())
	})

	suite.Run("mesh provider has the expected label", func() {
		suite.NotNil(ff.MeshProvider())
		suite.Equal("fluid_field_mesh", ff.MeshProvider().Label())
	})

	suite.Run("staged globals reflect default domain cells params render and color", func() {
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(-500), g.Origin[0], 1e-6)
		suite.InDelta(float32(-500), g.Origin[1], 1e-6)
		suite.InDelta(float32(1000)/float32(256), g.Origin[2], 1e-6)
		suite.InDelta(float32(1000)/float32(256), g.Origin[3], 1e-6)
		suite.Equal(uint32(256), g.Dims[0])
		suite.Equal(uint32(256), g.Dims[1])
		suite.Equal(uint32(0), g.Dims[2])
		suite.Equal(uint32(0), g.Dims[3])
		suite.InDelta(float32(0), g.Params[0], 1e-6)
		suite.InDelta(float32(9.81), g.Params[1], 1e-6)
		suite.InDelta(float32(0.02), g.Params[2], 1e-6)
		suite.InDelta(float32(0.001), g.Params[3], 1e-6)
		suite.Equal(uint32(129), g.Render[0])
		suite.Equal(uint32(129), g.Render[1])
		suite.Equal(uint32(128), g.Render[2])
		suite.Equal(uint32(128), g.Render[3])
		suite.InDelta(float32(0.1), g.Color[0], 1e-6)
		suite.InDelta(float32(0.4), g.Color[1], 1e-6)
		suite.InDelta(float32(0.75), g.Color[2], 1e-6)
		suite.InDelta(float32(0.62), g.Color[3], 1e-6)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
		suite.InDelta(float32(0), g.Shore[1], 1e-6)
		suite.InDelta(float32(0), g.Shore[2], 1e-6)
		suite.InDelta(float32(0), g.Shore[3], 1e-6)
	})
}

func (suite *fluidFieldTest) TestWithFluidFieldOptions() {
	suite.Run("domain option is reflected in staged globals origin and cell size", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldDomain(-10, -20, 30, 40))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(-10), g.Origin[0], 1e-6)
		suite.InDelta(float32(-20), g.Origin[1], 1e-6)
		suite.InDelta(float32(40)/float32(256), g.Origin[2], 1e-6)
		suite.InDelta(float32(60)/float32(256), g.Origin[3], 1e-6)
	})

	suite.Run("cells option updates cell counts and staged state size", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldCells(4, 8))
		suite.Equal(4, ff.CellsX())
		suite.Equal(8, ff.CellsZ())
		suite.Equal(32, ff.CellCount())
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		suite.Equal(32*16, len(w.Data))
	})

	suite.Run("render cells option updates render counts", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldRenderCells(16, 32))
		suite.Equal(16, ff.RenderCellsX())
		suite.Equal(32, ff.RenderCellsZ())
		suite.Equal(17*33, ff.RenderVertexCount())
		suite.Equal(16*32*6, ff.RenderIndexCount())
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.Equal(uint32(17), g.Render[0])
		suite.Equal(uint32(33), g.Render[1])
		suite.Equal(uint32(16), g.Render[2])
		suite.Equal(uint32(32), g.Render[3])
	})

	suite.Run("bed height option is reflected in staged state", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldBedHeight(-2.5))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, ff.CellsX(), 0, 0)
		suite.InDelta(float32(-2.5), cell[3], 1e-6)
		suite.InDelta(float32(3.5), cell[0], 1e-6)
	})

	suite.Run("bathymetry option overrides the flat bed height", func() {
		ff := fluid.NewFluidField(
			fluid.WithFluidFieldDomain(0, 0, 4, 4),
			fluid.WithFluidFieldCells(4, 4),
			fluid.WithFluidFieldBedHeight(10),
			fluid.WithFluidFieldBathymetry(func(x, z float32) float32 { return -x }),
		)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, 4, 0, 0)
		suite.InDelta(float32(-0.5), cell[3], 1e-6)
		suite.InDelta(float32(1.5), cell[0], 1e-6)
	})

	suite.Run("initial level option is reflected in staged state", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldInitialLevel(2.5))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, ff.CellsX(), 0, 0)
		suite.InDelta(float32(2.5), cell[0], 1e-6)
	})

	suite.Run("initial surface option overrides the initial level", func() {
		ff := fluid.NewFluidField(
			fluid.WithFluidFieldDomain(0, 0, 4, 4),
			fluid.WithFluidFieldCells(4, 4),
			fluid.WithFluidFieldInitialLevel(5),
			fluid.WithFluidFieldInitialSurface(func(x, z float32) float32 { return 2 }),
		)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, 4, 0, 0)
		suite.InDelta(float32(2), cell[0], 1e-6)
		suite.InDelta(float32(0), cell[3], 1e-6)
	})

	suite.Run("surface color option is reflected in staged globals", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldSurfaceColor([4]float32{0.11, 0.22, 0.33, 0.44}))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.11), g.Color[0], 1e-6)
		suite.InDelta(float32(0.22), g.Color[1], 1e-6)
		suite.InDelta(float32(0.33), g.Color[2], 1e-6)
		suite.InDelta(float32(0.44), g.Color[3], 1e-6)
	})

	suite.Run("gravity option is reflected in staged globals", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldGravity(3.7))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(3.7), g.Params[1], 1e-6)
	})

	suite.Run("damping option is reflected in staged globals", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldDamping(0.25))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.25), g.Params[2], 1e-6)
	})

	suite.Run("wet threshold option is reflected in staged globals", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldWetThreshold(0.75))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Params[3], 1e-6)
	})

	suite.Run("shore fade depth option is reflected in staged globals", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(2.5))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(2.5), g.Shore[0], 1e-6)
		suite.InDelta(float32(0), g.Shore[1], 1e-6)
		suite.InDelta(float32(0), g.Shore[2], 1e-6)
		suite.InDelta(float32(0), g.Shore[3], 1e-6)
	})

	suite.Run("zero shore fade depth option is ignored", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(0))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
	})

	suite.Run("negative shore fade depth option is ignored", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(-3))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
	})

	suite.Run("nan shore fade depth option is ignored", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(float32(math.NaN())))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
	})

	suite.Run("positive infinite shore fade depth option is ignored", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(float32(math.Inf(1))))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
	})

	suite.Run("negative infinite shore fade depth option is ignored", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(float32(math.Inf(-1))))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
	})
}

func (suite *fluidFieldTest) TestSanitizeInvalidInputs() {
	suite.Run("zero simulation cells clamp to one", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldCells(0, 0))
		suite.Equal(1, ff.CellsX())
		suite.Equal(1, ff.CellsZ())
		suite.Equal(1, ff.CellCount())
	})

	suite.Run("negative simulation cells clamp to one", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldCells(-5, -7))
		suite.Equal(1, ff.CellsX())
		suite.Equal(1, ff.CellsZ())
		suite.Equal(1, ff.CellCount())
	})

	suite.Run("zero render cells clamp to one", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldRenderCells(0, 0))
		suite.Equal(1, ff.RenderCellsX())
		suite.Equal(1, ff.RenderCellsZ())
		suite.Equal(4, ff.RenderVertexCount())
		suite.Equal(6, ff.RenderIndexCount())
	})

	suite.Run("negative render cells clamp to one", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldRenderCells(-3, -9))
		suite.Equal(1, ff.RenderCellsX())
		suite.Equal(1, ff.RenderCellsZ())
	})

	suite.Run("inverted domain expands from the minimum by one world unit", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldDomain(10, 20, -30, -40))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(10), g.Origin[0], 1e-6)
		suite.InDelta(float32(20), g.Origin[1], 1e-6)
		suite.InDelta(float32(1)/float32(256), g.Origin[2], 1e-6)
		suite.InDelta(float32(1)/float32(256), g.Origin[3], 1e-6)
	})

	suite.Run("degenerate domain where max equals min expands by one world unit", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldDomain(5, 5, 5, 5))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(5), g.Origin[0], 1e-6)
		suite.InDelta(float32(1)/float32(256), g.Origin[2], 1e-6)
	})

	suite.Run("nan domain falls back to the zero to one extent", func() {
		nan := float32(math.NaN())
		ff := fluid.NewFluidField(fluid.WithFluidFieldDomain(nan, nan, nan, nan))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0), g.Origin[0], 1e-6)
		suite.InDelta(float32(0), g.Origin[1], 1e-6)
		suite.InDelta(float32(1)/float32(256), g.Origin[2], 1e-6)
		suite.InDelta(float32(1)/float32(256), g.Origin[3], 1e-6)
	})

	suite.Run("negative gravity damping and wet threshold pass through unchanged", func() {
		ff := fluid.NewFluidField(
			fluid.WithFluidFieldGravity(-1),
			fluid.WithFluidFieldDamping(-0.5),
			fluid.WithFluidFieldWetThreshold(-2),
		)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(-1), g.Params[1], 1e-6)
		suite.InDelta(float32(-0.5), g.Params[2], 1e-6)
		suite.InDelta(float32(-2), g.Params[3], 1e-6)
	})

	suite.Run("invalid shore fade depth falls back to the default", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldShoreFadeDepth(-1))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
		suite.InDelta(float32(0), g.Shore[1], 1e-6)
		suite.InDelta(float32(0), g.Shore[2], 1e-6)
		suite.InDelta(float32(0), g.Shore[3], 1e-6)
	})
}

func (suite *fluidFieldTest) TestSnapshot() {
	suite.Run("defaults report no bathymetry or initial surface", func() {
		ff := fluid.NewFluidField()
		snap := ff.Snapshot()
		suite.InDelta(float32(-500), snap["minX"].(float32), 1e-6)
		suite.InDelta(float32(-500), snap["minZ"].(float32), 1e-6)
		suite.InDelta(float32(500), snap["maxX"].(float32), 1e-6)
		suite.InDelta(float32(500), snap["maxZ"].(float32), 1e-6)
		suite.Equal(256, snap["cellsX"])
		suite.Equal(256, snap["cellsZ"])
		suite.Equal(128, snap["renderCellsX"])
		suite.Equal(128, snap["renderCellsZ"])
		suite.InDelta(float32(0), snap["bedHeight"].(float32), 1e-6)
		suite.InDelta(float32(1), snap["initialLevel"].(float32), 1e-6)
		suite.Equal([4]float32{0.1, 0.4, 0.75, 0.62}, snap["surfaceColor"])
		suite.InDelta(float32(9.81), snap["gravity"].(float32), 1e-6)
		suite.InDelta(float32(0.02), snap["damping"].(float32), 1e-6)
		suite.InDelta(float32(0.001), snap["wetThreshold"].(float32), 1e-6)
		suite.InDelta(float32(0.75), snap["shoreFadeDepth"].(float32), 1e-6)
		suite.Equal(false, snap["hasBathymetry"])
		suite.Equal(false, snap["hasInitialSurface"])
	})

	suite.Run("bathymetry and initial surface are reported when configured", func() {
		ff := fluid.NewFluidField(
			fluid.WithFluidFieldBathymetry(func(x, z float32) float32 { return -x }),
			fluid.WithFluidFieldInitialSurface(func(x, z float32) float32 { return 2 }),
		)
		snap := ff.Snapshot()
		suite.Equal(true, snap["hasBathymetry"])
		suite.Equal(true, snap["hasInitialSurface"])
	})

	suite.Run("scalar config is reflected in the snapshot", func() {
		ff := fluid.NewFluidField(
			fluid.WithFluidFieldDomain(-10, -20, 30, 40),
			fluid.WithFluidFieldCells(4, 8),
			fluid.WithFluidFieldRenderCells(2, 4),
			fluid.WithFluidFieldBedHeight(-2.5),
			fluid.WithFluidFieldInitialLevel(3.5),
			fluid.WithFluidFieldSurfaceColor([4]float32{0.11, 0.22, 0.33, 0.44}),
			fluid.WithFluidFieldGravity(3.7),
			fluid.WithFluidFieldDamping(0.25),
			fluid.WithFluidFieldWetThreshold(0.75),
			fluid.WithFluidFieldShoreFadeDepth(2.5),
		)
		snap := ff.Snapshot()
		suite.InDelta(float32(-10), snap["minX"].(float32), 1e-6)
		suite.InDelta(float32(-20), snap["minZ"].(float32), 1e-6)
		suite.InDelta(float32(30), snap["maxX"].(float32), 1e-6)
		suite.InDelta(float32(40), snap["maxZ"].(float32), 1e-6)
		suite.Equal(4, snap["cellsX"])
		suite.Equal(8, snap["cellsZ"])
		suite.Equal(2, snap["renderCellsX"])
		suite.Equal(4, snap["renderCellsZ"])
		suite.Equal(3, snap["renderNodesX"])
		suite.Equal(5, snap["renderNodesZ"])
		suite.InDelta(float32(-2.5), snap["bedHeight"].(float32), 1e-6)
		suite.InDelta(float32(3.5), snap["initialLevel"].(float32), 1e-6)
		suite.Equal([4]float32{0.11, 0.22, 0.33, 0.44}, snap["surfaceColor"])
		suite.InDelta(float32(3.7), snap["gravity"].(float32), 1e-6)
		suite.InDelta(float32(0.25), snap["damping"].(float32), 1e-6)
		suite.InDelta(float32(0.75), snap["wetThreshold"].(float32), 1e-6)
		suite.InDelta(float32(2.5), snap["shoreFadeDepth"].(float32), 1e-6)
		suite.Equal(false, snap["hasBathymetry"])
		suite.Equal(false, snap["hasInitialSurface"])
	})
}

func (suite *fluidFieldTest) TestBuffersAndBgp() {
	ff := fluid.NewFluidField()

	suite.Run("primary buffer provider has the expected label", func() {
		suite.NotNil(ff.Buffers())
		suite.Equal("fluid_field_buffers", ff.Buffers().Label())
	})

	suite.Run("known stage bind group providers have expected labels", func() {
		suite.NotNil(ff.Bgp("swe_step"))
		suite.Equal("fluid_field_swe_step", ff.Bgp("swe_step").Label())
		suite.NotNil(ff.Bgp("mesh_update"))
		suite.Equal("fluid_field_mesh_update", ff.Bgp("mesh_update").Label())
	})

	suite.Run("unknown stage bind group provider is nil", func() {
		suite.Nil(ff.Bgp("does_not_exist"))
	})
}

func (suite *fluidFieldTest) TestPipelineKey() {
	ff := fluid.NewFluidField()

	suite.Run("unregistered stage returns an empty pipeline key", func() {
		suite.Equal("", ff.PipelineKey("swe_step"))
		suite.Equal("", ff.PipelineKey("mesh_update"))
	})

	suite.Run("set then retrieve returns the stored key", func() {
		ff.SetPipelineKey("swe_step", "swe_main")
		suite.Equal("swe_main", ff.PipelineKey("swe_step"))
	})

	suite.Run("overwriting a stage replaces the previous key", func() {
		ff.SetPipelineKey("mesh_update", "mesh_v1")
		ff.SetPipelineKey("mesh_update", "mesh_v2")
		suite.Equal("mesh_v2", ff.PipelineKey("mesh_update"))
	})
}

func (suite *fluidFieldTest) TestStagedWriteData() {
	suite.Run("construction stages state and globals writes in order", func() {
		ff := fluid.NewFluidField()
		writes := ff.StagedWriteData()
		suite.Len(writes, 2)
		suite.Equal(fluid.BindingFluidFieldState, writes[0].Binding)
		suite.Equal(uint64(0), writes[0].Offset)
		suite.Equal(fluid.BindingFluidFieldGlobals, writes[1].Binding)
		suite.Equal(uint64(0), writes[1].Offset)
		suite.Equal(96, len(writes[1].Data))
	})

	suite.Run("drain returns the writes and clears the internal buffer", func() {
		ff := fluid.NewFluidField()
		first := ff.StagedWriteData()
		suite.Len(first, 2)
		suite.Empty(ff.StagedWriteData())
	})
}

func (suite *fluidFieldTest) TestInitialStateStaging() {
	suite.Run("construction stages state at binding zero offset zero with cell count bytes", func() {
		ff := fluid.NewFluidField()
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		suite.Equal(uint64(0), w.Offset)
		suite.Equal(ff.CellCount()*16, len(w.Data))
	})

	suite.Run("default cells decode as depth one and bed zero", func() {
		ff := fluid.NewFluidField()
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, ff.CellsX(), 0, 0)
		suite.InDelta(float32(1), cell[0], 1e-6)
		suite.InDelta(float32(0), cell[1], 1e-6)
		suite.InDelta(float32(0), cell[2], 1e-6)
		suite.InDelta(float32(0), cell[3], 1e-6)
		last := fluidFieldStateCell(w.Data, ff.CellsX(), ff.CellsX()-1, ff.CellsZ()-1)
		suite.InDelta(float32(1), last[0], 1e-6)
		suite.InDelta(float32(0), last[3], 1e-6)
	})

	suite.Run("bed height subtracts from the initial level to produce depth", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldBedHeight(-3))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, ff.CellsX(), 0, 0)
		suite.InDelta(float32(-3), cell[3], 1e-6)
		suite.InDelta(float32(4), cell[0], 1e-6)
	})

	suite.Run("dry cells above the surface clamp depth to zero", func() {
		ff := fluid.NewFluidField(fluid.WithFluidFieldBedHeight(5))
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldState)
		suite.True(ok)
		cell := fluidFieldStateCell(w.Data, ff.CellsX(), 0, 0)
		suite.InDelta(float32(5), cell[3], 1e-6)
		suite.InDelta(float32(0), cell[0], 1e-6)
	})
}

func (suite *fluidFieldTest) TestStep() {
	suite.Run("zero substeps are a no-op", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		ff.Step(float32(1.0/60.0), 0)
		suite.Empty(ff.StagedWriteData())
	})

	suite.Run("negative substeps are a no-op", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		ff.Step(float32(1.0/60.0), -3)
		suite.Empty(ff.StagedWriteData())
	})

	suite.Run("substep no-op does not advance the ping-pong slice", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		ff.Step(float32(1.0/60.0), 0)
		ff.Step(float32(1.0/60.0), 1)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.Equal(uint32(0), g.Dims[2])
		suite.Equal(uint32(1), g.Dims[3])
	})

	suite.Run("step toggles read and write slices across consecutive calls", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		ff.Step(float32(1.0/60.0), 1)
		w1, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g1 := decodeFluidFieldGlobals(w1.Data)
		suite.Equal(uint32(0), g1.Dims[2])
		suite.Equal(uint32(1), g1.Dims[3])
		ff.Step(float32(1.0/60.0), 1)
		w2, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g2 := decodeFluidFieldGlobals(w2.Data)
		suite.Equal(uint32(1), g2.Dims[2])
		suite.Equal(uint32(0), g2.Dims[3])
	})

	suite.Run("globals reflect origin dims params render and color after step", func() {
		ff := fluid.NewFluidField(
			fluid.WithFluidFieldDomain(-10, -20, 30, 40),
			fluid.WithFluidFieldCells(4, 8),
			fluid.WithFluidFieldRenderCells(3, 5),
			fluid.WithFluidFieldGravity(1.5),
			fluid.WithFluidFieldDamping(0.25),
			fluid.WithFluidFieldWetThreshold(0.75),
			fluid.WithFluidFieldSurfaceColor([4]float32{0.2, 0.3, 0.4, 0.5}),
		)
		ff.StagedWriteData()
		fixedDt := float32(1.0 / 60.0)
		ff.Step(fixedDt, 2)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(-10), g.Origin[0], 1e-6)
		suite.InDelta(float32(-20), g.Origin[1], 1e-6)
		suite.InDelta(float32(40)/float32(4), g.Origin[2], 1e-6)
		suite.InDelta(float32(60)/float32(8), g.Origin[3], 1e-6)
		suite.Equal(uint32(4), g.Dims[0])
		suite.Equal(uint32(8), g.Dims[1])
		suite.Equal(uint32(0), g.Dims[2])
		suite.Equal(uint32(1), g.Dims[3])
		suite.InDelta(fixedDt*float32(2), g.Params[0], 1e-6)
		suite.InDelta(float32(1.5), g.Params[1], 1e-6)
		suite.InDelta(float32(0.25), g.Params[2], 1e-6)
		suite.InDelta(float32(0.75), g.Params[3], 1e-6)
		suite.Equal(uint32(4), g.Render[0])
		suite.Equal(uint32(6), g.Render[1])
		suite.Equal(uint32(3), g.Render[2])
		suite.Equal(uint32(5), g.Render[3])
		suite.InDelta(float32(0.2), g.Color[0], 1e-6)
		suite.InDelta(float32(0.3), g.Color[1], 1e-6)
		suite.InDelta(float32(0.4), g.Color[2], 1e-6)
		suite.InDelta(float32(0.5), g.Color[3], 1e-6)
		suite.InDelta(float32(0.75), g.Shore[0], 1e-6)
		suite.InDelta(float32(0), g.Shore[1], 1e-6)
		suite.InDelta(float32(0), g.Shore[2], 1e-6)
		suite.InDelta(float32(0), g.Shore[3], 1e-6)
	})

	suite.Run("substeps above eight clamp to eight", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		fixedDt := float32(1.0 / 60.0)
		ff.Step(fixedDt, 9)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(fixedDt*float32(8), g.Params[0], 1e-6)
	})

	suite.Run("zero fixed dt falls back to one sixtieth", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		ff.Step(0, 1)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(1.0/60.0), g.Params[0], 1e-6)
	})

	suite.Run("negative fixed dt falls back to one sixtieth", func() {
		ff := fluid.NewFluidField()
		ff.StagedWriteData()
		ff.Step(-1, 1)
		w, ok := findWrite(ff.StagedWriteData(), fluid.BindingFluidFieldGlobals)
		suite.True(ok)
		g := decodeFluidFieldGlobals(w.Data)
		suite.InDelta(float32(1.0/60.0), g.Params[0], 1e-6)
	})
}

// decodeFluidFieldGlobals deserializes a 96-byte GPUFluidFieldGlobals buffer
// using the same little-endian field layout as GPUFluidFieldGlobals.Marshal.
func decodeFluidFieldGlobals(data []byte) fluid.GPUFluidFieldGlobals {
	return fluid.GPUFluidFieldGlobals{
		Origin: [4]float32{
			readFloat32(data, 0), readFloat32(data, 4), readFloat32(data, 8), readFloat32(data, 12),
		},
		Dims: [4]uint32{
			readUint32(data, 16), readUint32(data, 20), readUint32(data, 24), readUint32(data, 28),
		},
		Params: [4]float32{
			readFloat32(data, 32), readFloat32(data, 36), readFloat32(data, 40), readFloat32(data, 44),
		},
		Render: [4]uint32{
			readUint32(data, 48), readUint32(data, 52), readUint32(data, 56), readUint32(data, 60),
		},
		Color: [4]float32{
			readFloat32(data, 64), readFloat32(data, 68), readFloat32(data, 72), readFloat32(data, 76),
		},
		Shore: [4]float32{
			readFloat32(data, 80), readFloat32(data, 84), readFloat32(data, 88), readFloat32(data, 92),
		},
	}
}

// fluidFieldStateCell decodes the vec4 cell at (ix, iz) from a staged
// fluid-field state buffer, returning (depth, lane1, lane2, bed).
func fluidFieldStateCell(data []byte, cellsX, ix, iz int) [4]float32 {
	off := (iz*cellsX + ix) * 16
	return [4]float32{
		readFloat32(data, off),
		readFloat32(data, off+4),
		readFloat32(data, off+8),
		readFloat32(data, off+12),
	}
}
