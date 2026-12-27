package fluid_test

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/physics/fluid"
)

func TestRunGPUTypesTests(t *testing.T) {
	suite.Run(t, new(gpuTypesTest))
}

type gpuTypesTest struct {
	suite.Suite
}

func (suite *gpuTypesTest) TestGPUFluidParticle() {
	suite.Run("Size should return 64 bytes", func() {
		g := &fluid.GPUFluidParticle{}
		suite.Equal(64, g.Size())
		suite.Equal(64, int(unsafe.Sizeof(*g)))
	})
}

func (suite *gpuTypesTest) TestGPUFluidGlobals() {
	suite.Run("Size should return 96 bytes", func() {
		g := &fluid.GPUFluidGlobals{}
		suite.Equal(96, g.Size())
		suite.Equal(96, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 96-byte buffer with every field at its offset", func() {
		g := &fluid.GPUFluidGlobals{
			DeltaTime:         1.0 / 60.0,
			KernelRadius:      0.6,
			RestDensity:       1000,
			SolverIterations:  7,
			SCorrK:            0.0001,
			ParticleMass:      27.0,
			ParticleCount:     1234,
			MaxGridCells:      4096,
			RelaxationEpsilon: 1e-6,
			SurfaceThreshold:  0.5,
			SourceCount:       0xDEADBEEF,
			BodySDFCount:      0xCAFEBABE,
			Gravity:           [4]float32{0, -9.81, 0, 99.5},
			DomainMin:         [4]float32{-10, -10, -10, 1.5},
			DomainMax:         [4]float32{10, 10, 10, 2.5},
		}
		buf := g.Marshal()
		suite.Equal(96, len(buf))

		// offset 0: DeltaTime
		suite.Equal(math.Float32bits(1.0/60.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: KernelRadius
		suite.Equal(math.Float32bits(0.6), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: RestDensity
		suite.Equal(math.Float32bits(1000), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: SolverIterations
		suite.Equal(uint32(7), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: SCorrK
		suite.Equal(math.Float32bits(0.0001), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: ParticleMass
		suite.Equal(math.Float32bits(27.0), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: ParticleCount
		suite.Equal(uint32(1234), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: MaxGridCells
		suite.Equal(uint32(4096), binary.LittleEndian.Uint32(buf[28:32]))
		// offset 32: RelaxationEpsilon
		suite.Equal(math.Float32bits(1e-6), binary.LittleEndian.Uint32(buf[32:36]))
		// offset 36: SurfaceThreshold
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[36:40]))
		// offset 40: SourceCount
		suite.Equal(uint32(0xDEADBEEF), binary.LittleEndian.Uint32(buf[40:44]))
		// offset 44: BodySDFCount
		suite.Equal(uint32(0xCAFEBABE), binary.LittleEndian.Uint32(buf[44:48]))
		// offset 48: Gravity[0]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[48:52]))
		// offset 52: Gravity[1]
		suite.Equal(math.Float32bits(-9.81), binary.LittleEndian.Uint32(buf[52:56]))
		// offset 56: Gravity[2]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[56:60]))
		// offset 60: Gravity[3]
		suite.Equal(math.Float32bits(99.5), binary.LittleEndian.Uint32(buf[60:64]))
		// offset 64: DomainMin[0]
		suite.Equal(math.Float32bits(-10), binary.LittleEndian.Uint32(buf[64:68]))
		// offset 68: DomainMin[1]
		suite.Equal(math.Float32bits(-10), binary.LittleEndian.Uint32(buf[68:72]))
		// offset 72: DomainMin[2]
		suite.Equal(math.Float32bits(-10), binary.LittleEndian.Uint32(buf[72:76]))
		// offset 76: DomainMin[3]
		suite.Equal(math.Float32bits(1.5), binary.LittleEndian.Uint32(buf[76:80]))
		// offset 80: DomainMax[0]
		suite.Equal(math.Float32bits(10), binary.LittleEndian.Uint32(buf[80:84]))
		// offset 84: DomainMax[1]
		suite.Equal(math.Float32bits(10), binary.LittleEndian.Uint32(buf[84:88]))
		// offset 88: DomainMax[2]
		suite.Equal(math.Float32bits(10), binary.LittleEndian.Uint32(buf[88:92]))
		// offset 92: DomainMax[3]
		suite.Equal(math.Float32bits(2.5), binary.LittleEndian.Uint32(buf[92:96]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidGridParams() {
	suite.Run("Size should return 32 bytes", func() {
		g := &fluid.GPUFluidGridParams{}
		suite.Equal(32, g.Size())
		suite.Equal(32, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 32-byte buffer with grid origin and dims", func() {
		g := &fluid.GPUFluidGridParams{
			GridOrigin: [4]float32{1.0, 2.0, 3.0, 0.6},
			GridDims:   [4]uint32{34, 34, 34, 39304},
		}
		buf := g.Marshal()
		suite.Equal(32, len(buf))
		// offset 0: GridOrigin[0]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: GridOrigin[1]
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: GridOrigin[2]
		suite.Equal(math.Float32bits(3.0), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: GridOrigin[3]
		suite.Equal(math.Float32bits(0.6), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: GridDims[0]
		suite.Equal(uint32(34), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: GridDims[1]
		suite.Equal(uint32(34), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: GridDims[2]
		suite.Equal(uint32(34), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: GridDims[3]
		suite.Equal(uint32(39304), binary.LittleEndian.Uint32(buf[28:32]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidSDFParams() {
	suite.Run("Size should return 32 bytes", func() {
		g := &fluid.GPUFluidSDFParams{}
		suite.Equal(32, g.Size())
		suite.Equal(32, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 32-byte buffer with grid origin and dims", func() {
		g := &fluid.GPUFluidSDFParams{
			GridOrigin: [4]float32{-3.0, -3.0, -3.0, 1.0},
			GridDims:   [4]uint32{6, 6, 6, 216},
		}
		buf := g.Marshal()
		suite.Equal(32, len(buf))
		// offset 0: GridOrigin[0]
		suite.Equal(math.Float32bits(-3.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: GridOrigin[1]
		suite.Equal(math.Float32bits(-3.0), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: GridOrigin[2]
		suite.Equal(math.Float32bits(-3.0), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: GridOrigin[3] (cell size)
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: GridDims[0]
		suite.Equal(uint32(6), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: GridDims[1]
		suite.Equal(uint32(6), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: GridDims[2]
		suite.Equal(uint32(6), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: GridDims[3] (total samples)
		suite.Equal(uint32(216), binary.LittleEndian.Uint32(buf[28:32]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidHeightmapParams() {
	suite.Run("Size should return 32 bytes", func() {
		g := &fluid.GPUFluidHeightmapParams{}
		suite.Equal(32, g.Size())
		suite.Equal(32, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 32-byte buffer with origin and dims", func() {
		g := &fluid.GPUFluidHeightmapParams{
			Origin: [4]float32{1.0, 2.0, 0.5, 0.0},
			Dims:   [4]uint32{4, 5, 20, 0},
		}
		buf := g.Marshal()
		suite.Equal(32, len(buf))
		// offset 0: Origin[0] (originX)
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: Origin[1] (originZ)
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: Origin[2] (cell size)
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: Origin[3]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: Dims[0] (width)
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: Dims[1] (height)
		suite.Equal(uint32(5), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: Dims[2] (total samples)
		suite.Equal(uint32(20), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: Dims[3]
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[28:32]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidSource() {
	suite.Run("Size should return 48 bytes", func() {
		g := &fluid.GPUFluidSource{}
		suite.Equal(48, g.Size())
		suite.Equal(48, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 48-byte buffer with origin, params, and meta", func() {
		g := &fluid.GPUFluidSource{
			Origin: [4]float32{1.0, 2.0, 3.0, 0.5},
			Params: [4]float32{10.0, 2.0, 0.25, 4.0},
			Meta:   [4]uint32{1, 7, 0, 0},
		}
		buf := g.Marshal()
		suite.Equal(48, len(buf))
		// offset 0: Origin[0]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: Origin[1]
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: Origin[2]
		suite.Equal(math.Float32bits(3.0), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: Origin[3] (spawn radius)
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: Params[0] (rate)
		suite.Equal(math.Float32bits(10.0), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: Params[1] (velocity)
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: Params[2] (jitter)
		suite.Equal(math.Float32bits(0.25), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: Params[3] (despawn depth)
		suite.Equal(math.Float32bits(4.0), binary.LittleEndian.Uint32(buf[28:32]))
		// offset 32: Meta[0] (kind)
		suite.Equal(uint32(1), binary.LittleEndian.Uint32(buf[32:36]))
		// offset 36: Meta[1] (index)
		suite.Equal(uint32(7), binary.LittleEndian.Uint32(buf[36:40]))
		// offset 40: Meta[2]
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[40:44]))
		// offset 44: Meta[3]
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[44:48]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidBodySDFHeader() {
	suite.Run("Size should return 48 bytes", func() {
		g := &fluid.GPUFluidBodySDFHeader{}
		suite.Equal(48, g.Size())
		suite.Equal(48, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 48-byte buffer with every field at its offset", func() {
		g := &fluid.GPUFluidBodySDFHeader{
			Origin:       [4]float32{1.0, 2.0, 3.0, 0.5},
			Dims:         [4]uint32{4, 5, 6, 120},
			BodyIndex:    7,
			SampleOffset: 42,
		}
		buf := g.Marshal()
		suite.Equal(48, len(buf))
		// offset 0: Origin[0]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: Origin[1]
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: Origin[2]
		suite.Equal(math.Float32bits(3.0), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: Origin[3] (cell size)
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: Dims[0]
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: Dims[1]
		suite.Equal(uint32(5), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: Dims[2]
		suite.Equal(uint32(6), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: Dims[3] (total samples)
		suite.Equal(uint32(120), binary.LittleEndian.Uint32(buf[28:32]))
		// offset 32: BodyIndex
		suite.Equal(uint32(7), binary.LittleEndian.Uint32(buf[32:36]))
		// offset 36: Pad0
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[36:40]))
		// offset 40: SampleOffset
		suite.Equal(uint32(42), binary.LittleEndian.Uint32(buf[40:44]))
		// offset 44: Pad1
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[44:48]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidSurfaceParams() {
	suite.Run("Size should return 48 bytes", func() {
		g := &fluid.GPUFluidSurfaceParams{}
		suite.Equal(48, g.Size())
		suite.Equal(48, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 48-byte buffer with origin dims and color", func() {
		g := &fluid.GPUFluidSurfaceParams{
			Origin: [4]float32{-2.0, -2.0, -2.0, 1.0},
			Dims:   [4]uint32{4, 4, 4, 64},
			Color:  [4]float32{0.12, 0.45, 0.85, 1.0},
		}
		buf := g.Marshal()
		suite.Equal(48, len(buf))
		// offset 0: Origin[0]
		suite.Equal(math.Float32bits(-2.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: Origin[1]
		suite.Equal(math.Float32bits(-2.0), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: Origin[2]
		suite.Equal(math.Float32bits(-2.0), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: Origin[3] (cell size)
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: Dims[0]
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: Dims[1]
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: Dims[2]
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: Dims[3] (total cells)
		suite.Equal(uint32(64), binary.LittleEndian.Uint32(buf[28:32]))
		// offset 32: Color[0]
		suite.Equal(math.Float32bits(0.12), binary.LittleEndian.Uint32(buf[32:36]))
		// offset 36: Color[1]
		suite.Equal(math.Float32bits(0.45), binary.LittleEndian.Uint32(buf[36:40]))
		// offset 40: Color[2]
		suite.Equal(math.Float32bits(0.85), binary.LittleEndian.Uint32(buf[40:44]))
		// offset 44: Color[3]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[44:48]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidFieldGlobals() {
	suite.Run("Size should return 96 bytes", func() {
		g := &fluid.GPUFluidFieldGlobals{}
		suite.Equal(96, g.Size())
		suite.Equal(96, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 96-byte buffer with every field at its offset", func() {
		g := &fluid.GPUFluidFieldGlobals{
			Origin: [4]float32{-10, -20, 2.5, 3.5},
			Dims:   [4]uint32{4, 8, 0, 1},
			Params: [4]float32{0.5, 9.81, 0.02, 0.001},
			Render: [4]uint32{5, 9, 4, 8},
			Color:  [4]float32{0.1, 0.4, 0.75, 0.62},
			Shore:  [4]float32{0.75, 1.5, 2.25, 3.5},
		}
		buf := g.Marshal()
		suite.Equal(96, len(buf))
		// offset 0: Origin[0] (minX)
		suite.Equal(math.Float32bits(-10), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: Origin[1] (minZ)
		suite.Equal(math.Float32bits(-20), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: Origin[2] (cellSizeX)
		suite.Equal(math.Float32bits(2.5), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: Origin[3] (cellSizeZ)
		suite.Equal(math.Float32bits(3.5), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: Dims[0] (cellsX)
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 20: Dims[1] (cellsZ)
		suite.Equal(uint32(8), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 24: Dims[2] (readSlice)
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[24:28]))
		// offset 28: Dims[3] (writeSlice)
		suite.Equal(uint32(1), binary.LittleEndian.Uint32(buf[28:32]))
		// offset 32: Params[0] (dt)
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[32:36]))
		// offset 36: Params[1] (gravity)
		suite.Equal(math.Float32bits(9.81), binary.LittleEndian.Uint32(buf[36:40]))
		// offset 40: Params[2] (damping)
		suite.Equal(math.Float32bits(0.02), binary.LittleEndian.Uint32(buf[40:44]))
		// offset 44: Params[3] (wetThreshold)
		suite.Equal(math.Float32bits(0.001), binary.LittleEndian.Uint32(buf[44:48]))
		// offset 48: Render[0] (renderNodesX)
		suite.Equal(uint32(5), binary.LittleEndian.Uint32(buf[48:52]))
		// offset 52: Render[1] (renderNodesZ)
		suite.Equal(uint32(9), binary.LittleEndian.Uint32(buf[52:56]))
		// offset 56: Render[2] (renderCellsX)
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[56:60]))
		// offset 60: Render[3] (renderCellsZ)
		suite.Equal(uint32(8), binary.LittleEndian.Uint32(buf[60:64]))
		// offset 64: Color[0]
		suite.Equal(math.Float32bits(0.1), binary.LittleEndian.Uint32(buf[64:68]))
		// offset 68: Color[1]
		suite.Equal(math.Float32bits(0.4), binary.LittleEndian.Uint32(buf[68:72]))
		// offset 72: Color[2]
		suite.Equal(math.Float32bits(0.75), binary.LittleEndian.Uint32(buf[72:76]))
		// offset 76: Color[3]
		suite.Equal(math.Float32bits(0.62), binary.LittleEndian.Uint32(buf[76:80]))
		// offset 80: Shore[0] (shoreFadeDepth)
		suite.Equal(math.Float32bits(0.75), binary.LittleEndian.Uint32(buf[80:84]))
		// offset 84: Shore[1]
		suite.Equal(math.Float32bits(1.5), binary.LittleEndian.Uint32(buf[84:88]))
		// offset 88: Shore[2]
		suite.Equal(math.Float32bits(2.25), binary.LittleEndian.Uint32(buf[88:92]))
		// offset 92: Shore[3]
		suite.Equal(math.Float32bits(3.5), binary.LittleEndian.Uint32(buf[92:96]))
	})
}

func (suite *gpuTypesTest) TestEmbeddedWGLSSources() {
	suite.Run("particle source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidParticleSource)
		suite.Contains(fluid.GPUFluidParticleSource, "struct FluidParticle")
	})

	suite.Run("globals source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidGlobalsSource)
		suite.Contains(fluid.GPUFluidGlobalsSource, "struct FluidGlobals")
	})

	suite.Run("grid params source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidGridParamsSource)
		suite.Contains(fluid.GPUFluidGridParamsSource, "struct FluidGridParams")
	})

	suite.Run("sdf params source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidSDFParamsSource)
		suite.Contains(fluid.GPUFluidSDFParamsSource, "struct FluidSDFParams")
	})

	suite.Run("heightmap params source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidHeightmapParamsSource)
		suite.Contains(fluid.GPUFluidHeightmapParamsSource, "struct FluidHeightmapParams")
	})

	suite.Run("source source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidSourceSource)
		suite.Contains(fluid.GPUFluidSourceSource, "struct FluidSource")
	})

	suite.Run("body sdf header source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidBodySDFHeaderSource)
		suite.Contains(fluid.GPUFluidBodySDFHeaderSource, "struct FluidBodySDFHeader")
	})

	suite.Run("surface params source is non-empty and declares the struct", func() {
		suite.NotEmpty(fluid.GPUFluidSurfaceParamsSource)
		suite.Contains(fluid.GPUFluidSurfaceParamsSource, "struct FluidSurfaceParams")
	})
}

func (suite *gpuTypesTest) TestGPUFluidTuningParams() {
	suite.Run("Size should return 16 bytes", func() {
		g := &fluid.GPUFluidTuningParams{}
		suite.Equal(16, g.Size())
		suite.Equal(16, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 16-byte buffer with every field at its offset", func() {
		g := &fluid.GPUFluidTuningParams{
			Viscosity:           0.5,
			BoundaryRestitution: 0.9,
			SurfaceTension:      1.25,
			Reserved:            7.5,
		}
		buf := g.Marshal()
		suite.Equal(16, len(buf))
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[0:4]))
		suite.Equal(math.Float32bits(0.9), binary.LittleEndian.Uint32(buf[4:8]))
		suite.Equal(math.Float32bits(1.25), binary.LittleEndian.Uint32(buf[8:12]))
		suite.Equal(math.Float32bits(7.5), binary.LittleEndian.Uint32(buf[12:16]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidWaveParams() {
	suite.Run("Size should return 64 bytes as a uint32", func() {
		g := &fluid.GPUFluidWaveParams{}
		suite.Equal(uint32(64), g.Size())
	})

	suite.Run("Marshal should return a 64-byte buffer with every field at its offset", func() {
		g := &fluid.GPUFluidWaveParams{
			Origin: [4]float32{1, 2, 0.15625, 3},
			Dims:   [4]uint32{64, 64, 0, 1},
			Params: [4]float32{5.0, 0.0015, 0.016, 1},
			Inject: [4]float32{0.0005, 1.0, 2.0, 0},
		}
		buf := g.Marshal()
		suite.Equal(64, len(buf))
		suite.Equal(math.Float32bits(1), binary.LittleEndian.Uint32(buf[0:4]))
		suite.Equal(math.Float32bits(2), binary.LittleEndian.Uint32(buf[4:8]))
		suite.Equal(math.Float32bits(0.15625), binary.LittleEndian.Uint32(buf[8:12]))
		suite.Equal(math.Float32bits(3), binary.LittleEndian.Uint32(buf[12:16]))
		suite.Equal(uint32(64), binary.LittleEndian.Uint32(buf[16:20]))
		suite.Equal(uint32(64), binary.LittleEndian.Uint32(buf[20:24]))
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[24:28]))
		suite.Equal(uint32(1), binary.LittleEndian.Uint32(buf[28:32]))
		suite.Equal(math.Float32bits(5.0), binary.LittleEndian.Uint32(buf[32:36]))
		suite.Equal(math.Float32bits(0.0015), binary.LittleEndian.Uint32(buf[36:40]))
		suite.Equal(math.Float32bits(0.016), binary.LittleEndian.Uint32(buf[40:44]))
		suite.Equal(math.Float32bits(1), binary.LittleEndian.Uint32(buf[44:48]))
		suite.Equal(math.Float32bits(0.0005), binary.LittleEndian.Uint32(buf[48:52]))
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[52:56]))
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[56:60]))
		suite.Equal(math.Float32bits(0), binary.LittleEndian.Uint32(buf[60:64]))
	})
}

func (suite *gpuTypesTest) TestGPUFluidRefractionParams() {
	suite.Run("Size should return 96 bytes", func() {
		g := &fluid.GPUFluidRefractionParams{}
		suite.Equal(96, g.Size())
		suite.Equal(96, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 96-byte buffer with every field at its offset", func() {
		g := &fluid.GPUFluidRefractionParams{
			ScreenSize:         [2]float32{1920, 1080},
			RefractionStrength: 0.02,
			AbsorptionStrength: 0.5,
			SoftDistance:       1.0,
			MaxThickness:       2.0,
			Enabled:            1.0,
			MinThickness:       0.1,
		}
		for i := 0; i < 16; i++ {
			g.InvViewProj[i] = float32(i + 1)
		}
		buf := g.Marshal()
		suite.Equal(96, len(buf))
		for i := 0; i < 16; i++ {
			suite.Equal(math.Float32bits(float32(i+1)), binary.LittleEndian.Uint32(buf[i*4:i*4+4]))
		}
		suite.Equal(math.Float32bits(1920), binary.LittleEndian.Uint32(buf[64:68]))
		suite.Equal(math.Float32bits(1080), binary.LittleEndian.Uint32(buf[68:72]))
		suite.Equal(math.Float32bits(0.02), binary.LittleEndian.Uint32(buf[72:76]))
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[76:80]))
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[80:84]))
		suite.Equal(math.Float32bits(2.0), binary.LittleEndian.Uint32(buf[84:88]))
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[88:92]))
		suite.Equal(math.Float32bits(0.1), binary.LittleEndian.Uint32(buf[92:96]))
	})
}
