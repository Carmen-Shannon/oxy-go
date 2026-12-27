package physics_test

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/physics"
)

func TestRunGPUTypesTests(t *testing.T) {
	suite.Run(t, new(gpuTypesTest))
}

type gpuTypesTest struct {
	suite.Suite
}

func (suite *gpuTypesTest) TestGPUBody() {
	suite.Run("Size should return 160 bytes", func() {
		g := &physics.GPUBody{}
		suite.Equal(160, g.Size())
		suite.Equal(160, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 160-byte buffer with correct encoding", func() {
		g := &physics.GPUBody{
			Position:        [4]float32{1.0, 2.0, 3.0, 0.0},
			Quaternion:      [4]float32{0.0, 0.0, 0.0, 1.0},
			LinearMomentum:  [4]float32{0.1, 0.2, 0.3, 0.0},
			AngularMomentum: [4]float32{0.4, 0.5, 0.6, 0.0},
			InvInertiaTBody: [12]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
			InverseMass:     0.5,
			ParticleStart:   10,
			ParticleCount:   20,
			Flags:           1,
			ExternalForce:   [4]float32{0.0, -9.8, 0.0, 0.0},
			ExternalTorque:  [4]float32{0.1, 0.2, 0.3, 0.4},
		}
		buf := g.Marshal()
		suite.Equal(160, len(buf))
		// offset 0: Position[0]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 16: Quaternion[0]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 64: InvInertiaTBody[0] (col0.x)
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[64:68]))
		// offset 76: zero padding after col0.z (64 + 3*4 = 76)
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[76:80]))
		// offset 112: InverseMass
		suite.Equal(math.Float32bits(0.5), binary.LittleEndian.Uint32(buf[112:116]))
		// offset 124: Flags
		suite.Equal(uint32(1), binary.LittleEndian.Uint32(buf[124:128]))
		// offset 128: ExternalForce[0]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[128:132]))
		// offset 156: ExternalTorque[3]
		suite.Equal(math.Float32bits(0.4), binary.LittleEndian.Uint32(buf[156:160]))
	})
}

func (suite *gpuTypesTest) TestGPUParticle() {
	suite.Run("Size should return 112 bytes", func() {
		g := &physics.GPUParticle{}
		suite.Equal(112, g.Size())
		suite.Equal(112, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 112-byte buffer with correct encoding", func() {
		g := &physics.GPUParticle{
			WorldPosition: [4]float32{1.0, 2.0, 3.0, 0.0},
			Velocity:      [4]float32{0.1, 0.2, 0.3, 0.0},
			RelPosition:   [4]float32{0.4, 0.5, 0.6, 0.0},
			Force:         [4]float32{0.0, -9.8, 0.0, 0.0},
			LocalPosition: [4]float32{1.1, 2.2, 3.3, math.Float32frombits(7)},
			SurfaceNormal: [4]float32{0.0, 1.0, 0.0, 1.0},
			NextIndex:     42,
		}
		buf := g.Marshal()
		suite.Equal(112, len(buf))
		// offset 0: WorldPosition[0]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 16: Velocity[0]
		suite.Equal(math.Float32bits(0.1), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 48: Force[0]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[48:52]))
		// offset 64: LocalPosition[0]
		suite.Equal(math.Float32bits(1.1), binary.LittleEndian.Uint32(buf[64:68]))
		// offset 80: SurfaceNormal[0]
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[80:84]))
		// offset 92: SurfaceNormal[3]
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[92:96]))
		// offset 96: NextIndex
		suite.Equal(uint32(42), binary.LittleEndian.Uint32(buf[96:100]))
		// offset 100: zero padding
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[100:104]))
		// offset 104: zero padding
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[104:108]))
		// offset 108: zero padding
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[108:112]))
	})
}

func (suite *gpuTypesTest) TestGPUGridCell() {
	suite.Run("Size should return 4 bytes", func() {
		g := &physics.GPUGridCell{}
		suite.Equal(4, g.Size())
		suite.Equal(4, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 4-byte buffer with correct encoding", func() {
		g := &physics.GPUGridCell{
			Head: 42,
		}
		buf := g.Marshal()
		suite.Equal(4, len(buf))
		// offset 0: Head = 42
		suite.Equal(uint32(42), binary.LittleEndian.Uint32(buf[0:4]))
	})
}

func (suite *gpuTypesTest) TestGPUPhysicsGlobals() {
	suite.Run("Size should return 256 bytes", func() {
		g := &physics.GPUPhysicsGlobals{}
		suite.Equal(256, g.Size())
		suite.Equal(256, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 256-byte buffer with correct encoding", func() {
		g := &physics.GPUPhysicsGlobals{
			DeltaTime:           0.016,
			BodyCount:           10,
			BoundaryCount:       2,
			GravityY:            -9.8,
			BoundaryPlanes:      [6][4]float32{{1, 0, 0, 5}},
			MeshColliderCount:   3,
			MeshColliderAlpha:   0.25,
			MeshColliderFrameDt: 0.016,
		}
		buf := g.Marshal()
		suite.Equal(256, len(buf))
		// offset 0: DeltaTime
		suite.InDelta(0.016, float64(math.Float32frombits(binary.LittleEndian.Uint32(buf[0:4]))), 1e-6)
		// offset 20: BodyCount = 10
		suite.Equal(uint32(10), binary.LittleEndian.Uint32(buf[20:24]))
		// offset 32: BoundaryCount = 2
		suite.Equal(uint32(2), binary.LittleEndian.Uint32(buf[32:36]))
		// offset 40: GravityY = -9.8
		suite.InDelta(-9.8, float64(math.Float32frombits(binary.LittleEndian.Uint32(buf[40:44]))), 1e-5)
		// offset 48: BoundaryPlanes[0][0] = 1.0
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[48:52]))
		// offset 144: BoundaryYRanges[0][0] = 0.0 (zero value)
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[144:148]))
		// offset 240: MeshColliderCount = 3
		suite.Equal(uint32(3), binary.LittleEndian.Uint32(buf[240:244]))
		// offset 244: MeshColliderAlpha = 0.25
		suite.Equal(math.Float32bits(0.25), binary.LittleEndian.Uint32(buf[244:248]))
		// offset 248: MeshColliderFrameDt = 0.016
		suite.Equal(math.Float32bits(0.016), binary.LittleEndian.Uint32(buf[248:252]))
		// offset 252: Pad2 = 0
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(buf[252:256]))
	})
}

func (suite *gpuTypesTest) TestGPUGridParams() {
	suite.Run("Size should return 32 bytes", func() {
		g := &physics.GPUGridParams{}
		suite.Equal(32, g.Size())
		suite.Equal(32, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 32-byte buffer with correct encoding", func() {
		g := &physics.GPUGridParams{
			GridOrigin: [4]float32{1.0, 2.0, 3.0, 0.0},
			GridDims:   [4]uint32{4, 5, 6, 120},
		}
		buf := g.Marshal()
		suite.Equal(32, len(buf))
		// offset 0: GridOrigin[0] = 1.0
		suite.Equal(math.Float32bits(1.0), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 12: GridOrigin[3] = 0.0
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[12:16]))
		// offset 16: GridDims[0] = 4
		suite.Equal(uint32(4), binary.LittleEndian.Uint32(buf[16:20]))
		// offset 28: GridDims[3] = 120
		suite.Equal(uint32(120), binary.LittleEndian.Uint32(buf[28:32]))
	})
}

func (suite *gpuTypesTest) TestGPUBodyProps() {
	suite.Run("Size should return 16 bytes", func() {
		g := &physics.GPUBodyProps{}
		suite.Equal(16, g.Size())
		suite.Equal(16, int(unsafe.Sizeof(*g)))
	})

	suite.Run("Marshal should return a 16-byte buffer with correct encoding", func() {
		g := &physics.GPUBodyProps{
			Friction:          0.8,
			Bounce:            0.6,
			RollingResistance: 0.08,
			Pad:               1.5,
		}
		buf := g.Marshal()
		suite.Equal(16, len(buf))
		// offset 0: Friction
		suite.Equal(math.Float32bits(0.8), binary.LittleEndian.Uint32(buf[0:4]))
		// offset 4: Bounce
		suite.Equal(math.Float32bits(0.6), binary.LittleEndian.Uint32(buf[4:8]))
		// offset 8: RollingResistance
		suite.Equal(math.Float32bits(0.08), binary.LittleEndian.Uint32(buf[8:12]))
		// offset 12: Pad
		suite.Equal(math.Float32bits(1.5), binary.LittleEndian.Uint32(buf[12:16]))
	})

	suite.Run("Marshal writes zero for unset rolling resistance and pad", func() {
		g := &physics.GPUBodyProps{
			Friction: 0.25,
			Bounce:   0.75,
		}
		buf := g.Marshal()
		suite.Equal(math.Float32bits(0.25), binary.LittleEndian.Uint32(buf[0:4]))
		suite.Equal(math.Float32bits(0.75), binary.LittleEndian.Uint32(buf[4:8]))
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[8:12]))
		suite.Equal(math.Float32bits(0.0), binary.LittleEndian.Uint32(buf[12:16]))
	})
}
