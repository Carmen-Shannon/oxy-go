package physics_test

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/shader"
	"github.com/Carmen-Shannon/webgpu/wgpu"
)

type physicsTest struct {
	suite.Suite
	p physics.Physics
}

func TestRunPhysicsTests(t *testing.T) {
	suite.Run(t, new(physicsTest))
}

func (suite *physicsTest) SetupSubTest() {
	suite.p = physics.NewPhysics()
}

func makeProcessReadbackBuf(pos [3]float32, quat [4]float32) []byte {
	buf := make([]byte, 160)
	binary.LittleEndian.PutUint32(buf[0:], math.Float32bits(pos[0]))
	binary.LittleEndian.PutUint32(buf[4:], math.Float32bits(pos[1]))
	binary.LittleEndian.PutUint32(buf[8:], math.Float32bits(pos[2]))
	// offset 12: unused w
	binary.LittleEndian.PutUint32(buf[16:], math.Float32bits(quat[0]))
	binary.LittleEndian.PutUint32(buf[20:], math.Float32bits(quat[1]))
	binary.LittleEndian.PutUint32(buf[24:], math.Float32bits(quat[2]))
	binary.LittleEndian.PutUint32(buf[28:], math.Float32bits(quat[3]))
	return buf
}

func (suite *physicsTest) TestNewPhysics() {
	suite.Run("MaxBodies defaults to 256", func() {
		suite.Equal(256, suite.p.MaxBodies())
	})

	suite.Run("MaxParticles defaults to 2048", func() {
		suite.Equal(2048, suite.p.MaxParticles())
	})

	suite.Run("MaxGridCells defaults to 128*128*128", func() {
		suite.Equal(128*128*128, suite.p.MaxGridCells())
	})

	suite.Run("SlotsPerCell defaults to 16", func() {
		suite.Equal(uint32(16), suite.p.SlotsPerCell())
	})

	suite.Run("BodyIdxMask defaults to 0xFFFFFF", func() {
		suite.Equal(uint32(0xFFFFFF), suite.p.BodyIdxMask())
	})

	suite.Run("Lifecycle defaults to registered state", func() {
		suite.NotNil(suite.p.Lifecycle())
		suite.Equal(lifecycle.LifecycleStateRegistered, suite.p.Lifecycle().State())
	})

	suite.Run("BodiesCount defaults to 0", func() {
		suite.Equal(0, suite.p.BodiesCount())
	})

	suite.Run("ParticleCount defaults to 0", func() {
		suite.Equal(0, suite.p.ParticleCount())
	})

	suite.Run("Buffers is non-nil", func() {
		suite.NotNil(suite.p.Buffers())
	})
}

func (suite *physicsTest) TestFixedDt() {
	suite.Run("defaults to 1/60", func() {
		suite.InDelta(float64(1.0/60.0), float64(suite.p.FixedDt()), 1e-6)
	})

	suite.Run("WithFixedDt overrides default", func() {
		p := physics.NewPhysics(physics.WithFixedDt(0.01))
		suite.InDelta(float64(0.01), float64(p.FixedDt()), 1e-6)
	})
}

func (suite *physicsTest) TestLifecycle() {
	suite.Run("registered initially", func() {
		suite.NotNil(suite.p.Lifecycle())
		suite.Equal(lifecycle.LifecycleStateRegistered, suite.p.Lifecycle().State())
	})
}

func (suite *physicsTest) TestBodiesCount() {
	suite.Run("0 initially", func() {
		suite.Equal(0, suite.p.BodiesCount())
	})
}

func (suite *physicsTest) TestParticleCount() {
	suite.Run("0 initially", func() {
		suite.Equal(0, suite.p.ParticleCount())
	})
}

func (suite *physicsTest) TestBuffers() {
	suite.Run("non-nil", func() {
		suite.NotNil(suite.p.Buffers())
	})
}

func (suite *physicsTest) TestPipelineKey() {
	suite.Run("empty string for unknown key", func() {
		suite.Equal("", suite.p.PipelineKey("unknown"))
	})

	suite.Run("returns value after SetPipelineKey", func() {
		suite.p.SetPipelineKey("integrate", "my_pipeline_key")
		suite.Equal("my_pipeline_key", suite.p.PipelineKey("integrate"))
	})
}

func (suite *physicsTest) TestMaxBodies() {
	suite.Run("default 256", func() {
		suite.Equal(256, suite.p.MaxBodies())
	})
}

func (suite *physicsTest) TestMaxParticles() {
	suite.Run("default 2048", func() {
		suite.Equal(2048, suite.p.MaxParticles())
	})
}

func (suite *physicsTest) TestMaxGridCells() {
	suite.Run("default 128*128*128", func() {
		suite.Equal(128*128*128, suite.p.MaxGridCells())
	})
}

func (suite *physicsTest) TestSlotsPerCell() {
	suite.Run("default 16", func() {
		suite.Equal(uint32(16), suite.p.SlotsPerCell())
	})
}

func (suite *physicsTest) TestBodyIdxMask() {
	suite.Run("default 0xFFFFFF", func() {
		suite.Equal(uint32(0xFFFFFF), suite.p.BodyIdxMask())
	})
}

func (suite *physicsTest) TestBgp() {
	suite.Run("non-nil for collision", func() {
		suite.NotNil(suite.p.Bgp("collision"))
	})

	suite.Run("nil for unknown key", func() {
		suite.Nil(suite.p.Bgp("unknown_key_xyz"))
	})
}

func (suite *physicsTest) TestBgps() {
	suite.Run("map contains all 9 expected keys", func() {
		bgps := suite.p.Bgps()
		for _, key := range []string{
			"particle_values", "aabb_reduce", "grid_build_params",
			"grid_clear", "grid_insert", "collision",
			"momenta", "integrate", "sync",
		} {
			suite.Contains(bgps, key)
		}
	})
}

func (suite *physicsTest) TestRequestReadback() {
	suite.Run("ReadbackPending is still false immediately after RequestReadback", func() {
		suite.p.RequestReadback()
		suite.False(suite.p.ReadbackPending())
	})
}

func (suite *physicsTest) TestReadbackPending() {
	suite.Run("false initially", func() {
		suite.False(suite.p.ReadbackPending())
	})
}

func (suite *physicsTest) TestClearReadbackPending() {
	suite.Run("safe to call when already false", func() {
		suite.p.ClearReadbackPending()
		suite.False(suite.p.ReadbackPending())
	})
}

func (suite *physicsTest) TestStagingBuffer() {
	suite.Run("nil initially", func() {
		suite.Nil(suite.p.StagingBuffer())
	})
}

func (suite *physicsTest) TestSetStagingBuffer() {
	suite.Run("nil stays nil after SetStagingBuffer(nil)", func() {
		suite.p.SetStagingBuffer(nil)
		suite.Nil(suite.p.StagingBuffer())
	})
}

func (suite *physicsTest) TestCollisionStagingBuffer() {
	suite.Run("nil initially", func() {
		suite.Nil(suite.p.CollisionStagingBuffer())
	})
}

func (suite *physicsTest) TestSetCollisionStagingBuffer() {
	suite.Run("set then get returns the buffer", func() {
		buf := &wgpu.Buffer{}
		suite.p.SetCollisionStagingBuffer(buf)
		suite.Equal(buf, suite.p.CollisionStagingBuffer())
	})

	suite.Run("set nil clears", func() {
		suite.p.SetCollisionStagingBuffer(&wgpu.Buffer{})
		suite.p.SetCollisionStagingBuffer(nil)
		suite.Nil(suite.p.CollisionStagingBuffer())
	})
}

func (suite *physicsTest) TestConsumeReadbackRequest() {
	suite.Run("returns false when readback not requested", func() {
		suite.False(suite.p.ConsumeReadbackRequest())
	})

	suite.Run("returns true when readback requested and sets ReadbackPending", func() {
		suite.p.RequestReadback()
		suite.True(suite.p.ConsumeReadbackRequest())
		suite.True(suite.p.ReadbackPending())
	})

	suite.Run("clears the readback request flag so second consume returns false", func() {
		suite.p.RequestReadback()
		suite.p.ConsumeReadbackRequest()
		suite.False(suite.p.ConsumeReadbackRequest())
	})
}

func (suite *physicsTest) TestProcessReadback() {
	suite.Run("short data clamps count to 0 and does not update position", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.StagedWriteData()
		// 100 bytes < 160 (one GPUBody), so count clamps to 0 and no body is updated
		suite.p.ProcessReadback(make([]byte, 100))
		suite.Equal([3]float32{}, rb.Position())
	})

	suite.Run("nil body slot does not panic", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.RemoveBody(1)
		suite.p.StagedWriteData()
		// bodiesCount=1, bodies[0]=nil: ProcessReadback must skip without panicking
		suite.p.ProcessReadback(make([]byte, 160))
	})

	suite.Run("normal: updates position and quaternion from buffer", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.StagedWriteData()

		pos := [3]float32{1.0, 2.0, 3.0}
		quat := [4]float32{0.1, 0.2, 0.3, 0.9}
		suite.p.ProcessReadback(makeProcessReadbackBuf(pos, quat))

		suite.InDelta(float64(pos[0]), float64(rb.Position()[0]), 1e-6)
		suite.InDelta(float64(pos[1]), float64(rb.Position()[1]), 1e-6)
		suite.InDelta(float64(pos[2]), float64(rb.Position()[2]), 1e-6)
		suite.InDelta(float64(quat[0]), float64(rb.Quaternion()[0]), 1e-6)
		suite.InDelta(float64(quat[1]), float64(rb.Quaternion()[1]), 1e-6)
		suite.InDelta(float64(quat[2]), float64(rb.Quaternion()[2]), 1e-6)
		suite.InDelta(float64(quat[3]), float64(rb.Quaternion()[3]), 1e-6)
	})
}

func (suite *physicsTest) TestRegisterBody() {
	suite.Run("first body returns index 0 and bodiesCount becomes 1", func() {
		rb := physics.NewRigidBody()
		idx := suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.Equal(0, idx)
		suite.Equal(1, suite.p.BodiesCount())
	})

	suite.Run("lifecycle remains registered after first registration", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.NotNil(suite.p.Lifecycle())
		suite.Equal(lifecycle.LifecycleStateRegistered, suite.p.Lifecycle().State())
	})

	suite.Run("slot reuse: second body after remove is assigned index 0", func() {
		rb1 := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb1, 0)
		suite.p.RemoveBody(1)
		rb2 := physics.NewRigidBody()
		idx := suite.p.RegisterBody(2, [3]float32{}, [3]float32{}, rb2, 0)
		suite.Equal(0, idx)
	})

	suite.Run("particle diameter set on first registration; second does not change it", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		rb1 := physics.NewRigidBody(physics.WithParticleRadius(0.1))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb1, 0)
		rb2 := physics.NewRigidBody(physics.WithParticleRadius(0.5))
		suite.p.RegisterBody(2, [3]float32{}, [3]float32{}, rb2, 0)
		_, globalsData := suite.p.PrepareStep(0.05)
		// ParticleDiameter is at offset 4 in GPUPhysicsGlobals
		diameter := math.Float32frombits(binary.LittleEndian.Uint32(globalsData[4:8]))
		// First body set diameter = 0.1*2 = 0.2; second body's 0.5 must not overwrite it
		suite.InDelta(float64(float32(0.2)), float64(diameter), 1e-6)
	})

	suite.Run("Active body has PhysicsStateActive flag set in body write data", func() {
		rb := physics.NewRigidBody(physics.WithActive(true))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		flags := binary.LittleEndian.Uint32(writes[0].Data[124:128])
		suite.True(flags&uint32(physics.PhysicsStateActive) != 0)
	})

	suite.Run("Static body has PhysicsStateStatic flag set in body write data", func() {
		rb := physics.NewRigidBody(physics.WithStatic(true))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		flags := binary.LittleEndian.Uint32(writes[0].Data[124:128])
		suite.True(flags&uint32(physics.PhysicsStateStatic) != 0)
	})

	suite.Run("Kinematic body has PhysicsStateKinematic flag set in body write data", func() {
		rb := physics.NewRigidBody(physics.WithKinematic(true))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		flags := binary.LittleEndian.Uint32(writes[0].Data[124:128])
		suite.True(flags&uint32(physics.PhysicsStateKinematic) != 0)
	})

	suite.Run("static body particle has snW=1.0 at SurfaceNormal.w (offset 92 per particle)", func() {
		part := physics.Particle{LocalPosition: [3]float32{1, 0, 0}}
		rb := physics.NewRigidBody(
			physics.WithStatic(true),
			physics.WithParticles([]physics.Particle{part}),
		)
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		// writes[2] is the particle batch write; each particle is 112 bytes
		// SurfaceNormal starts at offset 80; its w component (snW) is at 80+12=92
		particleData := writes[2].Data
		snW := math.Float32frombits(binary.LittleEndian.Uint32(particleData[92:96]))
		suite.InDelta(float64(1.0), float64(snW), 1e-6)
	})

	suite.Run("non-static body particle has snW=0.0 at SurfaceNormal.w", func() {
		part := physics.Particle{LocalPosition: [3]float32{1, 0, 0}}
		rb := physics.NewRigidBody(
			physics.WithActive(true),
			physics.WithParticles([]physics.Particle{part}),
		)
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		particleData := writes[2].Data
		snW := math.Float32frombits(binary.LittleEndian.Uint32(particleData[92:96]))
		suite.InDelta(float64(0.0), float64(snW), 1e-6)
	})

	suite.Run("angular momentum ok=true: invertible inertia tensor produces non-zero L", func() {
		rb := physics.NewRigidBody(
			physics.WithMass(1.0),
			physics.WithAngularVelocity([3]float32{1, 0, 0}),
			physics.WithParticles([]physics.Particle{
				{LocalPosition: [3]float32{1, 0, 0}},
				{LocalPosition: [3]float32{0, 1, 0}},
			}),
		)
		idx := suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.Equal(0, idx)
		writes := suite.p.StagedWriteData()
		// AngularMomentum is at offset 48 in the 160-byte GPUBody
		lx := math.Float32frombits(binary.LittleEndian.Uint32(writes[0].Data[48:52]))
		suite.NotEqual(float32(0), lx)
	})

	suite.Run("angular momentum ok=false: no particles yields zero angular momentum", func() {
		rb := physics.NewRigidBody(
			physics.WithMass(1.0),
			physics.WithAngularVelocity([3]float32{1, 0, 0}),
		)
		idx := suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.Equal(0, idx)
		writes := suite.p.StagedWriteData()
		// AngularMomentum at offset 48: inertia tensor is zero (no particles) → ok=false → L stays zero
		lx := math.Float32frombits(binary.LittleEndian.Uint32(writes[0].Data[48:52]))
		suite.Equal(float32(0), lx)
	})
}

func (suite *physicsTest) TestRegisterBodyProps() {
	suite.Run("stages a binding 6 write with friction bounce rolling resistance and zero pad", func() {
		rb := physics.NewRigidBody(
			physics.WithFriction(0.8),
			physics.WithBounce(0.6),
			physics.WithRollingResistance(0.08),
		)
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		propsWrites := bindingWrites(writes, 6)
		suite.Len(propsWrites, 1)
		suite.Equal(uint64(0), propsWrites[0].Offset)
		suite.Equal(16, len(propsWrites[0].Data))
		suite.Equal(math.Float32bits(rb.Friction()), binary.LittleEndian.Uint32(propsWrites[0].Data[0:4]))
		suite.Equal(math.Float32bits(rb.Bounce()), binary.LittleEndian.Uint32(propsWrites[0].Data[4:8]))
		suite.Equal(math.Float32bits(rb.RollingResistance()), binary.LittleEndian.Uint32(propsWrites[0].Data[8:12]))
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(propsWrites[0].Data[12:16]))
	})

	suite.Run("second body stages a binding 6 write at offset 16", func() {
		rb1 := physics.NewRigidBody(physics.WithFriction(0.5), physics.WithBounce(0.5), physics.WithRollingResistance(0.05))
		rb2 := physics.NewRigidBody(physics.WithFriction(0.2), physics.WithBounce(0.9), physics.WithRollingResistance(0.02))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb1, 0)
		suite.p.RegisterBody(2, [3]float32{}, [3]float32{}, rb2, 0)
		writes := suite.p.StagedWriteData()
		propsWrites := bindingWrites(writes, 6)
		suite.Len(propsWrites, 2)
		suite.Equal(uint64(0), propsWrites[0].Offset)
		suite.Equal(uint64(16), propsWrites[1].Offset)
		suite.Equal(math.Float32bits(rb2.Friction()), binary.LittleEndian.Uint32(propsWrites[1].Data[0:4]))
		suite.Equal(math.Float32bits(rb2.Bounce()), binary.LittleEndian.Uint32(propsWrites[1].Data[4:8]))
		suite.Equal(math.Float32bits(rb2.RollingResistance()), binary.LittleEndian.Uint32(propsWrites[1].Data[8:12]))
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(propsWrites[1].Data[12:16]))
	})

	suite.Run("slot reuse restages a binding 6 write at the reclaimed offset", func() {
		rb1 := physics.NewRigidBody(physics.WithFriction(0.5))
		rb2 := physics.NewRigidBody(physics.WithFriction(0.4))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb1, 0)
		suite.p.RegisterBody(2, [3]float32{}, [3]float32{}, rb2, 0)
		suite.p.RemoveBody(1) // frees slot 0
		suite.p.StagedWriteData()
		rb3 := physics.NewRigidBody(physics.WithFriction(0.3), physics.WithBounce(0.7), physics.WithRollingResistance(0.03))
		idx := suite.p.RegisterBody(3, [3]float32{}, [3]float32{}, rb3, 0)
		suite.Equal(0, idx)
		writes := suite.p.StagedWriteData()
		propsWrites := bindingWrites(writes, 6)
		suite.Len(propsWrites, 1)
		suite.Equal(uint64(0), propsWrites[0].Offset)
		suite.Equal(math.Float32bits(rb3.Friction()), binary.LittleEndian.Uint32(propsWrites[0].Data[0:4]))
		suite.Equal(math.Float32bits(rb3.Bounce()), binary.LittleEndian.Uint32(propsWrites[0].Data[4:8]))
		suite.Equal(math.Float32bits(rb3.RollingResistance()), binary.LittleEndian.Uint32(propsWrites[0].Data[8:12]))
	})
}

func (suite *physicsTest) TestRemoveBody() {
	suite.Run("unknown objID is a no-op with no staged writes", func() {
		suite.p.RemoveBody(999)
		suite.Empty(suite.p.StagedWriteData())
	})

	suite.Run("known objID stages two writes: zero flags and zero inverseMass", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.StagedWriteData()
		suite.p.RemoveBody(1)
		writes := suite.p.StagedWriteData()
		suite.Len(writes, 2)
		// flags write: binding 0, offset 0*160+124 = 124
		suite.Equal(uint64(124), writes[0].Offset)
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(writes[0].Data))
		// inverseMass write: binding 0, offset 0*160+112 = 112
		suite.Equal(uint64(112), writes[1].Offset)
		suite.Equal(uint32(0), binary.LittleEndian.Uint32(writes[1].Data))
	})

	suite.Run("lifecycle remains registered when last body is removed", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.RemoveBody(1)
		suite.NotNil(suite.p.Lifecycle())
		suite.Equal(lifecycle.LifecycleStateRegistered, suite.p.Lifecycle().State())
	})

	suite.Run("lifecycle remains registered when other bodies remain after removal", func() {
		rb1 := physics.NewRigidBody()
		rb2 := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb1, 0)
		suite.p.RegisterBody(2, [3]float32{}, [3]float32{}, rb2, 0)
		suite.p.RemoveBody(1)
		suite.NotNil(suite.p.Lifecycle())
		suite.Equal(lifecycle.LifecycleStateRegistered, suite.p.Lifecycle().State())
	})
}

func (suite *physicsTest) TestBodyParticleInfo() {
	suite.Run("negative body index returns (0, 0)", func() {
		start, count := suite.p.BodyParticleInfo(-1)
		suite.Equal(uint32(0), start)
		suite.Equal(uint32(0), count)
	})

	suite.Run("body index >= len returns (0, 0)", func() {
		start, count := suite.p.BodyParticleInfo(999)
		suite.Equal(uint32(0), start)
		suite.Equal(uint32(0), count)
	})

	suite.Run("valid index returns correct particle info", func() {
		parts := []physics.Particle{
			{LocalPosition: [3]float32{1, 0, 0}},
			{LocalPosition: [3]float32{0, 1, 0}},
		}
		rb := physics.NewRigidBody(physics.WithParticles(parts))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		start, count := suite.p.BodyParticleInfo(0)
		suite.Equal(uint32(0), start)
		suite.Equal(uint32(2), count)
	})
}

func (suite *physicsTest) TestStagedWriteData() {
	suite.Run("non-empty after RegisterBody", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		writes := suite.p.StagedWriteData()
		suite.NotEmpty(writes)
	})

	suite.Run("drained on first call", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		first := suite.p.StagedWriteData()
		suite.Len(first, 4)
	})

	suite.Run("empty on second call after drain", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.StagedWriteData()
		second := suite.p.StagedWriteData()
		suite.Empty(second)
	})
}

func (suite *physicsTest) TestBodyIndex() {
	suite.Run("returns false for unknown object ID", func() {
		_, ok := suite.p.BodyIndex(42)
		suite.False(ok)
	})

	suite.Run("returns correct index and true after registration", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, rb, 0)
		idx, ok := suite.p.BodyIndex(7)
		suite.True(ok)
		suite.Equal(0, idx)
	})

	suite.Run("returns false after body is removed", func() {
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.RemoveBody(7)
		_, ok := suite.p.BodyIndex(7)
		suite.False(ok)
	})
}

func (suite *physicsTest) TestBuilderOptions() {
	suite.Run("WithMaxBodies overrides default", func() {
		p := physics.NewPhysics(physics.WithMaxBodies(512))
		suite.Equal(512, p.MaxBodies())
	})

	suite.Run("WithMaxParticles overrides default", func() {
		p := physics.NewPhysics(physics.WithMaxParticles(1024))
		suite.Equal(1024, p.MaxParticles())
	})

	suite.Run("WithMaxGridCells overrides default", func() {
		p := physics.NewPhysics(physics.WithMaxGridCells(4096))
		suite.Equal(4096, p.MaxGridCells())
	})

	suite.Run("WithMaxSubsteps affects substep count", func() {
		p := physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(2))
		rb := physics.NewRigidBody()
		p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		substeps, _ := p.PrepareStep(0.05)
		suite.Equal(2, substeps)
	})

	suite.Run("WithSpringCoeff is reflected in PrepareStep globals", func() {
		p := physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithSpringCoeff(2.5))
		rb := physics.NewRigidBody()
		p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		_, globalsData := p.PrepareStep(0.05)
		// SpringCoeff is at offset 8 in GPUPhysicsGlobals
		v := math.Float32frombits(binary.LittleEndian.Uint32(globalsData[8:12]))
		suite.InDelta(float64(2.5), float64(v), 1e-6)
	})

	suite.Run("WithDampingCoeff is reflected in PrepareStep globals", func() {
		p := physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithDampingCoeff(0.3))
		rb := physics.NewRigidBody()
		p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		_, globalsData := p.PrepareStep(0.05)
		// DampingCoeff is at offset 12 in GPUPhysicsGlobals
		v := math.Float32frombits(binary.LittleEndian.Uint32(globalsData[12:16]))
		suite.InDelta(float64(0.3), float64(v), 1e-6)
	})

	suite.Run("WithShearCoeff is reflected in PrepareStep globals", func() {
		p := physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithShearCoeff(0.8))
		rb := physics.NewRigidBody()
		p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		_, globalsData := p.PrepareStep(0.05)
		// ShearCoeff is at offset 16 in GPUPhysicsGlobals
		v := math.Float32frombits(binary.LittleEndian.Uint32(globalsData[16:20]))
		suite.InDelta(float64(0.8), float64(v), 1e-6)
	})

	suite.Run("WithGravity is reflected in PrepareStep globals", func() {
		p := physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithGravity([3]float32{0, -9.81, 0}))
		rb := physics.NewRigidBody()
		p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		_, globalsData := p.PrepareStep(0.05)
		// GravityY is at offset 40 in GPUPhysicsGlobals
		gy := math.Float32frombits(binary.LittleEndian.Uint32(globalsData[40:44]))
		suite.InDelta(float64(-9.81), float64(gy), 1e-4)
	})

	suite.Run("WithBoundaryPlanes sets boundary count in PrepareStep globals", func() {
		planes := [][6]float32{
			{0, 1, 0, 0, -100, 100},
			{0, -1, 0, 10, -100, 100},
		}
		p := physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithBoundaryPlanes(planes))
		rb := physics.NewRigidBody()
		p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		_, globalsData := p.PrepareStep(0.05)
		// BoundaryCount is at offset 32 in GPUPhysicsGlobals
		bc := binary.LittleEndian.Uint32(globalsData[32:36])
		suite.Equal(uint32(2), bc)
	})
}

func (suite *physicsTest) TestWithMaxMeshColliderWords() {
	suite.Run("zero is ignored and the default is preserved", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(0))
		suite.Equal(1<<20, p.MaxMeshColliderWords())
	})

	suite.Run("negative is ignored and the default is preserved", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(-5))
		suite.Equal(1<<20, p.MaxMeshColliderWords())
	})

	suite.Run("positive value below the header minimum is clamped up", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(64))
		suite.Equal(128, p.MaxMeshColliderWords())
	})

	suite.Run("boundary value at the header minimum is stored exactly", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(128))
		suite.Equal(128, p.MaxMeshColliderWords())
	})

	suite.Run("value above the header minimum is stored exactly", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(1024))
		suite.Equal(1024, p.MaxMeshColliderWords())
	})
}

func (suite *physicsTest) TestWithMaxMeshColliders() {
	suite.Run("default is 16", func() {
		suite.Equal(16, physics.NewPhysics().MaxMeshColliders())
	})

	suite.Run("WithMaxMeshColliders(32) sets 32", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(32))
		suite.Equal(32, p.MaxMeshColliders())
	})

	suite.Run("zero keeps the default", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(0))
		suite.Equal(16, p.MaxMeshColliders())
	})

	suite.Run("negative keeps the default", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(-1))
		suite.Equal(16, p.MaxMeshColliders())
	})
}

func (suite *physicsTest) TestMaxMeshColliders() {
	suite.Run("returns the default of 16", func() {
		suite.Equal(16, suite.p.MaxMeshColliders())
	})

	suite.Run("returns the configured value", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(64))
		suite.Equal(64, p.MaxMeshColliders())
	})
}

func (suite *physicsTest) TestMaxMeshColliderOptionOrder() {
	suite.Run("words then colliders clamps up to the derived header", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(64), physics.WithMaxMeshColliders(64))
		suite.Equal(64, p.MaxMeshColliders())
		suite.Equal(64*8, p.MaxMeshColliderWords())
	})

	suite.Run("colliders then words clamps up to the derived header", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(64), physics.WithMaxMeshColliderWords(64))
		suite.Equal(64, p.MaxMeshColliders())
		suite.Equal(64*8, p.MaxMeshColliderWords())
	})

	suite.Run("words above the derived header survive when colliders are applied after", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliderWords(1024), physics.WithMaxMeshColliders(64))
		suite.Equal(1024, p.MaxMeshColliderWords())
	})

	suite.Run("words above the derived header survive when colliders are applied first", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(64), physics.WithMaxMeshColliderWords(1024))
		suite.Equal(1024, p.MaxMeshColliderWords())
	})
}

func (suite *physicsTest) TestSnapshot() {
	suite.Run("includes maxMeshColliders with the default value", func() {
		snap := suite.p.Snapshot()
		suite.Equal(16, snap["maxMeshColliders"])
	})

	suite.Run("reflects WithMaxMeshColliders configuration", func() {
		p := physics.NewPhysics(physics.WithMaxMeshColliders(32))
		snap := p.Snapshot()
		suite.Equal(32, snap["maxMeshColliders"])
	})
}

func (suite *physicsTest) TestPrepareStep() {
	suite.Run("with no bodies registered substeps are still computed", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		substeps, globalsData := suite.p.PrepareStep(0.05)
		suite.Equal(4, substeps)
		suite.NotNil(globalsData)
	})

	suite.Run("substeps=0 when dt is too small for fixedDt", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(1.0), physics.WithMaxSubsteps(4))
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		substeps, globalsData := suite.p.PrepareStep(0.001)
		suite.Equal(0, substeps)
		suite.Nil(globalsData)
	})

	suite.Run("substeps=4 and globalsData non-nil when dt covers 5 steps but capped at maxSubsteps", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		substeps, globalsData := suite.p.PrepareStep(0.05)
		suite.Equal(4, substeps)
		suite.NotNil(globalsData)
	})

	suite.Run("force drain: force write staged at ExternalForce offset 128", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		rb := physics.NewRigidBody(physics.WithActive(true))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.StagedWriteData()
		rb.ApplyForce([3]float32{1, 0, 0})
		suite.p.PrepareStep(0.05)
		writes := suite.p.StagedWriteData()
		found := false
		for _, w := range writes {
			if w.Binding == 0 && w.Offset == 128 {
				found = true
				break
			}
		}
		suite.True(found)
	})

	suite.Run("torque drain: torque write staged at ExternalTorque offset 144", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		rb := physics.NewRigidBody(physics.WithActive(true))
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		suite.p.StagedWriteData()
		rb.ApplyTorque([3]float32{0, 1, 0})
		suite.p.PrepareStep(0.05)
		writes := suite.p.StagedWriteData()
		found := false
		for _, w := range writes {
			if w.Binding == 0 && w.Offset == 144 {
				found = true
				break
			}
		}
		suite.True(found)
	})

	suite.Run("accumulator clamped when remaining time exceeds fixedDt after maxSubsteps", func() {
		// dt=0.06, fixedDt=0.01, maxSubsteps=4: 4 iters leave accumulator=0.02 > 0.01 → clamp
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		rb := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb, 0)
		substeps, globalsData := suite.p.PrepareStep(0.06)
		suite.Equal(4, substeps)
		suite.NotNil(globalsData)
	})

	suite.Run("nil body slot in loop is skipped without panic", func() {
		suite.p = physics.NewPhysics(physics.WithFixedDt(0.01), physics.WithMaxSubsteps(4))
		rb1 := physics.NewRigidBody()
		rb2 := physics.NewRigidBody()
		suite.p.RegisterBody(1, [3]float32{}, [3]float32{}, rb1, 0)
		suite.p.RegisterBody(2, [3]float32{}, [3]float32{}, rb2, 0)
		suite.p.RemoveBody(1) // bodies[0]=nil, bodies[1]=rb2
		suite.p.StagedWriteData()
		substeps, _ := suite.p.PrepareStep(0.05)
		suite.Equal(4, substeps)
	})
}

// TestCollisionReactionShader loads and preprocesses the real collision-reaction.wgsl
// physics asset through shader.NewShader with the injection map the scene uses,
// verifying the Phase 0 contact model's per-body props buffer (binding 5)
// preprocesses correctly.
func (suite *physicsTest) TestCollisionReactionShader() {
	path := filepath.Join("assets", "collision-reaction.wgsl")

	var s shader.Shader
	suite.Require().NotPanics(func() {
		s = shader.NewShader("collision-reaction", shader.ShaderTypeCompute, path,
			shader.WithInjections(map[string]string{
				"empty_sentinel":             "0xFFFFFFFFu",
				"flag_kinematic":             "4u",
				"slots_per_cell":             "16u",
				"mesh_collider_desc_words":   "8u",
				"bvh_node_words":             "8u",
				"mesh_triangle_words":        "12u",
				"flag_mesh_collider_static":  "1u",
				"flag_mesh_collider_skinned": "2u",
				"mesh_collider_owner_shift":  "8u",
			}),
		)
	})

	suite.Run("compute shader type and source are populated", func() {
		suite.Equal(shader.ShaderTypeCompute, s.ShaderType())
		suite.NotEmpty(s.Source())
	})

	suite.Run("declarations include physics_body on binding 4 as the bodies array", func() {
		d := bindingGroupDecl(s.Declarations(), 4)
		suite.NotNil(d)
		if d != nil {
			suite.Equal(shader.AnnotationArg("bodies"), d.Args[1])
			suite.Equal(shader.AnnotationArgPhysicsBody, declTypeArg(d))
		}
	})

	suite.Run("declarations include physics_body_props on binding 5 as the body_props array", func() {
		d := bindingGroupDecl(s.Declarations(), 5)
		suite.NotNil(d)
		if d != nil {
			suite.Equal(shader.AnnotationArg("body_props"), d.Args[1])
			suite.Equal(shader.AnnotationArgPhysicsBodyProps, declTypeArg(d))
		}
	})

	suite.Run("preprocessed source contains Body and BodyProps storage buffers", func() {
		suite.Contains(s.Source(), "var<storage, read> bodies: array<Body>;")
		suite.Contains(s.Source(), "var<storage, read> body_props: array<BodyProps>;")
		suite.Contains(s.Source(), "struct BodyProps")
	})

	suite.Run("mesh collider owner shift inject key resolves to 8u", func() {
		suite.Contains(s.Source(), "const MESH_COLLIDER_OWNER_SHIFT: u32 = 8u;")
	})
}

// TestMeshColliderSkinShader loads and preprocesses the real mesh-collider-skin.wgsl
// physics asset through shader.NewShader with the injection map the scene uses,
// verifying the injected stride constants are emitted and no literal strides remain.
func (suite *physicsTest) TestMeshColliderSkinShader() {
	path := filepath.Join("assets", "mesh-collider-skin.wgsl")

	var s shader.Shader
	suite.Require().NotPanics(func() {
		s = shader.NewShader("mesh-collider-skin", shader.ShaderTypeCompute, path,
			shader.WithInjections(map[string]string{
				"mesh_collider_desc_words":   "8u",
				"mesh_triangle_words":        "12u",
				"mesh_vertex_skin_words":     "12u",
				"flag_mesh_collider_skinned": "2u",
			}),
		)
	})

	suite.Run("compute shader type and source are populated", func() {
		suite.Equal(shader.ShaderTypeCompute, s.ShaderType())
		suite.NotEmpty(s.Source())
	})

	suite.Run("injected stride constants replace literal index arithmetic", func() {
		src := s.Source()
		suite.Contains(src, "const MESH_COLLIDER_DESC_WORDS: u32 = 8u;")
		suite.Contains(src, "const MESH_TRIANGLE_WORDS: u32 = 12u;")
		suite.Contains(src, "const MESH_VERTEX_SKIN_WORDS: u32 = 12u;")
		suite.Contains(src, "const FLAG_MESH_COLLIDER_SKINNED: u32 = 2u;")
		suite.NotContains(src, "* 8u")
		suite.NotContains(src, "* 12u")
	})
}

// TestMeshColliderRefitShader loads and preprocesses the real mesh-collider-refit.wgsl
// physics asset through shader.NewShader with the injection map the scene uses,
// verifying the injected stride constants are emitted and no literal strides remain.
func (suite *physicsTest) TestMeshColliderRefitShader() {
	path := filepath.Join("assets", "mesh-collider-refit.wgsl")

	var s shader.Shader
	suite.Require().NotPanics(func() {
		s = shader.NewShader("mesh-collider-refit", shader.ShaderTypeCompute, path,
			shader.WithInjections(map[string]string{
				"mesh_collider_desc_words":   "8u",
				"bvh_node_words":             "8u",
				"mesh_triangle_words":        "12u",
				"flag_mesh_collider_skinned": "2u",
			}),
		)
	})

	suite.Run("compute shader type and source are populated", func() {
		suite.Equal(shader.ShaderTypeCompute, s.ShaderType())
		suite.NotEmpty(s.Source())
	})

	suite.Run("injected stride constants replace literal index arithmetic", func() {
		src := s.Source()
		suite.Contains(src, "const MESH_COLLIDER_DESC_WORDS: u32 = 8u;")
		suite.Contains(src, "const BVH_NODE_WORDS: u32 = 8u;")
		suite.Contains(src, "const MESH_TRIANGLE_WORDS: u32 = 12u;")
		suite.Contains(src, "const FLAG_MESH_COLLIDER_SKINNED: u32 = 2u;")
		suite.NotContains(src, "* 8u")
		suite.NotContains(src, "* 12u")
	})
}

func (suite *physicsTest) TestProcessCollisionReadback() {
	suite.Run("decodes deduped sorted events keeping max depth", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(9, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		records := []physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.1, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			{BodyA: 1, BodyB: 0, Depth: 0.3, Point: [3]float32{2, 2, 2}, Normal: [3]float32{0, 1, 0}},
			{BodyA: 2, BodyB: 0, Depth: 0.2, Point: [3]float32{3, 3, 3}, Normal: [3]float32{1, 0, 0}},
		}
		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))

		events := suite.p.TakeCollisionEvents()
		suite.Len(events, 2)
		suite.Equal(uint64(5), events[0].ObjectA)
		suite.Equal(uint64(7), events[0].ObjectB)
		suite.Equal(uint64(5), events[1].ObjectA)
		suite.Equal(uint64(9), events[1].ObjectB)
		suite.InDelta(float64(0.3), float64(events[0].Depth), 1e-6)
		suite.InDelta(float64(2), float64(events[0].Point[0]), 1e-6)
		suite.InDelta(float64(0), float64(events[0].Normal[0]), 1e-6)
		suite.InDelta(float64(1), float64(events[0].Normal[1]), 1e-6)
		suite.InDelta(float64(0), float64(events[0].Normal[2]), 1e-6)
		suite.InDelta(float64(0.2), float64(events[1].Depth), 1e-6)
	})

	suite.Run("TakeCollisionEvents drains once then returns nil", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		records := []physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.1, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}
		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))
		first := suite.p.TakeCollisionEvents()
		suite.Len(first, 1)
		suite.Nil(suite.p.TakeCollisionEvents())
	})
}

func (suite *physicsTest) TestOnCollisionEvent() {
	suite.Run("enter fires on the first contact record", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		suite.Len(got, 1)
		suite.Equal(collision.EventPhaseEnter, got[0].Phase)
		suite.Equal(uint64(5), got[0].Event.ObjectA)
		suite.Equal(uint64(7), got[0].Event.ObjectB)
		suite.InDelta(float64(0.5), float64(got[0].Event.Depth), 1e-6)
	})

	suite.Run("self-pair records are dropped without a notification", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 0, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		suite.Empty(got)
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("no stay notification on a repeated identical readback", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		records := makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		})
		suite.p.ProcessCollisionReadback(records)
		suite.p.ProcessCollisionReadback(records)

		suite.Len(got, 1)
		suite.Equal(collision.EventPhaseEnter, got[0].Phase)
	})

	suite.Run("exit fires on a valid zero count readback with the previous event payload", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))
		suite.p.ProcessCollisionReadback(make([]byte, 16))

		suite.Len(got, 2)
		suite.Equal(collision.EventPhaseExit, got[1].Phase)
		suite.Equal(uint64(5), got[1].Event.ObjectA)
		suite.Equal(uint64(7), got[1].Event.ObjectB)
		suite.InDelta(float64(0.5), float64(got[1].Event.Depth), 1e-6)
	})

	suite.Run("truncated readback leaves previous state intact so no exit fires", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))
		suite.p.ProcessCollisionReadback(make([]byte, 15))

		suite.Len(got, 1)
		suite.Equal(collision.EventPhaseEnter, got[0].Phase)

		suite.p.ProcessCollisionReadback(make([]byte, 16))
		suite.Len(got, 2)
		suite.Equal(collision.EventPhaseExit, got[1].Phase)
	})

	suite.Run("pair is normalized so object a is always less than or equal to object b", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 1, BodyB: 0, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		suite.Len(got, 1)
		suite.Equal(uint64(5), got[0].Event.ObjectA)
		suite.Equal(uint64(7), got[0].Event.ObjectB)
	})

	suite.Run("multiple handlers run in registration order", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var order []int
		suite.p.OnCollisionEvent(func(collision.CollisionNotification) { order = append(order, 1) })
		suite.p.OnCollisionEvent(func(collision.CollisionNotification) { order = append(order, 2) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		suite.Equal([]int{1, 2}, order)
	})

	suite.Run("unsubscribe is idempotent", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		calls := 0
		unsub := suite.p.OnCollisionEvent(func(collision.CollisionNotification) { calls++ })
		unsub()
		unsub()

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		suite.Equal(0, calls)
	})

	suite.Run("unsubscribing from inside a handler is safe and effective", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		calls := 0
		var unsub func()
		unsub = suite.p.OnCollisionEvent(func(collision.CollisionNotification) {
			calls++
			unsub()
		})

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))
		suite.Equal(1, calls)

		suite.p.ProcessCollisionReadback(make([]byte, 16))
		suite.Equal(1, calls)
	})

	suite.Run("a handler may call take collision events without deadlocking", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		suite.p.OnCollisionEvent(func(collision.CollisionNotification) {
			suite.p.TakeCollisionEvents()
		})

		suite.NotPanics(func() {
			suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
				{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			}))
		})
	})

	suite.Run("take collision events behaviour is unchanged with handlers registered", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		suite.p.OnCollisionEvent(func(collision.CollisionNotification) {})

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		events := suite.p.TakeCollisionEvents()
		suite.Len(events, 1)
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("exit fires before enter when a frame drops one pair and adds another", func() {
		suite.p.RegisterBody(10, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(20, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(30, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(40, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(50, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(60, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			{BodyA: 2, BodyB: 3, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			{BodyA: 4, BodyB: 5, Depth: 0.25, Point: [3]float32{2, 2, 2}, Normal: [3]float32{0, 1, 0}},
		}))

		suite.Len(got, 2)
		suite.Equal(collision.EventPhaseExit, got[0].Phase)
		suite.Equal(uint64(30), got[0].Event.ObjectA)
		suite.Equal(uint64(40), got[0].Event.ObjectB)
		suite.Equal(collision.EventPhaseEnter, got[1].Phase)
		suite.Equal(uint64(50), got[1].Event.ObjectA)
		suite.Equal(uint64(60), got[1].Event.ObjectB)
	})

	suite.Run("multiple exits and enters in one frame are each sorted by object a then object b", func() {
		suite.p.RegisterBody(10, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(20, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(30, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(40, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(50, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(60, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(70, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(80, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 6, BodyB: 7, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			{BodyA: 2, BodyB: 3, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 4, BodyB: 5, Depth: 0.25, Point: [3]float32{2, 2, 2}, Normal: [3]float32{0, 1, 0}},
			{BodyA: 0, BodyB: 1, Depth: 0.25, Point: [3]float32{2, 2, 2}, Normal: [3]float32{0, 1, 0}},
		}))

		suite.Len(got, 4)
		suite.Equal(collision.EventPhaseExit, got[0].Phase)
		suite.Equal(uint64(30), got[0].Event.ObjectA)
		suite.Equal(uint64(40), got[0].Event.ObjectB)
		suite.Equal(collision.EventPhaseExit, got[1].Phase)
		suite.Equal(uint64(70), got[1].Event.ObjectA)
		suite.Equal(uint64(80), got[1].Event.ObjectB)
		suite.Equal(collision.EventPhaseEnter, got[2].Phase)
		suite.Equal(uint64(10), got[2].Event.ObjectA)
		suite.Equal(uint64(20), got[2].Event.ObjectB)
		suite.Equal(collision.EventPhaseEnter, got[3].Phase)
		suite.Equal(uint64(50), got[3].Event.ObjectA)
		suite.Equal(uint64(60), got[3].Event.ObjectB)
	})
}

func (suite *physicsTest) TestProcessCollisionReadbackTruncationGuard() {
	suite.Run("truncated readback suppresses exits and carries missing pairs forward", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(9, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(11, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))

		data := makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 2, BodyB: 3, Depth: 0.25, Point: [3]float32{2, 2, 2}, Normal: [3]float32{0, 1, 0}},
		})
		binary.LittleEndian.PutUint32(data[0:4], 100)
		suite.p.ProcessCollisionReadback(data)

		suite.Len(got, 2)
		suite.Equal(collision.EventPhaseEnter, got[1].Phase)
		suite.Equal(uint64(9), got[1].Event.ObjectA)
		suite.Equal(uint64(11), got[1].Event.ObjectB)

		suite.p.ProcessCollisionReadback(make([]byte, 16))

		suite.Len(got, 4)
		suite.Equal(collision.EventPhaseExit, got[2].Phase)
		suite.Equal(uint64(5), got[2].Event.ObjectA)
		suite.Equal(uint64(7), got[2].Event.ObjectB)
		suite.Equal(collision.EventPhaseExit, got[3].Phase)
		suite.Equal(uint64(9), got[3].Event.ObjectA)
		suite.Equal(uint64(11), got[3].Event.ObjectB)
	})

	suite.Run("non-truncated zero count readback still emits exits", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}))
		suite.p.ProcessCollisionReadback(make([]byte, 16))

		suite.Len(got, 2)
		suite.Equal(collision.EventPhaseEnter, got[0].Phase)
		suite.Equal(collision.EventPhaseExit, got[1].Phase)
		suite.Equal(uint64(5), got[1].Event.ObjectA)
		suite.Equal(uint64(7), got[1].Event.ObjectB)
	})
}

func (suite *physicsTest) TestProcessCollisionReadbackExitSortTieBreak() {
	suite.Run("exits sharing the same object a are ordered by object b", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(9, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		var got []collision.CollisionNotification
		suite.p.OnCollisionEvent(func(n collision.CollisionNotification) { got = append(got, n) })

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			{BodyA: 0, BodyB: 2, Depth: 0.25, Point: [3]float32{2, 2, 2}, Normal: [3]float32{0, 1, 0}},
		}))

		suite.p.ProcessCollisionReadback(make([]byte, 16))

		suite.Len(got, 4)
		suite.Equal(collision.EventPhaseExit, got[2].Phase)
		suite.Equal(uint64(5), got[2].Event.ObjectA)
		suite.Equal(uint64(7), got[2].Event.ObjectB)
		suite.Equal(collision.EventPhaseExit, got[3].Phase)
		suite.Equal(uint64(5), got[3].Event.ObjectA)
		suite.Equal(uint64(9), got[3].Event.ObjectB)
	})
}

func (suite *physicsTest) TestProcessCollisionReadbackDropsOldest() {
	suite.Run("queue bounded to cap keeps newest events and drops oldest", func() {
		const bodyCount = 46
		for i := 0; i < bodyCount; i++ {
			suite.p.RegisterBody(uint64(i+1), [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		}

		const cap = 1024
		records := make([]physics.GPUContact, 0, cap+1)
		for a := 0; a < bodyCount; a++ {
			for b := a + 1; b < bodyCount; b++ {
				records = append(records, physics.GPUContact{
					BodyA:  uint32(a),
					BodyB:  uint32(b),
					Depth:  0.1,
					Point:  [3]float32{1, 1, 1},
					Normal: [3]float32{0, 0, 1},
				})
				if len(records) > cap {
					break
				}
			}
			if len(records) > cap {
				break
			}
		}
		suite.Len(records, cap+1)

		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))

		events := suite.p.TakeCollisionEvents()
		suite.Len(events, cap)
		suite.Equal(uint64(1), events[0].ObjectA)
		suite.Equal(uint64(3), events[0].ObjectB)

		droppedPairPresent := false
		for _, ev := range events {
			if ev.ObjectA == 1 && ev.ObjectB == 2 {
				droppedPairPresent = true
			}
		}
		suite.False(droppedPairPresent)

		suite.Nil(suite.p.TakeCollisionEvents())
	})
}

func (suite *physicsTest) TestProcessCollisionReadbackInvalidInput() {
	suite.Run("empty data produces no events", func() {
		suite.NotPanics(func() { suite.p.ProcessCollisionReadback(nil) })
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("data shorter than the 16 byte header produces no events", func() {
		suite.NotPanics(func() { suite.p.ProcessCollisionReadback(make([]byte, 15)) })
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("header count exceeding available records clamps without panic", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		data := makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		})
		binary.LittleEndian.PutUint32(data[0:4], 100)
		suite.NotPanics(func() { suite.p.ProcessCollisionReadback(data) })
		events := suite.p.TakeCollisionEvents()
		suite.Len(events, 1)
	})

	suite.Run("slot pointing at removed body is skipped", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RemoveBody(5)

		records := []physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}
		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("out of range slot is skipped", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		records := []physics.GPUContact{
			{BodyA: 0, BodyB: 42, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}
		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("header count zero produces no events", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.NotPanics(func() { suite.p.ProcessCollisionReadback(make([]byte, 16)) })
		suite.Nil(suite.p.TakeCollisionEvents())
	})

	suite.Run("header count exceeding capacity clamps to capacity", func() {
		p := physics.NewPhysics(physics.WithCollisionRecordCapacity(1))
		p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		data := makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
			{BodyA: 0, BodyB: 1, Depth: 0.25, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		})
		suite.NotPanics(func() { p.ProcessCollisionReadback(data) })
		suite.Len(p.TakeCollisionEvents(), 1)
	})

	suite.Run("slot with object ID zero is skipped", func() {
		suite.p.RegisterBody(0, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		records := []physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}
		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))
		suite.Nil(suite.p.TakeCollisionEvents())
	})
}

func (suite *physicsTest) TestProcessCollisionReadbackSlotReuse() {
	suite.Run("reused slot reports the new object ID", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RemoveBody(5)
		suite.p.RegisterBody(11, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)

		records := []physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.25, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		}
		suite.p.ProcessCollisionReadback(makeCollisionReadbackBuf(records))
		events := suite.p.TakeCollisionEvents()
		suite.Len(events, 1)
		suite.Equal(uint64(7), events[0].ObjectA)
		suite.Equal(uint64(11), events[0].ObjectB)
	})
}

func (suite *physicsTest) TestCollisionRecordCapacity() {
	suite.Run("defaults to 65536", func() {
		suite.Equal(65536, suite.p.CollisionRecordCapacity())
	})

	suite.Run("WithCollisionRecordCapacity positive value sets capacity", func() {
		p := physics.NewPhysics(physics.WithCollisionRecordCapacity(1024))
		suite.Equal(1024, p.CollisionRecordCapacity())
	})

	suite.Run("WithCollisionRecordCapacity zero keeps default", func() {
		p := physics.NewPhysics(physics.WithCollisionRecordCapacity(0))
		suite.Equal(65536, p.CollisionRecordCapacity())
	})

	suite.Run("WithCollisionRecordCapacity negative keeps default", func() {
		p := physics.NewPhysics(physics.WithCollisionRecordCapacity(-1))
		suite.Equal(65536, p.CollisionRecordCapacity())
	})
}

func (suite *physicsTest) TestReadbackFlagFlow() {
	suite.Run("RequestReadback consumed once then flag clears", func() {
		suite.p.RequestReadback()
		suite.True(suite.p.ConsumeReadbackRequest())
		suite.True(suite.p.ReadbackPending())
		suite.False(suite.p.ConsumeReadbackRequest())
	})

	suite.Run("ClearReadbackPending clears pending flag", func() {
		suite.p.RequestReadback()
		suite.p.ConsumeReadbackRequest()
		suite.True(suite.p.ReadbackPending())
		suite.p.ClearReadbackPending()
		suite.False(suite.p.ReadbackPending())
	})
}

func (suite *physicsTest) TestProcessCollisionReadbackConcurrent() {
	suite.Run("concurrent ProcessCollisionReadback and TakeCollisionEvents are race free", func() {
		suite.p.RegisterBody(5, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		suite.p.RegisterBody(7, [3]float32{}, [3]float32{}, physics.NewRigidBody(), 0)
		data := makeCollisionReadbackBuf([]physics.GPUContact{
			{BodyA: 0, BodyB: 1, Depth: 0.5, Point: [3]float32{1, 1, 1}, Normal: [3]float32{0, 0, 1}},
		})

		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			for i := 0; i < 1000; i++ {
				suite.p.ProcessCollisionReadback(data)
			}
		}()
		go func() {
			defer wg.Done()
			for i := 0; i < 1000; i++ {
				suite.p.TakeCollisionEvents()
			}
		}()
		wg.Wait()
	})
}

// bindingWrites filters staged buffer writes to those targeting the given binding,
// preserving their original staging order.
func bindingWrites(writes []bind_group_provider.BufferWrite, binding int) []bind_group_provider.BufferWrite {
	var out []bind_group_provider.BufferWrite
	for _, w := range writes {
		if w.Binding == binding {
			out = append(out, w)
		}
	}
	return out
}

// bindingGroupDecl returns the first group declaration targeting the given binding, or nil.
func bindingGroupDecl(decls []shader.Annotation, binding int) *shader.Annotation {
	for i := range decls {
		if decls[i].Type == shader.AnnotationTypeBindingGroup && decls[i].Binding != nil && *decls[i].Binding == binding {
			return &decls[i]
		}
	}
	return nil
}

// declTypeArg returns the WGSL type key of a group declaration with any array<...> wrapper stripped.
func declTypeArg(decl *shader.Annotation) shader.AnnotationArg {
	typeArg := string(decl.Args[2])
	if stripped, ok := strings.CutPrefix(typeArg, "array<"); ok {
		return shader.AnnotationArg(strings.TrimSuffix(stripped, ">"))
	}
	return shader.AnnotationArg(typeArg)
}

// makeCollisionReadbackBuf builds a collision staging readback payload: a 16-byte
// header whose first 4 bytes hold the u32 record count, followed by the supplied
// GPUContact records laid out at their 48-byte stride.
func makeCollisionReadbackBuf(records []physics.GPUContact) []byte {
	data := make([]byte, 16+len(records)*48)
	binary.LittleEndian.PutUint32(data[0:4], uint32(len(records)))
	for i, rec := range records {
		base := 16 + i*48
		binary.LittleEndian.PutUint32(data[base:base+4], rec.BodyA)
		binary.LittleEndian.PutUint32(data[base+4:base+8], rec.BodyB)
		binary.LittleEndian.PutUint32(data[base+8:base+12], math.Float32bits(rec.Depth))
		binary.LittleEndian.PutUint32(data[base+16:base+20], math.Float32bits(rec.Point[0]))
		binary.LittleEndian.PutUint32(data[base+20:base+24], math.Float32bits(rec.Point[1]))
		binary.LittleEndian.PutUint32(data[base+24:base+28], math.Float32bits(rec.Point[2]))
		binary.LittleEndian.PutUint32(data[base+32:base+36], math.Float32bits(rec.Normal[0]))
		binary.LittleEndian.PutUint32(data[base+36:base+40], math.Float32bits(rec.Normal[1]))
		binary.LittleEndian.PutUint32(data[base+40:base+44], math.Float32bits(rec.Normal[2]))
	}
	return data
}
