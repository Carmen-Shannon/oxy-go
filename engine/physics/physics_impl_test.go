package physics

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
)

type physicsImplTest struct {
	suite.Suite
}

func TestRunPhysicsImplTests(t *testing.T) {
	suite.Run(t, new(physicsImplTest))
}

func (suite *physicsImplTest) SetupSubTest() {}

type stubRigidBody struct {
	common.DelegateImpl[RigidBody]
}

func (s *stubRigidBody) Position() [3]float32                 { return [3]float32{} }
func (s *stubRigidBody) Quaternion() [4]float32               { return [4]float32{} }
func (s *stubRigidBody) Velocity() [3]float32                 { return [3]float32{} }
func (s *stubRigidBody) AngularVelocity() [3]float32          { return [3]float32{} }
func (s *stubRigidBody) Mass() float32                        { return 0 }
func (s *stubRigidBody) InverseMass() float32                 { return 0 }
func (s *stubRigidBody) Bounce() float32                      { return 0 }
func (s *stubRigidBody) Friction() float32                    { return 0 }
func (s *stubRigidBody) RollingResistance() float32           { return 0 }
func (s *stubRigidBody) InverseInertiaTensorBody() [9]float32 { return [9]float32{} }
func (s *stubRigidBody) Active() bool                         { return false }
func (s *stubRigidBody) Static() bool                         { return false }
func (s *stubRigidBody) Kinematic() bool                      { return false }
func (s *stubRigidBody) Particles() []Particle                { return nil }
func (s *stubRigidBody) ParticleRadius() float32              { return 0 }
func (s *stubRigidBody) SurfaceOnly() bool                    { return false }
func (s *stubRigidBody) SetVelocity(_ [3]float32)             {}
func (s *stubRigidBody) SetAngularVelocity(_ [3]float32)      {}
func (s *stubRigidBody) SetMass(_ float32)                    {}
func (s *stubRigidBody) SetInverseMass(_ float32)             {}
func (s *stubRigidBody) SetBounce(_ float32)                  {}
func (s *stubRigidBody) SetFriction(_ float32)                {}
func (s *stubRigidBody) SetRollingResistance(_ float32)       {}
func (s *stubRigidBody) SetActive(_ bool)                     {}
func (s *stubRigidBody) SetStatic(_ bool)                     {}
func (s *stubRigidBody) SetKinematic(_ bool)                  {}
func (s *stubRigidBody) SetParticles(_ []Particle)            {}
func (s *stubRigidBody) SetParticleRadius(_ float32)          {}
func (s *stubRigidBody) SetSurfaceOnly(_ bool)                {}
func (s *stubRigidBody) SetPosition(_ [3]float32)             {}
func (s *stubRigidBody) SetQuaternion(_ [4]float32)           {}
func (s *stubRigidBody) ApplyForce(_ [3]float32)              {}
func (s *stubRigidBody) ApplyTorque(_ [3]float32)             {}

func (suite *physicsImplTest) TestEulerToQuaternion() {
	suite.Run("zero angles returns identity quaternion", func() {
		got := eulerToQuaternion([3]float32{0, 0, 0})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(1.0, got[3], 1e-6)
	})

	suite.Run("90 degrees around X", func() {
		got := eulerToQuaternion([3]float32{math.Pi / 2, 0, 0})
		suite.InDelta(math.Sqrt2/2, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})

	suite.Run("90 degrees around Y", func() {
		got := eulerToQuaternion([3]float32{0, math.Pi / 2, 0})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})

	suite.Run("90 degrees around Z", func() {
		got := eulerToQuaternion([3]float32{0, 0, math.Pi / 2})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})
}

func (suite *physicsImplTest) TestPrepareStepNonRigidBody() {
	suite.Run("stub body skipped and substeps still computed correctly", func() {
		p := NewPhysics(WithFixedDt(0.01), WithMaxSubsteps(4))
		pImpl := p.(*physicsImpl)
		pImpl.bodiesCount = 1
		pImpl.bodies = append(pImpl.bodies, &stubRigidBody{})

		substeps, data := p.PrepareStep(0.05)
		suite.Equal(4, substeps)
		suite.NotNil(data)
	})
}

func (suite *physicsImplTest) TestPipelineKeys() {
	suite.Run("PipelineKeys returns non-nil map", func() {
		p := NewPhysics()
		pImpl := p.(*physicsImpl)
		suite.NotNil(pImpl.PipelineKeys())
	})

	suite.Run("Lifecycle returns initialized lifecycle", func() {
		p := NewPhysics()
		pImpl := p.(*physicsImpl)
		suite.NotNil(pImpl.Lifecycle())
	})

	suite.Run("SetPipelineKey is visible in PipelineKeys", func() {
		p := NewPhysics()
		pImpl := p.(*physicsImpl)
		pImpl.SetPipelineKey("test", "test-pipeline")
		suite.Equal("test-pipeline", pImpl.PipelineKeys()["test"])
	})
}

func (suite *physicsImplTest) TestRegisterMeshCollider() {
	suite.Run("nil model returns an error", func() {
		p := NewPhysics().(*physicsImpl)
		_, err := p.RegisterMeshCollider(nil, colliderIdentityMatrix())
		suite.Error(err)
		suite.Contains(err.Error(), "nil model")
	})

	suite.Run("collider count at capacity returns an error", func() {
		p := NewPhysics().(*physicsImpl)
		p.meshColliderCount = maxMeshColliders
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(staticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.Error(err)
		suite.Contains(err.Error(), "mesh collider capacity exceeded")
	})

	suite.Run("buildMeshCollider errors propagate", func() {
		p := NewPhysics().(*physicsImpl)
		m := meshColliderTestModel(make([]byte, 64), false, nil, 0)
		_, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.Error(err)
		suite.Contains(err.Error(), "no index data")
	})

	suite.Run("skinned collider without bone weights fails to pack", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(skinnedVertexStride, verts, nil, nil), true, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.Error(err)
		suite.Contains(err.Error(), "no bone weights")
	})

	suite.Run("static collider stages descriptor and data writes", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(staticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.NoError(err)
		suite.Equal(0, id)
		suite.Equal(1, p.meshColliderCount)
		suite.Equal(2, len(p.stagedWriteData))
		descWrite := p.stagedWriteData[0]
		dataWrite := p.stagedWriteData[1]
		suite.Equal(p.buffers, descWrite.Provider)
		suite.Equal(p.buffers, dataWrite.Provider)
		suite.Equal(8, descWrite.Binding)
		suite.Equal(8, dataWrite.Binding)
		suite.Equal(uint64(0), descWrite.Offset)
		suite.Equal(32, len(descWrite.Data))
		desc := [8]uint32{}
		for i := range desc {
			desc[i] = binary.LittleEndian.Uint32(descWrite.Data[i*4:])
		}
		suite.Equal(uint32(meshColliderHeaderWords), desc[0])
		suite.Equal(uint32(1), desc[1])
		suite.Equal(uint32(meshColliderFlagStatic), desc[5])
		suite.Equal(uint64(desc[0])*4, dataWrite.Offset)
		suite.Equal([]uint32{1}, p.meshColliderTriCounts)
		suite.Equal([]uint32{1}, p.meshColliderNodeCounts)
		suite.Equal(meshColliderHeaderWords+len(dataWrite.Data)/4, p.colliderWordOffset)
	})

	suite.Run("skinned collider stages descriptor and data writes", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		boneIndices := [][4]uint32{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
		boneWeights := [][4]float32{{1, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(skinnedVertexStride, verts, boneIndices, boneWeights), true, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.NoError(err)
		suite.Equal(0, id)
		suite.Equal(2, len(p.stagedWriteData))
		descWrite := p.stagedWriteData[0]
		desc := [8]uint32{}
		for i := range desc {
			desc[i] = binary.LittleEndian.Uint32(descWrite.Data[i*4:])
		}
		suite.Equal(uint32(meshColliderHeaderWords), desc[0])
		suite.Equal(uint32(meshColliderFlagSkinned), desc[5])
	})

	suite.Run("storage capacity exceeded returns an error", func() {
		p := NewPhysics().(*physicsImpl)
		p.maxMeshColliderWords = meshColliderHeaderWords
		p.colliderWordOffset = meshColliderHeaderWords
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(staticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.Error(err)
		suite.Contains(err.Error(), "storage buffer capacity exceeded")
	})

	suite.Run("successive registrations return incrementing ids", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(staticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id0, err0 := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		id1, err1 := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.NoError(err0)
		suite.NoError(err1)
		suite.Equal(0, id0)
		suite.Equal(1, id1)
		suite.Equal(2, p.meshColliderCount)
		suite.Equal(4, len(p.stagedWriteData))
		suite.Equal(uint64(meshColliderDescWords*4), p.stagedWriteData[2].Offset)
	})
}

func (suite *physicsImplTest) TestMeshColliderSizes() {
	suite.Run("negative id returns not ok", func() {
		p := &physicsImpl{}
		tri, nodes, ok := p.MeshColliderSizes(-1)
		suite.False(ok)
		suite.Equal(uint32(0), tri)
		suite.Equal(uint32(0), nodes)
	})

	suite.Run("out-of-range id returns not ok", func() {
		p := &physicsImpl{}
		tri, nodes, ok := p.MeshColliderSizes(0)
		suite.False(ok)
		suite.Equal(uint32(0), tri)
		suite.Equal(uint32(0), nodes)
	})

	suite.Run("valid id returns stored counts", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(staticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, colliderIdentityMatrix())
		suite.NoError(err)
		tri, nodes, ok := p.MeshColliderSizes(id)
		suite.True(ok)
		suite.Equal(uint32(1), tri)
		suite.Equal(uint32(1), nodes)
	})
}

func (suite *physicsImplTest) TestMaxMeshColliderWords() {
	suite.Run("returns the default capacity", func() {
		p := NewPhysics().(*physicsImpl)
		suite.Equal(1<<20, p.MaxMeshColliderWords())
	})
}
