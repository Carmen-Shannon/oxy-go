package physics

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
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
func (s *stubRigidBody) MeshCollider() bool                   { return false }
func (s *stubRigidBody) Snapshot() map[string]any             { return map[string]any{} }

func (suite *physicsImplTest) TestEulerToQuaternion() {
	suite.Run("zero angles returns identity quaternion", func() {
		got := common.EulerToQuaternion([3]float32{0, 0, 0})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(1.0, got[3], 1e-6)
	})

	suite.Run("90 degrees around X", func() {
		got := common.EulerToQuaternion([3]float32{math.Pi / 2, 0, 0})
		suite.InDelta(math.Sqrt2/2, got[0], 1e-6)
		suite.InDelta(0.0, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})

	suite.Run("90 degrees around Y", func() {
		got := common.EulerToQuaternion([3]float32{0, math.Pi / 2, 0})
		suite.InDelta(0.0, got[0], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[1], 1e-6)
		suite.InDelta(0.0, got[2], 1e-6)
		suite.InDelta(math.Sqrt2/2, got[3], 1e-6)
	})

	suite.Run("90 degrees around Z", func() {
		got := common.EulerToQuaternion([3]float32{0, 0, math.Pi / 2})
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
		_, err := p.RegisterMeshCollider(nil, common.Identity4(), 0)
		suite.Error(err)
		suite.Contains(err.Error(), "nil model")
	})

	suite.Run("negative owner body index returns an error without registering", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, common.Identity4(), -1)
		suite.Error(err)
		suite.Contains(err.Error(), "owner body index must be non-negative")
		suite.Equal(0, id)
		suite.Equal(0, p.meshColliderCount)
		suite.Empty(p.meshColliderOwners)
		suite.Empty(p.stagedWriteData)
	})

	suite.Run("collider count at capacity returns an error", func() {
		p := NewPhysics().(*physicsImpl)
		p.meshColliderCount = defaultMaxMeshColliders
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.Error(err)
		suite.Contains(err.Error(), "mesh collider capacity exceeded")
	})

	suite.Run("buildMeshCollider errors propagate", func() {
		p := NewPhysics().(*physicsImpl)
		m := meshColliderTestModel(make([]byte, 64), false, nil, 0)
		_, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.Error(err)
		suite.Contains(err.Error(), "no index data")
	})

	suite.Run("skinned collider without bone weights fails to pack", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.SkinnedVertexStride, verts, nil, nil), true, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.Error(err)
		suite.Contains(err.Error(), "no bone weights")
	})

	suite.Run("static collider stages descriptor and data writes", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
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
		desc := [MeshColliderDescWords]uint32{}
		for i := range desc {
			desc[i] = binary.LittleEndian.Uint32(descWrite.Data[i*4:])
		}
		suite.Equal(uint32(defaultMaxMeshColliders*MeshColliderDescWords), desc[0])
		suite.Equal(uint32(1), desc[1])
		suite.Equal(uint32(MeshColliderFlagStatic), desc[5])
		suite.Equal(uint64(desc[0])*4, dataWrite.Offset)
		suite.Equal([]uint32{1}, p.meshColliderTriCounts)
		suite.Equal([]uint32{1}, p.meshColliderNodeCounts)
		suite.Equal(defaultMaxMeshColliders*MeshColliderDescWords+len(dataWrite.Data)/4, p.colliderWordOffset)
	})

	suite.Run("skinned collider stages descriptor and data writes", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		boneIndices := [][4]uint32{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
		boneWeights := [][4]float32{{1, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.SkinnedVertexStride, verts, boneIndices, boneWeights), true, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.NoError(err)
		suite.Equal(0, id)
		suite.Equal(2, len(p.stagedWriteData))
		descWrite := p.stagedWriteData[0]
		desc := [MeshColliderDescWords]uint32{}
		for i := range desc {
			desc[i] = binary.LittleEndian.Uint32(descWrite.Data[i*4:])
		}
		suite.Equal(uint32(defaultMaxMeshColliders*MeshColliderDescWords), desc[0])
		suite.Equal(uint32(MeshColliderFlagSkinned), desc[5])
	})

	suite.Run("non-zero owner body index propagates into the staged descriptor and owner map", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, common.Identity4(), 5)
		suite.NoError(err)
		suite.Equal(0, id)
		suite.Equal(2, len(p.stagedWriteData))
		descWrite := p.stagedWriteData[0]
		suite.Equal(8, descWrite.Binding)
		suite.Equal(uint64(0), descWrite.Offset)
		desc := [MeshColliderDescWords]uint32{}
		for i := range desc {
			desc[i] = binary.LittleEndian.Uint32(descWrite.Data[i*4:])
		}
		suite.Equal(uint32(5), desc[5]>>8)
		suite.Equal(uint32(MeshColliderFlagStatic), desc[5]&3)
		suite.Equal(5, p.meshColliderOwners[id])
	})

	suite.Run("storage capacity exceeded returns an error", func() {
		p := NewPhysics().(*physicsImpl)
		p.maxMeshColliderWords = defaultMaxMeshColliders * MeshColliderDescWords
		p.colliderWordOffset = defaultMaxMeshColliders * MeshColliderDescWords
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		_, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.Error(err)
		suite.Contains(err.Error(), "storage buffer capacity exceeded")
	})

	suite.Run("successive registrations return incrementing ids", func() {
		p := NewPhysics().(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id0, err0 := p.RegisterMeshCollider(m, common.Identity4(), 0)
		id1, err1 := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.NoError(err0)
		suite.NoError(err1)
		suite.Equal(0, id0)
		suite.Equal(1, id1)
		suite.Equal(2, p.meshColliderCount)
		suite.Equal(4, len(p.stagedWriteData))
		suite.Equal(uint64(MeshColliderDescWords*4), p.stagedWriteData[2].Offset)
	})

	suite.Run("configured collider capacity is respected", func() {
		p := NewPhysics(WithMaxMeshColliders(2)).(*physicsImpl)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id0, err0 := p.RegisterMeshCollider(m, common.Identity4(), 0)
		id1, err1 := p.RegisterMeshCollider(m, common.Identity4(), 0)
		_, err2 := p.RegisterMeshCollider(m, common.Identity4(), 0)
		suite.NoError(err0)
		suite.NoError(err1)
		suite.Equal(0, id0)
		suite.Equal(1, id1)
		suite.Equal(2, p.meshColliderCount)
		suite.Error(err2)
		suite.Contains(err2.Error(), "mesh collider capacity exceeded")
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
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		id, err := p.RegisterMeshCollider(m, common.Identity4(), 0)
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

func (suite *physicsImplTest) TestMaxMeshColliders() {
	suite.Run("returns the default capacity", func() {
		p := NewPhysics().(*physicsImpl)
		suite.Equal(defaultMaxMeshColliders, p.MaxMeshColliders())
	})

	suite.Run("returns the configured capacity", func() {
		p := NewPhysics(WithMaxMeshColliders(32)).(*physicsImpl)
		suite.Equal(32, p.MaxMeshColliders())
	})
}

func (suite *physicsImplTest) TestSnapshot() {
	suite.Run("exposes authored scalar settings gravity and boundaries", func() {
		p := NewPhysics(
			WithFixedDt(0.01),
			WithMaxSubsteps(8),
			WithMaxBodies(10),
			WithMaxParticles(100),
			WithMaxGridCells(1000),
			WithMaxMeshColliderWords(1<<18),
			WithMaxMeshColliders(32),
			WithSpringCoeff(2),
			WithDampingCoeff(0.2),
			WithShearCoeff(0.7),
			WithGravity([3]float32{0, -5, 0}),
			WithBoundaryPlanes([][6]float32{{0, 1, 0, 5, -10, 10}, {0, 0, 1, 7, -5, 5}}),
		).(*physicsImpl)

		snap := p.Snapshot()
		suite.InDelta(float32(0.01), snap["fixedDt"].(float32), 1e-6)
		suite.Equal(8, snap["maxSubsteps"])
		suite.Equal(10, snap["maxBodies"])
		suite.Equal(100, snap["maxParticles"])
		suite.Equal(1000, snap["maxGridCells"])
		suite.Equal(1<<18, snap["maxMeshColliderWords"])
		suite.Equal(32, snap["maxMeshColliders"])
		suite.InDelta(float32(2), snap["springCoeff"].(float32), 1e-6)
		suite.InDelta(float32(0.2), snap["dampingCoeff"].(float32), 1e-6)
		suite.InDelta(float32(0.7), snap["shearCoeff"].(float32), 1e-6)
		suite.Equal([3]float32{0, -5, 0}, snap["gravity"])
		suite.Equal([][6]float32{{0, 1, 0, 5, -10, 10}, {0, 0, 1, 7, -5, 5}}, snap["boundaryPlanes"])
		suite.Equal(uint32(16), snap["slotsPerCell"])
		suite.Equal(uint32(0xFFFFFF), snap["bodyIdxMask"])
	})

	suite.Run("default boundary count produces an empty boundary slice", func() {
		p := NewPhysics().(*physicsImpl)
		snap := p.Snapshot()
		suite.Empty(snap["boundaryPlanes"])
	})
}

func (suite *physicsImplTest) TestRemoveBodyMeshColliderDeactivation() {
	suite.Run("body owning a mesh collider stages a zero flags write and marks the owner removed", func() {
		p := NewPhysics().(*physicsImpl)
		bodyIndex := p.RegisterBody(1, [3]float32{}, [3]float32{}, NewRigidBody(), 0)
		verts := [][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
		m := meshColliderTestModel(meshColliderVertexBuffer(model.StaticVertexStride, verts, nil, nil), false, meshColliderIndexBuffer(0, 1, 2), 3)
		colliderID, err := p.RegisterMeshCollider(m, common.Identity4(), bodyIndex)
		suite.NoError(err)
		suite.Equal(0, colliderID)
		suite.Equal(bodyIndex, p.meshColliderOwners[colliderID])

		p.StagedWriteData()

		p.RemoveBody(1)

		flagsIdx := -1
		for i := range p.stagedWriteData {
			if p.stagedWriteData[i].Binding == 8 {
				flagsIdx = i
			}
		}
		suite.NotEqual(-1, flagsIdx)
		suite.Equal(uint64(colliderID)*MeshColliderDescWords*4+5*4, p.stagedWriteData[flagsIdx].Offset)
		suite.Equal([]byte{0, 0, 0, 0}, p.stagedWriteData[flagsIdx].Data)
		suite.Equal(-1, p.meshColliderOwners[colliderID])
	})

	suite.Run("body with no owned mesh colliders stages no collider flags write", func() {
		p := NewPhysics().(*physicsImpl)
		p.RegisterBody(1, [3]float32{}, [3]float32{}, NewRigidBody(), 0)
		p.StagedWriteData()

		p.RemoveBody(1)

		for _, w := range p.stagedWriteData {
			suite.NotEqual(8, w.Binding)
		}
		suite.Len(p.stagedWriteData, 2)
	})
}
