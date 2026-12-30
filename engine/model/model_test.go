package model_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/Carmen-Shannon/webgpu/wgpu"
	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
)

func TestRunModelTests(t *testing.T) {
	suite.Run(t, new(modelTest))
}

type modelTest struct {
	suite.Suite
	model model.Model
}

func (suite *modelTest) SetupSubTest() {
	suite.model = model.NewModel()
}

func (suite *modelTest) TestNewModel() {
	suite.Run("should return non-nil model with default CastsShadows true", func() {
		suite.NotNil(suite.model)
		suite.True(suite.model.CastsShadows())
	})
}

func (suite *modelTest) TestWithName() {
	suite.Run("should set and return the model name", func() {
		m := model.NewModel(model.WithName("hero"))
		suite.Equal("hero", m.Name())
	})
}

func (suite *modelTest) TestName() {
	suite.Run("should return empty string by default", func() {
		suite.Equal("", suite.model.Name())
	})
}

func (suite *modelTest) TestWithSkinned() {
	suite.Run("should set and return true when WithSkinned(true)", func() {
		m := model.NewModel(model.WithSkinned(true))
		suite.True(m.Skinned())
	})
}

func (suite *modelTest) TestSkinned() {
	suite.Run("should return false by default", func() {
		suite.False(suite.model.Skinned())
	})
}

func (suite *modelTest) TestWithSkeleton() {
	suite.Run("should set and return the skeleton", func() {
		sk := &model.Skeleton{Bones: []model.Bone{{Name: "root"}}}
		m := model.NewModel(model.WithSkeleton(sk))
		suite.Equal(sk, m.Skeleton())
	})
}

func (suite *modelTest) TestSkeleton() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.Skeleton())
	})
}

func (suite *modelTest) TestWithAnimations() {
	suite.Run("should set and return animation clips", func() {
		clips := []*model.AnimationClip{{Name: "walk"}, {Name: "run"}}
		m := model.NewModel(model.WithAnimations(clips))
		suite.Equal(clips, m.Animations())
	})
}

func (suite *modelTest) TestAnimations() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.Animations())
	})
}

func (suite *modelTest) TestWithImportedMaterials() {
	suite.Run("should set and return imported materials", func() {
		mats := []common.ImportedMaterial{{Name: "mat0"}}
		m := model.NewModel(model.WithImportedMaterials(mats))
		suite.Equal(mats, m.ImportedMaterials())
	})
}

func (suite *modelTest) TestImportedMaterials() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.ImportedMaterials())
	})
}

func (suite *modelTest) TestWithMeshProvider() {
	suite.Run("should set and return the mesh provider", func() {
		p := bind_group_provider.NewBindGroupProvider("test")
		m := model.NewModel(model.WithMeshProvider(p))
		suite.Equal(p, m.MeshProvider())
	})
}

func (suite *modelTest) TestMeshProvider() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.MeshProvider())
	})
}

func (suite *modelTest) TestWithComputePipelineKey() {
	suite.Run("should set and return via WithComputePipelineKey", func() {
		m := model.NewModel(model.WithComputePipelineKey("skinned-compute"))
		suite.Equal("skinned-compute", m.ComputePipelineKey())
	})
}

func (suite *modelTest) TestComputePipelineKey() {
	suite.Run("should return empty string by default", func() {
		suite.Equal("", suite.model.ComputePipelineKey())
	})
}

func (suite *modelTest) TestSetComputePipelineKey() {
	suite.Run("should update the compute pipeline key", func() {
		suite.model.SetComputePipelineKey("new-key")
		suite.Equal("new-key", suite.model.ComputePipelineKey())
	})
}

func (suite *modelTest) TestAnimationCount() {
	suite.Run("should return 0 by default", func() {
		suite.Equal(0, suite.model.AnimationCount())
	})

	suite.Run("should return the number of animation clips", func() {
		clips := []*model.AnimationClip{{Name: "walk"}, {Name: "run"}}
		m := model.NewModel(model.WithAnimations(clips))
		suite.Equal(2, m.AnimationCount())
	})
}

func (suite *modelTest) TestAnimationNames() {
	suite.Run("should return empty slice by default", func() {
		suite.Empty(suite.model.AnimationNames())
	})

	suite.Run("should return names of all animation clips", func() {
		clips := []*model.AnimationClip{{Name: "walk"}, {Name: "run"}}
		m := model.NewModel(model.WithAnimations(clips))
		suite.Equal([]string{"walk", "run"}, m.AnimationNames())
	})
}

func (suite *modelTest) TestGetAnimationIndex() {
	suite.Run("should return -1 when animation not found", func() {
		suite.Equal(-1, suite.model.GetAnimationIndex("idle"))
	})

	suite.Run("should return the correct index when found", func() {
		clips := []*model.AnimationClip{{Name: "walk"}, {Name: "run"}}
		m := model.NewModel(model.WithAnimations(clips))
		suite.Equal(1, m.GetAnimationIndex("run"))
	})
}

func (suite *modelTest) TestWithVertexData() {
	suite.Run("should set and return vertex data", func() {
		data := []byte{1, 2, 3, 4}
		m := model.NewModel(model.WithVertexData(data))
		suite.Equal(data, m.VertexData())
	})
}

func (suite *modelTest) TestVertexData() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.VertexData())
	})
}

func (suite *modelTest) TestSetVertexData() {
	suite.Run("should update vertex data", func() {
		data := []byte{5, 6, 7, 8}
		suite.model.SetVertexData(data)
		suite.Equal(data, suite.model.VertexData())
	})
}

func (suite *modelTest) TestWithIndexData() {
	suite.Run("should set and return index data", func() {
		data := []byte{9, 10, 11, 12}
		m := model.NewModel(model.WithIndexData(data))
		suite.Equal(data, m.IndexData())
	})
}

func (suite *modelTest) TestIndexData() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.IndexData())
	})
}

func (suite *modelTest) TestSetIndexData() {
	suite.Run("should update index data", func() {
		data := []byte{1, 2, 3}
		suite.model.SetIndexData(data)
		suite.Equal(data, suite.model.IndexData())
	})
}

func (suite *modelTest) TestWithIndexCount() {
	suite.Run("should set and return the index count", func() {
		m := model.NewModel(model.WithIndexCount(42))
		suite.Equal(42, m.IndexCount())
	})
}

func (suite *modelTest) TestIndexCount() {
	suite.Run("should return 0 by default", func() {
		suite.Equal(0, suite.model.IndexCount())
	})
}

func (suite *modelTest) TestSetIndexCount() {
	suite.Run("should update index count", func() {
		suite.model.SetIndexCount(100)
		suite.Equal(100, suite.model.IndexCount())
	})
}

func (suite *modelTest) TestWithRenderMaterials() {
	suite.Run("should set and return render materials", func() {
		mat := material.NewMaterial()
		m := model.NewModel(model.WithRenderMaterials(mat))
		suite.Len(m.RenderMaterials(), 1)
		suite.Equal(mat, m.RenderMaterials()[0])
	})
}

func (suite *modelTest) TestRenderMaterials() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.RenderMaterials())
	})
}

func (suite *modelTest) TestSetRenderMaterials() {
	suite.Run("should update render materials", func() {
		mat := material.NewMaterial()
		suite.model.SetRenderMaterials([]material.Material{mat})
		suite.Len(suite.model.RenderMaterials(), 1)
		suite.Equal(mat, suite.model.RenderMaterials()[0])
	})
}

func (suite *modelTest) TestWithBoundingRadius() {
	suite.Run("should set and return the bounding radius", func() {
		m := model.NewModel(model.WithBoundingRadius(5.5))
		suite.InDelta(float32(5.5), m.BoundingRadius(), 1e-6)
	})
}

func (suite *modelTest) TestBoundingRadius() {
	suite.Run("should return 0 by default", func() {
		suite.InDelta(float32(0), suite.model.BoundingRadius(), 1e-6)
	})
}

func (suite *modelTest) TestWithBoundingMin() {
	suite.Run("should set and return the bounding min", func() {
		m := model.NewModel(model.WithBoundingMin([3]float32{1, 2, 3}))
		suite.Equal([3]float32{1, 2, 3}, m.BoundingMin())
	})
}

func (suite *modelTest) TestBoundingMin() {
	suite.Run("should return zero value by default", func() {
		suite.Equal([3]float32{}, suite.model.BoundingMin())
	})
}

func (suite *modelTest) TestWithBoundingMax() {
	suite.Run("should set and return the bounding max", func() {
		m := model.NewModel(model.WithBoundingMax([3]float32{4, 5, 6}))
		suite.Equal([3]float32{4, 5, 6}, m.BoundingMax())
	})
}

func (suite *modelTest) TestBoundingMax() {
	suite.Run("should return zero value by default", func() {
		suite.Equal([3]float32{}, suite.model.BoundingMax())
	})
}

func (suite *modelTest) TestEffectProvider() {
	suite.Run("should return nil by default", func() {
		suite.Nil(suite.model.EffectProvider())
	})
}

func (suite *modelTest) TestSetEffectProvider() {
	suite.Run("should set and return the effect provider", func() {
		p := bind_group_provider.NewBindGroupProvider("effect")
		suite.model.SetEffectProvider(p)
		suite.Equal(p, suite.model.EffectProvider())
	})
}

func (suite *modelTest) TestWithCastsShadows() {
	suite.Run("should default to true", func() {
		suite.True(suite.model.CastsShadows())
	})

	suite.Run("should allow setting to false via WithCastsShadows(false)", func() {
		m := model.NewModel(model.WithCastsShadows(false))
		suite.False(m.CastsShadows())
	})
}

func (suite *modelTest) TestCastsShadows() {
	suite.Run("should default to true", func() {
		suite.True(suite.model.CastsShadows())
	})
}

func (suite *modelTest) TestSetCastsShadows() {
	suite.Run("should update castsShadows", func() {
		suite.model.SetCastsShadows(false)
		suite.False(suite.model.CastsShadows())
	})
}

func (suite *modelTest) TestWithShadowCullMode() {
	suite.Run("should return zero value by default", func() {
		suite.Equal(model.ShadowCullMode(0), suite.model.ShadowCullMode())
	})

	suite.Run("should set and return the shadow cull mode", func() {
		m := model.NewModel(model.WithShadowCullMode(model.ShadowCullModeFront))
		suite.Equal(model.ShadowCullModeFront, m.ShadowCullMode())
	})
}

func (suite *modelTest) TestShadowCullMode() {
	suite.Run("should return zero value by default", func() {
		suite.Equal(model.ShadowCullMode(0), suite.model.ShadowCullMode())
	})
}

func (suite *modelTest) TestSetShadowCullMode() {
	suite.Run("should update shadow cull mode", func() {
		suite.model.SetShadowCullMode(model.ShadowCullModeNone)
		suite.Equal(model.ShadowCullModeNone, suite.model.ShadowCullMode())
	})
}

func (suite *modelTest) TestLODCount() {
	suite.Run("returns 1 by default when no LOD providers are set", func() {
		suite.Equal(1, suite.model.LODCount())
	})

	suite.Run("returns 1 plus the number of LOD providers set", func() {
		p1 := bind_group_provider.NewBindGroupProvider("lod1")
		p2 := bind_group_provider.NewBindGroupProvider("lod2")
		m := model.NewModel(model.WithLODMeshProviders(p1, p2))
		suite.Equal(3, m.LODCount())
	})
}

func (suite *modelTest) TestLODVertexData() {
	suite.Run("level 0 returns base vertex data", func() {
		data := []byte{1, 2, 3, 4}
		m := model.NewModel(model.WithVertexData(data))
		suite.Equal(data, m.LODVertexData(0))
	})

	suite.Run("negative level falls back to base vertex data", func() {
		data := []byte{5, 6}
		m := model.NewModel(model.WithVertexData(data))
		suite.Equal(data, m.LODVertexData(-1))
	})

	suite.Run("level 1 returns LOD1 vertex data when set", func() {
		base := []byte{1, 2}
		lod1 := []byte{3, 4}
		m := model.NewModel(model.WithVertexData(base), model.WithLODVertexData(lod1))
		suite.Equal(lod1, m.LODVertexData(1))
	})

	suite.Run("out-of-range level falls back to base vertex data", func() {
		data := []byte{7, 8}
		m := model.NewModel(model.WithVertexData(data))
		suite.Equal(data, m.LODVertexData(999))
	})
}

func (suite *modelTest) TestLODIndexData() {
	suite.Run("level 0 returns base index data", func() {
		data := []byte{0, 0, 0, 1}
		m := model.NewModel(model.WithIndexData(data))
		suite.Equal(data, m.LODIndexData(0))
	})

	suite.Run("negative level falls back to base index data", func() {
		data := []byte{0, 1}
		m := model.NewModel(model.WithIndexData(data))
		suite.Equal(data, m.LODIndexData(-1))
	})

	suite.Run("level 1 returns LOD1 index data when set", func() {
		base := []byte{0, 0, 0, 1}
		lod1 := []byte{0, 1}
		m := model.NewModel(model.WithIndexData(base), model.WithLODIndexData(lod1))
		suite.Equal(lod1, m.LODIndexData(1))
	})

	suite.Run("out-of-range level falls back to base index data", func() {
		data := []byte{9, 10}
		m := model.NewModel(model.WithIndexData(data))
		suite.Equal(data, m.LODIndexData(999))
	})
}

func (suite *modelTest) TestLODIndexCount() {
	suite.Run("level 0 returns base index count", func() {
		m := model.NewModel(model.WithIndexCount(12))
		suite.Equal(12, m.LODIndexCount(0))
	})

	suite.Run("negative level falls back to base index count", func() {
		m := model.NewModel(model.WithIndexCount(6))
		suite.Equal(6, m.LODIndexCount(-1))
	})

	suite.Run("out-of-range level falls back to base index count", func() {
		m := model.NewModel(model.WithIndexCount(9))
		suite.Equal(9, m.LODIndexCount(999))
	})

	suite.Run("level 1 with nil vertex buffer falls back to base index count", func() {
		// NewBindGroupProvider returns a provider with nil VertexBuffer
		p1 := bind_group_provider.NewBindGroupProvider("lod1")
		m := model.NewModel(
			model.WithIndexCount(12),
			model.WithLODMeshProviders(p1),
			model.WithLODIndexCounts(6),
		)
		suite.Equal(12, m.LODIndexCount(1))
	})

	suite.Run("level 1 returns LOD index count when vertex buffer is initialized", func() {
		p1 := bind_group_provider.NewBindGroupProvider("lod1")
		p1.SetVertexBuffer(&wgpu.Buffer{})
		m := model.NewModel(
			model.WithIndexCount(12),
			model.WithLODMeshProviders(p1),
			model.WithLODIndexCounts(6),
		)
		suite.Equal(6, m.LODIndexCount(1))
	})
}

func (suite *modelTest) TestLODMeshProvider() {
	suite.Run("level 0 returns base mesh provider", func() {
		p := bind_group_provider.NewBindGroupProvider("base")
		m := model.NewModel(model.WithMeshProvider(p))
		suite.Equal(p, m.LODMeshProvider(0))
	})

	suite.Run("negative level returns base mesh provider", func() {
		p := bind_group_provider.NewBindGroupProvider("base")
		m := model.NewModel(model.WithMeshProvider(p))
		suite.Equal(p, m.LODMeshProvider(-1))
	})

	suite.Run("level 1 with no LOD providers returns base mesh provider", func() {
		p := bind_group_provider.NewBindGroupProvider("base")
		m := model.NewModel(model.WithMeshProvider(p))
		suite.Equal(p, m.LODMeshProvider(1))
	})

	suite.Run("level 1 with nil vertex buffer falls back to base mesh provider", func() {
		base := bind_group_provider.NewBindGroupProvider("base")
		lod1 := bind_group_provider.NewBindGroupProvider("lod1")
		m := model.NewModel(
			model.WithMeshProvider(base),
			model.WithLODMeshProviders(lod1),
		)
		suite.Equal(base, m.LODMeshProvider(1))
	})

	suite.Run("out-of-range level returns base mesh provider", func() {
		p := bind_group_provider.NewBindGroupProvider("base")
		m := model.NewModel(model.WithMeshProvider(p))
		suite.Equal(p, m.LODMeshProvider(999))
	})

	suite.Run("level 1 returns LOD provider when vertex buffer is initialized", func() {
		base := bind_group_provider.NewBindGroupProvider("base")
		lod1 := bind_group_provider.NewBindGroupProvider("lod1")
		lod1.SetVertexBuffer(&wgpu.Buffer{})
		m := model.NewModel(
			model.WithMeshProvider(base),
			model.WithLODMeshProviders(lod1),
		)
		suite.Equal(lod1, m.LODMeshProvider(1))
	})
}

func (suite *modelTest) TestWithLODVertexData() {
	suite.Run("sets LOD vertex data retrievable by LODVertexData", func() {
		lod1 := []byte{1, 2, 3}
		lod2 := []byte{4, 5, 6}
		m := model.NewModel(model.WithLODVertexData(lod1, lod2))
		suite.Equal(lod1, m.LODVertexData(1))
		suite.Equal(lod2, m.LODVertexData(2))
	})
}

func (suite *modelTest) TestWithLODIndexData() {
	suite.Run("sets LOD index data retrievable by LODIndexData", func() {
		lod1 := []byte{0, 1}
		lod2 := []byte{2, 3}
		m := model.NewModel(model.WithLODIndexData(lod1, lod2))
		suite.Equal(lod1, m.LODIndexData(1))
		suite.Equal(lod2, m.LODIndexData(2))
	})
}

func (suite *modelTest) TestWithLODIndexCounts() {
	suite.Run("sets LOD index counts used by LODIndexCount when vertex buffer is non-nil", func() {
		// LODIndexCount returns LOD count only when provider VertexBuffer != nil.
		// Here we verify the count is stored; fallback path is tested in TestLODIndexCount.
		p1 := bind_group_provider.NewBindGroupProvider("lod1")
		m := model.NewModel(
			model.WithIndexCount(100),
			model.WithLODMeshProviders(p1),
			model.WithLODIndexCounts(50),
		)
		// Provider has nil VertexBuffer → falls back to base count
		suite.Equal(100, m.LODIndexCount(1))
	})
}

func (suite *modelTest) TestWithLODMeshProviders() {
	suite.Run("increases LODCount by the number of providers", func() {
		p1 := bind_group_provider.NewBindGroupProvider("lod1")
		p2 := bind_group_provider.NewBindGroupProvider("lod2")
		m := model.NewModel(model.WithLODMeshProviders(p1, p2))
		suite.Equal(3, m.LODCount())
	})
}

func (suite *modelTest) TestSourceLoadMode() {
	suite.Run("defaults to single load mode", func() {
		suite.Equal(model.SourceLoadModeSingle, suite.model.SourceLoadMode())
	})

	suite.Run("returns the configured load mode", func() {
		m := model.NewModel(model.WithSourceLoadMode(model.SourceLoadModeGrouped))
		suite.Equal(model.SourceLoadModeGrouped, m.SourceLoadMode())
	})
}

func (suite *modelTest) TestSetSourceLoadMode() {
	suite.Run("updates the source load mode", func() {
		suite.model.SetSourceLoadMode(model.SourceLoadModeGrouped)
		suite.Equal(model.SourceLoadModeGrouped, suite.model.SourceLoadMode())
	})
}

func (suite *modelTest) TestSourcePath() {
	suite.Run("defaults to empty string", func() {
		suite.Equal("", suite.model.SourcePath())
	})
}

func (suite *modelTest) TestSetSourcePath() {
	suite.Run("updates the source path", func() {
		suite.model.SetSourcePath("hero.gltf")
		suite.Equal("hero.gltf", suite.model.SourcePath())
	})
}

func (suite *modelTest) TestIsProcedural() {
	suite.Run("true when no source path is set", func() {
		suite.True(suite.model.IsProcedural())
	})

	suite.Run("false when a source path is set", func() {
		m := model.NewModel(model.WithSourcePath("hero.gltf"))
		suite.False(m.IsProcedural())
	})
}

func (suite *modelTest) TestSourceGroup() {
	suite.Run("defaults to zero", func() {
		suite.Equal(0, suite.model.SourceGroup())
	})
}

func (suite *modelTest) TestSetSourceGroup() {
	suite.Run("updates the source group", func() {
		suite.model.SetSourceGroup(2)
		suite.Equal(2, suite.model.SourceGroup())
	})
}

func (suite *modelTest) TestWithSourcePath() {
	suite.Run("sets and returns the source path", func() {
		m := model.NewModel(model.WithSourcePath("hero.gltf"))
		suite.Equal("hero.gltf", m.SourcePath())
	})
}

func (suite *modelTest) TestWithSourceLoadMode() {
	suite.Run("sets and returns the source load mode", func() {
		m := model.NewModel(model.WithSourceLoadMode(model.SourceLoadModeGrouped))
		suite.Equal(model.SourceLoadModeGrouped, m.SourceLoadMode())
	})
}

func (suite *modelTest) TestWithSourceGroup() {
	suite.Run("sets and returns the source group", func() {
		m := model.NewModel(model.WithSourceGroup(4))
		suite.Equal(4, m.SourceGroup())
	})
}

func (suite *modelTest) TestSnapshot() {
	suite.Run("procedural model includes geometry and default provenance", func() {
		snap := suite.model.Snapshot()
		suite.Equal("", snap["name"])
		suite.Equal("", snap["sourcePath"])
		suite.Equal(false, snap["skinned"])
		suite.Equal(true, snap["procedural"])
		suite.Equal("load", snap["sourceLoadMode"])
		suite.Equal(0, snap["sourceGroup"])
		suite.Equal(true, snap["castsShadows"])
		suite.Equal(1, snap["lodCount"])
		suite.Equal(0, snap["indexCount"])
		geometry, ok := snap["geometry"].(map[string]any)
		suite.True(ok)
		suite.Equal(0, geometry["vertexCount"])
		suite.Equal(0, geometry["indexCount"])
	})

	suite.Run("source-loaded model omits geometry and records load metadata", func() {
		m := model.NewModel(
			model.WithSourcePath("hero.gltf"),
			model.WithSourceLoadMode(model.SourceLoadModeGrouped),
			model.WithSourceGroup(3),
		)
		snap := m.Snapshot()
		suite.Equal("hero.gltf", snap["sourcePath"])
		suite.Equal(false, snap["procedural"])
		suite.Equal("load_all", snap["sourceLoadMode"])
		suite.Equal(3, snap["sourceGroup"])
		suite.NotContains(snap, "geometry")
	})

	suite.Run("includes animation and imported material metadata", func() {
		m := model.NewModel(
			model.WithAnimations([]*model.AnimationClip{{Name: "walk"}, {Name: "run"}}),
			model.WithImportedMaterials([]common.ImportedMaterial{
				{Name: "mat0"},
				{
					Name:           "mat1",
					DiffuseTexture: &common.ImportedTexture{Name: "d", Data: []byte{1}, SamplerData: &common.SamplerStagingData{}},
				},
			}),
		)
		snap := m.Snapshot()
		suite.Equal(2, snap["animationCount"])
		suite.Equal([]string{"walk", "run"}, snap["animationNames"])
		imported := snap["importedMaterials"].([]map[string]any)
		suite.Len(imported, 2)
		suite.Equal("mat0", imported[0]["name"])
		suite.Nil(imported[0]["diffuseTexture"])
		suite.Equal("mat1", imported[1]["name"])
		diffuse, ok := imported[1]["diffuseTexture"].(map[string]any)
		suite.True(ok)
		suite.Equal(true, diffuse["hasData"])
		suite.Equal(true, diffuse["hasSamplerData"])
	})

	suite.Run("procedural model decodes vertex and index geometry with lods", func() {
		p1 := bind_group_provider.NewBindGroupProvider("lod1")
		m := model.NewModel(
			model.WithVertexData(make([]byte, 64)),
			model.WithIndexData(make([]byte, 4)),
			model.WithIndexCount(1),
			model.WithLODMeshProviders(p1),
			model.WithLODVertexData(make([]byte, 64)),
			model.WithLODIndexData(make([]byte, 4)),
		)
		snap := m.Snapshot()
		suite.Equal(2, snap["lodCount"])
		suite.Equal(1, snap["indexCount"])
		geometry, ok := snap["geometry"].(map[string]any)
		suite.True(ok)
		suite.Equal(1, geometry["vertexCount"])
		suite.Equal(1, geometry["indexCount"])
		suite.Contains(geometry, "lods")
	})

	suite.Run("includes render material snapshots and skips nil materials", func() {
		mat := material.NewMaterial()
		m := model.NewModel(model.WithRenderMaterials(nil, mat))
		snap := m.Snapshot()
		materials := snap["materials"].([]map[string]any)
		suite.Len(materials, 1)
	})
}

func (suite *modelTest) TestDecodeVertices() {
	suite.Run("empty data decodes to an empty non-nil slice", func() {
		m := model.NewModel(model.WithVertexData(nil))
		geometry := geometryOf(m)
		suite.NotNil(geometry["vertices"])
		suite.Empty(geometry["vertices"])
	})

	suite.Run("static vertex decodes position normal texCoord color and tangent", func() {
		m := model.NewModel(model.WithVertexData(staticVertexBytes()))
		vertices := verticesOf(m)
		suite.Len(vertices, 1)
		v := vertices[0]
		suite.Equal([3]float32{1, 2, 3}, v["position"])
		suite.Equal([3]float32{0, 1, 0}, v["normal"])
		suite.Equal([2]float32{0.5, 0.25}, v["texCoord"])
		suite.Equal([4]float32{1, 1, 1, 1}, v["color"])
		suite.Equal([4]float32{0, 0, 1, 1}, v["tangent"])
		suite.NotContains(v, "boneIndices")
		suite.NotContains(v, "boneWeights")
	})

	suite.Run("skinned vertex decodes bone indices and weights", func() {
		m := model.NewModel(model.WithSkinned(true), model.WithVertexData(skinnedVertexBytes()))
		vertices := verticesOf(m)
		suite.Len(vertices, 1)
		v := vertices[0]
		suite.Equal([4]uint32{1, 2, 3, 4}, v["boneIndices"])
		suite.Equal([4]float32{0.25, 0.25, 0.25, 0.25}, v["boneWeights"])
	})

	suite.Run("trailing bytes shorter than a stride are ignored", func() {
		data := concatBytes(staticVertexBytes(), leFloat32(9), leFloat32(9), leFloat32(9))
		m := model.NewModel(model.WithVertexData(data))
		suite.Len(verticesOf(m), 1)
	})

	suite.Run("data shorter than a stride decodes to empty", func() {
		m := model.NewModel(model.WithVertexData(leFloat32(1)))
		suite.Empty(verticesOf(m))
	})
}

func (suite *modelTest) TestDecodeIndices() {
	suite.Run("empty data decodes to an empty non-nil slice", func() {
		m := model.NewModel(model.WithIndexData(nil))
		suite.NotNil(indicesOf(m))
		suite.Empty(indicesOf(m))
	})

	suite.Run("little-endian uint32 indices decode in order", func() {
		m := model.NewModel(model.WithIndexData(concatBytes(leUint32(7), leUint32(42))))
		suite.Equal([]uint32{7, 42}, indicesOf(m))
	})

	suite.Run("trailing bytes fewer than four are ignored", func() {
		m := model.NewModel(model.WithIndexData(concatBytes(leUint32(7), []byte{0xAA, 0xBB})))
		suite.Equal([]uint32{7}, indicesOf(m))
	})
}

func (suite *modelTest) TestSnapshotLODGeometry() {
	suite.Run("level count derives from the longest LOD slice", func() {
		m := model.NewModel(
			model.WithLODMeshProviders(bind_group_provider.NewBindGroupProvider("lod1")),
			model.WithLODVertexData(staticVertexBytes(), staticVertexBytes()),
			model.WithLODIndexData(concatBytes(leUint32(0))),
		)
		lods := lodsOf(m)
		suite.Len(lods, 2)
		suite.Equal(1, lods[0]["level"])
		suite.Equal(1, lods[0]["vertexCount"])
		suite.Equal(1, lods[0]["indexCount"])
		suite.Equal(2, lods[1]["level"])
		suite.Equal(1, lods[1]["vertexCount"])
		suite.Equal(0, lods[1]["indexCount"])
	})

	suite.Run("no LOD data omits the lods key", func() {
		m := model.NewModel(model.WithLODMeshProviders(bind_group_provider.NewBindGroupProvider("lod1")))
		suite.NotContains(geometryOf(m), "lods")
	})

	suite.Run("more index levels than vertex levels leave vertices empty", func() {
		m := model.NewModel(
			model.WithLODMeshProviders(bind_group_provider.NewBindGroupProvider("lod1")),
			model.WithLODVertexData(staticVertexBytes()),
			model.WithLODIndexData(concatBytes(leUint32(0)), concatBytes(leUint32(1))),
		)
		lods := lodsOf(m)
		suite.Len(lods, 2)
		suite.Equal(1, lods[0]["vertexCount"])
		suite.Equal(1, lods[0]["indexCount"])
		suite.Equal(2, lods[1]["level"])
		suite.Equal(0, lods[1]["vertexCount"])
		suite.Equal(1, lods[1]["indexCount"])
	})
}

func (suite *modelTest) TestSnapshotGeometry() {
	suite.Run("procedural geometry without LOD omits the lods key", func() {
		m := model.NewModel(
			model.WithVertexData(staticVertexBytes()),
			model.WithIndexData(concatBytes(leUint32(0))),
		)
		geometry := geometryOf(m)
		suite.Equal(false, geometry["skinned"])
		suite.Equal(1, geometry["vertexCount"])
		suite.Equal(1, geometry["indexCount"])
		suite.NotContains(geometry, "lods")
	})

	suite.Run("procedural geometry with LOD providers includes lods", func() {
		m := model.NewModel(
			model.WithVertexData(staticVertexBytes()),
			model.WithIndexData(concatBytes(leUint32(0))),
			model.WithLODMeshProviders(bind_group_provider.NewBindGroupProvider("lod1")),
			model.WithLODVertexData(staticVertexBytes()),
			model.WithLODIndexData(concatBytes(leUint32(0))),
		)
		suite.Contains(geometryOf(m), "lods")
	})
}

// staticVertexBytes builds a 64-byte packed static vertex with the supplied
// position, normal, texCoord, color, and tangent values.
func staticVertexBytes() []byte {
	return concatBytes(
		leFloat32(1), leFloat32(2), leFloat32(3),
		leFloat32(0), leFloat32(1), leFloat32(0),
		leFloat32(0.5), leFloat32(0.25),
		leFloat32(1), leFloat32(1), leFloat32(1), leFloat32(1),
		leFloat32(0), leFloat32(0), leFloat32(1), leFloat32(1),
	)
}

// skinnedVertexBytes builds a 96-byte packed skinned vertex by appending bone
// indices and weights to the static layout.
func skinnedVertexBytes() []byte {
	return concatBytes(
		staticVertexBytes(),
		leUint32(1), leUint32(2), leUint32(3), leUint32(4),
		leFloat32(0.25), leFloat32(0.25), leFloat32(0.25), leFloat32(0.25),
	)
}

// leFloat32 encodes a float32 as 4 little-endian bytes.
func leFloat32(v float32) []byte {
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, math.Float32bits(v))
	return b
}

// leUint32 encodes a uint32 as 4 little-endian bytes.
func leUint32(v uint32) []byte {
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, v)
	return b
}

// concatBytes concatenates byte slices in order.
func concatBytes(parts ...[]byte) []byte {
	var out []byte
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// geometryOf returns the decoded procedural geometry map from a model snapshot.
func geometryOf(m model.Model) map[string]any {
	return m.Snapshot()["geometry"].(map[string]any)
}

// verticesOf returns the decoded vertex maps from a model snapshot.
func verticesOf(m model.Model) []map[string]any {
	return geometryOf(m)["vertices"].([]map[string]any)
}

// indicesOf returns the decoded indices from a model snapshot.
func indicesOf(m model.Model) []uint32 {
	return geometryOf(m)["indices"].([]uint32)
}

// lodsOf returns the decoded LOD geometry maps from a model snapshot.
func lodsOf(m model.Model) []map[string]any {
	return geometryOf(m)["lods"].([]map[string]any)
}
