package material_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/webgpu/wgpu"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
)

func TestRunMaterialTests(t *testing.T) {
	suite.Run(t, new(materialTest))
}

type materialTest struct {
	suite.Suite
	m material.Material
}

func (suite *materialTest) SetupSubTest() {
	suite.m = material.NewMaterial()
}

// --- NewMaterial defaults ---

func (suite *materialTest) TestNewMaterialDefaults() {
	suite.Run("base color should default to opaque white", func() {
		suite.Equal([4]float32{1, 1, 1, 1}, suite.m.BaseColor())
	})
	suite.Run("metallic should default to zero", func() {
		suite.InDelta(0.0, float64(suite.m.Metallic()), 1e-6)
	})
	suite.Run("roughness should default to one", func() {
		suite.InDelta(1.0, float64(suite.m.Roughness()), 1e-6)
	})
	suite.Run("alpha cutoff should default to 0.01", func() {
		suite.InDelta(0.01, float64(suite.m.AlphaCutoff()), 1e-6)
	})
	suite.Run("name should default to empty string", func() {
		suite.Equal("", suite.m.Name())
	})
	suite.Run("pipeline key should default to empty string", func() {
		suite.Equal("", suite.m.PipelineKey())
	})
	suite.Run("bind group provider should default to nil", func() {
		suite.Nil(suite.m.BindGroupProvider())
	})
	suite.Run("diffuse texture should default to nil", func() {
		suite.Nil(suite.m.DiffuseTexture())
	})
	suite.Run("normal texture should default to nil", func() {
		suite.Nil(suite.m.NormalTexture())
	})
	suite.Run("metallic roughness texture should default to nil", func() {
		suite.Nil(suite.m.MetallicRoughnessTexture())
	})
	suite.Run("pipeline config should default to zero", func() {
		suite.True(suite.m.PipelineConfig().IsZero())
	})
	suite.Run("gbuffer excluded should default to false", func() {
		suite.False(suite.m.GBufferExcluded())
	})
}

// --- WithName ---

func (suite *materialTest) TestWithName() {
	suite.Run("should set the material name", func() {
		m := material.NewMaterial(material.WithName("mat1"))
		suite.Equal("mat1", m.Name())
	})
}

// --- WithBaseColor ---

func (suite *materialTest) TestWithBaseColor() {
	suite.Run("should set the base color", func() {
		m := material.NewMaterial(material.WithBaseColor([4]float32{0.5, 0.6, 0.7, 0.8}))
		suite.Equal([4]float32{0.5, 0.6, 0.7, 0.8}, m.BaseColor())
	})
}

// --- WithMetallic ---

func (suite *materialTest) TestWithMetallic() {
	suite.Run("should set the metallic factor", func() {
		m := material.NewMaterial(material.WithMetallic(0.9))
		suite.InDelta(0.9, float64(m.Metallic()), 1e-6)
	})
}

// --- WithRoughness ---

func (suite *materialTest) TestWithRoughness() {
	suite.Run("should set the roughness factor", func() {
		m := material.NewMaterial(material.WithRoughness(0.3))
		suite.InDelta(0.3, float64(m.Roughness()), 1e-6)
	})
}

// --- WithAlphaCutoff ---

func (suite *materialTest) TestWithAlphaCutoff() {
	suite.Run("should set the alpha cutoff threshold", func() {
		m := material.NewMaterial(material.WithAlphaCutoff(0.5))
		suite.InDelta(0.5, float64(m.AlphaCutoff()), 1e-6)
	})
}

// --- WithDiffuseTexture ---

func (suite *materialTest) TestWithDiffuseTexture() {
	suite.Run("should set a non-nil diffuse texture", func() {
		m := material.NewMaterial(material.WithDiffuseTexture(&common.ImportedTexture{}))
		suite.NotNil(m.DiffuseTexture())
	})
	suite.Run("should allow setting diffuse texture to nil explicitly", func() {
		m := material.NewMaterial(material.WithDiffuseTexture(nil))
		suite.Nil(m.DiffuseTexture())
	})
}

// --- WithNormalTexture ---

func (suite *materialTest) TestWithNormalTexture() {
	suite.Run("should set a non-nil normal texture", func() {
		m := material.NewMaterial(material.WithNormalTexture(&common.ImportedTexture{}))
		suite.NotNil(m.NormalTexture())
	})
}

// --- WithMetallicRoughnessTexture ---

func (suite *materialTest) TestWithMetallicRoughnessTexture() {
	suite.Run("should set a non-nil metallic roughness texture", func() {
		m := material.NewMaterial(material.WithMetallicRoughnessTexture(&common.ImportedTexture{}))
		suite.NotNil(m.MetallicRoughnessTexture())
	})
}

// --- WithPipelineKey ---

func (suite *materialTest) TestWithPipelineKey() {
	suite.Run("should set the pipeline key", func() {
		m := material.NewMaterial(material.WithPipelineKey("lit"))
		suite.Equal("lit", m.PipelineKey())
	})
}

// --- WithBindGroupProvider ---

func (suite *materialTest) TestWithBindGroupProvider() {
	suite.Run("should set a non-nil bind group provider", func() {
		m := material.NewMaterial(material.WithBindGroupProvider(bind_group_provider.NewBindGroupProvider("test")))
		suite.NotNil(m.BindGroupProvider())
	})
}

// --- WithPipelineOptions ---

func (suite *materialTest) TestWithPipelineOptions() {
	suite.Run("should set pipeline config when args are provided", func() {
		m := material.NewMaterial(material.WithPipelineOptions(
			pipelineconfig.WithDepthWriteEnabled(false),
			pipelineconfig.WithCullMode(wgpu.CullModeBack),
		))
		cfg := m.PipelineConfig()
		suite.False(cfg.IsZero())
		suite.NotNil(cfg.DepthWriteEnabled)
		if cfg.DepthWriteEnabled != nil {
			suite.False(*cfg.DepthWriteEnabled)
		}
		suite.NotNil(cfg.CullMode)
		if cfg.CullMode != nil {
			suite.Equal(wgpu.CullModeBack, *cfg.CullMode)
		}
	})
	suite.Run("should set zero config when no args are provided", func() {
		m := material.NewMaterial(material.WithPipelineOptions())
		suite.True(m.PipelineConfig().IsZero())
	})
}

// --- WithGBufferExcluded ---

func (suite *materialTest) TestWithGBufferExcluded() {
	suite.Run("should set gbuffer excluded to true", func() {
		m := material.NewMaterial(material.WithGBufferExcluded(true))
		suite.True(m.GBufferExcluded())
	})
	suite.Run("should set gbuffer excluded to false", func() {
		m := material.NewMaterial(material.WithGBufferExcluded(false))
		suite.False(m.GBufferExcluded())
	})
}

// --- Snapshot ---

func (suite *materialTest) TestSnapshot() {
	suite.Run("should omit pipeline when pipeline config is zero", func() {
		snap := suite.m.Snapshot()
		suite.NotContains(snap, "pipeline")
	})
	suite.Run("should include pipeline when pipeline config is set", func() {
		m := material.NewMaterial(material.WithPipelineOptions(pipelineconfig.WithDepthWriteEnabled(false)))
		snap := m.Snapshot()
		suite.Contains(snap, "pipeline")
	})
	suite.Run("should include texture metadata for non-nil textures", func() {
		m := material.NewMaterial(material.WithDiffuseTexture(&common.ImportedTexture{
			Name: "d", Path: "p", MimeType: "image/png", Width: 4, Height: 4, Data: []byte{1},
		}))
		snap := m.Snapshot()
		diffuse, ok := snap["diffuseTexture"].(map[string]any)
		suite.True(ok)
		suite.Equal("d", diffuse["name"])
		suite.Equal("p", diffuse["path"])
		suite.Equal("image/png", diffuse["mimeType"])
		suite.Equal(4, diffuse["width"])
		suite.Equal(4, diffuse["height"])
		suite.Equal(true, diffuse["hasData"])
	})
	suite.Run("should include gbuffer excluded flag", func() {
		snap := suite.m.Snapshot()
		suite.Equal(false, snap["gbufferExcluded"])
	})
	suite.Run("should reflect gbuffer excluded when set", func() {
		m := material.NewMaterial(material.WithGBufferExcluded(true))
		snap := m.Snapshot()
		suite.Equal(true, snap["gbufferExcluded"])
	})
}

// --- SetPipelineKey ---

func (suite *materialTest) TestSetPipelineKey() {
	suite.Run("should update the pipeline key on the material", func() {
		suite.m.SetPipelineKey("gbuffer")
		suite.Equal("gbuffer", suite.m.PipelineKey())
	})
}

// --- SetBindGroupProvider ---

func (suite *materialTest) TestSetBindGroupProvider() {
	suite.Run("should set a non-nil bind group provider", func() {
		suite.m.SetBindGroupProvider(bind_group_provider.NewBindGroupProvider("x"))
		suite.NotNil(suite.m.BindGroupProvider())
	})
	suite.Run("should allow setting bind group provider to nil", func() {
		suite.m.SetBindGroupProvider(nil)
		suite.Nil(suite.m.BindGroupProvider())
	})
}

// --- SetGBufferExcluded ---

func (suite *materialTest) TestSetGBufferExcluded() {
	suite.Run("should set gbuffer excluded to true", func() {
		suite.m.SetGBufferExcluded(true)
		suite.True(suite.m.GBufferExcluded())
	})
	suite.Run("should toggle gbuffer excluded back to false", func() {
		suite.m.SetGBufferExcluded(true)
		suite.m.SetGBufferExcluded(false)
		suite.False(suite.m.GBufferExcluded())
	})
}

// --- Provider / SetProvider ---

func (suite *materialTest) TestProviderGetSet() {
	suite.Run("should return provider stored at group 0", func() {
		suite.m.SetProvider(0, bind_group_provider.NewBindGroupProvider("g0"))
		suite.NotNil(suite.m.Provider(0))
	})
	suite.Run("should return nil for an unset group", func() {
		suite.Nil(suite.m.Provider(1))
	})
	suite.Run("should allow storing nil for a group", func() {
		suite.m.SetProvider(1, nil)
		suite.Nil(suite.m.Provider(1))
	})
}

// --- SetBaseColor ---

func (suite *materialTest) TestSetBaseColor() {
	suite.Run("should update the base color", func() {
		suite.m.SetBaseColor([4]float32{0.1, 0.2, 0.3, 0.4})
		suite.Equal([4]float32{0.1, 0.2, 0.3, 0.4}, suite.m.BaseColor())
	})
	suite.Run("should copy the supplied array", func() {
		color := [4]float32{0.1, 0.2, 0.3, 0.4}
		suite.m.SetBaseColor(color)
		color[0] = 9.9
		suite.Equal([4]float32{0.1, 0.2, 0.3, 0.4}, suite.m.BaseColor())
	})
}

// --- SetMetallic ---

func (suite *materialTest) TestSetMetallic() {
	suite.Run("should map NaN to zero", func() {
		suite.m.SetMetallic(float32(math.NaN()))
		suite.InDelta(0.0, float64(suite.m.Metallic()), 1e-6)
	})
	suite.Run("should clamp values below zero to zero", func() {
		suite.m.SetMetallic(-0.25)
		suite.InDelta(0.0, float64(suite.m.Metallic()), 1e-6)
	})
	suite.Run("should clamp values above one to one", func() {
		suite.m.SetMetallic(1.5)
		suite.InDelta(1.0, float64(suite.m.Metallic()), 1e-6)
	})
	suite.Run("should pass through values within range", func() {
		suite.m.SetMetallic(0.6)
		suite.InDelta(0.6, float64(suite.m.Metallic()), 1e-6)
	})
}

// --- SetRoughness ---

func (suite *materialTest) TestSetRoughness() {
	suite.Run("should map NaN to zero", func() {
		suite.m.SetRoughness(float32(math.NaN()))
		suite.InDelta(0.0, float64(suite.m.Roughness()), 1e-6)
	})
	suite.Run("should clamp values below zero to zero", func() {
		suite.m.SetRoughness(-0.25)
		suite.InDelta(0.0, float64(suite.m.Roughness()), 1e-6)
	})
	suite.Run("should clamp values above one to one", func() {
		suite.m.SetRoughness(1.5)
		suite.InDelta(1.0, float64(suite.m.Roughness()), 1e-6)
	})
	suite.Run("should pass through values within range", func() {
		suite.m.SetRoughness(0.7)
		suite.InDelta(0.7, float64(suite.m.Roughness()), 1e-6)
	})
}

// --- SetAlphaCutoff ---

func (suite *materialTest) TestSetAlphaCutoff() {
	suite.Run("should map NaN to zero", func() {
		suite.m.SetAlphaCutoff(float32(math.NaN()))
		suite.InDelta(0.0, float64(suite.m.AlphaCutoff()), 1e-6)
	})
	suite.Run("should clamp values below zero to zero", func() {
		suite.m.SetAlphaCutoff(-0.25)
		suite.InDelta(0.0, float64(suite.m.AlphaCutoff()), 1e-6)
	})
	suite.Run("should clamp values above one to one", func() {
		suite.m.SetAlphaCutoff(1.5)
		suite.InDelta(1.0, float64(suite.m.AlphaCutoff()), 1e-6)
	})
	suite.Run("should pass through values within range", func() {
		suite.m.SetAlphaCutoff(0.25)
		suite.InDelta(0.25, float64(suite.m.AlphaCutoff()), 1e-6)
	})
}

// --- SetDiffuseTexture ---

func (suite *materialTest) TestSetDiffuseTexture() {
	suite.Run("should set a non-nil diffuse texture", func() {
		suite.m.SetDiffuseTexture(&common.ImportedTexture{})
		suite.NotNil(suite.m.DiffuseTexture())
	})
	suite.Run("should clear the diffuse texture when set to nil", func() {
		suite.m.SetDiffuseTexture(nil)
		suite.Nil(suite.m.DiffuseTexture())
	})
}

// --- SetNormalTexture ---

func (suite *materialTest) TestSetNormalTexture() {
	suite.Run("should set a non-nil normal texture", func() {
		suite.m.SetNormalTexture(&common.ImportedTexture{})
		suite.NotNil(suite.m.NormalTexture())
	})
	suite.Run("should clear the normal texture when set to nil", func() {
		suite.m.SetNormalTexture(nil)
		suite.Nil(suite.m.NormalTexture())
	})
}

// --- SetMetallicRoughnessTexture ---

func (suite *materialTest) TestSetMetallicRoughnessTexture() {
	suite.Run("should set a non-nil metallic roughness texture", func() {
		suite.m.SetMetallicRoughnessTexture(&common.ImportedTexture{})
		suite.NotNil(suite.m.MetallicRoughnessTexture())
	})
	suite.Run("should clear the metallic roughness texture when set to nil", func() {
		suite.m.SetMetallicRoughnessTexture(nil)
		suite.Nil(suite.m.MetallicRoughnessTexture())
	})
}

// --- InitializeParamsTarget ---

func (suite *materialTest) TestInitializeParamsTarget() {
	suite.Run("should return a full 64-byte write for a nil mr texture", func() {
		provider := bind_group_provider.NewBindGroupProvider("params")
		suite.m.SetBaseColor([4]float32{0.1, 0.2, 0.3, 0.4})
		suite.m.SetMetallic(0.6)
		suite.m.SetRoughness(0.7)
		suite.m.SetAlphaCutoff(0.25)

		write := suite.m.InitializeParamsTarget(provider, 2)

		suite.Equal(provider, write.Provider)
		suite.Equal(2, write.Binding)
		suite.Equal(uint64(0), write.Offset)
		suite.Len(write.Data, 64)
		if len(write.Data) < 64 {
			return
		}
		suite.InDelta(0.25, float64(float32LE(write.Data, 0)), 1e-6)
		suite.InDelta(0.1, float64(float32LE(write.Data, 32)), 1e-6)
		suite.InDelta(0.2, float64(float32LE(write.Data, 36)), 1e-6)
		suite.InDelta(0.3, float64(float32LE(write.Data, 40)), 1e-6)
		suite.InDelta(0.4, float64(float32LE(write.Data, 44)), 1e-6)
		suite.InDelta(0.6, float64(float32LE(write.Data, 48)), 1e-6)
		suite.InDelta(0.7, float64(float32LE(write.Data, 52)), 1e-6)
		suite.InDelta(0.0, float64(float32LE(write.Data, 56)), 1e-6)
	})

	suite.Run("should mark UseMRTexture for a non-nil mr texture", func() {
		provider := bind_group_provider.NewBindGroupProvider("params")
		suite.m.SetMetallicRoughnessTexture(&common.ImportedTexture{})

		write := suite.m.InitializeParamsTarget(provider, 2)

		suite.Len(write.Data, 64)
		if len(write.Data) < 64 {
			return
		}
		suite.InDelta(1.0, float64(float32LE(write.Data, 56)), 1e-6)
	})
}

// --- ParamsWrites ---

func (suite *materialTest) TestParamsWrites() {
	suite.Run("should return nil before the params target is initialized", func() {
		suite.Nil(suite.m.ParamsWrites())
	})

	suite.Run("should stage three writes for the recorded target", func() {
		provider := bind_group_provider.NewBindGroupProvider("params")
		suite.m.SetBaseColor([4]float32{0.1, 0.2, 0.3, 0.4})
		suite.m.SetMetallic(0.6)
		suite.m.SetRoughness(0.7)
		suite.m.SetAlphaCutoff(0.25)
		suite.m.InitializeParamsTarget(provider, 3)

		writes := suite.m.ParamsWrites()
		suite.Len(writes, 3)
		if len(writes) < 3 {
			return
		}

		alpha := writes[0]
		suite.Equal(provider, alpha.Provider)
		suite.Equal(3, alpha.Binding)
		suite.Equal(uint64(0), alpha.Offset)
		suite.Len(alpha.Data, 4)
		if len(alpha.Data) >= 4 {
			suite.InDelta(0.25, float64(float32LE(alpha.Data, 0)), 1e-6)
		}

		scalars := writes[1]
		suite.Equal(provider, scalars.Provider)
		suite.Equal(3, scalars.Binding)
		suite.Equal(uint64(32), scalars.Offset)
		suite.Len(scalars.Data, 24)
		if len(scalars.Data) >= 24 {
			suite.InDelta(0.1, float64(float32LE(scalars.Data, 0)), 1e-6)
			suite.InDelta(0.2, float64(float32LE(scalars.Data, 4)), 1e-6)
			suite.InDelta(0.3, float64(float32LE(scalars.Data, 8)), 1e-6)
			suite.InDelta(0.4, float64(float32LE(scalars.Data, 12)), 1e-6)
			suite.InDelta(0.6, float64(float32LE(scalars.Data, 16)), 1e-6)
			suite.InDelta(0.7, float64(float32LE(scalars.Data, 20)), 1e-6)
		}

		useMR := writes[2]
		suite.Equal(provider, useMR.Provider)
		suite.Equal(3, useMR.Binding)
		suite.Equal(uint64(56), useMR.Offset)
		suite.Len(useMR.Data, 4)
		if len(useMR.Data) >= 4 {
			suite.InDelta(0.0, float64(float32LE(useMR.Data, 0)), 1e-6)
		}
	})

	suite.Run("should toggle UseMRTexture when the mr texture is set and cleared", func() {
		provider := bind_group_provider.NewBindGroupProvider("params")
		suite.m.SetMetallicRoughnessTexture(&common.ImportedTexture{})
		suite.m.InitializeParamsTarget(provider, 1)

		writes := suite.m.ParamsWrites()
		suite.Len(writes, 3)
		if len(writes) < 3 {
			return
		}
		suite.Len(writes[2].Data, 4)
		if len(writes[2].Data) >= 4 {
			suite.InDelta(1.0, float64(float32LE(writes[2].Data, 0)), 1e-6)
		}

		suite.m.SetMetallicRoughnessTexture(nil)
		writes = suite.m.ParamsWrites()
		suite.Len(writes, 3)
		if len(writes) < 3 {
			return
		}
		suite.Len(writes[2].Data, 4)
		if len(writes[2].Data) >= 4 {
			suite.InDelta(0.0, float64(float32LE(writes[2].Data, 0)), 1e-6)
		}
	})
}

// --- GPUMaterialParams ---

func (suite *materialTest) TestGPUMaterialParamsSize() {
	suite.Run("size should be greater than zero", func() {
		p := &material.GPUMaterialParams{}
		suite.Greater(p.Size(), 0)
	})
}

func (suite *materialTest) TestGPUMaterialParamsMarshal() {
	suite.Run("marshal length should equal Size()", func() {
		p := &material.GPUMaterialParams{AlphaCutoff: 0.5}
		buf := p.Marshal()
		suite.Len(buf, p.Size())
	})
	suite.Run("offset 0 should encode AlphaCutoff as float32 LE", func() {
		p := &material.GPUMaterialParams{AlphaCutoff: 0.5}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[0:4]))
		suite.InDelta(0.5, float64(got), 1e-6)
	})
}

// --- GPUOverlayParams ---

func (suite *materialTest) TestGPUOverlayParamsSize() {
	suite.Run("size should equal 16 bytes", func() {
		p := &material.GPUOverlayParams{}
		suite.Equal(16, p.Size())
	})
}

func (suite *materialTest) TestGPUOverlayParamsMarshal() {
	suite.Run("marshal length should equal 16", func() {
		p := &material.GPUOverlayParams{OverlayColor: [4]float32{1, 2, 3, 4}}
		suite.Len(p.Marshal(), 16)
	})
	suite.Run("offset 0 should encode OverlayColor[0] as float32 LE", func() {
		p := &material.GPUOverlayParams{OverlayColor: [4]float32{1, 2, 3, 4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[0:4]))
		suite.InDelta(1.0, float64(got), 1e-6)
	})
	suite.Run("offset 4 should encode OverlayColor[1] as float32 LE", func() {
		p := &material.GPUOverlayParams{OverlayColor: [4]float32{1, 2, 3, 4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[4:8]))
		suite.InDelta(2.0, float64(got), 1e-6)
	})
	suite.Run("offset 8 should encode OverlayColor[2] as float32 LE", func() {
		p := &material.GPUOverlayParams{OverlayColor: [4]float32{1, 2, 3, 4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[8:12]))
		suite.InDelta(3.0, float64(got), 1e-6)
	})
	suite.Run("offset 12 should encode OverlayColor[3] as float32 LE", func() {
		p := &material.GPUOverlayParams{OverlayColor: [4]float32{1, 2, 3, 4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[12:16]))
		suite.InDelta(4.0, float64(got), 1e-6)
	})
}

// --- GPUEffectParams ---

func (suite *materialTest) TestGPUEffectParamsSize() {
	suite.Run("size should equal 16 bytes", func() {
		p := &material.GPUEffectParams{}
		suite.Equal(16, p.Size())
	})
}

func (suite *materialTest) TestGPUEffectParamsMarshal() {
	suite.Run("marshal length should equal 16", func() {
		p := &material.GPUEffectParams{TintColor: [4]float32{0.1, 0.2, 0.3, 0.4}}
		suite.Len(p.Marshal(), 16)
	})
	suite.Run("offset 0 should encode TintColor[0] as float32 LE", func() {
		p := &material.GPUEffectParams{TintColor: [4]float32{0.1, 0.2, 0.3, 0.4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[0:4]))
		suite.InDelta(0.1, float64(got), 1e-6)
	})
	suite.Run("offset 4 should encode TintColor[1] as float32 LE", func() {
		p := &material.GPUEffectParams{TintColor: [4]float32{0.1, 0.2, 0.3, 0.4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[4:8]))
		suite.InDelta(0.2, float64(got), 1e-6)
	})
	suite.Run("offset 8 should encode TintColor[2] as float32 LE", func() {
		p := &material.GPUEffectParams{TintColor: [4]float32{0.1, 0.2, 0.3, 0.4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[8:12]))
		suite.InDelta(0.3, float64(got), 1e-6)
	})
	suite.Run("offset 12 should encode TintColor[3] as float32 LE", func() {
		p := &material.GPUEffectParams{TintColor: [4]float32{0.1, 0.2, 0.3, 0.4}}
		buf := p.Marshal()
		got := math.Float32frombits(binary.LittleEndian.Uint32(buf[12:16]))
		suite.InDelta(0.4, float64(got), 1e-6)
	})
}

// --- Embedded WGSL sources ---

func (suite *materialTest) TestEmbeddedWGSLSourcesNonEmpty() {
	suite.Run("GPUOverlayParamsSource should be non-empty", func() {
		suite.NotEmpty(material.GPUOverlayParamsSource)
	})
	suite.Run("GPUEffectParamsSource should be non-empty", func() {
		suite.NotEmpty(material.GPUEffectParamsSource)
	})
}

// float32LE decodes a little-endian float32 at the given byte offset.
func float32LE(buf []byte, offset int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(buf[offset : offset+4]))
}
