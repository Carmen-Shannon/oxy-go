package pipelineconfig_test

import (
	"testing"

	"github.com/Carmen-Shannon/webgpu/wgpu"
	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
)

func TestRunPipelineConfigTests(t *testing.T) {
	suite.Run(t, new(configTest))
}

type configTest struct {
	suite.Suite
}

func (suite *configTest) TestIsZero() {
	suite.Run("zero value reports true", func() {
		suite.True((pipelineconfig.PipelineConfig{}).IsZero())
	})

	suite.Run("constructed config without options reports true", func() {
		suite.True(pipelineconfig.NewPipelineConfig().IsZero())
	})

	suite.Run("setting a scalar option reports false", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithDepthTestEnabled(true))
		suite.False(cfg.IsZero())
	})

	suite.Run("setting a shader override reports false", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithComputeShader(
			pipelineconfig.NewShaderConfig("k", pipelineconfig.ShaderTypeCompute, "comp.wgsl", nil),
		))
		suite.False(cfg.IsZero())
	})
}

func (suite *configTest) TestNewShaderConfig() {
	suite.Run("sets key type and source path", func() {
		sc := pipelineconfig.NewShaderConfig("key", pipelineconfig.ShaderTypeVertex, "vert.wgsl", nil)
		suite.Equal("key", sc.Key)
		suite.Equal(pipelineconfig.ShaderTypeVertex, sc.Type)
		suite.Equal("vert.wgsl", sc.SourcePath)
		suite.Nil(sc.Injections)
	})

	suite.Run("nil injection map stays nil", func() {
		sc := pipelineconfig.NewShaderConfig("key", pipelineconfig.ShaderTypeFragment, "frag.wgsl", nil)
		suite.Nil(sc.Injections)
	})

	suite.Run("injection map is copied defensively", func() {
		injections := map[string]string{"MAX_BONES": "64u"}
		sc := pipelineconfig.NewShaderConfig("key", pipelineconfig.ShaderTypeCompute, "comp.wgsl", injections)
		injections["MAX_BONES"] = "32u"
		suite.Equal(map[string]string{"MAX_BONES": "64u"}, sc.Injections)
	})
}

func (suite *configTest) TestSnapshotEmpty() {
	suite.Run("zero config produces an empty map", func() {
		snap := (pipelineconfig.PipelineConfig{}).Snapshot()
		suite.NotNil(snap)
		suite.Empty(snap)
	})
}

func (suite *configTest) TestSnapshotKnownEnums() {
	suite.Run("converts every configured field to its stable name", func() {
		cfg := pipelineconfig.NewPipelineConfig(
			pipelineconfig.WithVertexShader(pipelineconfig.NewShaderConfig(
				"vs-key", pipelineconfig.ShaderTypeVertex, "vert.wgsl", map[string]string{"A": "1"},
			)),
			pipelineconfig.WithFragmentShader(pipelineconfig.NewShaderConfig(
				"fs-key", pipelineconfig.ShaderTypeFragment, "frag.wgsl", nil,
			)),
			pipelineconfig.WithComputeShader(pipelineconfig.NewShaderConfig(
				"cs-key", pipelineconfig.ShaderTypeCompute, "comp.wgsl", map[string]string{"B": "2"},
			)),
			pipelineconfig.WithDepthTestEnabled(true),
			pipelineconfig.WithDepthWriteEnabled(false),
			pipelineconfig.WithDepthCompare(wgpu.CompareFunctionLess),
			pipelineconfig.WithDepthBias(3, 0.5),
			pipelineconfig.WithBlendEnabled(true),
			pipelineconfig.WithBlendState(&wgpu.BlendState{
				Color: wgpu.BlendComponent{
					Operation: wgpu.BlendOperationAdd,
					SrcFactor: wgpu.BlendFactorSrcAlpha,
					DstFactor: wgpu.BlendFactorOneMinusSrcAlpha,
				},
				Alpha: wgpu.BlendComponent{
					Operation: wgpu.BlendOperationMax,
					SrcFactor: wgpu.BlendFactorOne,
					DstFactor: wgpu.BlendFactorZero,
				},
			}),
			pipelineconfig.WithCullMode(wgpu.CullModeBack),
			pipelineconfig.WithTopology(wgpu.PrimitiveTopologyTriangleList),
			pipelineconfig.WithFrontFace(wgpu.FrontFaceCCW),
			pipelineconfig.WithWriteMask(wgpu.ColorWriteMaskAll),
		)

		snap := cfg.Snapshot()

		vs, ok := snap["vertexShader"].(map[string]any)
		suite.True(ok)
		suite.Equal("vs-key", vs["key"])
		suite.Equal("vertex", vs["type"])
		suite.Equal("vert.wgsl", vs["sourcePath"])
		suite.Equal(map[string]string{"A": "1"}, vs["injections"])

		fs, ok := snap["fragmentShader"].(map[string]any)
		suite.True(ok)
		suite.Equal("fragment", fs["type"])
		suite.Nil(fs["injections"])

		cs, ok := snap["computeShader"].(map[string]any)
		suite.True(ok)
		suite.Equal("compute", cs["type"])
		suite.Equal(map[string]string{"B": "2"}, cs["injections"])

		suite.Equal(true, snap["depthTestEnabled"])
		suite.Equal(false, snap["depthWriteEnabled"])
		suite.Equal("less", snap["depthCompare"])
		suite.Equal(int32(3), snap["depthBias"])
		suite.InDelta(float32(0.5), snap["depthBiasSlopeScale"].(float32), 1e-6)
		suite.Equal(true, snap["blendEnabled"])

		blend, ok := snap["blendState"].(map[string]any)
		suite.True(ok)
		color, ok := blend["color"].(map[string]any)
		suite.True(ok)
		suite.Equal("add", color["operation"])
		suite.Equal("src-alpha", color["srcFactor"])
		suite.Equal("one-minus-src-alpha", color["dstFactor"])
		alpha, ok := blend["alpha"].(map[string]any)
		suite.True(ok)
		suite.Equal("max", alpha["operation"])
		suite.Equal("one", alpha["srcFactor"])
		suite.Equal("zero", alpha["dstFactor"])

		suite.Equal("back", snap["cullMode"])
		suite.Equal("triangle-list", snap["topology"])
		suite.Equal("ccw", snap["frontFace"])
		suite.Equal("all", snap["writeMask"])
	})
}

func (suite *configTest) TestSnapshotUnknownEnumFallback() {
	suite.Run("unknown enum values fall back to numeric strings", func() {
		cfg := pipelineconfig.NewPipelineConfig(
			pipelineconfig.WithDepthCompare(wgpu.CompareFunction(9999)),
			pipelineconfig.WithBlendState(&wgpu.BlendState{
				Color: wgpu.BlendComponent{
					Operation: wgpu.BlendOperation(9999),
					SrcFactor: wgpu.BlendFactor(9999),
					DstFactor: wgpu.BlendFactor(9998),
				},
			}),
			pipelineconfig.WithCullMode(wgpu.CullMode(9999)),
			pipelineconfig.WithTopology(wgpu.PrimitiveTopology(9999)),
			pipelineconfig.WithFrontFace(wgpu.FrontFace(9999)),
			pipelineconfig.WithWriteMask(wgpu.ColorWriteMask(9999)),
		)

		snap := cfg.Snapshot()

		suite.Equal("9999", snap["depthCompare"])
		suite.Equal("9999", snap["cullMode"])
		suite.Equal("9999", snap["topology"])
		suite.Equal("9999", snap["frontFace"])
		suite.Equal("9999", snap["writeMask"])

		blend, ok := snap["blendState"].(map[string]any)
		suite.True(ok)
		color, ok := blend["color"].(map[string]any)
		suite.True(ok)
		suite.Equal("9999", color["operation"])
		suite.Equal("9999", color["srcFactor"])
		suite.Equal("9998", color["dstFactor"])
	})
}
