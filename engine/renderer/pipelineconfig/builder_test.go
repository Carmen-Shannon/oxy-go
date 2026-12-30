package pipelineconfig_test

import (
	"testing"

	"github.com/Carmen-Shannon/webgpu/wgpu"
	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
)

func TestRunPipelineConfigBuilderTests(t *testing.T) {
	suite.Run(t, new(builderTest))
}

type builderTest struct {
	suite.Suite
}

func (suite *builderTest) TestNewPipelineConfig() {
	suite.Run("no options yields a zero config", func() {
		cfg := pipelineconfig.NewPipelineConfig()
		suite.True(cfg.IsZero())
	})

	suite.Run("applies options in order", func() {
		cfg := pipelineconfig.NewPipelineConfig(
			pipelineconfig.WithDepthTestEnabled(true),
			pipelineconfig.WithDepthTestEnabled(false),
		)
		suite.False(cfg.IsZero())
		snap := cfg.Snapshot()
		suite.Equal(false, snap["depthTestEnabled"])
	})
}

func (suite *builderTest) TestWithShaderOptions() {
	suite.Run("vertex shader option sets the vertex shader override", func() {
		sc := pipelineconfig.NewShaderConfig("v", pipelineconfig.ShaderTypeVertex, "v.wgsl", nil)
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithVertexShader(sc))
		snap := cfg.Snapshot()
		vs, ok := snap["vertexShader"].(map[string]any)
		suite.True(ok)
		suite.Equal("v", vs["key"])
	})

	suite.Run("fragment shader option sets the fragment shader override", func() {
		sc := pipelineconfig.NewShaderConfig("f", pipelineconfig.ShaderTypeFragment, "f.wgsl", nil)
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithFragmentShader(sc))
		snap := cfg.Snapshot()
		fs, ok := snap["fragmentShader"].(map[string]any)
		suite.True(ok)
		suite.Equal("f", fs["key"])
	})

	suite.Run("compute shader option sets the compute shader override", func() {
		sc := pipelineconfig.NewShaderConfig("c", pipelineconfig.ShaderTypeCompute, "c.wgsl", nil)
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithComputeShader(sc))
		snap := cfg.Snapshot()
		cs, ok := snap["computeShader"].(map[string]any)
		suite.True(ok)
		suite.Equal("c", cs["key"])
	})
}

func (suite *builderTest) TestWithDepthOptions() {
	suite.Run("depth test and write options set their flags", func() {
		cfg := pipelineconfig.NewPipelineConfig(
			pipelineconfig.WithDepthTestEnabled(true),
			pipelineconfig.WithDepthWriteEnabled(false),
		)
		snap := cfg.Snapshot()
		suite.Equal(true, snap["depthTestEnabled"])
		suite.Equal(false, snap["depthWriteEnabled"])
	})

	suite.Run("depth compare option sets the compare function", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithDepthCompare(wgpu.CompareFunctionGreater))
		suite.Equal("greater", cfg.Snapshot()["depthCompare"])
	})

	suite.Run("depth bias option sets bias and slope scale", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithDepthBias(-2, 0.25))
		snap := cfg.Snapshot()
		suite.Equal(int32(-2), snap["depthBias"])
		suite.InDelta(float32(0.25), snap["depthBiasSlopeScale"].(float32), 1e-6)
	})
}

func (suite *builderTest) TestWithBlendOptions() {
	suite.Run("blend enabled option sets the flag", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithBlendEnabled(true))
		suite.Equal(true, cfg.Snapshot()["blendEnabled"])
	})

	suite.Run("blend state option copies the supplied state", func() {
		bs := &wgpu.BlendState{
			Color: wgpu.BlendComponent{Operation: wgpu.BlendOperationSubtract},
		}
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithBlendState(bs))
		bs.Color.Operation = wgpu.BlendOperationAdd
		snap := cfg.Snapshot()
		blend, ok := snap["blendState"].(map[string]any)
		suite.True(ok)
		color, ok := blend["color"].(map[string]any)
		suite.True(ok)
		suite.Equal("subtract", color["operation"])
	})

	suite.Run("nil blend state clears the override", func() {
		cfg := pipelineconfig.NewPipelineConfig(
			pipelineconfig.WithBlendState(&wgpu.BlendState{}),
			pipelineconfig.WithBlendState(nil),
		)
		_, hasBlend := cfg.Snapshot()["blendState"]
		suite.False(hasBlend)
	})
}

func (suite *builderTest) TestWithRasterizationOptions() {
	suite.Run("cull mode option sets the cull mode", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithCullMode(wgpu.CullModeFront))
		suite.Equal("front", cfg.Snapshot()["cullMode"])
	})

	suite.Run("topology option sets the primitive topology", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithTopology(wgpu.PrimitiveTopologyLineList))
		suite.Equal("line-list", cfg.Snapshot()["topology"])
	})

	suite.Run("front face option sets the winding order", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithFrontFace(wgpu.FrontFaceCW))
		suite.Equal("cw", cfg.Snapshot()["frontFace"])
	})

	suite.Run("write mask option sets the color write mask", func() {
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithWriteMask(wgpu.ColorWriteMaskRed))
		suite.Equal("red", cfg.Snapshot()["writeMask"])
	})
}

func (suite *builderTest) TestInjectionMapCopy() {
	suite.Run("constructor copies shader injection maps", func() {
		injections := map[string]string{"N": "8u"}
		sc := pipelineconfig.NewShaderConfig("v", pipelineconfig.ShaderTypeVertex, "v.wgsl", injections)
		cfg := pipelineconfig.NewPipelineConfig(pipelineconfig.WithVertexShader(sc))
		injections["N"] = "16u"
		snap := cfg.Snapshot()
		vs, ok := snap["vertexShader"].(map[string]any)
		suite.True(ok)
		suite.Equal(map[string]string{"N": "8u"}, vs["injections"])
	})
}
