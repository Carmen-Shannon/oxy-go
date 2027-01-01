package pipelineconfig

import (
	"maps"

	"github.com/Carmen-Shannon/webgpu/wgpu"
)

// Option is a functional option used to configure a [PipelineConfig].
type Option func(*PipelineConfig)

// WithVertexShader sets the vertex shader override.
//
// Parameters:
//   - s: the vertex shader config
//
// Returns:
//   - Option: a function that sets the vertex shader config
func WithVertexShader(s ShaderConfig) Option {
	return func(c *PipelineConfig) {
		c.VertexShader = &s
	}
}

// WithFragmentShader sets the fragment shader override.
//
// Parameters:
//   - s: the fragment shader config
//
// Returns:
//   - Option: a function that sets the fragment shader config
func WithFragmentShader(s ShaderConfig) Option {
	return func(c *PipelineConfig) {
		c.FragmentShader = &s
	}
}

// WithComputeShader sets the compute shader override.
//
// Parameters:
//   - s: the compute shader config
//
// Returns:
//   - Option: a function that sets the compute shader config
func WithComputeShader(s ShaderConfig) Option {
	return func(c *PipelineConfig) {
		c.ComputeShader = &s
	}
}

// WithDepthTestEnabled sets whether depth testing is enabled.
//
// Parameters:
//   - enabled: whether depth testing should be enabled
//
// Returns:
//   - Option: a function that sets the depth test enabled state
func WithDepthTestEnabled(enabled bool) Option {
	return func(c *PipelineConfig) {
		c.DepthTestEnabled = &enabled
	}
}

// WithDepthWriteEnabled sets whether depth writing is enabled.
//
// Parameters:
//   - enabled: whether depth writing should be enabled
//
// Returns:
//   - Option: a function that sets the depth write enabled state
func WithDepthWriteEnabled(enabled bool) Option {
	return func(c *PipelineConfig) {
		c.DepthWriteEnabled = &enabled
	}
}

// WithDepthCompare sets an explicit depth comparison function.
//
// Parameters:
//   - fn: the depth comparison function to use
//
// Returns:
//   - Option: a function that sets the depth compare function
func WithDepthCompare(fn wgpu.CompareFunction) Option {
	return func(c *PipelineConfig) {
		c.DepthCompare = &fn
	}
}

// WithDepthBias sets the depth bias parameters.
//
// Parameters:
//   - bias: the constant depth bias to apply
//   - slopeScale: the slope scale depth bias to apply
//
// Returns:
//   - Option: a function that sets the depth bias parameters
func WithDepthBias(bias int32, slopeScale float32) Option {
	return func(c *PipelineConfig) {
		c.DepthBias = &bias
		c.DepthBiasSlopeScale = &slopeScale
	}
}

// WithBlendEnabled sets whether blending is enabled.
//
// Parameters:
//   - enabled: whether blending should be enabled
//
// Returns:
//   - Option: a function that sets the blend enabled state
func WithBlendEnabled(enabled bool) Option {
	return func(c *PipelineConfig) {
		c.BlendEnabled = &enabled
	}
}

// WithBlendState sets the blend state.
//
// Parameters:
//   - blendState: the blend state to use, or nil to clear it
//
// Returns:
//   - Option: a function that sets the blend state
func WithBlendState(blendState *wgpu.BlendState) Option {
	return func(c *PipelineConfig) {
		if blendState == nil {
			c.BlendState = nil
			return
		}
		bs := *blendState
		c.BlendState = &bs
	}
}

// WithCullMode sets the cull mode.
//
// Parameters:
//   - mode: the cull mode to use
//
// Returns:
//   - Option: a function that sets the cull mode
func WithCullMode(mode wgpu.CullMode) Option {
	return func(c *PipelineConfig) {
		c.CullMode = &mode
	}
}

// WithTopology sets the primitive topology.
//
// Parameters:
//   - topology: the primitive topology to use
//
// Returns:
//   - Option: a function that sets the primitive topology
func WithTopology(topology wgpu.PrimitiveTopology) Option {
	return func(c *PipelineConfig) {
		c.Topology = &topology
	}
}

// WithFrontFace sets the front face winding order.
//
// Parameters:
//   - frontFace: the front face to use
//
// Returns:
//   - Option: a function that sets the front face
func WithFrontFace(frontFace wgpu.FrontFace) Option {
	return func(c *PipelineConfig) {
		c.FrontFace = &frontFace
	}
}

// WithWriteMask sets the color write mask.
//
// Parameters:
//   - writeMask: the color write mask to use
//
// Returns:
//   - Option: a function that sets the color write mask
func WithWriteMask(writeMask wgpu.ColorWriteMask) Option {
	return func(c *PipelineConfig) {
		c.WriteMask = &writeMask
	}
}

// NewPipelineConfig creates a PipelineConfig by applying options in order. Shader
// injection maps are copied so the returned config never shares a map with its
// caller.
//
// Parameters:
//   - opts: variadic list of Option functions to apply
//
// Returns:
//   - PipelineConfig: the configured pipeline config
func NewPipelineConfig(opts ...Option) PipelineConfig {
	var c PipelineConfig
	for _, opt := range opts {
		opt(&c)
	}
	c.copyShaderInjections()
	return c
}

// copyShaderInjections deep-copies the injection maps of any configured shaders.
func (c *PipelineConfig) copyShaderInjections() {
	if c.VertexShader != nil {
		c.VertexShader.Injections = maps.Clone(c.VertexShader.Injections)
	}
	if c.FragmentShader != nil {
		c.FragmentShader.Injections = maps.Clone(c.FragmentShader.Injections)
	}
	if c.ComputeShader != nil {
		c.ComputeShader.Injections = maps.Clone(c.ComputeShader.Injections)
	}
}
