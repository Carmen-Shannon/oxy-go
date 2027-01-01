// Package pipelineconfig provides typed, JSON-snapshot-safe render pipeline
// configuration shared between materials and the scene's pipeline registration.
//
// Materials store a [PipelineConfig] instead of opaque pipeline builder function
// values, which lets material state be snapshotted and copied without importing
// the pipeline or shader packages. The scene consumes a [PipelineConfig] at Add
// time and translates it back into pipeline builder options.
package pipelineconfig

import (
	"maps"
	"strconv"

	"github.com/Carmen-Shannon/webgpu/wgpu"
)

// ShaderType identifies the WGSL entry-point stage a shader config targets.
type ShaderType string

const (
	// ShaderTypeVertex targets a vertex-stage shader entry point.
	ShaderTypeVertex ShaderType = "vertex"

	// ShaderTypeFragment targets a fragment-stage shader entry point.
	ShaderTypeFragment ShaderType = "fragment"

	// ShaderTypeCompute targets a compute-stage shader entry point.
	ShaderTypeCompute ShaderType = "compute"
)

// ShaderConfig describes a shader override for a pipeline: its cache key, stage,
// source file path, and pre-processor injection map.
type ShaderConfig struct {
	Key        string
	Type       ShaderType
	SourcePath string
	Injections map[string]string
}

// PipelineConfig holds typed optional overrides for a render or compute pipeline.
// Every field is a pointer so an unset option is distinguishable from a zero value
// (false, 0, or an empty state).
type PipelineConfig struct {
	VertexShader   *ShaderConfig
	FragmentShader *ShaderConfig
	ComputeShader  *ShaderConfig

	DepthTestEnabled    *bool
	DepthWriteEnabled   *bool
	DepthCompare        *wgpu.CompareFunction
	DepthBias           *int32
	DepthBiasSlopeScale *float32

	BlendEnabled *bool
	BlendState   *wgpu.BlendState

	CullMode  *wgpu.CullMode
	Topology  *wgpu.PrimitiveTopology
	FrontFace *wgpu.FrontFace
	WriteMask *wgpu.ColorWriteMask
}

// IsZero reports whether no optional overrides are configured.
//
// Returns:
//   - bool: true when every field is nil, false otherwise
func (c PipelineConfig) IsZero() bool {
	return c.VertexShader == nil &&
		c.FragmentShader == nil &&
		c.ComputeShader == nil &&
		c.DepthTestEnabled == nil &&
		c.DepthWriteEnabled == nil &&
		c.DepthCompare == nil &&
		c.DepthBias == nil &&
		c.DepthBiasSlopeScale == nil &&
		c.BlendEnabled == nil &&
		c.BlendState == nil &&
		c.CullMode == nil &&
		c.Topology == nil &&
		c.FrontFace == nil &&
		c.WriteMask == nil
}

// NewShaderConfig creates a ShaderConfig, copying the supplied injection map so
// later mutation of the caller's map does not affect the config.
//
// Parameters:
//   - key: the unique cache key for the shader
//   - shaderType: the stage the shader targets
//   - sourcePath: the file path to read the WGSL source from
//   - injections: the pre-processor injection map, or nil
//
// Returns:
//   - ShaderConfig: the constructed shader config
func NewShaderConfig(key string, shaderType ShaderType, sourcePath string, injections map[string]string) ShaderConfig {
	return ShaderConfig{
		Key:        key,
		Type:       shaderType,
		SourcePath: sourcePath,
		Injections: maps.Clone(injections),
	}
}

// Snapshot returns a JSON-safe lower-camel map of the configured fields. Only set
// fields are included; function values and GPU handles are never exposed. WGSL
// enums are converted to stable string names, falling back to a numeric string
// for unknown values.
//
// Returns:
//   - map[string]any: a JSON-ready map of the configured pipeline fields
func (c PipelineConfig) Snapshot() map[string]any {
	snapshot := make(map[string]any)

	if c.VertexShader != nil {
		snapshot["vertexShader"] = shaderConfigSnapshot(c.VertexShader)
	}
	if c.FragmentShader != nil {
		snapshot["fragmentShader"] = shaderConfigSnapshot(c.FragmentShader)
	}
	if c.ComputeShader != nil {
		snapshot["computeShader"] = shaderConfigSnapshot(c.ComputeShader)
	}

	if c.DepthTestEnabled != nil {
		snapshot["depthTestEnabled"] = *c.DepthTestEnabled
	}
	if c.DepthWriteEnabled != nil {
		snapshot["depthWriteEnabled"] = *c.DepthWriteEnabled
	}
	if c.DepthCompare != nil {
		snapshot["depthCompare"] = compareFunctionString(*c.DepthCompare)
	}
	if c.DepthBias != nil {
		snapshot["depthBias"] = *c.DepthBias
	}
	if c.DepthBiasSlopeScale != nil {
		snapshot["depthBiasSlopeScale"] = *c.DepthBiasSlopeScale
	}
	if c.BlendEnabled != nil {
		snapshot["blendEnabled"] = *c.BlendEnabled
	}
	if c.BlendState != nil {
		snapshot["blendState"] = blendStateSnapshot(c.BlendState)
	}
	if c.CullMode != nil {
		snapshot["cullMode"] = cullModeString(*c.CullMode)
	}
	if c.Topology != nil {
		snapshot["topology"] = topologyString(*c.Topology)
	}
	if c.FrontFace != nil {
		snapshot["frontFace"] = frontFaceString(*c.FrontFace)
	}
	if c.WriteMask != nil {
		snapshot["writeMask"] = writeMaskString(*c.WriteMask)
	}

	return snapshot
}

// shaderConfigSnapshot converts a ShaderConfig into a JSON-ready map with a deep
// copy of its injection map.
//
// Parameters:
//   - sc: the shader config to snapshot
//
// Returns:
//   - map[string]any: the shader config snapshot
func shaderConfigSnapshot(sc *ShaderConfig) map[string]any {
	return map[string]any{
		"key":        sc.Key,
		"type":       string(sc.Type),
		"sourcePath": sc.SourcePath,
		"injections": maps.Clone(sc.Injections),
	}
}

// blendStateSnapshot converts a BlendState into a JSON-ready map of its color and
// alpha blend components.
//
// Parameters:
//   - bs: the blend state to snapshot
//
// Returns:
//   - map[string]any: the blend state snapshot
func blendStateSnapshot(bs *wgpu.BlendState) map[string]any {
	return map[string]any{
		"color": blendComponentSnapshot(bs.Color),
		"alpha": blendComponentSnapshot(bs.Alpha),
	}
}

// blendComponentSnapshot converts a BlendComponent into a JSON-ready map.
//
// Parameters:
//   - bc: the blend component to snapshot
//
// Returns:
//   - map[string]any: the blend component snapshot
func blendComponentSnapshot(bc wgpu.BlendComponent) map[string]any {
	return map[string]any{
		"srcFactor": blendFactorString(bc.SrcFactor),
		"dstFactor": blendFactorString(bc.DstFactor),
		"operation": blendOperationString(bc.Operation),
	}
}

// compareFunctionString returns the stable string name of a compare function,
// falling back to its numeric value for unknown functions.
//
// Parameters:
//   - fn: the compare function to name
//
// Returns:
//   - string: the stable name or numeric string
func compareFunctionString(fn wgpu.CompareFunction) string {
	if s := fn.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(fn), 10)
}

// blendFactorString returns the stable string name of a blend factor, falling
// back to its numeric value for unknown factors.
//
// Parameters:
//   - f: the blend factor to name
//
// Returns:
//   - string: the stable name or numeric string
func blendFactorString(f wgpu.BlendFactor) string {
	if s := f.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(f), 10)
}

// blendOperationString returns the stable string name of a blend operation,
// falling back to its numeric value for unknown operations.
//
// Parameters:
//   - op: the blend operation to name
//
// Returns:
//   - string: the stable name or numeric string
func blendOperationString(op wgpu.BlendOperation) string {
	if s := op.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(op), 10)
}

// cullModeString returns the stable string name of a cull mode, falling back to
// its numeric value for unknown modes.
//
// Parameters:
//   - mode: the cull mode to name
//
// Returns:
//   - string: the stable name or numeric string
func cullModeString(mode wgpu.CullMode) string {
	if s := mode.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(mode), 10)
}

// topologyString returns the stable string name of a primitive topology, falling
// back to its numeric value for unknown topologies.
//
// Parameters:
//   - topology: the primitive topology to name
//
// Returns:
//   - string: the stable name or numeric string
func topologyString(topology wgpu.PrimitiveTopology) string {
	if s := topology.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(topology), 10)
}

// frontFaceString returns the stable string name of a front face, falling back to
// its numeric value for unknown front faces.
//
// Parameters:
//   - frontFace: the front face to name
//
// Returns:
//   - string: the stable name or numeric string
func frontFaceString(frontFace wgpu.FrontFace) string {
	if s := frontFace.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(frontFace), 10)
}

// writeMaskString returns the stable string name of a color write mask, falling
// back to its numeric value for unknown masks.
//
// Parameters:
//   - writeMask: the color write mask to name
//
// Returns:
//   - string: the stable name or numeric string
func writeMaskString(writeMask wgpu.ColorWriteMask) string {
	if s := writeMask.String(); s != "" {
		return s
	}
	return strconv.FormatUint(uint64(writeMask), 10)
}
