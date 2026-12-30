// Package material defines renderer material abstractions for surface shading and resource setup.
//
// Its primary interface is [Material], which models render surface properties and
// GPU binding associations used by renderer initialization and draw paths. Scalar
// surface properties (base color, metallic, roughness, alpha cutoff) and texture
// references (diffuse, normal, metallic-roughness) are mutable via the setters on
// [Material]; the scene uploads scalar updates through Scene.UpdateMaterial and
// texture replacement through Scene.UpdateMaterialTextures.
package material

import (
	"encoding/binary"
	"math"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/pipelineconfig"
)

// Material defines the interface for a render material, encapsulating surface
// properties, texture references, and GPU resource bindings needed for draw calls.
//
// Scalar surface properties (base color, metallic, roughness, alpha cutoff) are
// mutable via their setters and uploaded to the GPU through Scene.UpdateMaterial.
// Texture references (diffuse, normal, metallic-roughness) are replaceable via
// their setters and uploaded to the GPU through Scene.UpdateMaterialTextures. GPU
// resource references (pipeline key, bind group provider) are mutable so they can
// be configured after construction during the Loader GPU-init phase.
type Material interface {
	common.Delegate[Material]

	// Name retrieves the material identifier.
	//
	// Returns:
	//   - string: the name of the material
	Name() string

	// BaseColor retrieves the albedo/diffuse RGBA color of the material.
	//
	// Returns:
	//   - [4]float32: the base color as RGBA values
	BaseColor() [4]float32

	// Metallic retrieves the metallic factor of the material.
	// A value of 0.0 represents a dielectric surface, 1.0 represents a fully metallic surface.
	//
	// Returns:
	//   - float32: the metallic factor
	Metallic() float32

	// Roughness retrieves the roughness factor of the material.
	// A value of 0.0 represents a perfectly smooth surface, 1.0 represents a fully rough surface.
	//
	// Returns:
	//   - float32: the roughness factor
	Roughness() float32

	// AlphaCutoff retrieves the alpha discard threshold for this material.
	// Fragments with alpha below this value are discarded in alpha-tested rendering.
	//
	// Returns:
	//   - float32: the alpha cutoff threshold
	AlphaCutoff() float32

	// SetBaseColor updates the albedo/diffuse RGBA color of the material.
	// The supplied array is copied, so later mutation of the caller's array
	// does not affect the material.
	//
	// Parameters:
	//   - color: the new base color as RGBA values
	SetBaseColor(color [4]float32)

	// SetMetallic updates the metallic factor of the material.
	// The value is clamped to [0,1]; NaN is mapped to 0.
	//
	// Parameters:
	//   - metallic: the new metallic factor (0.0 = dielectric, 1.0 = metal)
	SetMetallic(metallic float32)

	// SetRoughness updates the roughness factor of the material.
	// The value is clamped to [0,1]; NaN is mapped to 0.
	//
	// Parameters:
	//   - roughness: the new roughness factor (0.0 = smooth, 1.0 = rough)
	SetRoughness(roughness float32)

	// SetAlphaCutoff updates the alpha discard threshold for the material.
	// The value is clamped to [0,1]; NaN is mapped to 0.
	//
	// Parameters:
	//   - cutoff: the new alpha cutoff threshold
	SetAlphaCutoff(cutoff float32)

	// DiffuseTexture retrieves the diffuse/albedo texture data reference, or nil if none is set.
	//
	// Returns:
	//   - *common.ImportedTexture: the diffuse texture, or nil
	DiffuseTexture() *common.ImportedTexture

	// NormalTexture retrieves the normal map texture data reference, or nil if none is set.
	//
	// Returns:
	//   - *common.ImportedTexture: the normal texture, or nil
	NormalTexture() *common.ImportedTexture

	// MetallicRoughnessTexture retrieves the metallic-roughness texture data reference, or nil if none is set.
	//
	// Returns:
	//   - *common.ImportedTexture: the metallic-roughness texture, or nil
	MetallicRoughnessTexture() *common.ImportedTexture

	// SetDiffuseTexture replaces the diffuse/albedo texture reference. A nil
	// texture clears the slot so the scene falls back to its default diffuse
	// texture. Updating a texture only changes CPU-side material state; call
	// Scene.UpdateMaterialTextures to upload the new texture and rebuild the GPU
	// bindings.
	//
	// Parameters:
	//   - tex: the new diffuse texture, or nil to restore the fallback
	SetDiffuseTexture(tex *common.ImportedTexture)

	// SetNormalTexture replaces the normal map texture reference. A nil texture
	// clears the slot so the scene falls back to its default normal texture.
	// Updating a texture only changes CPU-side material state; call
	// Scene.UpdateMaterialTextures to upload the new texture and rebuild the GPU
	// bindings.
	//
	// Parameters:
	//   - tex: the new normal texture, or nil to restore the fallback
	SetNormalTexture(tex *common.ImportedTexture)

	// SetMetallicRoughnessTexture replaces the metallic-roughness texture
	// reference. A nil texture clears the slot so the scene falls back to its
	// default metallic-roughness texture. Updating a texture only changes
	// CPU-side material state; call Scene.UpdateMaterialTextures to upload the
	// new texture and rebuild the GPU bindings.
	//
	// Parameters:
	//   - tex: the new metallic-roughness texture, or nil to restore the fallback
	SetMetallicRoughnessTexture(tex *common.ImportedTexture)

	// PipelineKey retrieves the key identifying the render pipeline this material uses.
	//
	// Returns:
	//   - string: the pipeline key
	PipelineKey() string

	// BindGroupProvider retrieves the bind group provider holding GPU-side resources for this material.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the bind group provider, or nil if not yet initialized
	BindGroupProvider() bind_group_provider.BindGroupProvider

	// SetPipelineKey sets the render pipeline key for this material.
	//
	// Parameters:
	//   - key: the pipeline key to associate with this material
	SetPipelineKey(key string)

	// SetBindGroupProvider sets the bind group provider for this material.
	//
	// Parameters:
	//   - provider: the bind group provider containing GPU resources for this material
	SetBindGroupProvider(provider bind_group_provider.BindGroupProvider)

	// PipelineConfig retrieves the typed render pipeline configuration for this
	// material. The scene applies these overrides (shaders, depth, blend, cull,
	// topology, etc.) when registering the material's render pipeline at Add time.
	//
	// Returns:
	//   - pipelineconfig.PipelineConfig: the pipeline configuration, or the zero value when none is set
	PipelineConfig() pipelineconfig.PipelineConfig

	// Provider retrieves the bind group provider associated with the specified group index.
	// Returns nil if no provider has been set for the given group.
	//
	// Parameters:
	//   - group: the bind group index to look up
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the provider for the group, or nil
	Provider(group int) bind_group_provider.BindGroupProvider

	// SetProvider stores a bind group provider for the specified group index.
	// This allows a material to own GPU resources across multiple bind groups
	// (e.g. textures at one group and effect uniforms at another).
	//
	// Parameters:
	//   - group: the bind group index
	//   - provider: the bind group provider to associate with the group
	SetProvider(group int, provider bind_group_provider.BindGroupProvider)

	// InitializeParamsTarget records the params uniform target (provider and
	// binding) on the material and returns a full GPUMaterialParams write for
	// the material's current scalar surface properties. Renderer flags in the
	// uniform (offsets 4-31) are left zero for model materials.
	//
	// Parameters:
	//   - provider: the bind group provider owning the params uniform buffer
	//   - binding: the binding index of the params uniform buffer
	//
	// Returns:
	//   - bind_group_provider.BufferWrite: the full initial params write
	InitializeParamsTarget(provider bind_group_provider.BindGroupProvider, binding int) bind_group_provider.BufferWrite

	// ParamsWrites stages buffer writes that update the material's alpha cutoff
	// at offset 0, base color/metallic/roughness at offset 32, and UseMRTexture
	// at offset 56, preserving renderer flags at offsets 4-31. Returns nil when
	// the material has not been initialized on a scene (no params target
	// recorded).
	//
	// Returns:
	//   - []bind_group_provider.BufferWrite: the staged writes, or nil
	ParamsWrites() []bind_group_provider.BufferWrite

	// Snapshot returns a JSON-serializable editor view of this Material.
	// It exposes scalar surface properties, texture metadata, the pipeline key,
	// and the typed pipeline configuration; GPU resource references (bind groups)
	// are excluded.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the material's editable fields
	Snapshot() map[string]any
}

var _ Material = &material{}

func (m *material) Name() string                            { return m.name }
func (m *material) BaseColor() [4]float32                   { return m.baseColor }
func (m *material) Metallic() float32                       { return m.metallic }
func (m *material) Roughness() float32                      { return m.roughness }
func (m *material) AlphaCutoff() float32                    { return m.alphaCutoff }
func (m *material) DiffuseTexture() *common.ImportedTexture { return m.diffuseTexture }
func (m *material) NormalTexture() *common.ImportedTexture  { return m.normalTexture }
func (m *material) PipelineKey() string                     { return m.pipelineKey }
func (m *material) SetPipelineKey(key string)               { m.pipelineKey = key }

func (m *material) MetallicRoughnessTexture() *common.ImportedTexture {
	return m.metallicRoughnessTexture
}

func (m *material) PipelineConfig() pipelineconfig.PipelineConfig { return m.pipelineConfig }

func (m *material) BindGroupProvider() bind_group_provider.BindGroupProvider {
	return m.bindGroupProvider
}

func (m *material) SetBindGroupProvider(provider bind_group_provider.BindGroupProvider) {
	m.bindGroupProvider = provider
}

func (m *material) Provider(group int) bind_group_provider.BindGroupProvider {
	return m.providers[group]
}

func (m *material) SetProvider(group int, provider bind_group_provider.BindGroupProvider) {
	m.providers[group] = provider
}

// SetBaseColor updates the albedo/diffuse RGBA color of the material.
// The supplied array is copied, so later mutation of the caller's array
// does not affect the material.
//
// Parameters:
//   - color: the new base color as RGBA values
func (m *material) SetBaseColor(color [4]float32) {
	m.baseColor = color
}

// SetMetallic updates the metallic factor of the material.
// The value is clamped to [0,1]; NaN is mapped to 0.
//
// Parameters:
//   - metallic: the new metallic factor (0.0 = dielectric, 1.0 = metal)
func (m *material) SetMetallic(metallic float32) {
	m.metallic = clampUnit(metallic)
}

// SetRoughness updates the roughness factor of the material.
// The value is clamped to [0,1]; NaN is mapped to 0.
//
// Parameters:
//   - roughness: the new roughness factor (0.0 = smooth, 1.0 = rough)
func (m *material) SetRoughness(roughness float32) {
	m.roughness = clampUnit(roughness)
}

// SetAlphaCutoff updates the alpha discard threshold for the material.
// The value is clamped to [0,1]; NaN is mapped to 0.
//
// Parameters:
//   - cutoff: the new alpha cutoff threshold
func (m *material) SetAlphaCutoff(cutoff float32) {
	m.alphaCutoff = clampUnit(cutoff)
}

// SetDiffuseTexture replaces the diffuse/albedo texture reference. A nil texture
// clears the slot so the scene falls back to its default diffuse texture.
// Updating a texture only changes CPU-side material state; call
// Scene.UpdateMaterialTextures to upload the new texture and rebuild the GPU
// bindings.
//
// Parameters:
//   - tex: the new diffuse texture, or nil to restore the fallback
func (m *material) SetDiffuseTexture(tex *common.ImportedTexture) {
	m.diffuseTexture = tex
}

// SetNormalTexture replaces the normal map texture reference. A nil texture
// clears the slot so the scene falls back to its default normal texture.
// Updating a texture only changes CPU-side material state; call
// Scene.UpdateMaterialTextures to upload the new texture and rebuild the GPU
// bindings.
//
// Parameters:
//   - tex: the new normal texture, or nil to restore the fallback
func (m *material) SetNormalTexture(tex *common.ImportedTexture) {
	m.normalTexture = tex
}

// SetMetallicRoughnessTexture replaces the metallic-roughness texture reference.
// A nil texture clears the slot so the scene falls back to its default
// metallic-roughness texture. Updating a texture only changes CPU-side material
// state; call Scene.UpdateMaterialTextures to upload the new texture and rebuild
// the GPU bindings.
//
// Parameters:
//   - tex: the new metallic-roughness texture, or nil to restore the fallback
func (m *material) SetMetallicRoughnessTexture(tex *common.ImportedTexture) {
	m.metallicRoughnessTexture = tex
}

// clampUnit clamps v to the [0,1] range, mapping NaN to 0.
//
// Parameters:
//   - v: the value to clamp
//
// Returns:
//   - float32: the clamped value
func clampUnit(v float32) float32 {
	if v != v { // NaN
		return 0
	}
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// InitializeParamsTarget records the params uniform target and returns the full
// initial GPUMaterialParams write for the material's current scalar properties.
func (m *material) InitializeParamsTarget(provider bind_group_provider.BindGroupProvider, binding int) bind_group_provider.BufferWrite {
	m.paramsProvider = provider
	m.paramsBinding = binding

	useMR := float32(0)
	if m.metallicRoughnessTexture != nil {
		useMR = 1.0
	}

	params := GPUMaterialParams{
		AlphaCutoff:  m.alphaCutoff,
		BaseColor:    m.baseColor,
		Metallic:     m.metallic,
		Roughness:    m.roughness,
		UseMRTexture: useMR,
	}

	return bind_group_provider.BufferWrite{
		Provider: provider,
		Binding:  binding,
		Offset:   0,
		Data:     params.Marshal(),
	}
}

// ParamsWrites stages the scalar surface and UseMRTexture writes for the recorded
// params target, returning nil when no target has been recorded.
func (m *material) ParamsWrites() []bind_group_provider.BufferWrite {
	if m.paramsProvider == nil {
		return nil
	}

	alpha := make([]byte, 4)
	binary.LittleEndian.PutUint32(alpha, math.Float32bits(m.alphaCutoff))

	scalars := make([]byte, 24)
	binary.LittleEndian.PutUint32(scalars[0:4], math.Float32bits(m.baseColor[0]))
	binary.LittleEndian.PutUint32(scalars[4:8], math.Float32bits(m.baseColor[1]))
	binary.LittleEndian.PutUint32(scalars[8:12], math.Float32bits(m.baseColor[2]))
	binary.LittleEndian.PutUint32(scalars[12:16], math.Float32bits(m.baseColor[3]))
	binary.LittleEndian.PutUint32(scalars[16:20], math.Float32bits(m.metallic))
	binary.LittleEndian.PutUint32(scalars[20:24], math.Float32bits(m.roughness))

	useMR := make([]byte, 4)
	if m.metallicRoughnessTexture != nil {
		binary.LittleEndian.PutUint32(useMR, math.Float32bits(1.0))
	}

	return []bind_group_provider.BufferWrite{
		{Provider: m.paramsProvider, Binding: m.paramsBinding, Offset: 0, Data: alpha},
		{Provider: m.paramsProvider, Binding: m.paramsBinding, Offset: 32, Data: scalars},
		{Provider: m.paramsProvider, Binding: m.paramsBinding, Offset: 56, Data: useMR},
	}
}

// Snapshot returns a JSON-serializable editor view of this Material.
// It exposes scalar surface properties, texture metadata, the pipeline key, and
// the typed pipeline configuration; GPU resource references (bind groups) are
// excluded.
//
// Returns:
//   - map[string]any: a JSON-ready map of the material's editable fields
func (m *material) Snapshot() map[string]any {
	snapshot := map[string]any{
		"name":                     m.Name(),
		"baseColor":                m.BaseColor(),
		"metallic":                 m.Metallic(),
		"roughness":                m.Roughness(),
		"alphaCutoff":              m.AlphaCutoff(),
		"pipelineKey":              m.PipelineKey(),
		"diffuseTexture":           textureSnapshot(m.DiffuseTexture()),
		"normalTexture":            textureSnapshot(m.NormalTexture()),
		"metallicRoughnessTexture": textureSnapshot(m.MetallicRoughnessTexture()),
	}
	if cfg := m.PipelineConfig(); !cfg.IsZero() {
		snapshot["pipeline"] = cfg.Snapshot()
	}
	return snapshot
}

// textureSnapshot converts a *common.ImportedTexture into a JSON-ready map of
// texture metadata. It returns nil for a nil texture and never copies pixel
// bytes.
//
// Parameters:
//   - t: the imported texture to snapshot, or nil
//
// Returns:
//   - map[string]any: the texture metadata map, or nil if t is nil
func textureSnapshot(t *common.ImportedTexture) map[string]any {
	if t == nil {
		return nil
	}
	return map[string]any{
		"name":     t.Name,
		"path":     t.Path,
		"mimeType": t.MimeType,
		"width":    t.Width,
		"height":   t.Height,
		"hasData":  len(t.Data) > 0,
	}
}
