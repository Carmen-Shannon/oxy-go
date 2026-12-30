// Package model provides a GPU-ready container for loaded 3D model data.
//
// A [Model] holds CPU-side mesh geometry, skeletal hierarchy, animation clips,
// and material properties produced by the loader package. GPU resources are
// initialized by the scene when a model is added. The package also defines
// supporting domain types ([Skeleton], [AnimationClip], [ShadowCullMode]) and
// GPU-aligned vertex/instance structs ([GPUVertex], [GPUSkinnedVertex],
// [GPUModelData]). Instances are created via [NewModel] using the
// option-builder pattern.
package model

import (
	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
)

// Model defines the interface for a loaded 3D model.
// A Model is a GPU-ready container holding mesh data via a BindGroupProvider,
// skeleton hierarchy, animation clips, and material properties.
// It is produced by the Loader after importing and processing a model file.
type Model interface {
	// Name retrieves the model identifier.
	//
	// Returns:
	//   - string: the model name
	Name() string

	// SourcePath returns the file path this model was loaded from.
	// Returns an empty string when the model was not loaded from a path.
	//
	// Returns:
	//   - string: the source file path, or empty when not loaded from a path
	SourcePath() string

	// SetSourcePath sets the file path this model was loaded from.
	// Pass an empty string to clear the source path.
	//
	// Parameters:
	//   - path: the source file path
	SetSourcePath(path string)

	// IsProcedural reports whether this model was constructed procedurally
	// rather than loaded from an external source path.
	//
	// Returns:
	//   - bool: true when the model has no external source path
	IsProcedural() bool

	// SourceLoadMode returns how this model was loaded from its source file.
	//
	// Returns:
	//   - SourceLoadMode: the source load mode
	SourceLoadMode() SourceLoadMode

	// SetSourceLoadMode sets how this model was loaded from its source file.
	//
	// Parameters:
	//   - mode: the source load mode to set
	SetSourceLoadMode(mode SourceLoadMode)

	// SourceGroup returns the source group index of this model. This records the
	// model's position when multiple models are loaded from a single source file.
	//
	// Returns:
	//   - int: the source group index
	SourceGroup() int

	// SetSourceGroup sets the source group index of this model.
	//
	// Parameters:
	//   - group: the source group index to set
	SetSourceGroup(group int)

	// Skinned reports whether this model uses skeletal animation.
	//
	// Returns:
	//   - bool: true if the model has bone data
	Skinned() bool

	// Skeleton retrieves the bone hierarchy for this model.
	// Returns nil for static (non-skinned) models.
	//
	// Returns:
	//   - *Skeleton: the skeleton or nil
	Skeleton() *Skeleton

	// Animations retrieves all animation clips bundled with this model.
	//
	// Returns:
	//   - []*AnimationClip: the animation clips
	Animations() []*AnimationClip

	// ImportedMaterials retrieves the raw material properties imported from the model file.
	//
	// Returns:
	//   - []common.ImportedMaterial: the imported materials
	ImportedMaterials() []common.ImportedMaterial

	// MeshProvider retrieves the BindGroupProvider holding GPU mesh resources.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the mesh provider
	MeshProvider() bind_group_provider.BindGroupProvider

	// ComputePipelineKey returns the unique key for the compute pipeline used by this model's animator.
	// This is used to look up the correct pipeline when creating or updating the animator.
	//
	// Returns:
	//   - string: the compute pipeline key
	ComputePipelineKey() string

	// AnimationCount returns the number of available animation clips.
	//
	// Returns:
	//   - int: the animation count
	AnimationCount() int

	// AnimationNames returns the names of all animation clips.
	//
	// Returns:
	//   - []string: the animation clip names
	AnimationNames() []string

	// VertexData returns the raw vertex data for this model's mesh.
	//
	// Returns:
	//   - []byte: the vertex data
	VertexData() []byte

	// IndexData returns the raw index data for this model's mesh.
	//
	// Returns:
	//   - []byte: the index data
	IndexData() []byte

	// IndexCount returns the number of indices in the model's mesh.
	//
	// Returns:
	//   - int: the index count
	IndexCount() int

	// GetAnimationIndex returns the index of an animation by name, or -1 if not found.
	//
	// Parameters:
	//   - name: the animation clip name to search for
	//
	// Returns:
	//   - int: the animation index, or -1 if not found
	GetAnimationIndex(name string) int

	// RenderMaterials retrieves the render-ready materials for this model.
	// These are GPU-configured Material instances used during DrawCalls,
	// as opposed to the raw common.ImportedMaterial data from the loader.
	//
	// Returns:
	//   - []material.Material: the render-ready materials
	RenderMaterials() []material.Material

	// SetRenderMaterials replaces the render-ready material list for this model.
	//
	// Parameters:
	//   - mats: the render-ready materials to set
	SetRenderMaterials(mats []material.Material)

	// BoundingRadius returns the bounding sphere radius for this model, measured as
	// the maximum vertex distance from the origin. Used by frustum culling.
	//
	// Returns:
	//   - float32: the bounding radius
	BoundingRadius() float32

	// BoundingMin returns the minimum corner of the model's axis-aligned bounding box
	// in model space. Computed from all mesh vertices at load time.
	//
	// Returns:
	//   - [3]float32: the minimum corner (min X, min Y, min Z)
	BoundingMin() [3]float32

	// BoundingMax returns the maximum corner of the model's axis-aligned bounding box
	// in model space. Computed from all mesh vertices at load time.
	//
	// Returns:
	//   - [3]float32: the maximum corner (max X, max Y, max Z)
	BoundingMax() [3]float32

	// SetComputePipelineKey sets the compute pipeline key for this model's animator.
	//
	// Parameters:
	//   - key: the compute pipeline key to set
	SetComputePipelineKey(key string)

	// EffectProvider returns the bind group provider for per-model GPU effect
	// parameters (e.g. a tint uniform), or nil if none has been configured.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the effect provider, or nil
	EffectProvider() bind_group_provider.BindGroupProvider

	// SetEffectProvider assigns a bind group provider for per-model GPU effect parameters.
	//
	// Parameters:
	//   - provider: the effect bind group provider to associate
	SetEffectProvider(provider bind_group_provider.BindGroupProvider)

	// CastsShadows reports whether this model should be rendered into the shadow
	// depth map. Defaults to true. Disable for small or numerous objects (e.g.
	// particles) whose individual shadows are imperceptible and whose shadow-pass
	// draw calls dominate GPU time.
	//
	// Returns:
	//   - bool: true if this model participates in shadow map rendering
	CastsShadows() bool

	// SetCastsShadows sets whether this model should be rendered into the shadow
	// depth map.
	//
	// Parameters:
	//   - casts: true to enable shadow casting, false to skip
	SetCastsShadows(casts bool)

	// ShadowCullMode returns the face culling mode used when rendering this model
	// into the shadow depth map.
	//
	// Returns:
	//   - ShadowCullMode: the shadow cull mode for this model
	ShadowCullMode() ShadowCullMode

	// SetShadowCullMode sets the face culling mode used when rendering this model
	// into the shadow depth map.
	//
	// Parameters:
	//   - mode: the shadow cull mode to use
	SetShadowCullMode(mode ShadowCullMode)

	// SetVertexData sets the raw vertex data for this model's mesh.
	//
	// Parameters:
	//   - data: the vertex data to set
	SetVertexData(data []byte)

	// SetIndexData sets the raw index data for this model's mesh.
	//
	// Parameters:
	//   - data: the index data to set
	SetIndexData(data []byte)

	// SetIndexCount sets the number of indices in the model's mesh.
	//
	// Parameters:
	//   - count: the index count to set
	SetIndexCount(count int)

	// LODCount returns the number of available Level-of-Detail mesh variants.
	// Returns 1 when no LOD data has been set (base mesh only).
	//
	// Returns:
	//   - int: the LOD level count (1 = base only, 3 = base + LOD1 + LOD2)
	LODCount() int

	// LODVertexData returns the raw vertex data for a specific LOD level.
	// Level 0 returns the base mesh vertex data. Out-of-range levels fall back to level 0.
	//
	// Parameters:
	//   - level: the LOD level (0 = base, 1 = LOD1, 2 = LOD2)
	//
	// Returns:
	//   - []byte: the vertex data for the requested LOD level
	LODVertexData(level int) []byte

	// LODIndexData returns the raw index data for a specific LOD level.
	// Level 0 returns the base mesh index data. Out-of-range levels fall back to level 0.
	//
	// Parameters:
	//   - level: the LOD level (0 = base, 1 = LOD1, 2 = LOD2)
	//
	// Returns:
	//   - []byte: the index data for the requested LOD level
	LODIndexData(level int) []byte

	// LODIndexCount returns the number of indices for a specific LOD level.
	// Level 0 returns the base mesh index count. Out-of-range levels fall back to level 0.
	//
	// Parameters:
	//   - level: the LOD level (0 = base, 1 = LOD1, 2 = LOD2)
	//
	// Returns:
	//   - int: the index count for the requested LOD level
	LODIndexCount(level int) int

	// LODMeshProvider returns the BindGroupProvider for a specific LOD level.
	// Level 0 returns the base mesh provider. Out-of-range levels fall back to level 0.
	//
	// Parameters:
	//   - level: the LOD level (0 = base, 1 = LOD1, 2 = LOD2)
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the mesh provider for the requested LOD level
	LODMeshProvider(level int) bind_group_provider.BindGroupProvider

	// Snapshot returns a JSON-serializable editor view of this Model.
	// It exposes identity, source provenance, shadow settings, bounding volume,
	// animation metadata (names and count), LOD count, and render/imported
	// material metadata. For procedurally constructed models (no source path),
	// semantic geometry decoded from the raw vertex and index buffers is included
	// under the "geometry" key. Models loaded from a source path omit geometry and
	// are represented by their source path and load metadata instead.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the model's editable fields
	Snapshot() map[string]any
}

var _ Model = &model{}

func (m *model) SourceLoadMode() SourceLoadMode {
	if m.sourceLoadMode == "" {
		return SourceLoadModeSingle
	}
	return m.sourceLoadMode
}

func (m *model) Name() string                                          { return m.name }
func (m *model) SourcePath() string                                    { return m.sourcePath }
func (m *model) SetSourcePath(path string)                             { m.sourcePath = path }
func (m *model) IsProcedural() bool                                    { return m.sourcePath == "" }
func (m *model) SetSourceLoadMode(mode SourceLoadMode)                 { m.sourceLoadMode = mode }
func (m *model) SourceGroup() int                                      { return m.sourceGroup }
func (m *model) SetSourceGroup(group int)                              { m.sourceGroup = group }
func (m *model) Skinned() bool                                         { return m.skinned }
func (m *model) Skeleton() *Skeleton                                   { return m.skeleton }
func (m *model) Animations() []*AnimationClip                          { return m.animations }
func (m *model) ImportedMaterials() []common.ImportedMaterial          { return m.importedMaterials }
func (m *model) MeshProvider() bind_group_provider.BindGroupProvider   { return m.meshProvider }
func (m *model) ComputePipelineKey() string                            { return m.computePipelineKey }
func (m *model) SetComputePipelineKey(key string)                      { m.computePipelineKey = key }
func (m *model) AnimationCount() int                                   { return len(m.animations) }
func (m *model) VertexData() []byte                                    { return m.vertexData }
func (m *model) SetVertexData(data []byte)                             { m.vertexData = data }
func (m *model) IndexData() []byte                                     { return m.indexData }
func (m *model) SetIndexData(data []byte)                              { m.indexData = data }
func (m *model) IndexCount() int                                       { return m.indexCount }
func (m *model) SetIndexCount(count int)                               { m.indexCount = count }
func (m *model) RenderMaterials() []material.Material                  { return m.renderMaterials }
func (m *model) SetRenderMaterials(mats []material.Material)           { m.renderMaterials = mats }
func (m *model) BoundingRadius() float32                               { return m.boundingRadius }
func (m *model) BoundingMin() [3]float32                               { return m.boundingMin }
func (m *model) BoundingMax() [3]float32                               { return m.boundingMax }
func (m *model) EffectProvider() bind_group_provider.BindGroupProvider { return m.effectProvider }
func (m *model) CastsShadows() bool                                    { return m.castsShadows }
func (m *model) SetCastsShadows(casts bool)                            { m.castsShadows = casts }
func (m *model) ShadowCullMode() ShadowCullMode                        { return m.shadowCullMode }
func (m *model) SetShadowCullMode(mode ShadowCullMode)                 { m.shadowCullMode = mode }

func (m *model) LODCount() int { return 1 + len(m.lodProviders) }

func (m *model) LODVertexData(level int) []byte {
	if level <= 0 || level > len(m.lodVertexData) {
		return m.vertexData
	}
	return m.lodVertexData[level-1]
}

func (m *model) LODIndexData(level int) []byte {
	if level <= 0 || level > len(m.lodIndexData) {
		return m.indexData
	}
	return m.lodIndexData[level-1]
}

func (m *model) LODIndexCount(level int) int {
	if level <= 0 || level > len(m.lodIndexCounts) {
		return m.indexCount
	}
	idx := level - 1
	if idx >= len(m.lodProviders) || m.lodProviders[idx].VertexBuffer() == nil {
		return m.indexCount
	}
	return m.lodIndexCounts[level-1]
}

func (m *model) LODMeshProvider(level int) bind_group_provider.BindGroupProvider {
	if level <= 0 || len(m.lodProviders) == 0 || level > len(m.lodProviders) {
		return m.meshProvider
	}
	idx := level - 1
	if m.lodProviders[idx].VertexBuffer() == nil {
		return m.meshProvider
	}
	return m.lodProviders[idx]
}

func (m *model) SetEffectProvider(provider bind_group_provider.BindGroupProvider) {
	m.effectProvider = provider
}

func (m *model) AnimationNames() []string {
	names := make([]string, len(m.animations))
	for i, anim := range m.animations {
		names[i] = anim.Name
	}
	return names
}

func (m *model) GetAnimationIndex(name string) int {
	for i, anim := range m.animations {
		if anim.Name == name {
			return i
		}
	}
	return -1
}

// Snapshot returns a JSON-serializable editor view of this Model.
// Procedurally constructed models additionally include semantic geometry under
// the "geometry" key; models loaded from a source path omit geometry.
//
// Returns:
//   - map[string]any: a JSON-ready map of the model's editable fields
func (m *model) Snapshot() map[string]any {
	materials := make([]map[string]any, 0, len(m.renderMaterials))
	for _, mat := range m.renderMaterials {
		if mat == nil {
			continue
		}
		materials = append(materials, mat.Snapshot())
	}

	imported := make([]map[string]any, 0, len(m.importedMaterials))
	for _, im := range m.ImportedMaterials() {
		imported = append(imported, map[string]any{
			"name":                     im.Name,
			"baseColor":                im.BaseColor,
			"metallic":                 im.Metallic,
			"roughness":                im.Roughness,
			"diffuseTexturePath":       im.DiffuseTexturePath,
			"normalTexturePath":        im.NormalTexturePath,
			"metallicTexturePath":      im.MetallicTexturePath,
			"diffuseTexture":           importedTextureSnapshot(im.DiffuseTexture),
			"normalTexture":            importedTextureSnapshot(im.NormalTexture),
			"metallicRoughnessTexture": importedTextureSnapshot(im.MetallicRoughnessTexture),
			"alphaMode":                im.AlphaMode,
			"alphaCutoff":              im.AlphaCutoff,
		})
	}

	snapshot := map[string]any{
		"name":              m.Name(),
		"sourcePath":        m.SourcePath(),
		"skinned":           m.Skinned(),
		"procedural":        m.IsProcedural(),
		"sourceLoadMode":    string(m.SourceLoadMode()),
		"sourceGroup":       m.SourceGroup(),
		"castsShadows":      m.CastsShadows(),
		"shadowCullMode":    m.ShadowCullMode(),
		"boundingRadius":    m.BoundingRadius(),
		"boundingMin":       m.BoundingMin(),
		"boundingMax":       m.BoundingMax(),
		"materials":         materials,
		"animationCount":    m.AnimationCount(),
		"animationNames":    m.AnimationNames(),
		"lodCount":          m.LODCount(),
		"indexCount":        m.IndexCount(),
		"importedMaterials": imported,
	}
	if m.IsProcedural() {
		snapshot["geometry"] = m.snapshotGeometry()
	}
	return snapshot
}

// importedTextureSnapshot converts a *common.ImportedTexture into a JSON-ready
// map of texture metadata. It returns nil for a nil texture and never copies
// pixel bytes or exposes GPU sampler staging internals.
//
// Parameters:
//   - t: the imported texture to snapshot, or nil
//
// Returns:
//   - map[string]any: the texture metadata map, or nil if t is nil
func importedTextureSnapshot(t *common.ImportedTexture) map[string]any {
	if t == nil {
		return nil
	}
	return map[string]any{
		"name":           t.Name,
		"path":           t.Path,
		"mimeType":       t.MimeType,
		"width":          t.Width,
		"height":         t.Height,
		"hasData":        len(t.Data) > 0,
		"hasSamplerData": t.SamplerData != nil,
	}
}
