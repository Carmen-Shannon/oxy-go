package model

import (
	"encoding/binary"
	"math"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/material"
)

// model is the implementation of the Model interface.
type model struct {
	name                  string
	sourcePath            string
	sourceLoadMode        SourceLoadMode
	sourceGroup           int
	skinned               bool
	skeleton              *Skeleton
	animations            []*AnimationClip
	importedMaterials     []common.ImportedMaterial
	renderMaterials       []material.Material
	meshProvider          bind_group_provider.BindGroupProvider
	effectProvider        bind_group_provider.BindGroupProvider
	computePipelineKey    string
	boundingRadius        float32
	boundingMin           [3]float32
	boundingMax           [3]float32
	vertexData, indexData []byte
	indexCount            int
	shadowCullMode        ShadowCullMode
	castsShadows          bool
	lodProviders          []bind_group_provider.BindGroupProvider
	lodVertexData         [][]byte
	lodIndexData          [][]byte
	lodIndexCounts        []int
}

// decodeVertices decodes raw vertex bytes into JSON-safe semantic vertex maps.
// Static vertices use a 64-byte stride; skinned vertices use a 96-byte stride.
// Truncated or malformed trailing bytes are ignored and never panic.
//
// Parameters:
//   - data: the raw vertex bytes to decode
//   - skinned: true to decode skinned (96-byte) vertices, false for static (64-byte)
//
// Returns:
//   - []map[string]any: the decoded vertices, or an empty non-nil slice when data is empty
func decodeVertices(data []byte, skinned bool) []map[string]any {
	stride := StaticVertexStride
	if skinned {
		stride = SkinnedVertexStride
	}

	vertices := []map[string]any{}
	count := len(data) / stride
	for i := 0; i < count; i++ {
		base := i * stride
		vertex := map[string]any{
			"position": decodeFloat3(data[base : base+12]),
			"normal":   decodeFloat3(data[base+12 : base+24]),
			"texCoord": decodeFloat2(data[base+24 : base+32]),
			"color":    decodeFloat4(data[base+32 : base+48]),
			"tangent":  decodeFloat4(data[base+48 : base+64]),
		}
		if skinned {
			vertex["boneIndices"] = decodeUint4(data[base+64 : base+80])
			vertex["boneWeights"] = decodeFloat4(data[base+80 : base+96])
		}
		vertices = append(vertices, vertex)
	}
	return vertices
}

// decodeIndices decodes raw index bytes into little-endian uint32 indices.
// Trailing bytes fewer than 4 are ignored and never panic.
//
// Parameters:
//   - data: the raw index bytes to decode
//
// Returns:
//   - []uint32: the decoded indices, or an empty non-nil slice when data is empty
func decodeIndices(data []byte) []uint32 {
	indices := []uint32{}
	count := len(data) / 4
	for i := 0; i < count; i++ {
		base := i * 4
		indices = append(indices, binary.LittleEndian.Uint32(data[base:base+4]))
	}
	return indices
}

// decodeFloat3 decodes 12 bytes into a [3]float32 using little-endian order.
//
// Parameters:
//   - b: the 12-byte source buffer
//
// Returns:
//   - [3]float32: the decoded floats
func decodeFloat3(b []byte) [3]float32 {
	return [3]float32{
		math.Float32frombits(binary.LittleEndian.Uint32(b[0:4])),
		math.Float32frombits(binary.LittleEndian.Uint32(b[4:8])),
		math.Float32frombits(binary.LittleEndian.Uint32(b[8:12])),
	}
}

// decodeFloat2 decodes 8 bytes into a [2]float32 using little-endian order.
//
// Parameters:
//   - b: the 8-byte source buffer
//
// Returns:
//   - [2]float32: the decoded floats
func decodeFloat2(b []byte) [2]float32 {
	return [2]float32{
		math.Float32frombits(binary.LittleEndian.Uint32(b[0:4])),
		math.Float32frombits(binary.LittleEndian.Uint32(b[4:8])),
	}
}

// decodeFloat4 decodes 16 bytes into a [4]float32 using little-endian order.
//
// Parameters:
//   - b: the 16-byte source buffer
//
// Returns:
//   - [4]float32: the decoded floats
func decodeFloat4(b []byte) [4]float32 {
	return [4]float32{
		math.Float32frombits(binary.LittleEndian.Uint32(b[0:4])),
		math.Float32frombits(binary.LittleEndian.Uint32(b[4:8])),
		math.Float32frombits(binary.LittleEndian.Uint32(b[8:12])),
		math.Float32frombits(binary.LittleEndian.Uint32(b[12:16])),
	}
}

// decodeUint4 decodes 16 bytes into a [4]uint32 using little-endian order.
//
// Parameters:
//   - b: the 16-byte source buffer
//
// Returns:
//   - [4]uint32: the decoded unsigned integers
func decodeUint4(b []byte) [4]uint32 {
	return [4]uint32{
		binary.LittleEndian.Uint32(b[0:4]),
		binary.LittleEndian.Uint32(b[4:8]),
		binary.LittleEndian.Uint32(b[8:12]),
		binary.LittleEndian.Uint32(b[12:16]),
	}
}

// snapshotGeometry builds a JSON-safe semantic geometry map decoded from the
// model's raw vertex and index buffers, including procedural LOD levels when
// present.
//
// Parameters:
//   - m: the model whose geometry should be decoded
//
// Returns:
//   - map[string]any: the semantic geometry map
func (m *model) snapshotGeometry() map[string]any {
	vertices := decodeVertices(m.vertexData, m.Skinned())
	indices := decodeIndices(m.indexData)

	geometry := map[string]any{
		"skinned":     m.Skinned(),
		"vertexCount": len(vertices),
		"indexCount":  len(indices),
		"vertices":    vertices,
		"indices":     indices,
	}

	if m.LODCount() > 1 {
		lods := m.snapshotLODGeometry()
		if len(lods) > 0 {
			geometry["lods"] = lods
		}
	}

	return geometry
}

// snapshotLODGeometry builds JSON-safe semantic geometry maps for procedural
// LOD levels. Levels are 1-based and listed in order.
//
// Parameters:
//   - m: the model whose LOD geometry should be decoded
//
// Returns:
//   - []map[string]any: the decoded LOD geometry maps, or an empty non-nil slice when no LOD data exists
func (m *model) snapshotLODGeometry() []map[string]any {
	levelCount := len(m.lodVertexData)
	if len(m.lodIndexData) > levelCount {
		levelCount = len(m.lodIndexData)
	}

	lods := []map[string]any{}
	for i := 0; i < levelCount; i++ {
		vertices := []map[string]any{}
		if i < len(m.lodVertexData) {
			vertices = decodeVertices(m.lodVertexData[i], m.Skinned())
		}

		indices := []uint32{}
		if i < len(m.lodIndexData) {
			indices = decodeIndices(m.lodIndexData[i])
		}

		lods = append(lods, map[string]any{
			"level":       i + 1,
			"vertices":    vertices,
			"indices":     indices,
			"vertexCount": len(vertices),
			"indexCount":  len(indices),
		})
	}
	return lods
}
