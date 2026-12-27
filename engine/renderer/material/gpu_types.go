package material

import (
	_ "embed"
	"encoding/binary"
	"math"
	"unsafe"
)

// GPUMaterialParams holds per-material scalar parameters for the GPU uniform buffer.
type GPUMaterialParams struct {
	AlphaCutoff           float32    // offset  0: alpha discard threshold
	ShadowNormalBiasScale float32    // offset  4: CSM normal bias multiplier (<= 0 means shader default 1.0)
	ContactShadowExcluded float32    // offset  8: >= 0.5 disables screen-space contact shadow darkening
	ShadowNormalBiasFloor float32    // offset 12: minimum CSM normal bias factor used in max(1 - NdotL, floor)
	SSRExcluded           float32    // offset 16: >= 0.5 excludes the surface from SSR (written as negative roughness)
	FluidSurface          float32    // offset 20: >= 0.5 marks a fluid surface; 1.0 = pool layer (eligible for refraction composite); >= 1.5 = airborne layer (drawn over pool)
	FluidClipMin          float32    // offset 24: translucency clip lower bound (active when FluidSurface >= 0.5)
	FluidClipMax          float32    // offset 28: translucency clip upper bound (active when FluidSurface >= 0.5)
	BaseColor             [4]float32 // offset 32: albedo/diffuse RGBA color
	Metallic              float32    // offset 48: metallic factor
	Roughness             float32    // offset 52: roughness factor
	UseMRTexture          float32    // offset 56: >= 0.5 means multiply sampled MR texture by factors; < 0.5 means use Metallic/Roughness directly
	_pad                  float32    // offset 60: reserved (zero)
}

// Size returns the byte size of GPUMaterialParams as a GPU uniform buffer (64 bytes, std140 padded).
func (g *GPUMaterialParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes GPUMaterialParams to a 64-byte little-endian buffer.
func (g *GPUMaterialParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	binary.LittleEndian.PutUint32(buf[0:4], math.Float32bits(g.AlphaCutoff))
	binary.LittleEndian.PutUint32(buf[4:8], math.Float32bits(g.ShadowNormalBiasScale))
	binary.LittleEndian.PutUint32(buf[8:12], math.Float32bits(g.ContactShadowExcluded))
	binary.LittleEndian.PutUint32(buf[12:16], math.Float32bits(g.ShadowNormalBiasFloor))
	binary.LittleEndian.PutUint32(buf[16:20], math.Float32bits(g.SSRExcluded))
	binary.LittleEndian.PutUint32(buf[20:24], math.Float32bits(g.FluidSurface))
	binary.LittleEndian.PutUint32(buf[24:28], math.Float32bits(g.FluidClipMin))
	binary.LittleEndian.PutUint32(buf[28:32], math.Float32bits(g.FluidClipMax))
	binary.LittleEndian.PutUint32(buf[32:36], math.Float32bits(g.BaseColor[0]))
	binary.LittleEndian.PutUint32(buf[36:40], math.Float32bits(g.BaseColor[1]))
	binary.LittleEndian.PutUint32(buf[40:44], math.Float32bits(g.BaseColor[2]))
	binary.LittleEndian.PutUint32(buf[44:48], math.Float32bits(g.BaseColor[3]))
	binary.LittleEndian.PutUint32(buf[48:52], math.Float32bits(g.Metallic))
	binary.LittleEndian.PutUint32(buf[52:56], math.Float32bits(g.Roughness))
	binary.LittleEndian.PutUint32(buf[56:60], math.Float32bits(g.UseMRTexture))
	binary.LittleEndian.PutUint32(buf[60:64], math.Float32bits(g._pad))
	return buf
}

// GPUOverlayParamsSource is the canonical WGSL definition of the OverlayParams struct.
// Matches GPUOverlayParams layout exactly (16 bytes, std430 aligned).
//
//go:embed assets/overlay-params.wgsl
var GPUOverlayParamsSource string

// GPUOverlayParams is the GPU-aligned uniform for the overlay fragment shader.
// Matches the WGSL OverlayParams struct layout exactly (see GPUOverlayParamsSource).
// Size: 16 bytes (one vec4<f32>, std430 aligned).
type GPUOverlayParams struct {
	OverlayColor [4]float32 // offset 0: RGBA overlay color written to all fragments (16 bytes)
}

// Size returns the size of the GPUOverlayParams struct in bytes.
//
// Returns:
//   - int: the size of the struct in bytes.
func (g *GPUOverlayParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUOverlayParams struct into a byte buffer suitable for GPU upload.
//
// Returns:
//   - []byte: 16-byte buffer ready for GPU upload.
func (g *GPUOverlayParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	binary.LittleEndian.PutUint32(buf[0:4], math.Float32bits(g.OverlayColor[0]))
	binary.LittleEndian.PutUint32(buf[4:8], math.Float32bits(g.OverlayColor[1]))
	binary.LittleEndian.PutUint32(buf[8:12], math.Float32bits(g.OverlayColor[2]))
	binary.LittleEndian.PutUint32(buf[12:16], math.Float32bits(g.OverlayColor[3]))
	return buf
}

// GPUEffectParamsSource is the canonical WGSL definition of the EffectParams struct.
// Matches GPUEffectParams layout exactly (16 bytes, std430 aligned).
//
//go:embed assets/effect-params.wgsl
var GPUEffectParamsSource string

// GPUEffectParams is the GPU-aligned uniform for the textured and skinned-rainbow fragment shaders.
// The RGB channels set the tint color; the alpha channel controls the tint blend intensity
// (0.0 = no tint, 1.0 = fully tinted).
// Matches the WGSL EffectParams struct layout exactly (see GPUEffectParamsSource).
// Size: 16 bytes (one vec4<f32>, std430 aligned).
type GPUEffectParams struct {
	TintColor [4]float32 // offset 0: RGB tint color + alpha blend intensity (16 bytes)
}

// Size returns the size of the GPUEffectParams struct in bytes.
//
// Returns:
//   - int: the size of the struct in bytes.
func (g *GPUEffectParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUEffectParams struct into a byte buffer suitable for GPU upload.
//
// Returns:
//   - []byte: 16-byte buffer ready for GPU upload.
func (g *GPUEffectParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	binary.LittleEndian.PutUint32(buf[0:4], math.Float32bits(g.TintColor[0]))
	binary.LittleEndian.PutUint32(buf[4:8], math.Float32bits(g.TintColor[1]))
	binary.LittleEndian.PutUint32(buf[8:12], math.Float32bits(g.TintColor[2]))
	binary.LittleEndian.PutUint32(buf[12:16], math.Float32bits(g.TintColor[3]))
	return buf
}
