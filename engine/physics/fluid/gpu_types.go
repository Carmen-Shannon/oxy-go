package fluid

import (
	_ "embed"
	"encoding/binary"
	"math"
	"unsafe"
)

// GPUFluidParticleSource is the canonical WGSL definition of the FluidParticle
// struct. Matches GPUFluidParticle layout exactly (64 bytes, std430 aligned).
//
//go:embed assets/fluid-particle.wgsl
var GPUFluidParticleSource string

// GPUFluidParticle is the GPU-aligned representation of a single fluid
// particle. One element per seeded particle in the fluid storage buffer.
// Matches the WGSL FluidParticle struct layout exactly (see
// GPUFluidParticleSource). Size: 64 bytes (std430 / WGSL aligned).
type GPUFluidParticle struct {
	Position     [4]float32 // offset  0: world-space position (xyz), w = density
	Velocity     [4]float32 // offset 16: velocity (xyz), w = XPBD lambda
	PrevPosition [4]float32 // offset 32: pre-prediction position (xyz), w = live flag (1.0 = live, <= 0.0 = dead)
	Vorticity    [4]float32 // offset 48: vorticity (xyz), reused by the boundary stage as the ghost boundary density gradient; w = source index bitcast as f32
}

// Size returns the size of the GPUFluidParticle struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (64)
func (g *GPUFluidParticle) Size() int {
	return int(unsafe.Sizeof(*g))
}

// GPUFluidGlobalsSource is the canonical WGSL definition of the FluidGlobals
// struct. Matches GPUFluidGlobals layout exactly (96 bytes, std430 aligned).
//
//go:embed assets/fluid-globals.wgsl
var GPUFluidGlobalsSource string

// GPUFluidGlobals holds the solver uniforms shared by every fluid compute
// stage. Matches the WGSL FluidGlobals struct layout exactly (see
// GPUFluidGlobalsSource). Size: 96 bytes (std430 / WGSL aligned).
type GPUFluidGlobals struct {
	DeltaTime         float32    // offset  0: fixed timestep in seconds
	KernelRadius      float32    // offset  4: smoothing kernel radius h (also grid cell size)
	RestDensity       float32    // offset  8: reference density rho0 in kg/m^3
	SolverIterations  uint32     // offset 12: density-constraint solver iterations
	SCorrK            float32    // offset 16: s_corr surface-tension constant
	ParticleMass      float32    // offset 20: per-particle mass (rho0 * spacing^3)
	ParticleCount     uint32     // offset 24: number of live particles
	MaxGridCells      uint32     // offset 28: grid cell capacity
	RelaxationEpsilon float32    // offset 32: constraint denominator epsilon
	SurfaceThreshold  float32    // offset 36: surface detection threshold (reserved)
	SourceCount       uint32     // offset 40: number of active particle sources
	BodySDFCount      uint32     // offset 44: number of registered body SDF headers
	Gravity           [4]float32 // offset 48: gravity vector (xyz), w = reserved padding
	DomainMin         [4]float32 // offset 64: domain AABB minimum (xyz), w = reserved padding
	DomainMax         [4]float32 // offset 80: domain AABB maximum (xyz), w = reserved padding
}

// Size returns the size of the GPUFluidGlobals struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (96)
func (g *GPUFluidGlobals) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidGlobals struct into a byte buffer suitable
// for GPU upload. All scalars are written first, followed by the three vec4
// vectors, in little-endian order.
//
// Returns:
//   - []byte: 96-byte buffer ready for GPU upload
func (g *GPUFluidGlobals) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.DeltaTime))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.KernelRadius))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.RestDensity))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.SolverIterations)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.SCorrK))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.ParticleMass))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.ParticleCount)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.MaxGridCells)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.RelaxationEpsilon))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.SurfaceThreshold))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.SourceCount)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.BodySDFCount)
	off += 4

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Gravity[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.DomainMin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.DomainMax[i]))
		off += 4
	}

	return buf
}

// GPUFluidTuningParamsSource is the canonical WGSL definition of the
// FluidTuningParams struct. Matches GPUFluidTuningParams layout exactly (16
// bytes, std430 aligned).
//
//go:embed assets/fluid-tuning-params.wgsl
var GPUFluidTuningParamsSource string

// GPUFluidTuningParams holds the scalar solver tuning values that were
// previously packed into the GPUFluidGlobals vector w-lanes. Matches the WGSL
// FluidTuningParams struct layout exactly (see GPUFluidTuningParamsSource).
// Size: 16 bytes (std430 / WGSL aligned).
type GPUFluidTuningParams struct {
	Viscosity           float32 // offset  0: XSPH viscosity coefficient
	BoundaryRestitution float32 // offset  4: wall-normal restitution [0,1]
	SurfaceTension      float32 // offset  8: cohesion acceleration (m/s^2)
	Reserved            float32 // offset 12: padding
}

// Size returns the size of the GPUFluidTuningParams struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (16)
func (g *GPUFluidTuningParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidTuningParams struct into a byte buffer
// suitable for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 16-byte buffer ready for GPU upload
func (g *GPUFluidTuningParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Viscosity))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.BoundaryRestitution))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.SurfaceTension))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Reserved))
	off += 4

	return buf
}

// GPUFluidGridParamsSource is the canonical WGSL definition of the
// FluidGridParams struct. Matches GPUFluidGridParams layout exactly (32 bytes,
// std430 aligned).
//
//go:embed assets/fluid-grid-params.wgsl
var GPUFluidGridParamsSource string

// GPUFluidGridParams holds the spatial grid parameters shared by the grid
// build and neighbor-gather stages. Matches the WGSL FluidGridParams struct
// layout exactly (see GPUFluidGridParamsSource). Size: 32 bytes.
type GPUFluidGridParams struct {
	GridOrigin [4]float32 // offset  0: grid origin (xyz), w = cell size
	GridDims   [4]uint32  // offset 16: grid dimensions per axis (xyz), w = total cells
}

// Size returns the size of the GPUFluidGridParams struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (32)
func (g *GPUFluidGridParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidGridParams struct into a byte buffer suitable
// for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 32-byte buffer ready for GPU upload
func (g *GPUFluidGridParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.GridOrigin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.GridDims[i])
		off += 4
	}

	return buf
}

// GPUFluidSDFParamsSource is the canonical WGSL definition of the FluidSDFParams
// struct. Matches GPUFluidSDFParams layout exactly (32 bytes, std430 aligned).
//
//go:embed assets/fluid-sdf-params.wgsl
var GPUFluidSDFParamsSource string

// GPUFluidSDFParams holds the baked static SDF grid parameters shared by the
// boundary stage. Matches the WGSL FluidSDFParams struct layout exactly (see
// GPUFluidSDFParamsSource). Size: 32 bytes.
type GPUFluidSDFParams struct {
	GridOrigin [4]float32 // offset  0: grid origin (xyz), w = cell size
	GridDims   [4]uint32  // offset 16: grid dims per axis (xyz), w = total samples (0 = disabled)
}

// Size returns the size of the GPUFluidSDFParams struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (32)
func (g *GPUFluidSDFParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidSDFParams struct into a byte buffer suitable
// for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 32-byte buffer ready for GPU upload
func (g *GPUFluidSDFParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.GridOrigin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.GridDims[i])
		off += 4
	}

	return buf
}

// GPUFluidHeightmapParamsSource is the canonical WGSL definition of the
// FluidHeightmapParams struct. Matches GPUFluidHeightmapParams layout exactly
// (32 bytes, std430 aligned).
//
//go:embed assets/fluid-heightmap-params.wgsl
var GPUFluidHeightmapParamsSource string

// GPUFluidHeightmapParams holds the heightmap grid parameters shared by the
// boundary stage. Matches the WGSL FluidHeightmapParams struct layout exactly
// (see GPUFluidHeightmapParamsSource). Size: 32 bytes.
type GPUFluidHeightmapParams struct {
	Origin [4]float32 // offset  0: x = originX, y = originZ, z = cell size, w = 0
	Dims   [4]uint32  // offset 16: x = width, y = height, z = total samples (0 = disabled), w = 0
}

// Size returns the size of the GPUFluidHeightmapParams struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (32)
func (g *GPUFluidHeightmapParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidHeightmapParams struct into a byte buffer
// suitable for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 32-byte buffer ready for GPU upload
func (g *GPUFluidHeightmapParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Origin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Dims[i])
		off += 4
	}

	return buf
}

// GPUFluidSourceSource is the canonical WGSL definition of the FluidSource
// struct. Matches GPUFluidSource layout exactly (48 bytes, std430 aligned).
//
//go:embed assets/fluid-source.wgsl
var GPUFluidSourceSource string

// GPUFluidSource is the GPU-aligned representation of a single particle
// source. Matches the WGSL FluidSource struct layout exactly (see
// GPUFluidSourceSource). Size: 48 bytes.
type GPUFluidSource struct {
	Origin [4]float32 // offset  0: spawn origin (xyz), w = spawn radius
	Params [4]float32 // offset 16: x = spawn rate, y = spawn velocity, z = jitter, w = despawn depth
	Meta   [4]uint32  // offset 32: x = source kind, y = source index, z = spawn fractional accumulator (f32 bitcast), w = pad
}

// Size returns the size of the GPUFluidSource struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (48)
func (g *GPUFluidSource) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidSource struct into a byte buffer suitable for
// GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 48-byte buffer ready for GPU upload
func (g *GPUFluidSource) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Origin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Params[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Meta[i])
		off += 4
	}

	return buf
}

// GPUFluidBodySDFHeaderSource is the canonical WGSL definition of the
// FluidBodySDFHeader struct. Matches GPUFluidBodySDFHeader layout exactly (48
// bytes, std430 aligned).
//
//go:embed assets/fluid-body-sdf-header.wgsl
var GPUFluidBodySDFHeaderSource string

// GPUFluidBodySDFHeader is the GPU-aligned description of a single dynamic
// body's baked SDF region within the body SDF atlas. Matches the WGSL
// FluidBodySDFHeader struct layout exactly (see
// GPUFluidBodySDFHeaderSource). Size: 48 bytes.
type GPUFluidBodySDFHeader struct {
	Origin       [4]float32 // offset  0: local grid origin (xyz), w = cell size
	Dims         [4]uint32  // offset 16: grid dims per axis (xyz), w = total samples (0 = disabled)
	BodyIndex    uint32     // offset 32: index into the physics GPUBody buffer
	Pad0         uint32     // offset 36: padding
	SampleOffset uint32     // offset 40: word offset into the body SDF atlas
	Pad1         uint32     // offset 44: padding
}

// Size returns the size of the GPUFluidBodySDFHeader struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (48)
func (g *GPUFluidBodySDFHeader) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidBodySDFHeader struct into a byte buffer
// suitable for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 48-byte buffer ready for GPU upload
func (g *GPUFluidBodySDFHeader) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Origin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Dims[i])
		off += 4
	}
	binary.LittleEndian.PutUint32(buf[off:], g.BodyIndex)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.Pad0)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.SampleOffset)
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], g.Pad1)
	off += 4

	return buf
}

// GPUFluidSurfaceParamsSource is the canonical WGSL definition of the
// FluidSurfaceParams struct. Matches GPUFluidSurfaceParams layout exactly (48
// bytes, std430 aligned).
//
//go:embed assets/fluid-surface-params.wgsl
var GPUFluidSurfaceParamsSource string

// GPUFluidSurfaceParams holds the surface extraction grid parameters shared by
// the surface mesh generation stage. Matches the WGSL FluidSurfaceParams
// struct layout exactly (see GPUFluidSurfaceParamsSource). Size: 48 bytes.
type GPUFluidSurfaceParams struct {
	Origin [4]float32 // offset  0: grid origin (xyz), w = cell size
	Dims   [4]uint32  // offset 16: cell dims per axis (xyz), w = total cells
	Color  [4]float32 // offset 32: RGBA surface vertex color
}

// Size returns the size of the GPUFluidSurfaceParams struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (48)
func (g *GPUFluidSurfaceParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidSurfaceParams struct into a byte buffer
// suitable for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 48-byte buffer ready for GPU upload
func (g *GPUFluidSurfaceParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Origin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Dims[i])
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Color[i]))
		off += 4
	}

	return buf
}

// GPUFluidWaveParams is the GPU-aligned description of the optional 2D
// surface-wave overlay. Matches the WaveParams struct declared in
// fluid-wave-inject.wgsl, fluid-wave-step.wgsl, fluid-surface-gradient.wgsl,
// and fluid-surface-mesh.wgsl exactly (64 bytes, std140 aligned).
type GPUFluidWaveParams struct {
	Origin [4]float32 // offset 0: minX, minZ, cellSize, levelY
	Dims   [4]uint32  // offset 16: nx, nz, curSlice, prevSlice
	Params [4]float32 // offset 32: waveSpeed, damping, dt, active
	Inject [4]float32 // offset 48: injectionHeight, minImpactSpeed, sigmaCells, unused
}

// Size returns the size of the GPUFluidWaveParams struct in bytes.
//
// Returns:
//   - uint32: the struct size in bytes (64)
func (g *GPUFluidWaveParams) Size() uint32 {
	return 64
}

// Marshal serializes the GPUFluidWaveParams struct into a byte buffer suitable
// for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 64-byte buffer ready for GPU upload
func (g *GPUFluidWaveParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Origin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Dims[i])
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Params[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Inject[i]))
		off += 4
	}

	return buf
}

// GPUFluidRefractionParams is the GPU-aligned uniform for the lit fragment
// shader's screen-space fluid refraction + depth-based absorption pass. Matches
// the FluidRefractionParams struct declared in lit-frag-csm.wgsl exactly (96
// bytes, std430 aligned).
type GPUFluidRefractionParams struct {
	InvViewProj        [16]float32 // offset  0: inverse view-projection matrix (64 bytes)
	ScreenSize         [2]float32  // offset 64: viewport size in pixels (8 bytes)
	RefractionStrength float32     // offset 72: probe-uv offset scale
	AbsorptionStrength float32     // offset 76: depth-absorption exponent scale
	SoftDistance       float32     // offset 80: intersection smoothstep distance
	MaxThickness       float32     // offset 84: maximum water thickness clamp
	Enabled            float32     // offset 88: >= 0.5 enables the refraction composite
	MinThickness       float32     // offset 92: minimum optical thickness clamp to prevent shallow-edge washout
}

// Size returns the size of the GPUFluidRefractionParams struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (96)
func (g *GPUFluidRefractionParams) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidRefractionParams struct into a byte buffer
// suitable for GPU upload, in little-endian order. The 96-byte layout matches
// the FluidRefractionParams struct declared in lit-frag-csm.wgsl exactly.
//
// Returns:
//   - []byte: 96-byte buffer ready for GPU upload
func (g *GPUFluidRefractionParams) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 16; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.InvViewProj[i]))
		off += 4
	}
	for i := 0; i < 2; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.ScreenSize[i]))
		off += 4
	}
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.RefractionStrength))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.AbsorptionStrength))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.SoftDistance))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.MaxThickness))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Enabled))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.MinThickness))
	off += 4

	return buf
}

// GPUFluidFieldGlobals is the GPU-aligned uniform shared by the far-field
// fluid-field compute stages. Matches the FluidFieldGlobals struct declared in
// fluid-field-swe-step.wgsl and fluid-field-mesh.wgsl exactly. Size: 96 bytes
// (six vec4s, std140 / uniform aligned).
type GPUFluidFieldGlobals struct {
	Origin [4]float32 // offset  0: minX, minZ, cellSizeX, cellSizeZ
	Dims   [4]uint32  // offset 16: cellsX, cellsZ, readSlice, writeSlice
	Params [4]float32 // offset 32: dt, gravity, damping, wetThreshold
	Render [4]uint32  // offset 48: renderNodesX, renderNodesZ, renderCellsX, renderCellsZ
	Color  [4]float32 // offset 64: surface rgba
	Shore  [4]float32 // offset 80: shoreFadeDepth, reserved x3
}

// Size returns the size of the GPUFluidFieldGlobals struct in bytes.
//
// Returns:
//   - int: the struct size in bytes (96)
func (g *GPUFluidFieldGlobals) Size() int {
	return int(unsafe.Sizeof(*g))
}

// Marshal serializes the GPUFluidFieldGlobals struct into a byte buffer
// suitable for GPU upload, in little-endian order.
//
// Returns:
//   - []byte: 96-byte buffer ready for GPU upload
func (g *GPUFluidFieldGlobals) Marshal() []byte {
	buf := make([]byte, g.Size())
	off := 0

	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Origin[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Dims[i])
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Params[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], g.Render[i])
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Color[i]))
		off += 4
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(g.Shore[i]))
		off += 4
	}

	return buf
}
