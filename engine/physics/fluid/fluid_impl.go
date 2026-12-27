package fluid

import (
	"encoding/binary"
	"math"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// fluidImpl is the implementation of the Fluid interface. It manages GPU-side
// position-based fluid state including the particle pool, counting-sort grid
// parameters, staged buffer writes, and per-stage bind-group providers.
type fluidImpl struct {
	buffers bind_group_provider.BindGroupProvider
	bgps    map[string]bind_group_provider.BindGroupProvider

	pipelineKeys map[string]string

	stagedWriteData []bind_group_provider.BufferWrite

	maxParticles  int
	maxGridCells  int
	particleCount int

	kernelRadius     float32
	restDensity      float32
	solverIterations int

	adaptiveSolverDisabled  bool
	currentSolverIterations int
	burstClocks             []float32
	burstSince              []float32
	burstFired              []bool

	gravity   [3]float32
	domainMin [3]float32
	domainMax [3]float32

	sCorrK              float32
	relaxationEpsilon   float32
	viscosity           float32
	boundaryRestitution float32
	surfaceTension      float32
	surfaceThreshold    float32
	particleMass        float32

	gridParams    GPUFluidGridParams
	gridCellCount uint32

	heightmap            Heightmap
	heightmapParams      GPUFluidHeightmapParams
	heightmapSampleCount int

	staticColliders           []staticCollider
	staticSDF                 []float32
	staticSDFParams           GPUFluidSDFParams
	staticSDFSampleCount      int
	staticColliderMin         [3]float32
	staticColliderMax         [3]float32
	staticColliderBoundsValid bool

	sdfCellSize         float32
	maxStaticSDFSamples int
	domainExplicit      bool

	maxSources   int
	sourceCount  int
	despawnDepth float32

	maxFluidBodies int
	bodySDFHeaders []GPUFluidBodySDFHeader
	bodySDFAtlas   []float32
	bodySDFCount   int

	surfaceCellSize    float32
	surfaceColor       [4]float32
	maxSurfaceVertices int

	surfaceParams    GPUFluidSurfaceParams
	surfaceNodeCount int
	surfaceCellCount int

	surfaceMeshProvider bind_group_provider.BindGroupProvider

	surfaceExtractionEnabled bool
	surfaceDrawEnabled       bool
	waveAvailable            bool

	waveConfig    SurfaceWaveConfig
	waveEnabled   bool
	waveNX        uint32
	waveNZ        uint32
	waveCurSlice  uint32
	wavePrevSlice uint32
	waveParams    GPUFluidWaveParams

	pendingSources []Source

	// sources is a CPU-side copy of the registered sources with resolved
	// despawn depth, used only for domain derivation.
	sources []Source

	pendingStaticColliders []staticCollider
}

// computeGridParams derives the spatial grid dimensions and cell size from the
// configured domain and kernel radius, storing the result in gridParams and
// gridCellCount. The cell size equals the kernel radius and is grown as needed
// to keep the total cell count within maxGridCells.
func (f *fluidImpl) computeGridParams() {
	for i := 0; i < 3; i++ {
		if f.domainMax[i] <= f.domainMin[i] {
			f.domainMax[i] = f.domainMin[i] + f.kernelRadius
		}
	}

	cellSize := f.kernelRadius
	if cellSize <= 0 {
		cellSize = 0.6
	}

	extent := [3]float32{
		f.domainMax[0] - f.domainMin[0],
		f.domainMax[1] - f.domainMin[1],
		f.domainMax[2] - f.domainMin[2],
	}
	for i := 0; i < 3; i++ {
		if extent[i] <= 0 || math.IsNaN(float64(extent[i])) || math.IsInf(float64(extent[i]), 0) {
			extent[i] = cellSize
		}
	}

	maxCells := uint64(f.maxGridCells)
	if maxCells == 0 {
		maxCells = 1
	}

	dims, total := fluidGridDims(extent, cellSize)

	for iter := 0; iter < 8 && total > maxCells; iter++ {
		scale := math.Cbrt(float64(total) / float64(maxCells))
		if scale < 1.0 {
			scale = 1.0
		}
		cellSize *= float32(scale)
		dims, total = fluidGridDims(extent, cellSize)
	}

	// Guaranteed-fit fallback: keep growing cellSize (which only shrinks the
	// per-axis dimensions) until the product fits within maxCells.
	for total > maxCells {
		scale := math.Cbrt(float64(total)/float64(maxCells)) * 1.01
		cellSize *= float32(scale)
		dims, total = fluidGridDims(extent, cellSize)
	}

	f.gridCellCount = uint32(total)
	f.gridParams = GPUFluidGridParams{
		GridOrigin: [4]float32{f.domainMin[0], f.domainMin[1], f.domainMin[2], cellSize},
		GridDims:   [4]uint32{dims[0], dims[1], dims[2], uint32(total)},
	}
}

// fluidGridDims computes the per-axis grid dimensions for the given extent and
// cell size, clamped so the dimensions and their product cannot overflow.
func fluidGridDims(extent [3]float32, cellSize float32) ([3]uint32, uint64) {
	var dims [3]uint32
	for i := 0; i < 3; i++ {
		d := uint64(math.Ceil(float64(extent[i] / cellSize)))
		if d < 1 {
			d = 1
		}
		if d > math.MaxUint32 {
			d = math.MaxUint32
		}
		dims[i] = uint32(d)
	}
	total := mulSaturating(mulSaturating(uint64(dims[0]), uint64(dims[1])), uint64(dims[2]))
	return dims, total
}

// mulSaturating returns a * b, saturating at math.MaxUint64 on overflow.
func mulSaturating(a, b uint64) uint64 {
	if a != 0 && b > math.MaxUint64/a {
		return math.MaxUint64
	}
	return a * b
}

// packParticles serializes the given CPU particles into a contiguous byte
// buffer matching the GPUFluidParticle layout (64 bytes per particle,
// little-endian).
func (f *fluidImpl) packParticles(particles []Particle) []byte {
	data := make([]byte, len(particles)*64)
	off := 0
	for _, p := range particles {
		pos := [4]float32{p.Position[0], p.Position[1], p.Position[2], 0}
		vel := [4]float32{p.Velocity[0], p.Velocity[1], p.Velocity[2], 0}

		// Position (w = density, starts 0).
		for i := 0; i < 4; i++ {
			binary.LittleEndian.PutUint32(data[off:], math.Float32bits(pos[i]))
			off += 4
		}
		// Velocity (w = lambda, starts 0).
		for i := 0; i < 4; i++ {
			binary.LittleEndian.PutUint32(data[off:], math.Float32bits(vel[i]))
			off += 4
		}
		// PrevPosition (xyz = position, w = 1.0 means live; <= 0.0 means dead).
		for i := 0; i < 3; i++ {
			binary.LittleEndian.PutUint32(data[off:], math.Float32bits(pos[i]))
			off += 4
		}
		binary.LittleEndian.PutUint32(data[off:], math.Float32bits(1.0))
		off += 4
		// Vorticity (xyz = zero, w = source index bitcast as f32).
		for i := 0; i < 3; i++ {
			binary.LittleEndian.PutUint32(data[off:], 0)
			off += 4
		}
		binary.LittleEndian.PutUint32(data[off:], p.SourceIndex)
		off += 4
	}
	return data
}

// float32Bytes serializes a float32 slice into little-endian bytes.
//
// Parameters:
//   - values: the float32 values to serialize.
//
// Returns:
//   - []byte: the little-endian byte buffer.
func float32Bytes(values []float32) []byte {
	data := make([]byte, len(values)*4)
	for i, v := range values {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
	}
	return data
}

// uint32Bytes serializes a uint32 value into little-endian bytes.
//
// Parameters:
//   - value: the uint32 value to serialize.
//
// Returns:
//   - []byte: the little-endian byte buffer.
func uint32Bytes(value uint32) []byte {
	data := make([]byte, 4)
	binary.LittleEndian.PutUint32(data, value)
	return data
}

// configureHeightmap validates the configured heightmap and stages its GPU
// writes. Invalid or absent heightmaps leave the sample count at zero and
// stage no writes.
func (f *fluidImpl) configureHeightmap() {
	f.heightmapSampleCount = 0
	if !f.heightmap.valid() {
		return
	}

	f.heightmapParams = GPUFluidHeightmapParams{
		Origin: [4]float32{f.heightmap.OriginX, f.heightmap.OriginZ, f.heightmap.CellSize, 0},
		Dims:   [4]uint32{uint32(f.heightmap.Width), uint32(f.heightmap.Height), uint32(len(f.heightmap.Heights)), 0},
	}
	f.heightmapSampleCount = len(f.heightmap.Heights)

	f.stagedWriteData = append(f.stagedWriteData,
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingHeightmap,
			Offset:   0,
			Data:     float32Bytes(f.heightmap.Heights),
		},
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingHeightmapParams,
			Offset:   0,
			Data:     f.heightmapParams.Marshal(),
		},
	)
}

// stageStaticSDFWrites stages the baked static SDF samples and parameters. No
// writes are staged when there are no static SDF samples.
func (f *fluidImpl) stageStaticSDFWrites() {
	if f.staticSDFSampleCount == 0 {
		return
	}

	f.stagedWriteData = append(f.stagedWriteData,
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingStaticSDF,
			Offset:   0,
			Data:     float32Bytes(f.staticSDF),
		},
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingStaticSDFParams,
			Offset:   0,
			Data:     f.staticSDFParams.Marshal(),
		},
	)
}

// recomputeDomain derives the solver domain when no explicit domain was
// configured. The derived bounds merge the static collider bounds, the
// heightmap bounds, and every registered source's spawn volume and despawn
// plane, then expand the result by the kernel radius as overflow headroom so
// fluid can spill above open rims and despawn before reaching the domain
// clamp. The existing default domain is kept when no boundary bounds are
// available.
func (f *fluidImpl) recomputeDomain() {
	if f.domainExplicit {
		return
	}

	have := false
	var min, max [3]float32
	if f.staticColliderBoundsValid {
		min, max = f.staticColliderMin, f.staticColliderMax
		have = true
	}
	if f.heightmap.valid() {
		hmin, hmax := f.heightmap.bounds()
		if have {
			min, max = mergeDomainBounds(min, max, hmin)
			min, max = mergeDomainBounds(min, max, hmax)
		} else {
			min, max = hmin, hmax
			have = true
		}
	}
	for _, s := range f.sources {
		r := s.Radius
		if r < 0 {
			r = 0
		}
		j := s.Jitter
		if j < 0 {
			j = 0
		}
		// Burst Jitter is the spawn interval in seconds, not a spatial scatter:
		// a burst spawns in a radius-r sphere. Other kinds use Jitter as spatial
		// scatter (XZ radius r+j, Y half-extent j).
		rz := r + j
		ry := j
		if s.Kind == SourceKindBurst {
			rz = r
			ry = r
		}

		smin := [3]float32{s.Origin[0] - rz, s.Origin[1] - ry, s.Origin[2] - rz}
		smax := [3]float32{s.Origin[0] + rz, s.Origin[1] + ry, s.Origin[2] + rz}
		if have {
			min, max = mergeDomainBounds(min, max, smin)
			min, max = mergeDomainBounds(min, max, smax)
		} else {
			min, max = smin, smax
			have = true
		}

		if s.DespawnDepth > 0 {
			despawnY := s.Origin[1] - s.DespawnDepth
			if despawnY < min[1] {
				min[1] = despawnY
			}
		}
	}

	if have {
		pad := f.kernelRadius
		if pad <= 0 {
			pad = 0.6
		}
		for i := 0; i < 3; i++ {
			min[i] -= pad
			max[i] += pad
		}

		f.domainMin = min
		f.domainMax = max
	}
}

// mergeDomainBounds grows the accumulated bounds to include the point p. The
// bounds must already be initialized by a previous merge or direct assignment.
//
// Parameters:
//   - min: the current minimum bounds.
//   - max: the current maximum bounds.
//   - p: the point to include.
//
// Returns:
//   - [3]float32: the merged minimum bounds.
//   - [3]float32: the merged maximum bounds.
func mergeDomainBounds(min, max, p [3]float32) ([3]float32, [3]float32) {
	for i := 0; i < 3; i++ {
		if p[i] < min[i] {
			min[i] = p[i]
		}
		if p[i] > max[i] {
			max[i] = p[i]
		}
	}
	return min, max
}
