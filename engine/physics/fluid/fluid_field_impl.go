package fluid

import (
	"math"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// fluidFieldImpl is the implementation of the FluidField interface. It manages
// the GPU-side far-field shallow-water state including the two-slice cell state
// buffer, staged buffer writes, and per-stage bind-group providers.
type fluidFieldImpl struct {
	buffers bind_group_provider.BindGroupProvider
	bgps    map[string]bind_group_provider.BindGroupProvider

	meshProvider bind_group_provider.BindGroupProvider

	pipelineKeys map[string]string

	stagedWriteData []bind_group_provider.BufferWrite

	minX float32
	minZ float32
	maxX float32
	maxZ float32

	cellSizeX float32
	cellSizeZ float32

	cellsX int
	cellsZ int

	renderCellsX int
	renderCellsZ int
	renderNodesX int
	renderNodesZ int

	bedHeight      float32
	bathymetry     func(x, z float32) float32
	initialLevel   float32
	initialSurface func(x, z float32) float32

	surfaceColor   [4]float32
	gravity        float32
	damping        float32
	wetThreshold   float32
	shoreFadeDepth float32

	currentSlice uint32
}

// sanitize clamps invalid configuration values to usable bounds and derives
// the cell sizes and render-grid node counts used by the GPU stages.
func (f *fluidFieldImpl) sanitize() {
	if f.cellsX <= 0 {
		f.cellsX = 1
	}
	if f.cellsZ <= 0 {
		f.cellsZ = 1
	}
	if f.renderCellsX < 1 {
		f.renderCellsX = 1
	}
	if f.renderCellsZ < 1 {
		f.renderCellsZ = 1
	}

	f.minX, f.maxX = sanitizeFluidFieldAxis(f.minX, f.maxX)
	f.minZ, f.maxZ = sanitizeFluidFieldAxis(f.minZ, f.maxZ)

	f.cellSizeX = (f.maxX - f.minX) / float32(f.cellsX)
	f.cellSizeZ = (f.maxZ - f.minZ) / float32(f.cellsZ)
	if math.IsNaN(float64(f.cellSizeX)) || math.IsInf(float64(f.cellSizeX), 0) || f.cellSizeX <= 0 {
		f.cellSizeX = 1.0
	}
	if math.IsNaN(float64(f.cellSizeZ)) || math.IsInf(float64(f.cellSizeZ), 0) || f.cellSizeZ <= 0 {
		f.cellSizeZ = 1.0
	}

	if math.IsNaN(float64(f.shoreFadeDepth)) || math.IsInf(float64(f.shoreFadeDepth), 0) || f.shoreFadeDepth <= 0 {
		f.shoreFadeDepth = 0.75
	}

	f.renderNodesX = f.renderCellsX + 1
	f.renderNodesZ = f.renderCellsZ + 1
}

// sanitizeFluidFieldAxis returns a non-degenerate [min, max] extent. NaN or
// infinite bounds fall back to [0, 1], and inverted or degenerate bounds are
// expanded from min by one world unit.
func sanitizeFluidFieldAxis(min, max float32) (float32, float32) {
	if math.IsNaN(float64(min)) || math.IsInf(float64(min), 0) {
		min = 0
	}
	if math.IsNaN(float64(max)) || math.IsInf(float64(max), 0) || max <= min {
		max = min + 1.0
	}
	return min, max
}

// buildGlobals assembles the GPU uniform describing the current fluid-field
// configuration and ping-pong slice mapping.
func (f *fluidFieldImpl) buildGlobals(dt float32, readSlice, writeSlice uint32) GPUFluidFieldGlobals {
	return GPUFluidFieldGlobals{
		Origin: [4]float32{f.minX, f.minZ, f.cellSizeX, f.cellSizeZ},
		Dims:   [4]uint32{uint32(f.cellsX), uint32(f.cellsZ), readSlice, writeSlice},
		Params: [4]float32{dt, f.gravity, f.damping, f.wetThreshold},
		Render: [4]uint32{uint32(f.renderNodesX), uint32(f.renderNodesZ), uint32(f.renderCellsX), uint32(f.renderCellsZ)},
		Color:  f.surfaceColor,
		Shore:  [4]float32{f.shoreFadeDepth, 0, 0, 0},
	}
}

// stageInitialState builds the CPU-side slice-0 cell data and stages its GPU
// write. Each cell stores vec4(depth, 0, 0, bed) at its cell center, with the
// initial depth derived from the surface level minus the bed elevation.
func (f *fluidFieldImpl) stageInitialState() {
	n := f.cellsX * f.cellsZ
	state := make([]float32, n*4)

	off := 0
	for iz := 0; iz < f.cellsZ; iz++ {
		z := f.minZ + (float32(iz)+0.5)*f.cellSizeZ
		for ix := 0; ix < f.cellsX; ix++ {
			x := f.minX + (float32(ix)+0.5)*f.cellSizeX

			bed := f.bedHeight
			if f.bathymetry != nil {
				bed = f.bathymetry(x, z)
			}

			surface := f.initialLevel
			if f.initialSurface != nil {
				surface = f.initialSurface(x, z)
			}

			depth := surface - bed
			if depth < 0 {
				depth = 0
			}

			state[off+0] = depth
			state[off+1] = 0
			state[off+2] = 0
			state[off+3] = bed
			off += 4
		}
	}

	f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: f.buffers,
		Binding:  BindingFluidFieldState,
		Offset:   0,
		Data:     float32Bytes(state),
	})
}

// stageInitialGlobals stages the construction-time globals write with both
// ping-pong slices pointing at slice 0.
func (f *fluidFieldImpl) stageInitialGlobals() {
	globals := f.buildGlobals(0, 0, 0)
	f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: f.buffers,
		Binding:  BindingFluidFieldGlobals,
		Offset:   0,
		Data:     globals.Marshal(),
	})
}

// Snapshot returns a JSON-serializable editor view of this fluid field.
// It exposes the grid extents, render node counts, bed/initial level,
// surface color, and water-interaction scalars only; function closures,
// GPU buffers, and runtime/staged/current-slice state are excluded.
//
// Returns:
//   - map[string]any: a JSON-ready map of the fluid field's editable fields
func (f *fluidFieldImpl) Snapshot() map[string]any {
	return map[string]any{
		"minX":              f.minX,
		"minZ":              f.minZ,
		"maxX":              f.maxX,
		"maxZ":              f.maxZ,
		"cellsX":            f.cellsX,
		"cellsZ":            f.cellsZ,
		"renderCellsX":      f.renderCellsX,
		"renderCellsZ":      f.renderCellsZ,
		"cellSizeX":         f.cellSizeX,
		"cellSizeZ":         f.cellSizeZ,
		"renderNodesX":      f.renderNodesX,
		"renderNodesZ":      f.renderNodesZ,
		"bedHeight":         f.bedHeight,
		"initialLevel":      f.initialLevel,
		"surfaceColor":      f.surfaceColor,
		"gravity":           f.gravity,
		"damping":           f.damping,
		"wetThreshold":      f.wetThreshold,
		"shoreFadeDepth":    f.shoreFadeDepth,
		"hasBathymetry":     f.bathymetry != nil,
		"hasInitialSurface": f.initialSurface != nil,
	}
}
