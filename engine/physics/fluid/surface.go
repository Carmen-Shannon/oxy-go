package fluid

import (
	"math"
)

// updateSurfaceParams derives the surface extraction grid from the configured
// domain and surface cell size, storing the result in surfaceParams,
// surfaceCellCount, and surfaceNodeCount. The cell grid is expanded by one
// full cell on every side beyond the solver domain so reconstruction always
// has outside nodes to close the surface, and the node grid extends one node
// past the cell grid on each axis.
func (f *fluidImpl) updateSurfaceParams() {
	var extent [3]float32
	for i := 0; i < 3; i++ {
		ext := f.domainMax[i] - f.domainMin[i]
		if math.IsNaN(float64(ext)) || math.IsInf(float64(ext), 0) {
			ext = f.kernelRadius
		}
		if ext < f.kernelRadius {
			ext = f.kernelRadius
		}
		extent[i] = ext
	}

	cellSize := f.surfaceCellSize
	if cellSize <= 0 || math.IsNaN(float64(cellSize)) || math.IsInf(float64(cellSize), 0) {
		cellSize = f.kernelRadius * 0.5
	}
	if cellSize <= 0 || math.IsNaN(float64(cellSize)) || math.IsInf(float64(cellSize), 0) {
		cellSize = 0.3
	}

	var dims [3]uint32
	for i := 0; i < 3; i++ {
		d := uint64(math.Ceil(float64(extent[i] / cellSize)))
		if d < 1 {
			d = 1
		}
		// One extra cell on each side keeps outside reconstruction nodes beyond
		// the solver domain so a saturated domain still closes its surface.
		d += 2
		if d > math.MaxUint32 {
			d = math.MaxUint32
		}
		dims[i] = uint32(d)
	}

	cellCount := mulSaturating(mulSaturating(uint64(dims[0]), uint64(dims[1])), uint64(dims[2]))

	var nodeDims [3]uint64
	for i := 0; i < 3; i++ {
		nodeDims[i] = uint64(dims[i]) + 1
	}
	nodeCount := mulSaturating(mulSaturating(nodeDims[0], nodeDims[1]), nodeDims[2])

	if cellCount > math.MaxInt64 {
		cellCount = math.MaxInt64
	}
	if nodeCount > math.MaxInt64 {
		nodeCount = math.MaxInt64
	}

	f.surfaceCellCount = int(cellCount)
	f.surfaceNodeCount = int(nodeCount)
	f.surfaceParams = GPUFluidSurfaceParams{
		Origin: [4]float32{
			f.domainMin[0] - cellSize,
			f.domainMin[1] - cellSize,
			f.domainMin[2] - cellSize,
			cellSize,
		},
		Dims:  [4]uint32{dims[0], dims[1], dims[2], uint32(cellCount)},
		Color: f.surfaceColor,
	}
}
