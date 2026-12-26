package fluid

import (
	"math"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// FluidFieldBuilderOption is a functional option for configuring a
// fluidFieldImpl during construction.
type FluidFieldBuilderOption func(*fluidFieldImpl)

// WithFluidFieldDomain sets the horizontal simulation domain extent in world
// space. Degenerate or inverted extents are sanitized during construction.
//
// Parameters:
//   - minX: the domain minimum x coordinate.
//   - minZ: the domain minimum z coordinate.
//   - maxX: the domain maximum x coordinate.
//   - maxZ: the domain maximum z coordinate.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the domain option to a fluidFieldImpl.
func WithFluidFieldDomain(minX, minZ, maxX, maxZ float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.minX = minX
		f.minZ = minZ
		f.maxX = maxX
		f.maxZ = maxZ
	}
}

// WithFluidFieldCells sets the simulation grid resolution. Values <= 0 are
// sanitized to 1 during construction.
//
// Parameters:
//   - cellsX: the number of simulation cells along x.
//   - cellsZ: the number of simulation cells along z.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the cells option to a fluidFieldImpl.
func WithFluidFieldCells(cellsX, cellsZ int) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.cellsX = cellsX
		f.cellsZ = cellsZ
	}
}

// WithFluidFieldRenderCells sets the render-grid resolution. Values < 1 are
// clamped to 1 during construction.
//
// Parameters:
//   - cellsX: the number of render cells along x.
//   - cellsZ: the number of render cells along z.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the render cells option to a fluidFieldImpl.
func WithFluidFieldRenderCells(cellsX, cellsZ int) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.renderCellsX = cellsX
		f.renderCellsZ = cellsZ
	}
}

// WithFluidFieldBedHeight sets the flat bed elevation used when no bathymetry
// function is configured.
//
// Parameters:
//   - y: the flat bed elevation in world space.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the bed height option to a fluidFieldImpl.
func WithFluidFieldBedHeight(y float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.bedHeight = y
	}
}

// WithFluidFieldBathymetry sets the bed elevation sampling function, overriding
// the flat bed height for every cell. Passing nil is safe and leaves the flat
// bed height in effect.
//
// Parameters:
//   - fn: the bed elevation function taking world-space (x, z) and returning y.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the bathymetry option to a fluidFieldImpl.
func WithFluidFieldBathymetry(fn func(x, z float32) float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.bathymetry = fn
	}
}

// WithFluidFieldInitialLevel sets the default initial surface level used when
// no initial surface function is configured.
//
// Parameters:
//   - y: the initial surface level in world space.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the initial level option to a fluidFieldImpl.
func WithFluidFieldInitialLevel(y float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.initialLevel = y
	}
}

// WithFluidFieldInitialSurface sets the per-cell initial surface sampling
// function, overriding the initial level for every cell. Passing nil is safe
// and leaves the initial level in effect.
//
// Parameters:
//   - fn: the initial surface function taking world-space (x, z) and returning y.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the initial surface option to a fluidFieldImpl.
func WithFluidFieldInitialSurface(fn func(x, z float32) float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.initialSurface = fn
	}
}

// WithFluidFieldSurfaceColor sets the RGBA color applied to mesh vertices.
//
// Parameters:
//   - color: the surface vertex color.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the surface color option to a fluidFieldImpl.
func WithFluidFieldSurfaceColor(color [4]float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.surfaceColor = color
	}
}

// WithFluidFieldGravity sets the gravitational acceleration magnitude applied
// by the shallow-water update.
//
// Parameters:
//   - g: the gravitational acceleration magnitude in m/s^2.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the gravity option to a fluidFieldImpl.
func WithFluidFieldGravity(g float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.gravity = g
	}
}

// WithFluidFieldDamping sets the velocity damping coefficient applied by the
// shallow-water update.
//
// Parameters:
//   - d: the damping coefficient.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the damping option to a fluidFieldImpl.
func WithFluidFieldDamping(d float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.damping = d
	}
}

// WithFluidFieldWetThreshold sets the depth below which a cell is considered
// dry. Dry cells hold zero velocity and render with zero alpha.
//
// Parameters:
//   - h: the wet-depth threshold in world units.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the wet threshold option to a fluidFieldImpl.
func WithFluidFieldWetThreshold(h float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		f.wetThreshold = h
	}
}

// WithFluidFieldShoreFadeDepth sets the depth range over which shoreline
// alpha fades from fully dry (alpha 0) to fully wet. Values <= 0 or NaN/Inf
// are ignored and leave the default in effect.
//
// Parameters:
//   - depth: the shoreline fade depth in world units.
//
// Returns:
//   - FluidFieldBuilderOption: a function that applies the shore fade depth option to a fluidFieldImpl.
func WithFluidFieldShoreFadeDepth(depth float32) FluidFieldBuilderOption {
	return func(f *fluidFieldImpl) {
		if math.IsNaN(float64(depth)) || math.IsInf(float64(depth), 0) || depth <= 0 {
			return
		}
		f.shoreFadeDepth = depth
	}
}

// NewFluidField creates a new FluidField instance with sensible defaults. Use
// FluidFieldBuilderOption values to override the default configuration.
//
// Parameters:
//   - options: variadic list of FluidFieldBuilderOption functions to configure the field.
//
// Returns:
//   - FluidField: a new FluidField instance.
func NewFluidField(options ...FluidFieldBuilderOption) FluidField {
	f := &fluidFieldImpl{
		minX: -500,
		minZ: -500,
		maxX: 500,
		maxZ: 500,

		cellsX: 256,
		cellsZ: 256,

		renderCellsX: 128,
		renderCellsZ: 128,

		bedHeight:    0,
		initialLevel: 1.0,

		surfaceColor: [4]float32{0.1, 0.4, 0.75, 0.62},

		gravity:        9.81,
		damping:        0.02,
		wetThreshold:   0.001,
		shoreFadeDepth: 0.75,

		currentSlice: 0,

		buffers: bind_group_provider.NewBindGroupProvider("fluid_field_buffers"),
		bgps: map[string]bind_group_provider.BindGroupProvider{
			"swe_step":    bind_group_provider.NewBindGroupProvider("fluid_field_swe_step"),
			"mesh_update": bind_group_provider.NewBindGroupProvider("fluid_field_mesh_update"),
		},
		meshProvider:    bind_group_provider.NewBindGroupProvider("fluid_field_mesh"),
		pipelineKeys:    make(map[string]string),
		stagedWriteData: make([]bind_group_provider.BufferWrite, 0, 4),
	}

	for _, opt := range options {
		opt(f)
	}

	f.sanitize()
	f.stageInitialState()
	f.stageInitialGlobals()

	return f
}
