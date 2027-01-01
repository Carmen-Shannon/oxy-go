package fluid

import (
	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// FluidBuilderOption is a functional option for configuring a fluidImpl during
// construction.
type FluidBuilderOption func(*fluidImpl)

// WithMaxParticles sets the particle pool capacity. Values <= 0 are ignored.
//
// Parameters:
//   - maxParticles: the maximum number of fluid particles
//
// Returns:
//   - FluidBuilderOption: a function that applies the max particles option to a fluidImpl
func WithMaxParticles(maxParticles int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if maxParticles <= 0 {
			return
		}
		f.maxParticles = maxParticles
	}
}

// WithKernelRadius sets the smoothing kernel radius, which also defines the
// spatial grid cell size. Values <= 0 are ignored.
//
// Parameters:
//   - kernelRadius: the kernel radius in meters
//
// Returns:
//   - FluidBuilderOption: a function that applies the kernel radius option to a fluidImpl
func WithKernelRadius(kernelRadius float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if kernelRadius <= 0 {
			return
		}
		f.kernelRadius = kernelRadius
	}
}

// WithRestDensity sets the reference density used by the density constraint.
// Values <= 0 are ignored.
//
// Parameters:
//   - restDensity: the rest density in kg/m^3
//
// Returns:
//   - FluidBuilderOption: a function that applies the rest density option to a fluidImpl
func WithRestDensity(restDensity float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if restDensity <= 0 {
			return
		}
		f.restDensity = restDensity
	}
}

// WithSolverIterations sets the number of density-constraint solver iterations
// per step. Values <= 0 are ignored.
//
// Parameters:
//   - iterations: the solver iteration count
//
// Returns:
//   - FluidBuilderOption: a function that applies the solver iterations option to a fluidImpl
func WithSolverIterations(iterations int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if iterations <= 0 {
			return
		}
		f.solverIterations = iterations
	}
}

// WithGravity sets the gravity vector applied to fluid particles.
//
// Parameters:
//   - gravity: the gravity vector in m/s^2
//
// Returns:
//   - FluidBuilderOption: a function that applies the gravity option to a fluidImpl
func WithGravity(gravity [3]float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		f.gravity = gravity
	}
}

// WithViscosity sets the XSPH kinematic viscosity coefficient applied in the
// velocity stage to damp high-frequency relative neighbor motion. Negative
// values are ignored; 0 disables XSPH.
//
// Parameters:
//   - viscosity: the XSPH viscosity coefficient
//
// Returns:
//   - FluidBuilderOption: a function that applies the viscosity option to a fluidImpl
func WithViscosity(viscosity float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if viscosity < 0 {
			return
		}
		f.viscosity = viscosity
	}
}

// WithSurfaceTension sets the pairwise cohesion acceleration used to emulate
// surface tension. Values < 0 are ignored; 0 disables cohesion.
//
// Parameters:
//   - tension: the cohesion strength in m/s^2
//
// Returns:
//   - FluidBuilderOption: a function that applies the surface tension option to a fluidImpl
func WithSurfaceTension(tension float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if tension < 0 {
			return
		}
		f.surfaceTension = tension
	}
}

// WithSCorrK sets the s_corr surface-tension constant used by the density
// correction stage. Negative values are ignored; 0 disables s_corr.
//
// Parameters:
//   - k: the s_corr surface-tension constant
//
// Returns:
//   - FluidBuilderOption: a function that applies the s_corr constant option to a fluidImpl
func WithSCorrK(k float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if k < 0 {
			return
		}
		f.sCorrK = k
	}
}

// WithRelaxationEpsilon sets the relaxation epsilon added to the density
// constraint denominator. Values <= 0 are ignored.
//
// Parameters:
//   - epsilon: the constraint denominator epsilon
//
// Returns:
//   - FluidBuilderOption: a function that applies the relaxation epsilon option to a fluidImpl
func WithRelaxationEpsilon(epsilon float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if epsilon <= 0 {
			return
		}
		f.relaxationEpsilon = epsilon
	}
}

// WithBoundaryRestitution sets the boundary restitution coefficient applied to
// wall-normal impacts in the velocity stage. Negative values are ignored and
// values greater than 1 are clamped to 1; 0 preserves inelastic stops.
//
// Parameters:
//   - restitution: the boundary restitution coefficient in [0,1]
//
// Returns:
//   - FluidBuilderOption: a function that applies the boundary restitution option to a fluidImpl
func WithBoundaryRestitution(restitution float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if restitution < 0 {
			return
		}
		if restitution > 1 {
			restitution = 1
		}
		f.boundaryRestitution = restitution
	}
}

// WithDomain sets the analytical domain AABB that bounds the spatial grid. The
// per-axis values are applied as given; Step sanitizes inverted or degenerate
// extents.
//
// Parameters:
//   - min: the domain minimum corner
//   - max: the domain maximum corner
//
// Returns:
//   - FluidBuilderOption: a function that applies the domain option to a fluidImpl
func WithDomain(min, max [3]float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		f.domainMin = min
		f.domainMax = max
		f.domainExplicit = true
	}
}

// WithMaxGridCells sets the spatial grid cell capacity. Values <= 0 are ignored.
//
// Parameters:
//   - maxCells: the maximum number of grid cells
//
// Returns:
//   - FluidBuilderOption: a function that applies the max grid cells option to a fluidImpl
func WithMaxGridCells(maxCells int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if maxCells <= 0 {
			return
		}
		f.maxGridCells = maxCells
	}
}

// WithMaxSources sets the particle source table capacity. Values <= 0 are
// ignored.
//
// Parameters:
//   - maxSources: the maximum number of particle sources
//
// Returns:
//   - FluidBuilderOption: a function that applies the max sources option to a fluidImpl
func WithMaxSources(maxSources int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if maxSources <= 0 {
			return
		}
		f.maxSources = maxSources
	}
}

// WithDespawnDepth sets the default despawn depth applied to sources that do
// not specify their own. Values <= 0 are ignored.
//
// Parameters:
//   - depth: the default despawn depth in meters
//
// Returns:
//   - FluidBuilderOption: a function that applies the despawn depth option to a fluidImpl
func WithDespawnDepth(depth float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if depth <= 0 {
			return
		}
		f.despawnDepth = depth
	}
}

// WithSource queues a particle source to be registered after all options are
// applied, so option ordering relative to WithMaxSources is deterministic.
//
// Parameters:
//   - source: the source to queue
//
// Returns:
//   - FluidBuilderOption: a function that queues the source on a fluidImpl
func WithSource(source Source) FluidBuilderOption {
	return func(f *fluidImpl) {
		f.pendingSources = append(f.pendingSources, source)
	}
}

// WithHeightmap sets the optional heightmap boundary, storing a deep copy of
// the supplied heights. A nil or empty heights slice leaves the heightmap
// disabled.
//
// Parameters:
//   - hm: the heightmap configuration
//
// Returns:
//   - FluidBuilderOption: a function that applies the heightmap option to a fluidImpl
func WithHeightmap(hm Heightmap) FluidBuilderOption {
	return func(f *fluidImpl) {
		hm.Heights = append([]float32(nil), hm.Heights...)
		f.heightmap = hm
	}
}

// WithStaticCollider queues a model to be baked as a static SDF boundary with
// an identity column-major transform after all options are applied.
//
// Parameters:
//   - mdl: the model providing the collision geometry
//
// Returns:
//   - FluidBuilderOption: a function that queues the static collider on a fluidImpl
func WithStaticCollider(mdl model.Model) FluidBuilderOption {
	return func(f *fluidImpl) {
		f.pendingStaticColliders = append(f.pendingStaticColliders, staticCollider{
			mdl:         mdl,
			modelMatrix: common.Identity4(),
		})
	}
}

// WithStaticSDFCellSize sets the static SDF grid cell size. Values <= 0 are
// ignored, in which case the cell size defaults to half the kernel radius.
//
// Parameters:
//   - cellSize: the SDF cell size in world units
//
// Returns:
//   - FluidBuilderOption: a function that applies the SDF cell size option to a fluidImpl
func WithStaticSDFCellSize(cellSize float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if cellSize <= 0 {
			return
		}
		f.sdfCellSize = cellSize
	}
}

// WithMaxStaticSDFSamples sets the maximum static SDF sample count. Values <= 0
// are ignored.
//
// Parameters:
//   - samples: the maximum number of SDF samples
//
// Returns:
//   - FluidBuilderOption: a function that applies the max SDF samples option to a fluidImpl
func WithMaxStaticSDFSamples(samples int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if samples <= 0 {
			return
		}
		f.maxStaticSDFSamples = samples
	}
}

// WithMaxFluidBodies sets the maximum number of dynamic bodies that can be
// registered as per-body SDF boundaries. Values <= 0 are ignored.
//
// Parameters:
//   - maxBodies: the maximum number of dynamic fluid bodies
//
// Returns:
//   - FluidBuilderOption: a function that applies the max fluid bodies option to a fluidImpl
func WithMaxFluidBodies(maxBodies int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if maxBodies <= 0 {
			return
		}
		f.maxFluidBodies = maxBodies
	}
}

// WithSurfaceCellSize sets the surface extraction grid cell size. Values <= 0
// are ignored, in which case the cell size defaults to half the kernel radius.
//
// Parameters:
//   - cellSize: the surface grid cell size in world units
//
// Returns:
//   - FluidBuilderOption: a function that applies the surface cell size option to a fluidImpl
func WithSurfaceCellSize(cellSize float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if cellSize <= 0 {
			return
		}
		f.surfaceCellSize = cellSize
	}
}

// WithSurfaceThreshold sets the density threshold used to classify surface
// particles during surface extraction. Values <= 0 are ignored.
//
// Parameters:
//   - threshold: the surface detection density threshold
//
// Returns:
//   - FluidBuilderOption: a function that applies the surface threshold option to a fluidImpl
func WithSurfaceThreshold(threshold float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		if threshold <= 0 {
			return
		}
		f.surfaceThreshold = threshold
	}
}

// WithSurfaceColor sets the RGBA color applied to extracted surface vertices.
//
// Parameters:
//   - color: the surface vertex color
//
// Returns:
//   - FluidBuilderOption: a function that applies the surface color option to a fluidImpl
func WithSurfaceColor(color [4]float32) FluidBuilderOption {
	return func(f *fluidImpl) {
		f.surfaceColor = color
	}
}

// WithMaxSurfaceVertices sets the maximum number of surface mesh vertices that
// can be emitted by the surface extraction stage. Values <= 0 are ignored.
//
// Parameters:
//   - vertices: the maximum surface vertex count
//
// Returns:
//   - FluidBuilderOption: a function that applies the max surface vertices option to a fluidImpl
func WithMaxSurfaceVertices(vertices int) FluidBuilderOption {
	return func(f *fluidImpl) {
		if vertices <= 0 {
			return
		}
		f.maxSurfaceVertices = vertices
	}
}

// WithSurfaceWave configures the optional 2D surface-wave overlay. The
// configuration is always applied; validation, default fallback, and grid
// derivation happen in configureSurfaceWave during construction.
//
// Parameters:
//   - config: the surface wave configuration
//
// Returns:
//   - FluidBuilderOption: a function that applies the surface wave option to a fluidImpl
func WithSurfaceWave(config SurfaceWaveConfig) FluidBuilderOption {
	return func(f *fluidImpl) {
		f.waveConfig = config
	}
}

// NewFluid creates a new Fluid instance with sensible defaults. Use
// FluidBuilderOption values to override the default configuration. The
// per-particle mass is derived internally as restDensity * spacing^3 with
// spacing = kernelRadius * 0.5.
//
// Parameters:
//   - options: variadic list of FluidBuilderOption functions to configure the solver
//
// Returns:
//   - Fluid: a new Fluid instance
func NewFluid(options ...FluidBuilderOption) Fluid {
	f := &fluidImpl{
		maxParticles:             200000,
		kernelRadius:             0.6,
		restDensity:              1000,
		solverIterations:         3,
		gravity:                  [3]float32{0, -9.81, 0},
		domainMin:                [3]float32{-10, -10, -10},
		domainMax:                [3]float32{10, 10, 10},
		maxGridCells:             1 << 20,
		sCorrK:                   0.0001,
		relaxationEpsilon:        0.000001,
		surfaceThreshold:         0.5,
		maxSources:               16,
		despawnDepth:             10,
		sdfCellSize:              0,
		maxStaticSDFSamples:      4 << 20,
		maxFluidBodies:           32,
		surfaceCellSize:          0,
		surfaceColor:             [4]float32{0.12, 0.45, 0.85, 1.0},
		maxSurfaceVertices:       250000,
		surfaceMeshProvider:      bind_group_provider.NewBindGroupProvider("fluid_surface_mesh"),
		surfaceExtractionEnabled: true,
		surfaceDrawEnabled:       true,
		buffers:                  bind_group_provider.NewBindGroupProvider("fluid_buffers"),
		bgps: map[string]bind_group_provider.BindGroupProvider{
			"grid_clear":            bind_group_provider.NewBindGroupProvider("fluid_grid_clear"),
			"grid_count":            bind_group_provider.NewBindGroupProvider("fluid_grid_count"),
			"grid_scan":             bind_group_provider.NewBindGroupProvider("fluid_grid_scan"),
			"grid_block_offsets":    bind_group_provider.NewBindGroupProvider("fluid_grid_block_offsets"),
			"grid_finalize":         bind_group_provider.NewBindGroupProvider("fluid_grid_finalize"),
			"grid_scatter":          bind_group_provider.NewBindGroupProvider("fluid_grid_scatter"),
			"neighbor_build":        bind_group_provider.NewBindGroupProvider("fluid_neighbor_build"),
			"predict":               bind_group_provider.NewBindGroupProvider("fluid_predict"),
			"density":               bind_group_provider.NewBindGroupProvider("fluid_density"),
			"correct":               bind_group_provider.NewBindGroupProvider("fluid_correct"),
			"apply_correct":         bind_group_provider.NewBindGroupProvider("fluid_apply_correct"),
			"velocity":              bind_group_provider.NewBindGroupProvider("fluid_velocity"),
			"wave_inject":           bind_group_provider.NewBindGroupProvider("fluid_wave_inject"),
			"boundary":              bind_group_provider.NewBindGroupProvider("fluid_boundary"),
			"despawn":               bind_group_provider.NewBindGroupProvider("fluid_despawn"),
			"spawn":                 bind_group_provider.NewBindGroupProvider("fluid_spawn"),
			"dispatch_args":         bind_group_provider.NewBindGroupProvider("fluid_dispatch_args"),
			"coupling":              bind_group_provider.NewBindGroupProvider("fluid_coupling"),
			"surface_density":       bind_group_provider.NewBindGroupProvider("fluid_surface_density"),
			"surface_smooth":        bind_group_provider.NewBindGroupProvider("fluid_surface_smooth"),
			"surface_smooth_x":      bind_group_provider.NewBindGroupProvider("fluid_surface_smooth_x"),
			"surface_mesh":          bind_group_provider.NewBindGroupProvider("fluid_surface_mesh"),
			"surface_mesh_finalize": bind_group_provider.NewBindGroupProvider("fluid_surface_mesh_finalize"),
			"surface_gradient":      bind_group_provider.NewBindGroupProvider("fluid_surface_gradient"),
			"surface_bounds_reset":  bind_group_provider.NewBindGroupProvider("fluid_surface_bounds_reset"),
			"surface_bounds_reduce": bind_group_provider.NewBindGroupProvider("fluid_surface_bounds_reduce"),
			"wave_step":             bind_group_provider.NewBindGroupProvider("fluid_wave_step"),
		},
		pipelineKeys:    make(map[string]string),
		stagedWriteData: make([]bind_group_provider.BufferWrite, 0, 16),
	}

	for _, opt := range options {
		opt(f)
	}

	spacing := f.kernelRadius * 0.5
	if f.kernelRadius <= 0 || f.restDensity <= 0 || spacing <= 0 {
		f.particleMass = 1.0
	} else {
		f.particleMass = f.restDensity * spacing * spacing * spacing
	}

	if f.sdfCellSize <= 0 {
		f.sdfCellSize = spacing
	}
	if f.sdfCellSize <= 0 {
		f.sdfCellSize = 0.3
	}

	f.configureHeightmap()

	for _, c := range f.pendingStaticColliders {
		if err := f.AddStaticCollider(c.mdl, c.modelMatrix); err != nil {
			panic("fluid: static collider bake failed: " + err.Error())
		}
	}
	f.pendingStaticColliders = nil

	for _, s := range f.pendingSources {
		f.AddSource(s)
	}
	f.pendingSources = nil

	f.recomputeDomain()
	f.updateSurfaceParams()
	f.configureSurfaceWave()

	return f
}
