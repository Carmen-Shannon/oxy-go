// Package fluid provides a GPU-accelerated position-based fluid (PBF) solver
// for the oxy-go engine.
//
// The [Fluid] interface exposes the solver surface: particle seeding, fixed-rate
// stepping, staged GPU buffer writes, and per-stage bind-group providers. The
// solver uses a counting-sort spatial grid and density-constraint iterations,
// mirroring the bind-group and staged-write architecture of the engine's
// rigid-body physics subsystem. Instances are created via [NewFluid] using
// functional options.
package fluid

import (
	"errors"

	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

// Fluid defines the interface for the GPU-accelerated position-based fluid
// solver subsystem.
type Fluid interface {
	// Buffers returns the primary bind-group provider holding the shared fluid
	// storage buffers (particles, globals, and grid params).
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the primary fluid bind-group provider
	Buffers() bind_group_provider.BindGroupProvider

	// Bgp returns the named per-stage bind-group provider.
	//
	// Parameters:
	//   - key: the stage key (e.g. "predict", "density")
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the provider for the stage, or nil if unknown
	Bgp(key string) bind_group_provider.BindGroupProvider

	// PipelineKey returns the pipeline key registered for a stage.
	//
	// Parameters:
	//   - key: the stage key
	//
	// Returns:
	//   - string: the pipeline key, or "" if unregistered
	PipelineKey(key string) string

	// SetPipelineKey registers a pipeline key for a stage.
	//
	// Parameters:
	//   - name: the stage key
	//   - key: the pipeline key to associate with the stage
	SetPipelineKey(name, key string)

	// StagedWriteData drains the GPU buffer writes staged by the last Step or
	// AddParticles call, resetting the internal staging buffer.
	//
	// Returns:
	//   - []bind_group_provider.BufferWrite: the staged buffer writes
	StagedWriteData() []bind_group_provider.BufferWrite

	// Step advances the fluid solver by one fixed timestep, staging the GPU
	// writes required for the next solver dispatch.
	//
	// Parameters:
	//   - fixedDt: the fixed timestep in seconds (values <= 0 fall back to 1/60)
	//   - substeps: the number of substeps the owning scene intends to run; the
	//     scene owns substep cadence, so a single step is performed here
	Step(fixedDt float32, substeps int)

	// AddParticles seeds up to the remaining particle capacity, staging one
	// contiguous GPU write for the new particles.
	//
	// AddParticles is intended for initial seeding; when GPU sources are
	// active it should be called before stepping because it reinitializes
	// the fresh-slot frontier.
	//
	// Parameters:
	//   - particles: the particles to add
	//
	// Returns:
	//   - int: the number of particles actually added
	AddParticles(particles []Particle) int

	// ParticleCount returns the number of particles currently seeded.
	//
	// Returns:
	//   - int: the current particle count
	ParticleCount() int

	// SimulationParticleCount returns the number of particle slots the solver
	// dispatches over each step. When a GPU spawner is active (sourceCount >
	// 0) every pool slot is processed and dead slots are skipped, otherwise
	// only the currently seeded particles are processed.
	//
	// Returns:
	//   - uint32: the simulation particle count
	SimulationParticleCount() uint32

	// MaxParticles returns the particle pool capacity.
	//
	// Returns:
	//   - int: the maximum number of particles
	MaxParticles() int

	// MaxGridCells returns the spatial grid cell capacity.
	//
	// Returns:
	//   - int: the maximum number of grid cells
	MaxGridCells() int

	// GridCellCount returns the grid cell count computed by the last Step call.
	//
	// Returns:
	//   - uint32: the total number of grid cells
	GridCellCount() uint32

	// SolverIterations returns the configured number of density-constraint
	// solver iterations per step.
	//
	// Returns:
	//   - int: the solver iteration count
	SolverIterations() int

	// AddSource registers a new particle source and stages its GPU write. The
	// source's despawn depth falls back to the configured default when it is
	// not positive. Registering a source refreshes the derived solver domain
	// and surface grid parameters, because the source spawn volume and despawn
	// plane contribute to the derived bounds.
	//
	// Parameters:
	//   - source: the source to add.
	//
	// Returns:
	//   - int: the source index, or -1 when the source table is at capacity
	AddSource(source Source) int

	// MaxSources returns the particle source table capacity.
	//
	// Returns:
	//   - int: the maximum number of sources
	MaxSources() int

	// AddStaticCollider bakes the given model as a static SDF boundary and
	// stages the resulting SDF data. On error the solver state is unchanged.
	//
	// Parameters:
	//   - mdl: the model providing the collision geometry.
	//   - modelMatrix: the column-major world transform for the model.
	//
	// Returns:
	//   - error: non-nil when baking fails
	AddStaticCollider(mdl model.Model, modelMatrix [16]float32) error

	// StaticSDFSampleCount returns the number of baked static SDF samples, or
	// zero when no static collider is present.
	//
	// Returns:
	//   - int: the static SDF sample count
	StaticSDFSampleCount() int

	// AddDynamicBody bakes the given model as a local SDF body boundary and
	// stages the resulting SDF data. The baked samples are appended to the body
	// SDF atlas and referenced by the supplied body index. On error the solver
	// state is unchanged.
	//
	// Parameters:
	//   - mdl: the model providing the collision geometry.
	//   - modelMatrix: the column-major world transform for the model.
	//   - bodyIndex: the index into the physics GPUBody buffer.
	//
	// Returns:
	//   - error: non-nil when baking or registration fails
	AddDynamicBody(mdl model.Model, modelMatrix [16]float32, bodyIndex int) error

	// MaxFluidBodies returns the maximum number of dynamic bodies that can be
	// registered as per-body SDF boundaries.
	//
	// Returns:
	//   - int: the maximum number of dynamic fluid bodies
	MaxFluidBodies() int

	// BodySDFAtlasSampleCount returns the number of samples in the baked body
	// SDF atlas.
	//
	// Returns:
	//   - int: the body SDF atlas sample count
	BodySDFAtlasSampleCount() int

	// HeightmapSampleCount returns the number of valid heightmap samples, or
	// zero when the heightmap is absent or invalid.
	//
	// Returns:
	//   - int: the heightmap sample count
	HeightmapSampleCount() int

	// MaxSurfaceVertices returns the maximum number of surface mesh vertices
	// that can be emitted by the surface extraction stage.
	//
	// Returns:
	//   - int: the maximum surface vertex count
	MaxSurfaceVertices() int

	// SurfaceNodeCount returns the number of marching-cubes grid nodes
	// computed by the last surface grid parameter update.
	//
	// Returns:
	//   - int: the surface node count
	SurfaceNodeCount() int

	// SurfaceCellCount returns the number of surface grid cells computed by
	// the last surface grid parameter update.
	//
	// Returns:
	//   - int: the surface cell count
	SurfaceCellCount() int

	// SurfaceMeshProvider returns the bind-group provider for the surface mesh
	// extraction stage.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the surface mesh bind-group provider
	SurfaceMeshProvider() bind_group_provider.BindGroupProvider

	// Snapshot returns a JSON-serializable editor view of the fluid solver.
	// It exposes the authored solver, source, collider, heightmap, and
	// surface-wave configuration only; runtime GPU state (particles, grid,
	// SDF, providers, staging, and pipelines) is excluded.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the fluid configuration
	Snapshot() map[string]any
}

// Source emission kinds. The Kind value is packed into the GPU source's
// meta_data.x lane and selects the spawn behavior in fluid-spawn.wgsl.
const (
	// SourceKindContinuous emits particles continuously at Source.Rate per second
	// within a flat XZ disk of Source.Radius (+ Source.Jitter) and downward
	// Source.Velocity.
	SourceKindContinuous uint32 = 0

	// SourceKindBurst emits compact spherical particle droplets. For this kind:
	//   - Source.Rate is the maximum particle count per burst; the burst fills
	//     the sphere on a rest-density lattice and may emit slightly fewer points
	//   - Source.Radius is the sphere radius
	//   - Source.Velocity is the downward launch speed
	//   - Source.Jitter is the interval in seconds between bursts (<= 0 emits one
	//     burst once and then latches off)
	SourceKindBurst uint32 = 1
)

// Source is the CPU-side description of a particle emitter used by the fluid
// solver's despawn stage. Field semantics depend on the emission Kind:
//
//   - SourceKindContinuous: Rate is the continuous emission rate per second,
//     Radius is the flat XZ disk radius, Jitter widens that disk and adds
//     height spread, and Velocity is the downward emission speed.
//   - SourceKindBurst: Rate is the maximum particle count per burst (the
//     burst fills the sphere on a rest-density lattice and may emit slightly
//     fewer points), Radius is the compact sphere radius, Velocity is the
//     downward launch speed, and Jitter is the interval in seconds between
//     bursts (<= 0 emits one burst once and then latches off).
type Source struct {
	Origin [3]float32
	Radius float32
	Rate   float32
	// Velocity is the downward emission speed along -Y; positive emits
	// downward.
	Velocity     float32
	Jitter       float32
	DespawnDepth float32
	Kind         uint32
}

// compile-time check that fluidImpl implements Fluid
var _ Fluid = &fluidImpl{}

// Particle is the CPU-side seed description for a single fluid particle.
//
// SourceIndex identifies the emitting Source index (the index returned by
// AddSource) and is packed into the particle's vorticity.w lane as
// bitcast<f32>(SourceIndex). The default value 0 maps to source 0.
type Particle struct {
	Position    [3]float32
	Velocity    [3]float32
	SourceIndex uint32
}

// SurfaceWaveConfig configures the optional 2D surface-wave overlay. The
// overlay propagates persistent ripples across a horizontal pool surface and
// displaces the extracted fluid surface near Level. Zero/negative optional
// fields fall back to defaults; Level <= 0 or degenerate Min/Max disables it.
type SurfaceWaveConfig struct {
	Min            [2]float32
	Max            [2]float32
	Level          float32
	Speed          float32
	Damping        float32
	CellSize       float32
	Injection      float32
	MinImpactSpeed float32
}

// Canonical fluid binding indices. Every fluid compute shader uses @group(0)
// with these binding slots, so the Go-side buffer wiring and the WGSL shaders
// agree on layout.
const (
	// BindingParticles is the canonical binding for the fluid particle array
	// (one GPUFluidParticle per particle, 64 bytes each).
	BindingParticles = 0

	// BindingGlobals is the canonical binding for the solver uniforms
	// (GPUFluidGlobals, 96 bytes).
	BindingGlobals = 1

	// BindingGridParams is the canonical binding for the spatial grid
	// parameters (GPUFluidGridParams, 32 bytes).
	BindingGridParams = 2

	// BindingGridCounts is the canonical binding for the per-cell count buffer.
	BindingGridCounts = 3

	// BindingGridStart is the canonical binding for the per-cell start offsets.
	BindingGridStart = 4

	// BindingGridCursor is the canonical binding for the scatter cursor buffer.
	BindingGridCursor = 5

	// BindingSortedIndices is the canonical binding for the sorted particle
	// index buffer.
	BindingSortedIndices = 6

	// BindingDeltaPos is the canonical binding for the position-correction
	// scratch buffer (array<vec4<f32>>).
	BindingDeltaPos = 7

	// BindingGridBlockSums is the canonical binding for the per-block prefix
	// sums produced by the grid scan stage.
	BindingGridBlockSums = 8

	// BindingStaticSDF is the canonical binding for the baked static SDF
	// sample array (array<f32>, row-major x + y*nx + z*nx*ny).
	BindingStaticSDF = 9

	// BindingStaticSDFParams is the canonical binding for the static SDF
	// parameters (GPUFluidSDFParams, 32 bytes).
	BindingStaticSDFParams = 10

	// BindingHeightmap is the canonical binding for the heightmap height
	// samples (array<f32>, row-major z*Width + x).
	BindingHeightmap = 11

	// BindingHeightmapParams is the canonical binding for the heightmap
	// parameters (GPUFluidHeightmapParams, 32 bytes).
	BindingHeightmapParams = 12

	// BindingSources is the canonical binding for the particle source array
	// (array<FluidSource>, 48 bytes each).
	BindingSources = 13

	// BindingFreeList is the canonical binding for the despawn free-list
	// (array<u32> of recycled particle slot indices).
	BindingFreeList = 14

	// BindingLifecycleCounters is the canonical binding for the despawn
	// lifecycle counters (array<atomic<u32>>).
	BindingLifecycleCounters = 15

	// BindingBodySDFHeaders is the canonical binding for the per-body SDF
	// header array (array<FluidBodySDFHeader>, 48 bytes each).
	BindingBodySDFHeaders = 16

	// BindingBodySDFAtlas is the canonical binding for the baked per-body SDF
	// sample atlas (array<f32>, row-major x + y*nx + z*nx*ny).
	BindingBodySDFAtlas = 17

	// BindingRigidBodies is the canonical binding for the external rigid-body
	// physics buffer (not owned by fluid.Buffers).
	BindingRigidBodies = 18

	// BindingRigidParticles is the canonical binding for the external rigid
	// particle physics buffer (not owned by fluid.Buffers).
	BindingRigidParticles = 19

	// BindingSurfaceParams is the canonical binding for the surface extraction
	// grid parameters (GPUFluidSurfaceParams, 48 bytes).
	BindingSurfaceParams = 20

	// BindingSurfaceDensity is the canonical binding for the surface density
	// field buffer.
	BindingSurfaceDensity = 21

	// BindingSurfaceVertices is the canonical binding for the surface vertex
	// output buffer.
	BindingSurfaceVertices = 22

	// BindingSurfaceIndirect is the canonical binding for the surface mesh
	// indirect dispatch buffer.
	BindingSurfaceIndirect = 23

	// BindingGhostFraction is the canonical binding for the per-particle ghost
	// boundary density fraction buffer written by the boundary stage and read by
	// the density stage.
	BindingGhostFraction = 24

	// BindingDispatchArgs is the canonical binding for the indirect compute
	// dispatch arguments buffer produced by the dispatch_args stage.
	BindingDispatchArgs = 25

	// BindingNeighborList is the canonical binding for the compact per-particle
	// neighbor list buffer built once per substep and reused by the density and
	// correct stages.
	BindingNeighborList = 26

	// BindingNeighborCounts is the canonical binding for the per-particle neighbor
	// count buffer produced by the neighbor_build stage.
	BindingNeighborCounts = 27

	// BindingSurfaceGradients is the canonical binding for the per-node surface
	// density gradient buffer (one vec4 per surface-grid node) consumed by the
	// surface mesh stage.
	BindingSurfaceGradients = 28

	// BindingSurfaceSmoothedDensity is the canonical binding for the smoothed
	// per-node surface density buffer produced by the surface_smooth stage and
	// consumed by the surface gradient and surface mesh stages.
	BindingSurfaceSmoothedDensity = 29

	// BindingSurfaceWaveState is the canonical binding for the 3-slice surface
	// wave heightfield buffer (array<f32>, 3 * MaxSurfaceWaveCells samples).
	BindingSurfaceWaveState = 30

	// BindingSurfaceWaveParams is the canonical binding for the surface wave
	// parameters uniform (GPUFluidWaveParams, 64 bytes).
	BindingSurfaceWaveParams = 31

	// BindingSurfaceWaveImpulse is the canonical binding for the surface wave
	// impulse buffer (array<atomic<i32>>, MaxSurfaceWaveCells entries).
	BindingSurfaceWaveImpulse = 32

	// BindingSurfaceBounds is the canonical binding for the active surface
	// bounds scratch buffer (six u32 order-preserving float keys: minX, minY,
	// minZ, maxX, maxY, maxZ).
	BindingSurfaceBounds = 33

	// BindingFluidTuningParams is the canonical binding for the solver tuning
	// uniform (GPUFluidTuningParams, 16 bytes): XSPH viscosity, boundary
	// restitution, and surface tension.
	BindingFluidTuningParams = 34

	// BindingSurfaceMask is the canonical binding for the per-node surface
	// culling mask (array<u32>, one entry per surface grid node): 0 = computed
	// surface band, 1 = full interior (rest-density sentinel), 2 = empty space.
	BindingSurfaceMask = 35

	// BindingSurfaceIndirectAir is the canonical binding for the airborne-layer
	// surface mesh indirect draw arguments (DrawIndexedIndirect layout, 20 bytes).
	BindingSurfaceIndirectAir = 36

	// MaxSurfaceWaveCells is the maximum number of cells in the surface wave
	// heightfield. The wave state buffer allocates three full slices of this
	// capacity for the ping-pong propagation.
	MaxSurfaceWaveCells = 1 << 16

	// NeighborListCapacity is the maximum number of neighbor entries stored per
	// particle in the neighbor list buffer. It must match the NEIGHBOR_CAP
	// constant declared in fluid-neighbor-build.wgsl, fluid-density.wgsl, and
	// fluid-correct.wgsl.
	NeighborListCapacity = 64
)

func (f *fluidImpl) SimulationParticleCount() uint32 {
	if f.sourceCount > 0 {
		return uint32(f.maxParticles)
	}
	return uint32(f.particleCount)
}

func (f *fluidImpl) Buffers() bind_group_provider.BindGroupProvider { return f.buffers }

func (f *fluidImpl) Bgp(key string) bind_group_provider.BindGroupProvider {
	return f.bgps[key]
}

func (f *fluidImpl) PipelineKey(key string) string { return f.pipelineKeys[key] }

func (f *fluidImpl) SetPipelineKey(name, key string) { f.pipelineKeys[name] = key }

func (f *fluidImpl) StagedWriteData() []bind_group_provider.BufferWrite {
	w := f.stagedWriteData
	f.stagedWriteData = f.stagedWriteData[:0]
	return w
}

func (f *fluidImpl) ParticleCount() int    { return f.particleCount }
func (f *fluidImpl) MaxParticles() int     { return f.maxParticles }
func (f *fluidImpl) MaxGridCells() int     { return f.maxGridCells }
func (f *fluidImpl) GridCellCount() uint32 { return f.gridCellCount }
func (f *fluidImpl) SolverIterations() int { return f.solverIterations }

// adaptiveBurstHoldSeconds is the number of seconds after a burst fires during
// which the solver keeps its configured iteration count before ramping down to
// the calm-state count.
const adaptiveBurstHoldSeconds float32 = 1.5

// CurrentSolverIterations returns the iteration count used by the most recent
// solver step, falling back to the configured count and then to 1.
//
// Returns:
//   - int: the current solver iteration count.
func (f *fluidImpl) CurrentSolverIterations() int {
	if f.currentSolverIterations > 0 {
		return f.currentSolverIterations
	}
	if f.solverIterations > 0 {
		return f.solverIterations
	}
	return 1
}

// SetSolverIterations sets the configured solver iteration count and resets the
// current-step count to match.
//
// Parameters:
//   - iterations: the solver iteration count; values <= 0 are ignored.
func (f *fluidImpl) SetSolverIterations(iterations int) {
	if iterations <= 0 {
		return
	}
	f.solverIterations = iterations
	f.currentSolverIterations = iterations
}

// SetAdaptiveSolver enables or disables adaptive solver iteration reduction.
//
// Parameters:
//   - enabled: when false, the solver always uses the configured iteration count.
func (f *fluidImpl) SetAdaptiveSolver(enabled bool) {
	f.adaptiveSolverDisabled = !enabled
}

// resolveSolverIterations determines the solver iteration count for a step.
// Burst-source activity timers are advanced when substeps were accumulated, and
// the configured count is reduced to a calm-state count only when every burst
// source has been idle past the adaptive hold window and no continuous source
// is active.
//
// Parameters:
//   - fixedDt: the fixed timestep in seconds.
//   - substeps: the number of substeps accumulated for this step.
//
// Returns:
//   - int: the resolved solver iteration count (always >= 1).
func (f *fluidImpl) resolveSolverIterations(fixedDt float32, substeps int) int {
	configured := f.solverIterations
	if configured < 1 {
		configured = 1
	}

	if substeps > 0 {
		dt := fixedDt * float32(substeps)

		// Defensive alignment: AddSource appends clock entries, but keep the
		// slices indexed to len(f.sources) in case sources were registered
		// outside AddSource.
		if len(f.burstClocks) < len(f.sources) {
			f.burstClocks = append(f.burstClocks, make([]float32, len(f.sources)-len(f.burstClocks))...)
		}
		if len(f.burstSince) < len(f.sources) {
			f.burstSince = append(f.burstSince, make([]float32, len(f.sources)-len(f.burstSince))...)
		}
		if len(f.burstFired) < len(f.sources) {
			f.burstFired = append(f.burstFired, make([]bool, len(f.sources)-len(f.burstFired))...)
		}

		for i := range f.sources {
			src := f.sources[i]
			if src.Kind != SourceKindBurst || src.Rate <= 0 {
				continue
			}

			if src.Jitter > 0 {
				f.burstClocks[i] += dt
				fired := false
				for f.burstClocks[i] >= src.Jitter {
					f.burstClocks[i] -= src.Jitter
					fired = true
				}
				if fired {
					f.burstSince[i] = 0
				} else if f.burstSince[i] < adaptiveBurstHoldSeconds {
					f.burstSince[i] += dt
					if f.burstSince[i] > adaptiveBurstHoldSeconds {
						f.burstSince[i] = adaptiveBurstHoldSeconds
					}
				}
			} else {
				if !f.burstFired[i] {
					f.burstFired[i] = true
					f.burstSince[i] = 0
				} else if f.burstSince[i] < adaptiveBurstHoldSeconds {
					f.burstSince[i] += dt
					if f.burstSince[i] > adaptiveBurstHoldSeconds {
						f.burstSince[i] = adaptiveBurstHoldSeconds
					}
				}
			}
		}
	}

	if f.adaptiveSolverDisabled || f.sourceCount == 0 {
		return configured
	}

	anyBurstActive := false
	hasBurst := false
	for i, src := range f.sources {
		if src.Kind == SourceKindContinuous && src.Rate > 0 {
			return configured
		}
		if src.Kind == SourceKindBurst && src.Rate > 0 {
			hasBurst = true
			if i < len(f.burstSince) && f.burstSince[i] < adaptiveBurstHoldSeconds {
				anyBurstActive = true
			}
		}
	}

	if anyBurstActive {
		return configured
	}
	if !hasBurst {
		return configured
	}

	reduction := configured / 3
	if reduction < 1 {
		reduction = 1
	}
	calm := configured - reduction
	if calm < 1 {
		calm = 1
	}
	return calm
}

func (f *fluidImpl) Step(fixedDt float32, substeps int) {
	// The scene owns substep cadence; a single solver step is performed here.

	if fixedDt <= 0 {
		fixedDt = 1.0 / 60.0
	}

	// Rotate the wave ping-pong slices on real substep frames (matching the
	// scene's surface extraction cadence) and stage the wave parameters.
	if f.waveEnabled {
		if substeps > 0 {
			f.rotateWaveSlices()
		}
		f.updateWaveParams(fixedDt)
	}

	f.computeGridParams()
	f.updateSurfaceParams()

	iterations := f.resolveSolverIterations(fixedDt, substeps)
	f.currentSolverIterations = iterations

	globals := GPUFluidGlobals{
		DeltaTime:         fixedDt,
		KernelRadius:      f.kernelRadius,
		RestDensity:       f.restDensity,
		SolverIterations:  uint32(iterations),
		SCorrK:            f.sCorrK,
		ParticleMass:      f.particleMass,
		ParticleCount:     f.SimulationParticleCount(),
		MaxGridCells:      uint32(f.maxGridCells),
		RelaxationEpsilon: f.relaxationEpsilon,
		SurfaceThreshold:  f.surfaceThreshold,
		SourceCount:       uint32(f.sourceCount),
		BodySDFCount:      uint32(f.bodySDFCount),
		Gravity:           [4]float32{f.gravity[0], f.gravity[1], f.gravity[2], 0},
		DomainMin:         [4]float32{f.domainMin[0], f.domainMin[1], f.domainMin[2], 0},
		DomainMax:         [4]float32{f.domainMax[0], f.domainMax[1], f.domainMax[2], 0},
	}

	f.stagedWriteData = append(f.stagedWriteData,
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingGlobals,
			Offset:   0,
			Data:     globals.Marshal(),
		},
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingGridParams,
			Offset:   0,
			Data:     f.gridParams.Marshal(),
		},
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingSurfaceParams,
			Offset:   0,
			Data:     f.surfaceParams.Marshal(),
		},
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingLifecycleCounters,
			Offset:   12,
			Data:     uint32Bytes(uint32(f.maxParticles)),
		},
	)

	if f.viscosity != 0 || f.boundaryRestitution != 0 || f.surfaceTension != 0 {
		f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingFluidTuningParams,
			Offset:   0,
			Data: (&GPUFluidTuningParams{
				Viscosity:           f.viscosity,
				BoundaryRestitution: f.boundaryRestitution,
				SurfaceTension:      f.surfaceTension,
			}).Marshal(),
		})
	}

	if f.waveEnabled {
		f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingSurfaceWaveParams,
			Offset:   0,
			Data:     f.waveParams.Marshal(),
		})
	}
}

func (f *fluidImpl) AddParticles(particles []Particle) int {
	if len(particles) == 0 {
		return 0
	}

	remaining := f.maxParticles - f.particleCount
	if remaining <= 0 {
		return 0
	}

	n := len(particles)
	if n > remaining {
		n = remaining
	}

	data := f.packParticles(particles[:n])

	f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: f.buffers,
		Binding:  BindingParticles,
		Offset:   uint64(f.particleCount) * 64,
		Data:     data,
	})

	f.particleCount += n

	f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: f.buffers,
		Binding:  BindingLifecycleCounters,
		Offset:   4,
		Data:     uint32Bytes(uint32(f.particleCount)),
	})

	return n
}

func (f *fluidImpl) AddSource(source Source) int {
	if f.sourceCount >= f.maxSources {
		return -1
	}

	index := f.sourceCount
	f.sourceCount++

	despawnDepth := source.DespawnDepth
	if despawnDepth <= 0 {
		despawnDepth = f.despawnDepth
	}

	gpu := GPUFluidSource{
		Origin: [4]float32{source.Origin[0], source.Origin[1], source.Origin[2], source.Radius},
		Params: [4]float32{source.Rate, source.Velocity, source.Jitter, despawnDepth},
		Meta:   [4]uint32{source.Kind, uint32(index), 0, 0},
	}

	f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: f.buffers,
		Binding:  BindingSources,
		Offset:   uint64(index) * 48,
		Data:     gpu.Marshal(),
	})

	source.DespawnDepth = despawnDepth
	f.sources = append(f.sources, source)
	f.burstClocks = append(f.burstClocks, 0)
	f.burstSince = append(f.burstSince, adaptiveBurstHoldSeconds)
	f.burstFired = append(f.burstFired, false)

	f.recomputeDomain()
	f.updateSurfaceParams()

	return index
}

func (f *fluidImpl) MaxSources() int { return f.maxSources }

func (f *fluidImpl) AddStaticCollider(mdl model.Model, modelMatrix [16]float32) error {
	colliders := append(append([]staticCollider(nil), f.staticColliders...), staticCollider{
		mdl:         mdl,
		modelMatrix: modelMatrix,
	})

	sdf, params, min, max, err := bakeStaticSDF(colliders, f.sdfCellSize, f.maxStaticSDFSamples)
	if err != nil {
		return err
	}

	f.staticColliders = colliders
	f.staticSDF = sdf
	f.staticSDFParams = params
	f.staticSDFSampleCount = len(sdf)
	f.staticColliderMin = min
	f.staticColliderMax = max
	f.staticColliderBoundsValid = true

	f.stageStaticSDFWrites()
	f.recomputeDomain()
	f.updateSurfaceParams()

	return nil
}

func (f *fluidImpl) StaticSDFSampleCount() int { return f.staticSDFSampleCount }
func (f *fluidImpl) HeightmapSampleCount() int { return f.heightmapSampleCount }

func (f *fluidImpl) AddDynamicBody(mdl model.Model, modelMatrix [16]float32, bodyIndex int) error {
	if mdl == nil {
		return errors.New("fluid: dynamic body model must not be nil")
	}
	if bodyIndex < 0 {
		return errors.New("fluid: dynamic body index must be non-negative")
	}
	if f.bodySDFCount >= f.maxFluidBodies {
		return errors.New("fluid: maximum dynamic body count reached")
	}
	for _, h := range f.bodySDFHeaders {
		if h.BodyIndex == uint32(bodyIndex) {
			return errors.New("fluid: dynamic body index already registered")
		}
	}

	sdf, params, _, _, err := bakeStaticSDF(
		[]staticCollider{{mdl: mdl, modelMatrix: modelMatrix}},
		f.sdfCellSize,
		f.maxStaticSDFSamples,
	)
	if err != nil {
		return err
	}

	headerIndex := f.bodySDFCount
	sampleOffset := uint32(len(f.bodySDFAtlas))
	header := GPUFluidBodySDFHeader{
		Origin:       params.GridOrigin,
		Dims:         params.GridDims,
		BodyIndex:    uint32(bodyIndex),
		SampleOffset: sampleOffset,
	}

	f.stagedWriteData = append(f.stagedWriteData,
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingBodySDFHeaders,
			Offset:   uint64(headerIndex) * 48,
			Data:     header.Marshal(),
		},
		bind_group_provider.BufferWrite{
			Provider: f.buffers,
			Binding:  BindingBodySDFAtlas,
			Offset:   uint64(sampleOffset) * 4,
			Data:     float32Bytes(sdf),
		},
	)

	f.bodySDFHeaders = append(f.bodySDFHeaders, header)
	f.bodySDFAtlas = append(f.bodySDFAtlas, sdf...)
	f.bodySDFCount++

	return nil
}

func (f *fluidImpl) MaxFluidBodies() int { return f.maxFluidBodies }

func (f *fluidImpl) BodySDFAtlasSampleCount() int { return len(f.bodySDFAtlas) }

func (f *fluidImpl) MaxSurfaceVertices() int { return f.maxSurfaceVertices }
func (f *fluidImpl) SurfaceNodeCount() int   { return f.surfaceNodeCount }
func (f *fluidImpl) SurfaceCellCount() int   { return f.surfaceCellCount }

func (f *fluidImpl) SurfaceMeshProvider() bind_group_provider.BindGroupProvider {
	return f.surfaceMeshProvider
}

// SetSurfaceExtractionEnabled enables or disables surface mesh extraction.
// Disabling extraction leaves the last generated mesh and indirect draw args
// in place so A/B performance measurements can isolate extraction cost.
//
// Parameters:
//   - enabled: when true, surface extraction runs each step.
func (f *fluidImpl) SetSurfaceExtractionEnabled(enabled bool) {
	f.surfaceExtractionEnabled = enabled
}

// SurfaceExtractionEnabled reports whether surface mesh extraction is enabled.
//
// Returns:
//   - bool: true when surface extraction is enabled.
func (f *fluidImpl) SurfaceExtractionEnabled() bool {
	return f.surfaceExtractionEnabled
}

// SetSurfaceDrawEnabled enables or disables drawing of the extracted fluid
// surface mesh.
//
// Parameters:
//   - enabled: when true, the fluid surface mesh is drawn.
func (f *fluidImpl) SetSurfaceDrawEnabled(enabled bool) {
	f.surfaceDrawEnabled = enabled
}

// SurfaceDrawEnabled reports whether the fluid surface mesh is drawn.
//
// Returns:
//   - bool: true when the fluid surface mesh is drawn.
func (f *fluidImpl) SurfaceDrawEnabled() bool {
	return f.surfaceDrawEnabled
}

// Snapshot returns a JSON-serializable editor view of this fluid system.
// It exposes the authored/effective scalar settings, sources, heightmap,
// static colliders, and surface-wave configuration only; runtime particle,
// grid, SDF, body-SDF, surface-provider, wave ping-pong, accumulator, staged,
// provider, and pipeline state are excluded.
//
// Returns:
//   - map[string]any: a JSON-ready map of the fluid configuration
func (f *fluidImpl) Snapshot() map[string]any {
	sources := make([]map[string]any, 0, len(f.sources))
	for _, src := range f.sources {
		sources = append(sources, map[string]any{
			"origin":       src.Origin,
			"radius":       src.Radius,
			"rate":         src.Rate,
			"velocity":     src.Velocity,
			"jitter":       src.Jitter,
			"despawnDepth": src.DespawnDepth,
			"kind":         src.Kind,
		})
	}

	colliders := make([]map[string]any, 0, len(f.staticColliders))
	for _, sc := range f.staticColliders {
		modelName := ""
		modelSourcePath := ""
		if sc.mdl != nil {
			modelName = sc.mdl.Name()
			modelSourcePath = sc.mdl.SourcePath()
		}
		colliders = append(colliders, map[string]any{
			"modelName":       modelName,
			"modelSourcePath": modelSourcePath,
			"modelMatrix":     sc.modelMatrix,
		})
	}

	return map[string]any{
		"maxParticles":             f.maxParticles,
		"maxGridCells":             f.maxGridCells,
		"kernelRadius":             f.kernelRadius,
		"restDensity":              f.restDensity,
		"solverIterations":         f.solverIterations,
		"adaptiveSolver":           !f.adaptiveSolverDisabled,
		"gravity":                  f.gravity,
		"viscosity":                f.viscosity,
		"surfaceTension":           f.surfaceTension,
		"sCorrK":                   f.sCorrK,
		"relaxationEpsilon":        f.relaxationEpsilon,
		"boundaryRestitution":      f.boundaryRestitution,
		"domainMin":                f.domainMin,
		"domainMax":                f.domainMax,
		"domainExplicit":           f.domainExplicit,
		"maxSources":               f.maxSources,
		"despawnDepth":             f.despawnDepth,
		"sdfCellSize":              f.sdfCellSize,
		"maxStaticSDFSamples":      f.maxStaticSDFSamples,
		"maxFluidBodies":           f.maxFluidBodies,
		"surfaceCellSize":          f.surfaceCellSize,
		"surfaceThreshold":         f.surfaceThreshold,
		"surfaceColor":             f.surfaceColor,
		"maxSurfaceVertices":       f.maxSurfaceVertices,
		"surfaceExtractionEnabled": f.surfaceExtractionEnabled,
		"surfaceDrawEnabled":       f.surfaceDrawEnabled,
		"waveEnabled":              f.waveEnabled,
		"sources":                  sources,
		"heightmap": map[string]any{
			"originX":  f.heightmap.OriginX,
			"originZ":  f.heightmap.OriginZ,
			"cellSize": f.heightmap.CellSize,
			"width":    f.heightmap.Width,
			"height":   f.heightmap.Height,
			"heights":  append([]float32(nil), f.heightmap.Heights...),
		},
		"staticColliders": colliders,
		"surfaceWave": map[string]any{
			"min":            f.waveConfig.Min,
			"max":            f.waveConfig.Max,
			"level":          f.waveConfig.Level,
			"speed":          f.waveConfig.Speed,
			"damping":        f.waveConfig.Damping,
			"cellSize":       f.waveConfig.CellSize,
			"injection":      f.waveConfig.Injection,
			"minImpactSpeed": f.waveConfig.MinImpactSpeed,
		},
	}
}
