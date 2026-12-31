package fluid

import "github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"

// FluidField defines the interface for the GPU-accelerated far-field shallow
// fluid field subsystem. It complements the particle-based Fluid solver by
// representing large open-water regions as a two-slice heightfield grid that
// is advanced by a simplified explicit shallow-water update and tessellated
// into a render mesh by a second compute stage.
type FluidField interface {
	// Buffers returns the primary bind-group provider holding the shared
	// fluid-field storage buffers (cell state and globals).
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the primary fluid-field bind-group provider.
	Buffers() bind_group_provider.BindGroupProvider

	// Bgp returns the named per-stage bind-group provider.
	//
	// Parameters:
	//   - key: the stage key (e.g. "swe_step", "mesh_update").
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the provider for the stage, or nil if unknown.
	Bgp(key string) bind_group_provider.BindGroupProvider

	// PipelineKey returns the pipeline key registered for a stage.
	//
	// Parameters:
	//   - key: the stage key.
	//
	// Returns:
	//   - string: the pipeline key, or "" if unregistered.
	PipelineKey(key string) string

	// SetPipelineKey registers a pipeline key for a stage.
	//
	// Parameters:
	//   - name: the stage key.
	//   - key: the pipeline key to associate with the stage.
	SetPipelineKey(name, key string)

	// StagedWriteData drains the GPU buffer writes staged by construction or
	// the last Step call, resetting the internal staging buffer.
	//
	// Returns:
	//   - []bind_group_provider.BufferWrite: the staged buffer writes.
	StagedWriteData() []bind_group_provider.BufferWrite

	// Step advances the fluid field by one fixed timestep, staging the globals
	// write required for the next shallow-water dispatch. It rotates the
	// ping-pong slices so the shallow-water stage reads the previous slice and
	// writes the next.
	//
	// Parameters:
	//   - fixedDt: the fixed timestep in seconds (values <= 0 fall back to 1/60).
	//   - substeps: the number of substeps the owning scene intends to run;
	//     values <= 0 perform no update.
	Step(fixedDt float32, substeps int)

	// CellsX returns the number of simulation cells along the x axis.
	//
	// Returns:
	//   - int: the simulation cell count along x.
	CellsX() int

	// CellsZ returns the number of simulation cells along the z axis.
	//
	// Returns:
	//   - int: the simulation cell count along z.
	CellsZ() int

	// CellCount returns the total number of simulation cells.
	//
	// Returns:
	//   - int: the total simulation cell count (CellsX * CellsZ).
	CellCount() int

	// RenderCellsX returns the number of render-grid cells along the x axis.
	//
	// Returns:
	//   - int: the render cell count along x.
	RenderCellsX() int

	// RenderCellsZ returns the number of render-grid cells along the z axis.
	//
	// Returns:
	//   - int: the render cell count along z.
	RenderCellsZ() int

	// RenderVertexCount returns the number of vertices in the render grid.
	//
	// Returns:
	//   - int: (RenderCellsX+1) * (RenderCellsZ+1).
	RenderVertexCount() int

	// RenderIndexCount returns the number of indices required to draw the
	// render grid as triangles.
	//
	// Returns:
	//   - int: RenderCellsX * RenderCellsZ * 6.
	RenderIndexCount() int

	// MeshProvider returns the bind-group provider holding the render mesh
	// vertex buffer written by the mesh stage.
	//
	// Returns:
	//   - bind_group_provider.BindGroupProvider: the fluid-field mesh provider.
	MeshProvider() bind_group_provider.BindGroupProvider

	// Snapshot returns a JSON-serializable editor view of the fluid field.
	// It exposes the shallow-water grid configuration (extents, cell counts,
	// levels, surface color, and water-interaction scalars) only; GPU buffers
	// and runtime/staged/current-slice state are excluded.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the fluid-field configuration
	Snapshot() map[string]any
}

// compile-time check that fluidFieldImpl implements FluidField
var _ FluidField = &fluidFieldImpl{}

// Canonical fluid-field binding indices. Every fluid-field compute shader uses
// @group(0) with these binding slots, so the Go-side buffer wiring and the WGSL
// shaders agree on layout.
const (
	// BindingFluidFieldState is the canonical binding for the two-slice cell
	// state buffer (array<vec4<f32>>, 2 * CellsX * CellsZ vec4s).
	BindingFluidFieldState = 0

	// BindingFluidFieldGlobals is the canonical binding for the fluid-field
	// uniforms (GPUFluidFieldGlobals, 96 bytes).
	BindingFluidFieldGlobals = 1

	// BindingFluidFieldVertices is the canonical binding for the render mesh
	// vertex output buffer (array<vec4<f32>>, 4 * RenderVertexCount vec4s).
	BindingFluidFieldVertices = 2
)

func (f *fluidFieldImpl) Buffers() bind_group_provider.BindGroupProvider { return f.buffers }

func (f *fluidFieldImpl) Bgp(key string) bind_group_provider.BindGroupProvider {
	return f.bgps[key]
}

func (f *fluidFieldImpl) PipelineKey(key string) string { return f.pipelineKeys[key] }

func (f *fluidFieldImpl) SetPipelineKey(name, key string) { f.pipelineKeys[name] = key }

func (f *fluidFieldImpl) StagedWriteData() []bind_group_provider.BufferWrite {
	d := f.stagedWriteData
	f.stagedWriteData = f.stagedWriteData[:0]
	return d
}

func (f *fluidFieldImpl) Step(fixedDt float32, substeps int) {
	if fixedDt <= 0 {
		fixedDt = 1.0 / 60.0
	}
	if substeps <= 0 {
		return
	}
	if substeps > 8 {
		substeps = 8
	}

	readSlice := f.currentSlice
	writeSlice := 1 - f.currentSlice
	f.currentSlice = writeSlice

	dt := fixedDt * float32(substeps)

	globals := f.buildGlobals(dt, readSlice, writeSlice)
	f.stagedWriteData = append(f.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: f.buffers,
		Binding:  BindingFluidFieldGlobals,
		Offset:   0,
		Data:     globals.Marshal(),
	})
}

func (f *fluidFieldImpl) CellsX() int            { return f.cellsX }
func (f *fluidFieldImpl) CellsZ() int            { return f.cellsZ }
func (f *fluidFieldImpl) CellCount() int         { return f.cellsX * f.cellsZ }
func (f *fluidFieldImpl) RenderCellsX() int      { return f.renderCellsX }
func (f *fluidFieldImpl) RenderCellsZ() int      { return f.renderCellsZ }
func (f *fluidFieldImpl) RenderVertexCount() int { return f.renderNodesX * f.renderNodesZ }
func (f *fluidFieldImpl) RenderIndexCount() int  { return f.renderCellsX * f.renderCellsZ * 6 }
func (f *fluidFieldImpl) MeshProvider() bind_group_provider.BindGroupProvider {
	return f.meshProvider
}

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
