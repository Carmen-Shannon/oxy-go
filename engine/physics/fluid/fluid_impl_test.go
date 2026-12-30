package fluid

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/model"
)

type fluidImplTest struct {
	suite.Suite
}

func TestRunFluidImplTests(t *testing.T) {
	suite.Run(t, new(fluidImplTest))
}

func (suite *fluidImplTest) TestWithViscosity() {
	suite.Run("applies a positive viscosity", func() {
		f := &fluidImpl{}
		WithViscosity(0.5)(f)
		suite.Equal(float32(0.5), f.viscosity)
	})

	suite.Run("zero viscosity is accepted and disables XSPH", func() {
		f := &fluidImpl{viscosity: 0.25}
		WithViscosity(0)(f)
		suite.Equal(float32(0), f.viscosity)
	})

	suite.Run("negative viscosity is ignored", func() {
		f := &fluidImpl{viscosity: 0.25}
		WithViscosity(-1)(f)
		suite.Equal(float32(0.25), f.viscosity)
	})
}

func (suite *fluidImplTest) TestWithSurfaceTension() {
	suite.Run("applies a positive tension", func() {
		f := &fluidImpl{}
		WithSurfaceTension(1.5)(f)
		suite.Equal(float32(1.5), f.surfaceTension)
	})

	suite.Run("negative tension is ignored", func() {
		f := &fluidImpl{surfaceTension: 0.75}
		WithSurfaceTension(-0.5)(f)
		suite.Equal(float32(0.75), f.surfaceTension)
	})
}

func (suite *fluidImplTest) TestWithSCorrK() {
	suite.Run("applies a positive constant", func() {
		f := &fluidImpl{}
		WithSCorrK(0.02)(f)
		suite.Equal(float32(0.02), f.sCorrK)
	})

	suite.Run("negative constant is ignored", func() {
		f := &fluidImpl{sCorrK: 0.0001}
		WithSCorrK(-1)(f)
		suite.Equal(float32(0.0001), f.sCorrK)
	})
}

func (suite *fluidImplTest) TestWithRelaxationEpsilon() {
	suite.Run("applies a positive epsilon", func() {
		f := &fluidImpl{}
		WithRelaxationEpsilon(0.001)(f)
		suite.Equal(float32(0.001), f.relaxationEpsilon)
	})

	suite.Run("zero epsilon is ignored", func() {
		f := &fluidImpl{relaxationEpsilon: 0.000001}
		WithRelaxationEpsilon(0)(f)
		suite.Equal(float32(0.000001), f.relaxationEpsilon)
	})

	suite.Run("negative epsilon is ignored", func() {
		f := &fluidImpl{relaxationEpsilon: 0.000001}
		WithRelaxationEpsilon(-0.5)(f)
		suite.Equal(float32(0.000001), f.relaxationEpsilon)
	})
}

func (suite *fluidImplTest) TestWithBoundaryRestitution() {
	suite.Run("applies an in-range restitution", func() {
		f := &fluidImpl{}
		WithBoundaryRestitution(0.5)(f)
		suite.Equal(float32(0.5), f.boundaryRestitution)
	})

	suite.Run("negative restitution is ignored", func() {
		f := &fluidImpl{boundaryRestitution: 0.25}
		WithBoundaryRestitution(-0.5)(f)
		suite.Equal(float32(0.25), f.boundaryRestitution)
	})

	suite.Run("restitution above one is clamped to one", func() {
		f := &fluidImpl{}
		WithBoundaryRestitution(1.5)(f)
		suite.Equal(float32(1), f.boundaryRestitution)
	})
}

func (suite *fluidImplTest) TestWithSurfaceWave() {
	suite.Run("stores the config verbatim", func() {
		f := &fluidImpl{}
		cfg := SurfaceWaveConfig{Min: [2]float32{0, 0}, Max: [2]float32{10, 10}, Level: 2}
		WithSurfaceWave(cfg)(f)
		suite.Equal(cfg, f.waveConfig)
	})
}

func (suite *fluidImplTest) TestConfigureSurfaceWave() {
	suite.Run("zero config disables the wave overlay", func() {
		f := &fluidImpl{}
		f.configureSurfaceWave()
		suite.False(f.waveAvailable)
		suite.False(f.waveEnabled)
		suite.Equal(uint32(0), f.waveNX)
		suite.Equal(uint32(0), f.waveNZ)
		suite.Equal(uint32(0), f.waveCurSlice)
		suite.Equal(uint32(1), f.wavePrevSlice)
	})

	suite.Run("degenerate max bounds disable the wave overlay", func() {
		f := &fluidImpl{waveConfig: SurfaceWaveConfig{Min: [2]float32{0, 0}, Max: [2]float32{0, 10}, Level: 2}}
		f.configureSurfaceWave()
		suite.False(f.waveEnabled)
		suite.False(f.waveAvailable)
	})

	suite.Run("valid config applies defaults and derives grid dimensions", func() {
		f := &fluidImpl{waveConfig: SurfaceWaveConfig{Min: [2]float32{0, 0}, Max: [2]float32{10, 10}, Level: 2}}
		f.configureSurfaceWave()
		suite.True(f.waveAvailable)
		suite.True(f.waveEnabled)
		suite.Equal(float32(5.0), f.waveConfig.Speed)
		suite.Equal(float32(0.0015), f.waveConfig.Damping)
		suite.Equal(float32(0.15625), f.waveConfig.CellSize)
		suite.Equal(float32(0.0005), f.waveConfig.Injection)
		suite.Equal(float32(1.0), f.waveConfig.MinImpactSpeed)
		suite.Equal(uint32(64), f.waveNX)
		suite.Equal(uint32(64), f.waveNZ)
		suite.Equal(uint32(0), f.waveCurSlice)
		suite.Equal(uint32(1), f.wavePrevSlice)
	})

	suite.Run("explicit config values are preserved", func() {
		f := &fluidImpl{waveConfig: SurfaceWaveConfig{
			Min: [2]float32{1, 2}, Max: [2]float32{5, 8}, Level: 3,
			Speed: 7, Damping: 0.01, CellSize: 1, Injection: 0.002, MinImpactSpeed: 2,
		}}
		f.configureSurfaceWave()
		suite.True(f.waveEnabled)
		suite.Equal(float32(7), f.waveConfig.Speed)
		suite.Equal(float32(0.01), f.waveConfig.Damping)
		suite.Equal(float32(1), f.waveConfig.CellSize)
		suite.Equal(float32(0.002), f.waveConfig.Injection)
		suite.Equal(float32(2), f.waveConfig.MinImpactSpeed)
		suite.Equal(uint32(4), f.waveNX)
		suite.Equal(uint32(6), f.waveNZ)
	})

	suite.Run("grows cell size until the grid fits the wave capacity", func() {
		f := &fluidImpl{waveConfig: SurfaceWaveConfig{Min: [2]float32{0, 0}, Max: [2]float32{100, 100}, Level: 1, CellSize: 0.1}}
		f.configureSurfaceWave()
		suite.True(f.waveEnabled)
		suite.True(uint64(f.waveNX)*uint64(f.waveNZ) <= uint64(MaxSurfaceWaveCells))
		suite.True(f.waveNX >= 1)
		suite.True(f.waveNZ >= 1)
	})

	suite.Run("infinite cell size clamps the grid dimensions to one", func() {
		f := &fluidImpl{waveConfig: SurfaceWaveConfig{
			Min: [2]float32{0, 0}, Max: [2]float32{10, 10}, Level: 2,
			CellSize: float32(math.Inf(1)),
		}}
		f.configureSurfaceWave()
		suite.True(f.waveEnabled)
		suite.Equal(uint32(1), f.waveNX)
		suite.Equal(uint32(1), f.waveNZ)
	})
}

func (suite *fluidImplTest) TestUpdateWaveParams() {
	suite.Run("builds params with the active flag when the wave is enabled", func() {
		f := &fluidImpl{
			waveConfig:    SurfaceWaveConfig{Min: [2]float32{1, 2}, Max: [2]float32{5, 8}, Level: 3, Speed: 7, Damping: 0.01, CellSize: 1, Injection: 0.002, MinImpactSpeed: 2},
			waveEnabled:   true,
			waveNX:        4,
			waveNZ:        6,
			waveCurSlice:  2,
			wavePrevSlice: 0,
		}
		f.updateWaveParams(0.016)
		suite.Equal([4]float32{1, 2, 1, 3}, f.waveParams.Origin)
		suite.Equal([4]uint32{4, 6, 2, 0}, f.waveParams.Dims)
		suite.Equal([4]float32{7, 0.01, 0.016, 1}, f.waveParams.Params)
		suite.Equal([4]float32{0.002, 2, 2.0, 0}, f.waveParams.Inject)
	})

	suite.Run("sets the active flag to zero when the wave is disabled", func() {
		f := &fluidImpl{}
		f.updateWaveParams(0.016)
		suite.Equal([4]float32{0, 0, 0, 0}, f.waveParams.Origin)
		suite.Equal(float32(0), f.waveParams.Params[3])
	})
}

func (suite *fluidImplTest) TestRotateWaveSlices() {
	suite.Run("cycles the three-slice ping-pong rotation", func() {
		f := &fluidImpl{waveCurSlice: 0, wavePrevSlice: 1}
		f.rotateWaveSlices()
		suite.Equal(uint32(2), f.waveCurSlice)
		suite.Equal(uint32(0), f.wavePrevSlice)
		f.rotateWaveSlices()
		suite.Equal(uint32(1), f.waveCurSlice)
		suite.Equal(uint32(2), f.wavePrevSlice)
		f.rotateWaveSlices()
		suite.Equal(uint32(0), f.waveCurSlice)
		suite.Equal(uint32(1), f.wavePrevSlice)
	})
}

func (suite *fluidImplTest) TestSurfaceWaveLevel() {
	suite.Run("returns zero when the wave is disabled", func() {
		f := &fluidImpl{}
		suite.Equal(float32(0), f.SurfaceWaveLevel())
	})

	suite.Run("returns the configured level when enabled", func() {
		f := &fluidImpl{waveEnabled: true, waveConfig: SurfaceWaveConfig{Level: 2.5}}
		suite.Equal(float32(2.5), f.SurfaceWaveLevel())
	})
}

func (suite *fluidImplTest) TestSetSurfaceWaveEnabled() {
	suite.Run("cannot enable when no valid wave configuration exists", func() {
		f := &fluidImpl{}
		f.SetSurfaceWaveEnabled(true)
		suite.False(f.SurfaceWaveEnabled())
	})

	suite.Run("can disable and re-enable an available wave", func() {
		f := &fluidImpl{waveAvailable: true, waveEnabled: true}
		f.SetSurfaceWaveEnabled(false)
		suite.False(f.SurfaceWaveEnabled())
		f.SetSurfaceWaveEnabled(true)
		suite.True(f.SurfaceWaveEnabled())
	})
}

func (suite *fluidImplTest) TestCurrentSolverIterations() {
	suite.Run("falls back to one when nothing is configured", func() {
		f := &fluidImpl{}
		suite.Equal(1, f.CurrentSolverIterations())
	})

	suite.Run("returns the configured count when current is zero", func() {
		f := &fluidImpl{solverIterations: 5}
		suite.Equal(5, f.CurrentSolverIterations())
	})

	suite.Run("returns the current count when set", func() {
		f := &fluidImpl{currentSolverIterations: 4, solverIterations: 5}
		suite.Equal(4, f.CurrentSolverIterations())
	})
}

func (suite *fluidImplTest) TestSetSolverIterations() {
	suite.Run("sets both the configured and current counts", func() {
		f := &fluidImpl{}
		f.SetSolverIterations(6)
		suite.Equal(6, f.solverIterations)
		suite.Equal(6, f.currentSolverIterations)
	})

	suite.Run("ignores non-positive values", func() {
		f := &fluidImpl{solverIterations: 3, currentSolverIterations: 3}
		f.SetSolverIterations(0)
		suite.Equal(3, f.solverIterations)
		suite.Equal(3, f.currentSolverIterations)
		f.SetSolverIterations(-2)
		suite.Equal(3, f.solverIterations)
		suite.Equal(3, f.currentSolverIterations)
	})
}

func (suite *fluidImplTest) TestSetAdaptiveSolver() {
	suite.Run("disabling sets the disabled flag", func() {
		f := &fluidImpl{}
		f.SetAdaptiveSolver(false)
		suite.True(f.adaptiveSolverDisabled)
	})

	suite.Run("enabling clears the disabled flag", func() {
		f := &fluidImpl{adaptiveSolverDisabled: true}
		f.SetAdaptiveSolver(true)
		suite.False(f.adaptiveSolverDisabled)
	})
}

func (suite *fluidImplTest) TestResolveSolverIterations() {
	suite.Run("returns the configured count when there are no sources", func() {
		f := &fluidImpl{solverIterations: 6}
		suite.Equal(6, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("returns the configured count when adaptive reduction is disabled", func() {
		f := &fluidImpl{
			solverIterations:       6,
			adaptiveSolverDisabled: true,
			sourceCount:            1,
			sources:                []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 1}},
		}
		suite.Equal(6, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("returns the configured count when a continuous source is active", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindContinuous, Rate: 1}},
		}
		suite.Equal(6, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("returns the configured count while a burst is within the hold window", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{0.2},
			burstFired:       []bool{false},
		}
		suite.Equal(6, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("one-shot burst latches as active on its first step", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{adaptiveBurstHoldSeconds},
			burstFired:       []bool{false},
		}
		suite.Equal(6, f.resolveSolverIterations(0.016, 1))
		suite.True(f.burstFired[0])
		suite.Equal(float32(0), f.burstSince[0])
	})

	suite.Run("reduces to the calm count once every burst is past the hold window", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{1.6},
			burstFired:       []bool{true},
		}
		suite.Equal(4, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("reduces a non-multiple configured count", func() {
		f := &fluidImpl{
			solverIterations: 3,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{1.6},
			burstFired:       []bool{true},
		}
		suite.Equal(2, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("clamps the reduction step for small configured counts", func() {
		f := &fluidImpl{
			solverIterations: 2,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{1.6},
			burstFired:       []bool{true},
		}
		suite.Equal(1, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("clamps the calm count to at least one", func() {
		f := &fluidImpl{
			solverIterations: 1,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{1.6},
			burstFired:       []bool{true},
		}
		suite.Equal(1, f.resolveSolverIterations(0.016, 1))
	})

	suite.Run("configured count below one clamps to one", func() {
		f := &fluidImpl{solverIterations: 0}
		suite.Equal(1, f.resolveSolverIterations(0.016, 0))
	})

	suite.Run("periodic burst fires and resets its hold timer", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 0.01}},
			burstClocks:      []float32{0},
			burstSince:       []float32{0.5},
			burstFired:       []bool{false},
		}
		suite.Equal(6, f.resolveSolverIterations(0.016, 1))
		suite.Equal(float32(0), f.burstSince[0])
	})

	suite.Run("periodic burst hold timer clamps at the adaptive hold window", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1, Jitter: 10}},
			burstClocks:      []float32{0},
			burstSince:       []float32{0},
			burstFired:       []bool{false},
		}
		suite.Equal(4, f.resolveSolverIterations(2, 1))
		suite.Equal(float32(adaptiveBurstHoldSeconds), f.burstSince[0])
	})

	suite.Run("one-shot burst ramps its hold timer toward the hold window", func() {
		f := &fluidImpl{
			solverIterations: 6,
			sourceCount:      1,
			sources:          []Source{{Kind: SourceKindBurst, Rate: 1}},
			burstClocks:      []float32{0},
			burstSince:       []float32{0.8},
			burstFired:       []bool{true},
		}
		suite.Equal(4, f.resolveSolverIterations(1, 1))
		suite.Equal(float32(adaptiveBurstHoldSeconds), f.burstSince[0])
	})
}

func (suite *fluidImplTest) TestSetSurfaceExtractionEnabled() {
	suite.Run("disables and re-enables surface extraction", func() {
		f := &fluidImpl{surfaceExtractionEnabled: true}
		suite.True(f.SurfaceExtractionEnabled())
		f.SetSurfaceExtractionEnabled(false)
		suite.False(f.SurfaceExtractionEnabled())
		f.SetSurfaceExtractionEnabled(true)
		suite.True(f.SurfaceExtractionEnabled())
	})
}

func (suite *fluidImplTest) TestSetSurfaceDrawEnabled() {
	suite.Run("disables and re-enables surface drawing", func() {
		f := &fluidImpl{surfaceDrawEnabled: true}
		suite.True(f.SurfaceDrawEnabled())
		f.SetSurfaceDrawEnabled(false)
		suite.False(f.SurfaceDrawEnabled())
		f.SetSurfaceDrawEnabled(true)
		suite.True(f.SurfaceDrawEnabled())
	})
}

func (suite *fluidImplTest) TestComputeGridParams() {
	suite.Run("zero kernel radius falls back to the default cell size", func() {
		f := &fluidImpl{
			maxGridCells: 1 << 20,
			kernelRadius: 0,
			domainMin:    [3]float32{0, 0, 0},
			domainMax:    [3]float32{10, 10, 10},
		}
		f.computeGridParams()

		suite.Equal(uint32(17*17*17), f.gridCellCount)
		suite.InDelta(0.6, float64(f.gridParams.GridOrigin[3]), 1e-6)
	})

	suite.Run("zero max grid cells falls back to one", func() {
		f := &fluidImpl{
			maxGridCells: 0,
			kernelRadius: 0.6,
			domainMin:    [3]float32{0, 0, 0},
			domainMax:    [3]float32{10, 10, 10},
		}
		f.computeGridParams()

		suite.Equal(uint32(1), f.gridCellCount)
		suite.Equal([4]uint32{1, 1, 1, 1}, f.gridParams.GridDims)
	})
}

func (suite *fluidImplTest) TestFluidGridDims() {
	suite.Run("zero extent clamps dimensions to one", func() {
		dims, total := fluidGridDims([3]float32{0, 0, 0}, 0.6)
		suite.Equal([3]uint32{1, 1, 1}, dims)
		suite.Equal(uint64(1), total)
	})

	suite.Run("huge extent clamps dimensions and saturates the product", func() {
		dims, total := fluidGridDims([3]float32{1e20, 1e20, 1e20}, 1e9)
		suite.Equal([3]uint32{math.MaxUint32, math.MaxUint32, math.MaxUint32}, dims)
		suite.Equal(uint64(math.MaxUint64), total)
	})
}

func (suite *fluidImplTest) TestMulSaturating() {
	suite.Run("overflow saturates at max uint64", func() {
		suite.Equal(uint64(math.MaxUint64), mulSaturating(math.MaxUint64, 2))
	})

	suite.Run("product within range is exact", func() {
		suite.Equal(uint64(12), mulSaturating(3, 4))
	})
}

func (suite *fluidImplTest) TestStageStaticSDFWrites() {
	suite.Run("no samples stage no writes", func() {
		f := &fluidImpl{}
		f.stageStaticSDFWrites()
		suite.Empty(f.stagedWriteData)
	})
}

func (suite *fluidImplTest) TestRecomputeDomainFallbacks() {
	suite.Run("negative source radius and jitter clamp to zero", func() {
		f := &fluidImpl{
			kernelRadius: 0.6,
			sources: []Source{{
				Origin: [3]float32{1, 2, 3},
				Radius: -1,
				Jitter: -1,
			}},
		}
		f.recomputeDomain()

		suite.InDelta(0.4, float64(f.domainMin[0]), 1e-6)
		suite.InDelta(1.4, float64(f.domainMin[1]), 1e-6)
		suite.InDelta(2.4, float64(f.domainMin[2]), 1e-6)
		suite.InDelta(1.6, float64(f.domainMax[0]), 1e-6)
		suite.InDelta(2.6, float64(f.domainMax[1]), 1e-6)
		suite.InDelta(3.6, float64(f.domainMax[2]), 1e-6)
	})

	suite.Run("zero kernel radius pads the derived domain with the default", func() {
		f := &fluidImpl{
			kernelRadius: 0,
			sources:      []Source{{Origin: [3]float32{0, 0, 0}}},
		}
		f.recomputeDomain()

		suite.InDelta(-0.6, float64(f.domainMin[0]), 1e-6)
		suite.InDelta(0.6, float64(f.domainMax[0]), 1e-6)
	})
}

func (suite *fluidImplTest) TestMergeDomainBounds() {
	suite.Run("merges a point below the current minimum", func() {
		min, max := mergeDomainBounds([3]float32{1, 1, 1}, [3]float32{3, 3, 3}, [3]float32{0, 2, 2})
		suite.Equal([3]float32{0, 1, 1}, min)
		suite.Equal([3]float32{3, 3, 3}, max)
	})
}

func (suite *fluidImplTest) TestUpdateSurfaceParamsFallbacks() {
	suite.Run("zero kernel radius and degenerate domain fall back to the hardcoded cell size", func() {
		f := &fluidImpl{
			kernelRadius:    0,
			surfaceCellSize: 0,
			domainMin:       [3]float32{0, 0, 0},
			domainMax:       [3]float32{0, 0, 0},
		}
		f.updateSurfaceParams()

		suite.Equal(27, f.surfaceCellCount)
		suite.Equal(64, f.surfaceNodeCount)
		suite.InDelta(0.3, float64(f.surfaceParams.Origin[3]), 1e-6)
	})

	suite.Run("huge extent saturates the surface dims and counts", func() {
		f := &fluidImpl{
			kernelRadius:    0.6,
			surfaceCellSize: 1e9,
			domainMin:       [3]float32{0, 0, 0},
			domainMax:       [3]float32{1e20, 1e20, 1e20},
		}
		f.updateSurfaceParams()

		suite.Equal(int(math.MaxInt64), f.surfaceCellCount)
		suite.Equal(int(math.MaxInt64), f.surfaceNodeCount)
		suite.Equal(uint32(math.MaxUint32), f.surfaceParams.Dims[0])
	})
}

func (suite *fluidImplTest) TestBakeStaticSDFErrorFallbacks() {
	suite.Run("no colliders returns an error", func() {
		_, _, _, _, err := bakeStaticSDF(nil, 1.0, 1<<20)
		suite.Error(err)
	})

	suite.Run("non-positive cell size returns an error", func() {
		_, _, _, _, err := bakeStaticSDF([]staticCollider{{}}, 0, 1<<20)
		suite.Error(err)
	})

	suite.Run("non-positive max samples falls back to the default", func() {
		c := staticCollider{mdl: newFluidTriangleModel(), modelMatrix: common.Identity4()}
		samples, _, _, _, err := bakeStaticSDF([]staticCollider{c}, 0.5, 0)
		suite.NoError(err)
		suite.NotEmpty(samples)
	})

	suite.Run("infinite cell size clamps the grid to a single sample", func() {
		c := staticCollider{mdl: newFluidTriangleModel(), modelMatrix: common.Identity4()}
		samples, params, _, _, err := bakeStaticSDF([]staticCollider{c}, float32(math.Inf(1)), 1<<20)
		suite.NoError(err)
		suite.Len(samples, 1)
		suite.Equal(uint32(1), params.GridDims[3])
	})
}

func (suite *fluidImplTest) TestSanitizeDefensiveFallbacks() {
	suite.Run("infinite x cell size falls back to one", func() {
		f := &fluidFieldImpl{
			minX:         -math.MaxFloat32,
			maxX:         math.MaxFloat32,
			cellsX:       2,
			minZ:         0,
			maxZ:         1,
			cellsZ:       1,
			renderCellsX: 1,
			renderCellsZ: 1,
		}
		f.sanitize()
		suite.Equal(float32(1.0), f.cellSizeX)
		suite.Equal(float32(1.0), f.cellSizeZ)
	})

	suite.Run("infinite z cell size falls back to one", func() {
		f := &fluidFieldImpl{
			minX:         0,
			maxX:         1,
			cellsX:       1,
			minZ:         -math.MaxFloat32,
			maxZ:         math.MaxFloat32,
			cellsZ:       2,
			renderCellsX: 1,
			renderCellsZ: 1,
		}
		f.sanitize()
		suite.Equal(float32(1.0), f.cellSizeX)
		suite.Equal(float32(1.0), f.cellSizeZ)
	})

	suite.Run("nan shore fade depth falls back to the default", func() {
		f := &fluidFieldImpl{
			minX:           0,
			maxX:           1,
			cellsX:         1,
			minZ:           0,
			maxZ:           1,
			cellsZ:         1,
			renderCellsX:   1,
			renderCellsZ:   1,
			shoreFadeDepth: float32(math.NaN()),
		}
		f.sanitize()
		suite.Equal(float32(0.75), f.shoreFadeDepth)
	})
}

func (suite *fluidImplTest) TestSampleGridNanCoordinates() {
	suite.Run("nan grid coordinates clamp to the lower index without panicking", func() {
		h := Heightmap{
			OriginX:  0,
			OriginZ:  0,
			CellSize: 1,
			Width:    2,
			Height:   2,
			Heights:  []float32{3, 3, 3, 3},
		}

		var got float32
		suite.NotPanics(func() {
			got = h.sampleGrid(float32(math.NaN()), float32(math.NaN()))
		})
		suite.True(math.IsNaN(float64(got)))
	})
}

func (suite *fluidImplTest) TestNewFluidMassAndSDFFallbacks() {
	suite.Run("zero kernel radius and rest density fall back to unit mass and default sdf cell size", func() {
		fl := NewFluid(func(f *fluidImpl) {
			f.kernelRadius = 0
			f.restDensity = 0
		})

		f, ok := fl.(*fluidImpl)
		suite.True(ok)
		if !ok {
			return
		}

		suite.InDelta(1.0, float64(f.particleMass), 1e-6)
		suite.InDelta(0.3, float64(f.sdfCellSize), 1e-6)
	})
}

func (suite *fluidImplTest) TestComputeGridParamsGuaranteedFitFallback() {
	suite.Run("guaranteed-fit fallback shrinks the grid after eight stalled cbrt iterations", func() {
		f := &fluidImpl{
			kernelRadius: 1,
			domainMin:    [3]float32{0, 0, 0},
			domainMax:    [3]float32{10000, 10000, 10},
			maxGridCells: 999_999_999,
		}
		f.computeGridParams()

		suite.True(uint64(f.gridCellCount) <= uint64(f.maxGridCells))
		suite.True(f.gridCellCount > 0)
		suite.True(f.gridParams.GridDims[0] > 0)
		suite.True(f.gridParams.GridDims[1] > 0)
		suite.True(f.gridParams.GridDims[2] > 0)
	})
}

func (suite *fluidImplTest) TestSnapshot() {
	suite.Run("exposes scalar config sources heightmap and surface wave", func() {
		f := NewFluid(
			WithMaxParticles(1000),
			WithKernelRadius(0.5),
			WithRestDensity(900),
			WithSolverIterations(5),
			WithGravity([3]float32{0, -5, 0}),
			WithViscosity(0.1),
			WithSurfaceTension(0.2),
			WithSCorrK(0.0005),
			WithRelaxationEpsilon(0.00001),
			WithBoundaryRestitution(0.8),
			WithDomain([3]float32{-5, -5, -5}, [3]float32{5, 5, 5}),
			WithMaxGridCells(4096),
			WithMaxSources(4),
			WithDespawnDepth(8),
			WithSource(Source{
				Origin:       [3]float32{0, 2, 0},
				Radius:       1,
				Rate:         10,
				Velocity:     3,
				Jitter:       0.5,
				DespawnDepth: 5,
				Kind:         SourceKindBurst,
			}),
			WithHeightmap(Heightmap{
				OriginX:  1,
				OriginZ:  2,
				CellSize: 0.5,
				Width:    2,
				Height:   2,
				Heights:  []float32{0, 1, 2, 3},
			}),
			WithStaticSDFCellSize(0.3),
			WithMaxStaticSDFSamples(1000),
			WithMaxFluidBodies(16),
			WithSurfaceCellSize(0.25),
			WithSurfaceThreshold(0.4),
			WithSurfaceColor([4]float32{0.1, 0.2, 0.3, 0.4}),
			WithMaxSurfaceVertices(5000),
			WithSurfaceWave(SurfaceWaveConfig{
				Min:            [2]float32{0, 0},
				Max:            [2]float32{10, 10},
				Level:          1,
				Speed:          2,
				Damping:        0.5,
				CellSize:       0.5,
				Injection:      0.3,
				MinImpactSpeed: 1.5,
			}),
		).(*fluidImpl)

		snap := f.Snapshot()
		suite.Equal(1000, snap["maxParticles"])
		suite.Equal(4096, snap["maxGridCells"])
		suite.InDelta(float32(0.5), snap["kernelRadius"].(float32), 1e-6)
		suite.InDelta(float32(900), snap["restDensity"].(float32), 1e-6)
		suite.Equal(5, snap["solverIterations"])
		suite.Equal(true, snap["adaptiveSolver"])
		suite.Equal([3]float32{0, -5, 0}, snap["gravity"])
		suite.InDelta(float32(0.1), snap["viscosity"].(float32), 1e-6)
		suite.InDelta(float32(0.2), snap["surfaceTension"].(float32), 1e-6)
		suite.InDelta(float32(0.0005), snap["sCorrK"].(float32), 1e-6)
		suite.InDelta(float32(0.00001), snap["relaxationEpsilon"].(float32), 1e-6)
		suite.InDelta(float32(0.8), snap["boundaryRestitution"].(float32), 1e-6)
		suite.Equal([3]float32{-5, -5, -5}, snap["domainMin"])
		suite.Equal([3]float32{5, 5, 5}, snap["domainMax"])
		suite.Equal(true, snap["domainExplicit"])
		suite.Equal(4, snap["maxSources"])
		suite.InDelta(float32(8), snap["despawnDepth"].(float32), 1e-6)
		suite.InDelta(float32(0.3), snap["sdfCellSize"].(float32), 1e-6)
		suite.Equal(1000, snap["maxStaticSDFSamples"])
		suite.Equal(16, snap["maxFluidBodies"])
		suite.InDelta(float32(0.25), snap["surfaceCellSize"].(float32), 1e-6)
		suite.InDelta(float32(0.4), snap["surfaceThreshold"].(float32), 1e-6)
		suite.Equal([4]float32{0.1, 0.2, 0.3, 0.4}, snap["surfaceColor"])
		suite.Equal(5000, snap["maxSurfaceVertices"])
		suite.Equal(true, snap["surfaceExtractionEnabled"])
		suite.Equal(true, snap["surfaceDrawEnabled"])
		suite.Equal(true, snap["waveEnabled"])

		sources := snap["sources"].([]map[string]any)
		suite.Len(sources, 1)
		suite.Equal([3]float32{0, 2, 0}, sources[0]["origin"])
		suite.InDelta(float32(1), sources[0]["radius"].(float32), 1e-6)
		suite.InDelta(float32(10), sources[0]["rate"].(float32), 1e-6)
		suite.InDelta(float32(3), sources[0]["velocity"].(float32), 1e-6)
		suite.InDelta(float32(0.5), sources[0]["jitter"].(float32), 1e-6)
		suite.InDelta(float32(5), sources[0]["despawnDepth"].(float32), 1e-6)
		suite.Equal(uint32(SourceKindBurst), sources[0]["kind"])

		heightmap := snap["heightmap"].(map[string]any)
		suite.InDelta(float32(1), heightmap["originX"].(float32), 1e-6)
		suite.InDelta(float32(2), heightmap["originZ"].(float32), 1e-6)
		suite.InDelta(float32(0.5), heightmap["cellSize"].(float32), 1e-6)
		suite.Equal(2, heightmap["width"])
		suite.Equal(2, heightmap["height"])
		suite.Equal([]float32{0, 1, 2, 3}, heightmap["heights"])

		wave := snap["surfaceWave"].(map[string]any)
		suite.Equal([2]float32{0, 0}, wave["min"])
		suite.Equal([2]float32{10, 10}, wave["max"])
		suite.InDelta(float32(1), wave["level"].(float32), 1e-6)
		suite.InDelta(float32(2), wave["speed"].(float32), 1e-6)
		suite.InDelta(float32(0.5), wave["damping"].(float32), 1e-6)
		suite.InDelta(float32(0.5), wave["cellSize"].(float32), 1e-6)
		suite.InDelta(float32(0.3), wave["injection"].(float32), 1e-6)
		suite.InDelta(float32(1.5), wave["minImpactSpeed"].(float32), 1e-6)
	})

	suite.Run("default config has empty sources and colliders", func() {
		f := NewFluid().(*fluidImpl)
		snap := f.Snapshot()
		suite.Empty(snap["sources"])
		suite.Empty(snap["staticColliders"])
	})

	suite.Run("static collider with a model exposes its provenance", func() {
		f := NewFluid().(*fluidImpl)
		f.staticColliders = []staticCollider{{
			mdl:         model.NewModel(model.WithName("col"), model.WithSourcePath("col.gltf")),
			modelMatrix: common.Identity4(),
		}}
		colliders := f.Snapshot()["staticColliders"].([]map[string]any)
		suite.Len(colliders, 1)
		suite.Equal("col", colliders[0]["modelName"])
		suite.Equal("col.gltf", colliders[0]["modelSourcePath"])
	})

	suite.Run("static collider with nil model exposes empty provenance", func() {
		f := NewFluid().(*fluidImpl)
		f.staticColliders = []staticCollider{{modelMatrix: common.Identity4()}}
		colliders := f.Snapshot()["staticColliders"].([]map[string]any)
		suite.Len(colliders, 1)
		suite.Equal("", colliders[0]["modelName"])
		suite.Equal("", colliders[0]["modelSourcePath"])
	})
}

// newFluidTriangleModel builds a single non-watertight triangle model with a
// 64-byte static vertex stride (position at bytes 0..12), lying in the YZ
// plane at x=0 with y in [-1,1] and z in [-1,1].
func newFluidTriangleModel() model.Model {
	verts := [3][3]float32{
		{0, -1, -1},
		{0, 1, -1},
		{0, 0, 1},
	}

	buf := make([]byte, 3*64)
	for i, v := range verts {
		off := i * 64
		binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(v[0]))
		binary.LittleEndian.PutUint32(buf[off+4:], math.Float32bits(v[1]))
		binary.LittleEndian.PutUint32(buf[off+8:], math.Float32bits(v[2]))
	}

	idx := make([]byte, 0, 12)
	for _, i := range [3]uint32{0, 1, 2} {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], i)
		idx = append(idx, b[:]...)
	}

	return model.NewModel(
		model.WithVertexData(buf),
		model.WithIndexData(idx),
		model.WithIndexCount(3),
		model.WithSkinned(false),
	)
}
