package fluid

import (
	"testing"

	"github.com/stretchr/testify/suite"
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
