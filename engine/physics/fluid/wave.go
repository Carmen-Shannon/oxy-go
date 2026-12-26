package fluid

import "math"

// configureSurfaceWave validates the optional surface-wave configuration,
// resolves its defaults, and derives the wave grid dimensions. The overlay is
// disabled when Level is non-positive or the XZ bounds are degenerate.
//
// The grid dimensions are computed from the configured cell size and grown as
// needed to keep nx*nz within MaxSurfaceWaveCells. The three ping-pong slices
// start at cur=0 and prev=1.
func (f *fluidImpl) configureSurfaceWave() {
	f.waveAvailable = false
	f.waveEnabled = false
	f.waveNX = 0
	f.waveNZ = 0
	f.waveCurSlice = 0
	f.wavePrevSlice = 1

	cfg := f.waveConfig
	if cfg.Level <= 0 || cfg.Max[0] <= cfg.Min[0] || cfg.Max[1] <= cfg.Min[1] {
		return
	}

	if cfg.Speed <= 0 {
		cfg.Speed = 5.0
	}
	if cfg.Damping <= 0 {
		cfg.Damping = 0.0015
	}
	if cfg.CellSize <= 0 {
		cfg.CellSize = 0.15625
	}
	if cfg.Injection <= 0 {
		cfg.Injection = 0.0005
	}
	if cfg.MinImpactSpeed <= 0 {
		cfg.MinImpactSpeed = 1.0
	}

	cellSize := cfg.CellSize
	extentX := cfg.Max[0] - cfg.Min[0]
	extentZ := cfg.Max[1] - cfg.Min[1]

	nx := uint32(math.Ceil(float64(extentX / cellSize)))
	nz := uint32(math.Ceil(float64(extentZ / cellSize)))
	if nx < 1 {
		nx = 1
	}
	if nz < 1 {
		nz = 1
	}

	// Grow the cell size until the cell product fits within the wave capacity.
	for uint64(nx)*uint64(nz) > uint64(MaxSurfaceWaveCells) {
		cellSize *= 1.1
		nx = uint32(math.Ceil(float64(extentX / cellSize)))
		nz = uint32(math.Ceil(float64(extentZ / cellSize)))
		if nx < 1 {
			nx = 1
		}
		if nz < 1 {
			nz = 1
		}
	}

	f.waveConfig = cfg
	f.waveNX = nx
	f.waveNZ = nz
	f.waveCurSlice = 0
	f.wavePrevSlice = 1
	f.waveAvailable = true
	f.waveEnabled = true
}

// updateWaveParams builds the GPU wave parameters uniform from the resolved
// configuration and the current ping-pong slice indices. sigmaCells is fixed
// at 2.0.
//
// Parameters:
//   - dt: the fixed timestep in seconds
func (f *fluidImpl) updateWaveParams(dt float32) {
	cfg := f.waveConfig
	active := float32(0)
	if f.waveEnabled {
		active = 1
	}

	f.waveParams = GPUFluidWaveParams{
		Origin: [4]float32{cfg.Min[0], cfg.Min[1], cfg.CellSize, cfg.Level},
		Dims:   [4]uint32{f.waveNX, f.waveNZ, f.waveCurSlice, f.wavePrevSlice},
		Params: [4]float32{cfg.Speed, cfg.Damping, dt, active},
		Inject: [4]float32{cfg.Injection, cfg.MinImpactSpeed, 2.0, 0},
	}
}

// rotateWaveSlices advances the three-slice ping-pong rotation. The next
// output slice is 3-cur-prev; after a wave step the current slice becomes that
// output slice and the previous slice becomes the old current slice.
func (f *fluidImpl) rotateWaveSlices() {
	next := 3 - f.waveCurSlice - f.wavePrevSlice
	f.wavePrevSlice = f.waveCurSlice
	f.waveCurSlice = next
}

// SurfaceWaveLevel returns the configured wave overlay pool level, or 0 when
// the wave overlay is disabled.
func (f *fluidImpl) SurfaceWaveLevel() float32 {
	if !f.waveEnabled {
		return 0
	}
	return f.waveConfig.Level
}

// SetSurfaceWaveEnabled enables or disables the surface wave overlay. The
// overlay can only be enabled when a valid wave configuration was resolved
// during construction.
//
// Parameters:
//   - enabled: when true and the wave is available, the overlay is enabled.
func (f *fluidImpl) SetSurfaceWaveEnabled(enabled bool) {
	f.waveEnabled = enabled && f.waveAvailable
}

// SurfaceWaveEnabled reports whether the surface wave overlay is currently
// enabled.
//
// Returns:
//   - bool: true when the surface wave overlay is enabled.
func (f *fluidImpl) SurfaceWaveEnabled() bool {
	return f.waveEnabled
}
