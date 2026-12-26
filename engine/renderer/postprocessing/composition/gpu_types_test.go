package composition_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/composition"
)

func TestRunCompositionGPUParamsTests(t *testing.T) {
	suite.Run(t, new(compositionGPUParamsTest))
}

type compositionGPUParamsTest struct {
	suite.Suite
}

func (suite *compositionGPUParamsTest) TestGPUCompositionParams() {
	suite.Run("Size should return 32 bytes", func() {
		p := &composition.GPUCompositionParams{}
		suite.Equal(32, p.Size())
	})

	suite.Run("Marshal should return a 32-byte buffer with every field at its offset", func() {
		p := &composition.GPUCompositionParams{
			ToneMappingEnabled:  1,
			Exposure:            1.5,
			AutoExposureEnabled: 0xDEADBEEF,
			BloomEnabled:        1,
			BloomIntensity:      0.25,
		}
		buf := p.Marshal()
		suite.Equal(32, len(buf))
		suite.Equal(uint32(1), readUint32LE(buf, 0))
		suite.Equal(math.Float32bits(1.5), readUint32LE(buf, 4))
		suite.Equal(uint32(0xDEADBEEF), readUint32LE(buf, 8))
		suite.Equal(uint32(1), readUint32LE(buf, 12))
		suite.Equal(math.Float32bits(0.25), readUint32LE(buf, 16))
		suite.Equal(uint32(0), readUint32LE(buf, 20))
		suite.Equal(uint32(0), readUint32LE(buf, 24))
		suite.Equal(uint32(0), readUint32LE(buf, 28))
	})
}

func (suite *compositionGPUParamsTest) TestGPULuminanceParams() {
	suite.Run("Size should return 32 bytes as a uint64", func() {
		p := &composition.GPULuminanceParams{}
		suite.Equal(uint64(32), p.Size())
	})

	suite.Run("Marshal should return a 32-byte buffer with every field at its offset", func() {
		p := &composition.GPULuminanceParams{
			ScreenWidth:         1920,
			ScreenHeight:        1080,
			AdaptSpeed:          2.0,
			DeltaTime:           0.016,
			MinExposure:         0.1,
			MaxExposure:         10.0,
			KeyValue:            0.18,
			AutoExposureEnabled: 1,
		}
		buf := p.Marshal()
		suite.Equal(32, len(buf))
		suite.Equal(uint32(1920), readUint32LE(buf, 0))
		suite.Equal(uint32(1080), readUint32LE(buf, 4))
		suite.Equal(math.Float32bits(2.0), readUint32LE(buf, 8))
		suite.Equal(math.Float32bits(0.016), readUint32LE(buf, 12))
		suite.Equal(math.Float32bits(0.1), readUint32LE(buf, 16))
		suite.Equal(math.Float32bits(10.0), readUint32LE(buf, 20))
		suite.Equal(math.Float32bits(0.18), readUint32LE(buf, 24))
		suite.Equal(uint32(1), readUint32LE(buf, 28))
	})
}

func (suite *compositionGPUParamsTest) TestGPUBloomParams() {
	suite.Run("Size should return 16 bytes", func() {
		p := &composition.GPUBloomParams{}
		suite.Equal(16, p.Size())
	})

	suite.Run("Marshal should return a 16-byte buffer with threshold and zero padding", func() {
		p := &composition.GPUBloomParams{Threshold: 0.8}
		buf := p.Marshal()
		suite.Equal(16, len(buf))
		suite.Equal(math.Float32bits(0.8), readUint32LE(buf, 0))
		suite.Equal(uint32(0), readUint32LE(buf, 4))
		suite.Equal(uint32(0), readUint32LE(buf, 8))
		suite.Equal(uint32(0), readUint32LE(buf, 12))
	})
}

// readUint32LE reads a little-endian uint32 from buf at the given byte offset.
func readUint32LE(buf []byte, off int) uint32 {
	return binary.LittleEndian.Uint32(buf[off : off+4])
}
