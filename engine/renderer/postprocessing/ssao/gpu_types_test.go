package ssao_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssao"
)

func TestRunSSAOGPUParamsTests(t *testing.T) {
	suite.Run(t, new(ssaoGPUParamsTest))
}

type ssaoGPUParamsTest struct {
	suite.Suite
}

func (suite *ssaoGPUParamsTest) TestGPUBlurParams() {
	suite.Run("Size should return 24 bytes", func() {
		p := &ssao.GPUBlurParams{}
		suite.Equal(24, p.Size())
	})

	suite.Run("Marshal should return a 24-byte buffer with every field at its offset", func() {
		p := &ssao.GPUBlurParams{
			Direction:    [2]int32{1, 0},
			Radius:       4,
			GBufferScale: 2,
			CascadeWidth: 64,
		}
		buf := p.Marshal()
		suite.Equal(24, len(buf))
		suite.Equal(uint32(1), readUint32LE(buf, 0))
		suite.Equal(uint32(0), readUint32LE(buf, 4))
		suite.Equal(uint32(4), readUint32LE(buf, 8))
		suite.Equal(uint32(2), readUint32LE(buf, 12))
		suite.Equal(uint32(64), readUint32LE(buf, 16))
		suite.Equal(uint32(0), readUint32LE(buf, 20))
	})

	suite.Run("Marshal should bitcast negative signed values with two's complement", func() {
		p := &ssao.GPUBlurParams{
			Direction: [2]int32{-1, 0},
			Radius:    -3,
		}
		buf := p.Marshal()
		suite.Equal(uint32(0xFFFFFFFF), readUint32LE(buf, 0))
		suite.Equal(uint32(0xFFFFFFFD), readUint32LE(buf, 8))
	})
}

func (suite *ssaoGPUParamsTest) TestGPUSSAOParams() {
	suite.Run("Size should return 176 bytes", func() {
		p := &ssao.GPUSSAOParams{}
		suite.Equal(176, p.Size())
	})

	suite.Run("Marshal should return a 176-byte buffer with every field at its offset", func() {
		p := &ssao.GPUSSAOParams{}
		for i := 0; i < 16; i++ {
			p.Projection[i] = float32(i)
		}
		for i := 0; i < 16; i++ {
			p.InvViewProj[i] = float32(100 + i)
		}
		p.Radius = 0.5
		p.Bias = 0.025
		p.Power = 2.0
		p.SampleCount = 16
		p.ScreenWidth = 1280
		p.ScreenHeight = 720
		p.GBufferScale = 2.0
		p.CameraPosition = [3]float32{1, 2, 3}

		buf := p.Marshal()
		suite.Equal(176, len(buf))
		for i := 0; i < 16; i++ {
			suite.Equal(math.Float32bits(float32(i)), readUint32LE(buf, i*4))
		}
		for i := 0; i < 16; i++ {
			suite.Equal(math.Float32bits(float32(100+i)), readUint32LE(buf, 64+i*4))
		}
		suite.Equal(math.Float32bits(0.5), readUint32LE(buf, 128))
		suite.Equal(math.Float32bits(0.025), readUint32LE(buf, 132))
		suite.Equal(math.Float32bits(2.0), readUint32LE(buf, 136))
		suite.Equal(uint32(16), readUint32LE(buf, 140))
		suite.Equal(math.Float32bits(1280), readUint32LE(buf, 144))
		suite.Equal(math.Float32bits(720), readUint32LE(buf, 148))
		suite.Equal(math.Float32bits(2.0), readUint32LE(buf, 152))
		suite.Equal(uint32(0), readUint32LE(buf, 156))
		suite.Equal(math.Float32bits(1), readUint32LE(buf, 160))
		suite.Equal(math.Float32bits(2), readUint32LE(buf, 164))
		suite.Equal(math.Float32bits(3), readUint32LE(buf, 168))
		suite.Equal(uint32(0), readUint32LE(buf, 172))
	})
}

// readUint32LE reads a little-endian uint32 from buf at the given byte offset.
func readUint32LE(buf []byte, off int) uint32 {
	return binary.LittleEndian.Uint32(buf[off : off+4])
}
