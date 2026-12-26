package taa_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/taa"
)

func TestRunTAAGPUParamsTests(t *testing.T) {
	suite.Run(t, new(taaGPUParamsTest))
}

type taaGPUParamsTest struct {
	suite.Suite
}

func (suite *taaGPUParamsTest) TestGPUTAAParams() {
	suite.Run("Size should return 176 bytes", func() {
		p := &taa.GPUTAAParams{}
		suite.Equal(176, p.Size())
	})

	suite.Run("Marshal should return a 176-byte buffer with every field at its offset", func() {
		p := &taa.GPUTAAParams{}
		for i := 0; i < 16; i++ {
			p.InvCurrViewProj[i] = float32(i + 1)
			p.PrevViewProj[i] = float32(100 + i)
		}
		p.JitterCurr = [2]float32{0.5, -0.25}
		p.JitterPrev = [2]float32{0.1, 0.2}
		p.ScreenWidth = 1280
		p.ScreenHeight = 720
		p.BlendFactor = 0.1
		p.HistoryRectificationScale = 2.0
		p.RawHistoryOnly = 1.0

		buf := p.Marshal()
		suite.Equal(176, len(buf))
		for i := 0; i < 16; i++ {
			suite.Equal(math.Float32bits(float32(i+1)), readUint32LE(buf, i*4))
			suite.Equal(math.Float32bits(float32(100+i)), readUint32LE(buf, 64+i*4))
		}
		suite.Equal(math.Float32bits(0.5), readUint32LE(buf, 128))
		suite.Equal(math.Float32bits(-0.25), readUint32LE(buf, 132))
		suite.Equal(math.Float32bits(0.1), readUint32LE(buf, 136))
		suite.Equal(math.Float32bits(0.2), readUint32LE(buf, 140))
		suite.Equal(math.Float32bits(1280), readUint32LE(buf, 144))
		suite.Equal(math.Float32bits(720), readUint32LE(buf, 148))
		suite.Equal(math.Float32bits(0.1), readUint32LE(buf, 152))
		suite.Equal(math.Float32bits(2.0), readUint32LE(buf, 156))
		suite.Equal(math.Float32bits(1.0), readUint32LE(buf, 160))
		suite.Equal(uint32(0), readUint32LE(buf, 164))
		suite.Equal(uint32(0), readUint32LE(buf, 168))
		suite.Equal(uint32(0), readUint32LE(buf, 172))
	})
}

// readUint32LE reads a little-endian uint32 from buf at the given byte offset.
func readUint32LE(buf []byte, off int) uint32 {
	return binary.LittleEndian.Uint32(buf[off : off+4])
}
