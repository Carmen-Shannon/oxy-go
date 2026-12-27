package ssr_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/renderer/postprocessing/ssr"
)

func TestRunSSRGPUParamsTests(t *testing.T) {
	suite.Run(t, new(ssrGPUParamsTest))
}

type ssrGPUParamsTest struct {
	suite.Suite
}

func (suite *ssrGPUParamsTest) TestGPUSSRParams() {
	suite.Run("Size should return 224 bytes", func() {
		p := &ssr.GPUSSRParams{}
		suite.Equal(224, p.Size())
	})

	suite.Run("Marshal should return a 224-byte buffer with every field at its offset", func() {
		p := &ssr.GPUSSRParams{}
		for i := 0; i < 16; i++ {
			p.Projection[i] = float32(i + 1)
			p.InvProjection[i] = float32(100 + i)
			p.View[i] = float32(200 + i)
		}
		p.MaxDistance = 50
		p.Thickness = 0.1
		p.Stride = 1.5
		p.MaxSteps = 128
		p.ScreenWidth = 1920
		p.ScreenHeight = 1080
		p.RoughnessCutoff = 0.4
		p.HiZMipCount = 8

		buf := p.Marshal()
		suite.Equal(224, len(buf))
		for i := 0; i < 16; i++ {
			suite.Equal(math.Float32bits(float32(i+1)), readUint32LE(buf, i*4))
			suite.Equal(math.Float32bits(float32(100+i)), readUint32LE(buf, 64+i*4))
			suite.Equal(math.Float32bits(float32(200+i)), readUint32LE(buf, 128+i*4))
		}
		suite.Equal(math.Float32bits(50), readUint32LE(buf, 192))
		suite.Equal(math.Float32bits(0.1), readUint32LE(buf, 196))
		suite.Equal(math.Float32bits(1.5), readUint32LE(buf, 200))
		suite.Equal(uint32(128), readUint32LE(buf, 204))
		suite.Equal(math.Float32bits(1920), readUint32LE(buf, 208))
		suite.Equal(math.Float32bits(1080), readUint32LE(buf, 212))
		suite.Equal(math.Float32bits(0.4), readUint32LE(buf, 216))
		suite.Equal(uint32(8), readUint32LE(buf, 220))
	})
}

// readUint32LE reads a little-endian uint32 from buf at the given byte offset.
func readUint32LE(buf []byte, off int) uint32 {
	return binary.LittleEndian.Uint32(buf[off : off+4])
}
