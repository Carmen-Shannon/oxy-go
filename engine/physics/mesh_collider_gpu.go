package physics

import (
	"encoding/binary"
	"errors"

	"github.com/Carmen-Shannon/oxy-go/engine/model"
	"github.com/Carmen-Shannon/oxy-go/engine/renderer/bind_group_provider"
)

func (p *physicsImpl) RegisterMeshCollider(mdl model.Model, modelMatrix [16]float32) (int, error) {
	if mdl == nil {
		return 0, errors.New("physics: cannot register a mesh collider from a nil model")
	}
	if p.meshColliderCount >= maxMeshColliders {
		return 0, errors.New("physics: mesh collider capacity exceeded")
	}

	c, err := buildMeshCollider(mdl, &modelMatrix)
	if err != nil {
		return 0, err
	}

	id := p.meshColliderCount
	var desc [8]uint32
	var words []uint32
	if c.skinned {
		desc, words, err = c.packSkinnedCollider(uint32(p.colliderWordOffset))
	} else {
		desc, words, err = c.packStaticCollider(uint32(p.colliderWordOffset))
	}
	if err != nil {
		return 0, err
	}
	if p.colliderWordOffset+len(words) > p.maxMeshColliderWords {
		return 0, errors.New("physics: mesh collider storage buffer capacity exceeded")
	}

	descData := make([]byte, meshColliderDescWords*4)
	for i, w := range desc {
		binary.LittleEndian.PutUint32(descData[i*4:], w)
	}
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  8,
		Offset:   uint64(id) * meshColliderDescWords * 4,
		Data:     descData,
	})

	data := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(data[i*4:], w)
	}
	p.stagedWriteData = append(p.stagedWriteData, bind_group_provider.BufferWrite{
		Provider: p.buffers,
		Binding:  8,
		Offset:   uint64(desc[0]) * 4,
		Data:     data,
	})

	p.meshColliderCount++
	p.colliderWordOffset += len(words)
	p.meshColliderTriCounts = append(p.meshColliderTriCounts, uint32(len(c.bvh.order)))
	p.meshColliderNodeCounts = append(p.meshColliderNodeCounts, uint32(len(c.bvh.nodes)))
	return id, nil
}

func (p *physicsImpl) MaxMeshColliderWords() int {
	return p.maxMeshColliderWords
}

func (p *physicsImpl) MeshColliderSizes(id int) (triangles, nodes uint32, ok bool) {
	if id < 0 || id >= len(p.meshColliderTriCounts) {
		return 0, 0, false
	}
	return p.meshColliderTriCounts[id], p.meshColliderNodeCounts[id], true
}
