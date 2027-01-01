package common_test

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
)

func TestHandlerRegistry(t *testing.T) {
	suite.Run(t, new(handlerRegistryTest))
}

type handlerRegistryTest struct {
	suite.Suite
}

func (suite *handlerRegistryTest) TestAdd() {
	suite.Run("add returns an entry and increments the length", func() {
		var reg common.HandlerRegistry[func()]
		entry := reg.Add(func() {})
		suite.NotNil(entry)
		suite.Equal(1, reg.Len())
	})

	suite.Run("entries are appended in registration order", func() {
		var reg common.HandlerRegistry[int]
		reg.Add(1)
		reg.Add(2)
		suite.Equal([]int{1, 2}, reg.Snapshot())
	})
}

func (suite *handlerRegistryTest) TestRemove() {
	suite.Run("remove by pointer identity removes the matching entry", func() {
		var reg common.HandlerRegistry[int]
		e1 := reg.Add(1)
		e2 := reg.Add(2)

		removed, empty := reg.Remove(e1)
		suite.True(removed)
		suite.False(empty)
		suite.Equal(1, reg.Len())
		suite.Equal([]int{2}, reg.Snapshot())

		removed, empty = reg.Remove(e2)
		suite.True(removed)
		suite.True(empty)
		suite.Equal(0, reg.Len())
	})

	suite.Run("remove of an unknown entry is a no-op", func() {
		var reg common.HandlerRegistry[int]
		reg.Add(1)

		removed, empty := reg.Remove(&common.HandlerEntry[int]{})
		suite.False(removed)
		suite.False(empty)
		suite.Equal(1, reg.Len())
	})

	suite.Run("remove of an already removed entry reports false", func() {
		var reg common.HandlerRegistry[int]
		e := reg.Add(1)
		reg.Remove(e)

		removed, empty := reg.Remove(e)
		suite.False(removed)
		suite.False(empty)
	})
}

func (suite *handlerRegistryTest) TestLen() {
	suite.Run("zero value registry has length zero", func() {
		var reg common.HandlerRegistry[int]
		suite.Equal(0, reg.Len())
	})

	suite.Run("length tracks the number of registered handlers", func() {
		var reg common.HandlerRegistry[int]
		reg.Add(1)
		reg.Add(2)
		reg.Add(3)
		suite.Equal(3, reg.Len())
	})
}

func (suite *handlerRegistryTest) TestSnapshot() {
	suite.Run("snapshot returns a copy in registration order", func() {
		var reg common.HandlerRegistry[int]
		reg.Add(10)
		reg.Add(20)
		reg.Add(30)

		suite.Equal([]int{10, 20, 30}, reg.Snapshot())
	})

	suite.Run("mutating the returned slice does not affect the registry", func() {
		var reg common.HandlerRegistry[int]
		reg.Add(10)
		reg.Add(20)

		snap := reg.Snapshot()
		snap[0] = 999
		snap = append(snap, 777)

		suite.Equal([]int{10, 20}, reg.Snapshot())
	})

	suite.Run("snapshot of an empty registry is empty", func() {
		var reg common.HandlerRegistry[int]
		suite.Empty(reg.Snapshot())
	})
}

func (suite *handlerRegistryTest) TestSubscribe() {
	suite.Run("subscribe registers the handler and returns an idempotent unsubscribe", func() {
		var reg common.HandlerRegistry[func()]
		calls := 0
		unsub := reg.Subscribe(func() { calls++ })
		suite.Equal(1, reg.Len())

		unsub()
		suite.Equal(0, reg.Len())

		unsub()
		suite.Equal(0, reg.Len())
		suite.Equal(0, calls)
	})

	suite.Run("unsubscribe removes only the subscribed handler by pointer identity", func() {
		var reg common.HandlerRegistry[func() int]
		unsubFirst := reg.Subscribe(func() int { return 1 })
		reg.Subscribe(func() int { return 2 })

		unsubFirst()

		suite.Equal(1, reg.Len())
		suite.Equal(2, reg.Snapshot()[0]())
	})
}

func (suite *handlerRegistryTest) TestConcurrentAccess() {
	suite.Run("concurrent add remove snapshot and len are safe", func() {
		var reg common.HandlerRegistry[int]
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for j := 0; j < 100; j++ {
					entry := reg.Add(j)
					reg.Len()
					reg.Snapshot()
					reg.Remove(entry)
				}
			}()
		}
		wg.Wait()
	})
}
