package engine

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/Carmen-Shannon/webgpu/wgpu"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/common"
	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	collision_mocks "github.com/Carmen-Shannon/oxy-go/engine/collision/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/command"
	oxycontext "github.com/Carmen-Shannon/oxy-go/engine/context"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	physics_mocks "github.com/Carmen-Shannon/oxy-go/engine/physics/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/profiler"
	renderer_mocks "github.com/Carmen-Shannon/oxy-go/engine/renderer/mocks"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
	scene_mocks "github.com/Carmen-Shannon/oxy-go/engine/scene/mocks"
	window_mocks "github.com/Carmen-Shannon/oxy-go/engine/window/mocks"
)

func TestRunEngineTests(t *testing.T) {
	suite.Run(t, new(engineTest))
}

type engineTest struct {
	suite.Suite
	windowMock     *window_mocks.MockWindow
	sceneMock      *scene_mocks.MockScene
	sceneLifecycle lifecycle.Lifecycle
	engine         Engine
}

type lifecycleStub struct {
	state      lifecycle.LifecycleState
	setStateFn func(target lifecycle.LifecycleState) error
}

func (stub *lifecycleStub) State() lifecycle.LifecycleState {
	return stub.state
}

func (stub *lifecycleStub) SetState(state lifecycle.LifecycleState) error {
	if stub.setStateFn != nil {
		return stub.setStateFn(state)
	}
	stub.state = state
	return nil
}

func (stub *lifecycleStub) OnTransitionTo(to lifecycle.LifecycleState, hook lifecycle.Hook) func() {
	return func() {}
}

func (stub *lifecycleStub) OnTransitionFrom(from lifecycle.LifecycleState, hook lifecycle.Hook) func() {
	return func() {}
}

func newSceneMockWithLifecycle(t *testing.T, name string, state lifecycle.LifecycleState) (*scene_mocks.MockScene, lifecycle.Lifecycle) {
	sceneMock := scene_mocks.NewMockScene(t)
	lc := lifecycle.NewLifecycle(lifecycle.WithState(state))
	sceneMock.EXPECT().Lifecycle().Return(lc).Maybe()
	sceneMock.EXPECT().Name().Return(name).Maybe()
	return sceneMock, lc
}

func (suite *engineTest) configurePrimaryScene(name string, state lifecycle.LifecycleState) (*scene_mocks.MockScene, lifecycle.Lifecycle) {
	sceneMock, lc := newSceneMockWithLifecycle(suite.T(), name, state)
	eImpl := suite.engine.(*engine)
	for key := range eImpl.scenes {
		delete(eImpl.scenes, key)
	}
	eImpl.scenes[0] = sceneMock
	suite.sceneMock = sceneMock
	suite.sceneLifecycle = lc
	return sceneMock, lc
}

func (suite *engineTest) setSceneAtKey(key int, name string, state lifecycle.LifecycleState) (*scene_mocks.MockScene, lifecycle.Lifecycle) {
	sceneMock, lc := newSceneMockWithLifecycle(suite.T(), name, state)
	eImpl := suite.engine.(*engine)
	eImpl.scenes[key] = sceneMock
	return sceneMock, lc
}

// newEventSceneMock registers a mock scene at key whose CollisionHandler and
// PhysicsHandler are mockery mocks, and returns the mocks plus fire helpers
// that invoke whatever callbacks the engine subscribed on those handlers.
func (suite *engineTest) newEventSceneMock(key int) (*scene_mocks.MockScene, *collision_mocks.MockCollision, *physics_mocks.MockPhysics, func(collision.OverlapNotification), func(collision.CollisionNotification)) {
	col := collision_mocks.NewMockCollision(suite.T())
	phy := physics_mocks.NewMockPhysics(suite.T())
	var overlapCB func(collision.OverlapNotification)
	var collisionCB func(collision.CollisionNotification)
	col.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
		overlapCB = h
		return func() {}
	}).Maybe()
	phy.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
		collisionCB = h
		return func() {}
	}).Maybe()

	sceneMock := scene_mocks.NewMockScene(suite.T())
	lc := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateStopped))
	sceneMock.EXPECT().Lifecycle().Return(lc).Maybe()
	sceneMock.EXPECT().Name().Return("event-scene").Maybe()
	sceneMock.EXPECT().CollisionHandler().Return(col).Maybe()
	sceneMock.EXPECT().PhysicsHandler().Return(phy).Maybe()

	eImpl := suite.engine.(*engine)
	eImpl.scenes[key] = sceneMock
	return sceneMock, col, phy,
		func(n collision.OverlapNotification) { overlapCB(n) },
		func(n collision.CollisionNotification) { collisionCB(n) }
}

func (suite *engineTest) TestOnOverlapEventErrors() {
	suite.Run("nil handler returns an error", func() {
		unsub, err := suite.engine.OnOverlapEvent(0, nil)

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnOverlapEvent: handler is nil")
	})

	suite.Run("missing scene returns an error", func() {
		handler := OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {})
		unsub, err := suite.engine.OnOverlapEvent(999, handler)

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnOverlapEvent: scene 999 is not registered")
	})

	suite.Run("scene without a collision handler returns an error", func() {
		suite.sceneMock.EXPECT().CollisionHandler().Return(nil).Maybe()
		handler := OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {})
		unsub, err := suite.engine.OnOverlapEvent(0, handler)

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnOverlapEvent: scene 0 has no collision handler")
	})
}

func (suite *engineTest) TestOnCollisionEventErrors() {
	suite.Run("nil handler returns an error", func() {
		unsub, err := suite.engine.OnCollisionEvent(0, nil)

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnCollisionEvent: handler is nil")
	})

	suite.Run("missing scene returns an error", func() {
		handler := CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) {})
		unsub, err := suite.engine.OnCollisionEvent(999, handler)

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnCollisionEvent: scene 999 is not registered")
	})

	suite.Run("scene without a physics handler returns an error", func() {
		suite.sceneMock.EXPECT().PhysicsHandler().Return(nil).Maybe()
		handler := CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) {})
		unsub, err := suite.engine.OnCollisionEvent(0, handler)

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnCollisionEvent: scene 0 has no physics handler")
	})
}

func (suite *engineTest) TestOverlapEventSubscriptionSharing() {
	suite.Run("one underlying subscription is shared and removed after the last handler", func() {
		eImpl := suite.engine.(*engine)
		col := collision_mocks.NewMockCollision(suite.T())
		unsubCalls := 0
		col.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			return func() { unsubCalls++ }
		}).Once()

		sceneMock := scene_mocks.NewMockScene(suite.T())
		lc := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateStopped))
		sceneMock.EXPECT().Lifecycle().Return(lc).Maybe()
		sceneMock.EXPECT().Name().Return("share-scene").Maybe()
		sceneMock.EXPECT().CollisionHandler().Return(col).Maybe()
		eImpl.scenes[0] = sceneMock

		unsub1, err1 := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err1)
		unsub2, err2 := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err2)

		suite.Equal(0, unsubCalls)

		unsub1()
		suite.Equal(0, unsubCalls)

		unsub2()
		suite.Equal(1, unsubCalls)
	})
}

func (suite *engineTest) TestOverlapEventDispatch() {
	suite.Run("queued notifications dispatch with the registered scene and allow scene calls without deadlock", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _, _, fireOverlap, _ := suite.newEventSceneMock(0)

		var gotScene scene.Scene
		var gotEvents []collision.OverlapEvent
		var gotPhases []collision.EventPhase
		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(sc scene.Scene, ev collision.OverlapEvent, ph collision.EventPhase) {
			gotScene = sc
			gotEvents = append(gotEvents, ev)
			gotPhases = append(gotPhases, ph)
			sc.Name()
		}))
		suite.NoError(err)

		ev := collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2, Depth: 0.5}
		fireOverlap(collision.OverlapNotification{Event: ev, Phase: collision.EventPhaseEnter})

		eImpl.dispatchSceneEvents()

		suite.Equal(sceneMock, gotScene)
		suite.Len(gotEvents, 1)
		suite.Equal(ev, gotEvents[0])
		suite.Equal(collision.EventPhaseEnter, gotPhases[0])
	})

	suite.Run("multiple handlers run in registration order", func() {
		eImpl := suite.engine.(*engine)
		_, _, _, fireOverlap, _ := suite.newEventSceneMock(0)

		var order []int
		suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { order = append(order, 1) }))
		suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { order = append(order, 2) }))
		suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { order = append(order, 3) }))

		fireOverlap(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal([]int{1, 2, 3}, order)
	})

	suite.Run("exit before enter ordering is preserved through dispatch", func() {
		eImpl := suite.engine.(*engine)
		_, _, _, fireOverlap, _ := suite.newEventSceneMock(0)

		var phases []collision.EventPhase
		suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(sc scene.Scene, ev collision.OverlapEvent, ph collision.EventPhase) {
			phases = append(phases, ph)
		}))

		fireOverlap(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseExit})
		fireOverlap(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 3, BoundingShapeB: 4}, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal([]collision.EventPhase{collision.EventPhaseExit, collision.EventPhaseEnter}, phases)
	})

	suite.Run("unsubscribe is idempotent", func() {
		eImpl := suite.engine.(*engine)
		_, _, _, fireOverlap, _ := suite.newEventSceneMock(0)

		calls := 0
		unsub, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { calls++ }))
		suite.NoError(err)
		unsub()
		unsub()

		fireOverlap(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal(0, calls)
	})

	suite.Run("a panicking handler is recovered and later handlers still run", func() {
		eImpl := suite.engine.(*engine)
		_, _, _, fireOverlap, _ := suite.newEventSceneMock(0)

		secondCalled := false
		suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {
			panic("boom")
		}))
		suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {
			secondCalled = true
		}))

		suite.NotPanics(func() {
			fireOverlap(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
			eImpl.dispatchSceneEvents()
		})
		suite.True(secondCalled)
	})
}

func (suite *engineTest) TestCollisionEventDispatch() {
	suite.Run("queued collision notifications dispatch to the handler", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _, _, _, fireCollision := suite.newEventSceneMock(0)

		var gotScene scene.Scene
		var gotEvents []collision.CollisionEvent
		var gotPhases []collision.EventPhase
		_, err := suite.engine.OnCollisionEvent(0, CollisionEventHandler(func(sc scene.Scene, ev collision.CollisionEvent, ph collision.EventPhase) {
			gotScene = sc
			gotEvents = append(gotEvents, ev)
			gotPhases = append(gotPhases, ph)
		}))
		suite.NoError(err)

		ev := collision.CollisionEvent{ObjectA: 5, ObjectB: 7, Depth: 0.5}
		fireCollision(collision.CollisionNotification{Event: ev, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal(sceneMock, gotScene)
		suite.Len(gotEvents, 1)
		suite.Equal(ev, gotEvents[0])
		suite.Equal(collision.EventPhaseEnter, gotPhases[0])
	})
}

func (suite *engineTest) TestSceneRemovalDropsEventSubscriptions() {
	suite.Run("remove scene unsubscribes the underlying handler and purges queued notifications", func() {
		eImpl := suite.engine.(*engine)
		col := collision_mocks.NewMockCollision(suite.T())
		unsubCalls := 0
		var overlapCB func(collision.OverlapNotification)
		col.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			overlapCB = h
			return func() { unsubCalls++ }
		}).Once()

		sceneMock := scene_mocks.NewMockScene(suite.T())
		lc := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateRunning))
		sceneMock.EXPECT().Lifecycle().Return(lc).Maybe()
		sceneMock.EXPECT().Name().Return("remove-scene").Maybe()
		sceneMock.EXPECT().CollisionHandler().Return(col).Maybe()
		eImpl.scenes[0] = sceneMock

		calls := 0
		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { calls++ }))
		suite.NoError(err)

		overlapCB(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})

		suite.engine.RemoveScene(0)

		suite.Equal(1, unsubCalls)

		eImpl.dispatchSceneEvents()
		suite.Equal(0, calls)
	})

	suite.Run("replacing a scene at the same key drops its subscriptions", func() {
		eImpl := suite.engine.(*engine)
		col := collision_mocks.NewMockCollision(suite.T())
		unsubCalls := 0
		col.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			return func() { unsubCalls++ }
		}).Once()

		sceneMock := scene_mocks.NewMockScene(suite.T())
		lc := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateStopped))
		sceneMock.EXPECT().Lifecycle().Return(lc).Maybe()
		sceneMock.EXPECT().Name().Return("replace-scene").Maybe()
		sceneMock.EXPECT().CollisionHandler().Return(col).Maybe()
		eImpl.scenes[0] = sceneMock

		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err)

		replacement := scene_mocks.NewMockScene(suite.T())
		replacementLC := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateStopped))
		replacement.EXPECT().Lifecycle().Return(replacementLC).Maybe()
		replacement.EXPECT().Name().Return("replacement-scene").Maybe()
		suite.engine.AddScene(0, replacement)

		suite.Equal(1, unsubCalls)
	})
}

func (suite *engineTest) TestCollisionEventSubscriptionSharing() {
	suite.Run("removing one event kind keeps the other kind subscribed and firing", func() {
		eImpl := suite.engine.(*engine)
		col := collision_mocks.NewMockCollision(suite.T())
		phy := physics_mocks.NewMockPhysics(suite.T())

		var overlapCB func(collision.OverlapNotification)
		overlapUnsubCalls := 0
		collisionUnsubCalls := 0
		col.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			overlapCB = h
			return func() { overlapUnsubCalls++ }
		}).Maybe()
		phy.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
			return func() { collisionUnsubCalls++ }
		}).Maybe()

		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().CollisionHandler().Return(col).Maybe()
		sceneMock.EXPECT().PhysicsHandler().Return(phy).Maybe()
		eImpl.scenes[0] = sceneMock

		overlapCalls := 0
		_, err1 := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { overlapCalls++ }))
		suite.NoError(err1)
		unsubCollision, err2 := suite.engine.OnCollisionEvent(0, CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) {}))
		suite.NoError(err2)

		unsubCollision()

		suite.Equal(1, collisionUnsubCalls)
		suite.Equal(0, overlapUnsubCalls)

		overlapCB(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal(1, overlapCalls)
		suite.NotNil(eImpl.eventSubscriptions[0])
	})
}

func (suite *engineTest) TestSceneEventHandlerRebind() {
	suite.Run("swapping the collision handler reattaches once and preserves registered handlers", func() {
		eImpl := suite.engine.(*engine)
		col1 := collision_mocks.NewMockCollision(suite.T())
		col2 := collision_mocks.NewMockCollision(suite.T())

		var overlapCB2 func(collision.OverlapNotification)
		col1AttachCalls := 0
		col2AttachCalls := 0
		col1UnsubCalls := 0
		col2UnsubCalls := 0
		col1.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			col1AttachCalls++
			return func() { col1UnsubCalls++ }
		}).Maybe()
		col2.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			col2AttachCalls++
			overlapCB2 = h
			return func() { col2UnsubCalls++ }
		}).Maybe()

		var currentCollision collision.Collision = col1
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().CollisionHandler().RunAndReturn(func() collision.Collision {
			return currentCollision
		}).Maybe()
		eImpl.scenes[0] = sceneMock

		calls := 0
		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { calls++ }))
		suite.NoError(err)
		suite.Equal(1, col1AttachCalls)
		suite.Equal(0, col2AttachCalls)

		currentCollision = col2
		eImpl.dispatchSceneEvents()

		suite.Equal(1, col1AttachCalls)
		suite.Equal(1, col2AttachCalls)
		suite.Equal(1, col1UnsubCalls)
		suite.Equal(0, col2UnsubCalls)

		overlapCB2(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal(1, calls)
	})

	suite.Run("swapping the physics handler reattaches once and preserves registered handlers", func() {
		eImpl := suite.engine.(*engine)
		phy1 := physics_mocks.NewMockPhysics(suite.T())
		phy2 := physics_mocks.NewMockPhysics(suite.T())

		var collisionCB2 func(collision.CollisionNotification)
		phy1AttachCalls := 0
		phy2AttachCalls := 0
		phy1UnsubCalls := 0
		phy2UnsubCalls := 0
		phy1.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
			phy1AttachCalls++
			return func() { phy1UnsubCalls++ }
		}).Maybe()
		phy2.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
			phy2AttachCalls++
			collisionCB2 = h
			return func() { phy2UnsubCalls++ }
		}).Maybe()

		var currentPhysics physics.Physics = phy1
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().PhysicsHandler().RunAndReturn(func() physics.Physics {
			return currentPhysics
		}).Maybe()
		eImpl.scenes[0] = sceneMock

		calls := 0
		_, err := suite.engine.OnCollisionEvent(0, CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) { calls++ }))
		suite.NoError(err)
		suite.Equal(1, phy1AttachCalls)
		suite.Equal(0, phy2AttachCalls)

		currentPhysics = phy2
		eImpl.dispatchSceneEvents()

		suite.Equal(1, phy1AttachCalls)
		suite.Equal(1, phy2AttachCalls)
		suite.Equal(1, phy1UnsubCalls)
		suite.Equal(0, phy2UnsubCalls)

		collisionCB2(collision.CollisionNotification{Event: collision.CollisionEvent{ObjectA: 5, ObjectB: 7}, Phase: collision.EventPhaseEnter})
		eImpl.dispatchSceneEvents()

		suite.Equal(1, calls)
	})
}

func (suite *engineTest) TestSceneEventHandlerNilRebind() {
	suite.Run("nil collision handler unsubscribes and clears the bound reference", func() {
		eImpl := suite.engine.(*engine)
		col := collision_mocks.NewMockCollision(suite.T())

		colUnsubCalls := 0
		col.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			return func() { colUnsubCalls++ }
		}).Maybe()

		var currentCollision collision.Collision = col
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().CollisionHandler().RunAndReturn(func() collision.Collision {
			return currentCollision
		}).Maybe()
		eImpl.scenes[0] = sceneMock

		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err)

		currentCollision = nil
		eImpl.dispatchSceneEvents()

		suite.Equal(1, colUnsubCalls)
		sub := eImpl.eventSubscriptions[0]
		suite.NotNil(sub)
		suite.Nil(sub.overlap.unsub)
		suite.Nil(sub.boundCollision)
	})

	suite.Run("nil physics handler unsubscribes and clears the bound reference", func() {
		eImpl := suite.engine.(*engine)
		phy := physics_mocks.NewMockPhysics(suite.T())

		phyUnsubCalls := 0
		phy.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
			return func() { phyUnsubCalls++ }
		}).Maybe()

		var currentPhysics physics.Physics = phy
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().PhysicsHandler().RunAndReturn(func() physics.Physics {
			return currentPhysics
		}).Maybe()
		eImpl.scenes[0] = sceneMock

		_, err := suite.engine.OnCollisionEvent(0, CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) {}))
		suite.NoError(err)

		currentPhysics = nil
		eImpl.dispatchSceneEvents()

		suite.Equal(1, phyUnsubCalls)
		sub := eImpl.eventSubscriptions[0]
		suite.NotNil(sub)
		suite.Nil(sub.collision.unsub)
		suite.Nil(sub.boundPhysics)
	})
}

func (suite *engineTest) TestRemoveScenePurgesOnlyThatScene() {
	suite.Run("removing one scene purges only its queued notifications", func() {
		eImpl := suite.engine.(*engine)
		_, _, _, fireOverlap0, _ := suite.newEventSceneMock(0)
		_, _, _, fireOverlap1, _ := suite.newEventSceneMock(1)

		calls0 := 0
		calls1 := 0
		_, err0 := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { calls0++ }))
		suite.NoError(err0)
		_, err1 := suite.engine.OnOverlapEvent(1, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { calls1++ }))
		suite.NoError(err1)

		fireOverlap0(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
		fireOverlap1(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 3, BoundingShapeB: 4}, Phase: collision.EventPhaseEnter})

		suite.engine.RemoveScene(0)

		eImpl.dispatchSceneEvents()

		suite.Equal(0, calls0)
		suite.Equal(1, calls1)
	})
}

func (suite *engineTest) TestCollisionEventUnsubscribe() {
	suite.Run("dropping a collision subscription invokes its underlying unsubscribe closure", func() {
		eImpl := suite.engine.(*engine)
		phy := physics_mocks.NewMockPhysics(suite.T())

		phyUnsubCalls := 0
		phy.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
			return func() { phyUnsubCalls++ }
		}).Maybe()

		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().PhysicsHandler().Return(phy).Maybe()
		eImpl.scenes[0] = sceneMock

		unsub, err := suite.engine.OnCollisionEvent(0, CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) {}))
		suite.NoError(err)

		unsub()

		suite.Equal(1, phyUnsubCalls)
		suite.Nil(eImpl.eventSubscriptions[0])
	})
}

func (suite *engineTest) TestSceneEventHandlerStaleBindingOnRegister() {
	suite.Run("re-registering after a source handler swap unsubscribes the stale binding", func() {
		eImpl := suite.engine.(*engine)
		col1 := collision_mocks.NewMockCollision(suite.T())
		col2 := collision_mocks.NewMockCollision(suite.T())

		col1AttachCalls := 0
		col2AttachCalls := 0
		col1UnsubCalls := 0
		col2UnsubCalls := 0
		col1.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			col1AttachCalls++
			return func() { col1UnsubCalls++ }
		}).Maybe()
		col2.EXPECT().OnOverlapEvent(mock.Anything).RunAndReturn(func(h func(collision.OverlapNotification)) func() {
			col2AttachCalls++
			return func() { col2UnsubCalls++ }
		}).Maybe()

		var currentCollision collision.Collision = col1
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().CollisionHandler().RunAndReturn(func() collision.Collision {
			return currentCollision
		}).Maybe()
		eImpl.scenes[0] = sceneMock

		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err)
		suite.Equal(1, col1AttachCalls)

		currentCollision = col2
		_, err = suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err)

		suite.Equal(1, col1AttachCalls)
		suite.Equal(1, col2AttachCalls)
		suite.Equal(1, col1UnsubCalls)
		suite.Equal(0, col2UnsubCalls)
	})
}

func (suite *engineTest) TestSceneEventHandlerInternalBranches() {
	suite.Run("removing a scene unsubscribes collision event handlers", func() {
		eImpl := suite.engine.(*engine)
		phy := physics_mocks.NewMockPhysics(suite.T())

		phyUnsubCalls := 0
		phy.EXPECT().OnCollisionEvent(mock.Anything).RunAndReturn(func(h func(collision.CollisionNotification)) func() {
			return func() { phyUnsubCalls++ }
		}).Maybe()

		sceneMock := scene_mocks.NewMockScene(suite.T())
		lc := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateRunning))
		sceneMock.EXPECT().Lifecycle().Return(lc).Maybe()
		sceneMock.EXPECT().Name().Return("remove-collision-scene").Maybe()
		sceneMock.EXPECT().PhysicsHandler().Return(phy).Maybe()
		eImpl.scenes[0] = sceneMock

		_, err := suite.engine.OnCollisionEvent(0, CollisionEventHandler(func(scene.Scene, collision.CollisionEvent, collision.EventPhase) {}))
		suite.NoError(err)

		suite.engine.RemoveScene(0)

		suite.Equal(1, phyUnsubCalls)
		suite.Nil(eImpl.eventSubscriptions[0])
	})

	suite.Run("dispatching after the scene is removed skips its queued notifications", func() {
		eImpl := suite.engine.(*engine)
		_, _, _, fireOverlap, _ := suite.newEventSceneMock(0)

		calls := 0
		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) { calls++ }))
		suite.NoError(err)

		fireOverlap(collision.OverlapNotification{Event: collision.OverlapEvent{BoundingShapeA: 1, BoundingShapeB: 2}, Phase: collision.EventPhaseEnter})
		delete(eImpl.scenes, 0)

		suite.NotPanics(func() { eImpl.dispatchSceneEvents() })
		suite.Equal(0, calls)
	})

	suite.Run("removing a handler with no subscription is a no-op", func() {
		eImpl := suite.engine.(*engine)
		entry := &common.HandlerEntry[CollisionEventHandler]{}
		suite.NotPanics(func() {
			eImpl.removeSceneEventHandler(999, entry, func(sub *sceneEventSubscription) *sceneEventRegistry[CollisionEventHandler] {
				return &sub.collision
			})
		})
	})

	suite.Run("removing an unknown handler entry from an existing subscription is a no-op", func() {
		eImpl := suite.engine.(*engine)
		suite.newEventSceneMock(0)

		_, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))
		suite.NoError(err)

		bogus := &common.HandlerEntry[OverlapEventHandler]{}
		suite.NotPanics(func() {
			eImpl.removeSceneEventHandler(0, bogus, func(sub *sceneEventSubscription) *sceneEventRegistry[OverlapEventHandler] {
				return &sub.overlap
			})
		})
		suite.NotNil(eImpl.eventSubscriptions[0])
	})

	suite.Run("rebinding an unsubscribed scene is a no-op", func() {
		eImpl := suite.engine.(*engine)
		suite.NotPanics(func() {
			rebindSceneEventHandler(eImpl, 999, nil, eImpl.overlapEventKind(999))
		})
	})

	suite.Run("registering when the source handler becomes nil between checks returns an error", func() {
		eImpl := suite.engine.(*engine)
		col := collision_mocks.NewMockCollision(suite.T())

		sourceCalls := 0
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().CollisionHandler().RunAndReturn(func() collision.Collision {
			sourceCalls++
			if sourceCalls == 1 {
				return col
			}
			return nil
		}).Maybe()
		eImpl.scenes[0] = sceneMock

		unsub, err := suite.engine.OnOverlapEvent(0, OverlapEventHandler(func(scene.Scene, collision.OverlapEvent, collision.EventPhase) {}))

		suite.Nil(unsub)
		suite.EqualError(err, "engine: OnOverlapEvent: scene 0 has no collision handler")
	})
}

func (suite *engineTest) SetupSubTest() {
	suite.windowMock = window_mocks.NewMockWindow(suite.T())
	suite.windowMock.EXPECT().SetResizeCallback(mock.Anything).Return().Maybe()
	suite.windowMock.EXPECT().SetCloseCallback(mock.Anything).Return().Maybe()
	suite.sceneMock, suite.sceneLifecycle = newSceneMockWithLifecycle(suite.T(), "setup-scene", lifecycle.LifecycleStateStopped)
	suite.engine = NewEngine(WithWindow(suite.windowMock), WithScene(0, suite.sceneMock))
}

func (suite *engineTest) TearDownSubTest() {
	eImpl := suite.engine.(*engine)
	eImpl.signalQuit()
	eImpl.wg.Wait()
}

// startRenderLoop launches the render producer and consumer goroutines exactly
// as the running engine does in handle().
func (suite *engineTest) startRenderLoop() {
	eImpl := suite.engine.(*engine)
	eImpl.startRenderProducer()
	eImpl.wg.Add(1)
	go eImpl.handleRender()
}

func (suite *engineTest) TestNewEngine() {
	suite.Run("should apply any provided options", func() {
		dummyEngine := NewEngine(
			WithProfiling(true),
			WithTickRate(0),
			WithWindow(suite.windowMock),
			WithScene(0, suite.sceneMock),
			WithRenderFrameLimit(30), // allowing the conditional check to run
			WithRenderFrameLimit(0),
		)
		suite.NotNil(dummyEngine)
	})
}

func (suite *engineTest) TestWindow() {
	suite.Run("should return the underlying window", func() {
		window := suite.engine.Window()
		suite.Equal(suite.windowMock, window)
	})
}

func (suite *engineTest) TestEnableProfiler() {
	suite.Run("should enable profiling output", func() {
		suite.engine.EnableProfiler()
		eImpl := suite.engine.(*engine)
		suite.NotNil(eImpl.profiler)
		suite.True(eImpl.profilingEnabled.Load())
	})
}

func (suite *engineTest) TestDisableProfiler() {
	suite.Run("should disable profiling output", func() {
		suite.engine.DisableProfiler()
		eImpl := suite.engine.(*engine)
		suite.False(eImpl.profilingEnabled.Load())
	})
}

func (suite *engineTest) TestSetTickRate() {
	suite.Run("should update the tick rate when the engine is running", func() {
		eImpl := suite.engine.(*engine)
		eImpl.running.Store(true)

		suite.engine.SetTickRate(120)
		select {
		case received := <-eImpl.tickRateChannel:
			suite.Equal(time.Second/time.Duration(120), received)
		default:
			suite.Fail("expected a value on tickRateChannel but got none")
		}
	})

	suite.Run("should drain and replace a pending tick rate update when channel is full", func() {
		eImpl := suite.engine.(*engine)
		eImpl.running.Store(true)

		eImpl.tickRateChannel <- time.Second / time.Duration(60)

		suite.engine.SetTickRate(120)

		select {
		case received := <-eImpl.tickRateChannel:
			suite.Equal(time.Second/time.Duration(120), received)
		default:
			suite.Fail("expected updated tick rate on tickRateChannel but got none")
		}
	})

	suite.Run("should update the tick rate when the engine is not running", func() {
		eImpl := suite.engine.(*engine)
		eImpl.running.Store(false)

		suite.engine.SetTickRate(120)
		suite.Equal(time.Second/time.Duration(120), time.Duration(eImpl.engineTickRate.Load()))
	})

	suite.Run("should default to a 60hz tick rate when the provided value is 0 or less", func() {
		eImpl := suite.engine.(*engine)
		eImpl.running.Store(false)

		suite.engine.SetTickRate(0)
		suite.Equal(time.Second/time.Duration(60), time.Duration(eImpl.engineTickRate.Load()))
	})
}

func (suite *engineTest) TestSetTickCallback() {
	suite.Run("should set the tick callback function", func() {
		called := false
		dummyCallback := func(deltaTime float32) { called = true }
		suite.engine.SetTickCallback(dummyCallback)
		eImpl := suite.engine.(*engine)
		suite.NotNil(eImpl.tickCallback.Load())
		if p := eImpl.tickCallback.Load(); p != nil {
			(*p)(0)
		}
		suite.True(called)
	})

	suite.Run("should clear the tick callback when passed nil", func() {
		suite.engine.SetTickCallback(func(deltaTime float32) {})
		eImpl := suite.engine.(*engine)
		suite.NotNil(eImpl.tickCallback.Load())

		suite.engine.SetTickCallback(nil)
		suite.Nil(eImpl.tickCallback.Load())
	})
}

func (suite *engineTest) TestSetRenderFrameLimit() {
	suite.Run("should update the render frame limit", func() {
		suite.engine.SetRenderFrameLimit(30)
		eImpl := suite.engine.(*engine)
		suite.Equal(time.Second/time.Duration(30), time.Duration(eImpl.renderFrameLimit.Load()))
	})

	suite.Run("should uncap the render frame limit when the provided value is 0 or less", func() {
		suite.engine.SetRenderFrameLimit(0)
		eImpl := suite.engine.(*engine)
		suite.Equal(time.Duration(0), time.Duration(eImpl.renderFrameLimit.Load()))
	})
}

func (suite *engineTest) TestAddScene() {
	suite.Run("should add a scene to the engine", func() {
		newSceneMock, _ := newSceneMockWithLifecycle(suite.T(), "added-scene", lifecycle.LifecycleStateStopped)
		suite.engine.AddScene(1, newSceneMock)
		scene := suite.engine.Scene(1)
		suite.Equal(newSceneMock, scene)
	})

	suite.Run("should transition registered scenes to running", func() {
		newSceneMock, lc := newSceneMockWithLifecycle(suite.T(), "registered-scene", lifecycle.LifecycleStateRegistered)
		suite.engine.AddScene(2, newSceneMock)
		suite.Equal(lifecycle.LifecycleStateRunning, lc.State())
	})

	suite.Run("should transition starting scenes to running", func() {
		newSceneMock, lc := newSceneMockWithLifecycle(suite.T(), "starting-scene", lifecycle.LifecycleStateStarting)
		suite.engine.AddScene(3, newSceneMock)
		suite.Equal(lifecycle.LifecycleStateRunning, lc.State())
	})

	suite.Run("should overwrite an existing scene with the same key", func() {
		newSceneMock, _ := newSceneMockWithLifecycle(suite.T(), "replacement-scene", lifecycle.LifecycleStateStopped)
		suite.engine.AddScene(0, newSceneMock)
		scene := suite.engine.Scene(0)
		suite.Equal(newSceneMock, scene)
	})

	suite.Run("lifecycle transition hook observes the newly added scene in the command context", func() {
		eImpl := suite.engine.(*engine)
		newSceneMock, lc := newSceneMockWithLifecycle(suite.T(), "context-visible-scene", lifecycle.LifecycleStateRegistered)

		_, beforeExists := eImpl.cmdCtx.Scene(7)
		suite.False(beforeExists)

		var sawScene bool
		lc.OnTransitionTo(lifecycle.LifecycleStateStarting, lifecycle.Hook(func() error {
			s, exists := eImpl.cmdCtx.Scene(7)
			sawScene = exists && s == newSceneMock
			return nil
		}))

		suite.engine.AddScene(7, newSceneMock)

		suite.True(sawScene)
		suite.Equal(lifecycle.LifecycleStateRunning, lc.State())
	})
}

func (suite *engineTest) TestRemoveScene() {
	suite.Run("should remove a stopped scene from the engine", func() {
		suite.engine.RemoveScene(0)
		scene := suite.engine.Scene(0)
		suite.Nil(scene)
		suite.Equal(lifecycle.LifecycleStateRemoved, suite.sceneLifecycle.State())
	})

	suite.Run("should transition registered scene through stopped to removed", func() {
		_, lc := suite.setSceneAtKey(1, "registered-remove", lifecycle.LifecycleStateRegistered)
		suite.engine.RemoveScene(1)
		suite.Nil(suite.engine.Scene(1))
		suite.Equal(lifecycle.LifecycleStateRemoved, lc.State())
	})

	suite.Run("should transition running scene through draining and stopped to removed", func() {
		_, lc := suite.setSceneAtKey(2, "running-remove", lifecycle.LifecycleStateRunning)
		suite.engine.RemoveScene(2)
		suite.Nil(suite.engine.Scene(2))
		suite.Equal(lifecycle.LifecycleStateRemoved, lc.State())
	})

	suite.Run("should transition paused scene through stopped to removed", func() {
		_, lc := suite.setSceneAtKey(3, "paused-remove", lifecycle.LifecycleStatePaused)
		suite.engine.RemoveScene(3)
		suite.Nil(suite.engine.Scene(3))
		suite.Equal(lifecycle.LifecycleStateRemoved, lc.State())
	})

	suite.Run("should transition draining scene through stopped to removed", func() {
		_, lc := suite.setSceneAtKey(4, "draining-remove", lifecycle.LifecycleStateDraining)
		suite.engine.RemoveScene(4)
		suite.Nil(suite.engine.Scene(4))
		suite.Equal(lifecycle.LifecycleStateRemoved, lc.State())
	})

	suite.Run("should transition errored scene through draining and stopped to removed", func() {
		_, lc := suite.setSceneAtKey(5, "errored-remove", lifecycle.LifecycleStateErrored)
		suite.engine.RemoveScene(5)
		suite.Nil(suite.engine.Scene(5))
		suite.Equal(lifecycle.LifecycleStateRemoved, lc.State())
	})
}

func (suite *engineTest) TestScene() {
	suite.Run("should return the scene for a given z-index key", func() {
		scene := suite.engine.Scene(0)
		suite.Equal(suite.sceneMock, scene)
	})

	suite.Run("should return nil for a non-existent key", func() {
		scene := suite.engine.Scene(999)
		suite.Nil(scene)
	})
}

func (suite *engineTest) TestScenes() {
	suite.Run("should return all registered scenes", func() {
		scenes := suite.engine.Scenes()
		suite.Equal(1, len(scenes))
		suite.Equal(suite.sceneMock, scenes[0])
	})

	suite.Run("should return a copy of the registered scene map", func() {
		eImpl := suite.engine.(*engine)
		scenes := suite.engine.Scenes()
		scenes[999] = nil
		delete(scenes, 0)

		suite.Equal(1, len(eImpl.scenes))
		suite.NotNil(eImpl.scenes[0])
		_, exists := eImpl.scenes[999]
		suite.False(exists)
	})
}

func (suite *engineTest) TestRun() {
	suite.Run("runs the loop then quits cleanly once window messages return", func() {
		suite.windowMock.EXPECT().ProcessMessages().Return().Once()
		eImpl := suite.engine.(*engine)

		done := make(chan struct{})
		go func() {
			suite.engine.Run()
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(5 * time.Second):
			suite.Fail("Run did not return within timeout")
			eImpl.signalQuit()
		}

		suite.False(eImpl.running.Load())
		select {
		case <-eImpl.quitChannel:
		default:
			suite.Fail("quit channel was not closed after Run")
		}
	})
}

// drainCommandQueue blocks until the linear commands queued before it finish.
// It submits a completion command after the queue has started and waits for it
// to run. Because the linear queue is FIFO, previously queued scene mutations
// complete before the completion command closes done.
func (suite *engineTest) drainCommandQueue(eImpl *engine) {
	done := make(chan struct{})
	eImpl.cmdQueue.Submit(command.NewCommand(
		command.CommandTypeLinear,
		command.WithCommandName("drain-queue-completion"),
		command.WithCommandFunc(func(_ oxycontext.Context) error {
			close(done)
			return nil
		}),
	))

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		suite.Fail("queued commands did not drain before the completion command ran")
	}
}

func (suite *engineTest) TestQueuedSceneMutation() {
	suite.Run("applies add immediately when the queue is not started", func() {
		eImpl := suite.engine.(*engine)
		suite.False(eImpl.queueStarted.Load())

		newSceneMock, _ := newSceneMockWithLifecycle(suite.T(), "direct-add", lifecycle.LifecycleStateStopped)
		suite.engine.AddScene(6, newSceneMock)
		suite.Equal(newSceneMock, suite.engine.Scene(6))
	})

	suite.Run("queues add when started and applies once drained", func() {
		eImpl := suite.engine.(*engine)
		eImpl.queueStarted.Store(true)

		newSceneMock, _ := newSceneMockWithLifecycle(suite.T(), "queued-add", lifecycle.LifecycleStateStopped)
		suite.engine.AddScene(5, newSceneMock)
		suite.Nil(suite.engine.Scene(5))

		eImpl.cmdQueue.Start(eImpl.cmdCtx, eImpl.quitChannel)
		suite.drainCommandQueue(eImpl)

		suite.Equal(newSceneMock, suite.engine.Scene(5))
		s, ok := eImpl.cmdCtx.Scene(5)
		suite.True(ok)
		suite.Equal(newSceneMock, s)
	})

	suite.Run("queues remove when started and applies once drained", func() {
		eImpl := suite.engine.(*engine)
		targetMock, targetLC := suite.setSceneAtKey(9, "queued-remove", lifecycle.LifecycleStateStopped)
		eImpl.queueStarted.Store(true)

		suite.engine.RemoveScene(9)
		suite.Equal(targetMock, suite.engine.Scene(9))

		eImpl.cmdQueue.Start(eImpl.cmdCtx, eImpl.quitChannel)
		suite.drainCommandQueue(eImpl)

		suite.Nil(suite.engine.Scene(9))
		suite.Equal(lifecycle.LifecycleStateRemoved, targetLC.State())
		_, ok := eImpl.cmdCtx.Scene(9)
		suite.False(ok)
	})

	suite.Run("queued remove leaves the scene when shutdown fails", func() {
		eImpl := suite.engine.(*engine)
		badMock := scene_mocks.NewMockScene(suite.T())
		badMock.EXPECT().Lifecycle().Return(nil).Maybe()
		badMock.EXPECT().Name().Return("queued-shutdown-fail").Maybe()
		eImpl.scenes[12] = badMock
		eImpl.queueStarted.Store(true)

		suite.engine.RemoveScene(12)
		eImpl.cmdQueue.Start(eImpl.cmdCtx, eImpl.quitChannel)
		suite.drainCommandQueue(eImpl)

		suite.Equal(badMock, eImpl.scenes[12])
	})
}

func (suite *engineTest) TestWindowCloseCallback() {
	suite.Run("signals quit when invoked", func() {
		e := &engine{quitChannel: make(chan struct{})}
		e.windowCloseCallback()

		select {
		case <-e.quitChannel:
		default:
			suite.Fail("quit channel was not closed")
		}
		suite.False(e.running.Load())
	})

	suite.Run("does not block when the linear queue is full", func() {
		eImpl := suite.engine.(*engine)
		for i := 0; i < 10; i++ {
			eImpl.cmdQueue.Submit(command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(func(_ oxycontext.Context) error { return nil })))
		}

		done := make(chan struct{})
		go func() {
			eImpl.windowCloseCallback()
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("window close callback blocked on the full queue")
		}

		select {
		case <-eImpl.quitChannel:
		default:
			suite.Fail("quit channel was not closed")
		}
		suite.False(eImpl.running.Load())
	})

	suite.Run("NewEngine registers a close callback that signals quit", func() {
		windowMock := window_mocks.NewMockWindow(suite.T())
		var closeCallback func()
		windowMock.EXPECT().SetResizeCallback(mock.Anything).Return().Maybe()
		windowMock.EXPECT().SetCloseCallback(mock.Anything).RunAndReturn(func(callback func()) {
			closeCallback = callback
		}).Once()

		sceneMock, _ := newSceneMockWithLifecycle(suite.T(), "close-callback-scene", lifecycle.LifecycleStateStopped)
		eng := NewEngine(WithWindow(windowMock), WithScene(0, sceneMock))
		eImpl := eng.(*engine)
		suite.NotNil(closeCallback)

		closeCallback()

		select {
		case <-eImpl.quitChannel:
		case <-time.After(2 * time.Second):
			suite.Fail("close callback did not signal quit")
		}
		suite.False(eImpl.running.Load())
	})
}

func (suite *engineTest) TestScenesConcurrentAccess() {
	suite.Run("concurrent Scenes reads and AddScene writes do not race", func() {
		eImpl := suite.engine.(*engine)
		done := make(chan struct{})
		var wg sync.WaitGroup

		for i := 0; i < 4; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					_ = suite.engine.Scenes()
					select {
					case <-done:
						return
					default:
					}
				}
			}()
		}

		for i := 0; i < 100; i++ {
			sc, _ := newSceneMockWithLifecycle(suite.T(), fmt.Sprintf("race-%d", i), lifecycle.LifecycleStateStopped)
			suite.engine.AddScene(1000+i, sc)
		}

		close(done)
		wg.Wait()

		engineScenes := suite.engine.Scenes()
		contextScenes := eImpl.cmdCtx.Scenes()
		suite.Len(contextScenes, len(engineScenes))
		for key, sc := range engineScenes {
			s, ok := contextScenes[key]
			suite.True(ok)
			suite.Equal(sc, s)
		}
	})
}

func (suite *engineTest) TestEngineSettersConcurrentWithLoops() {
	suite.Run("concurrent setters and snapshot reads do not race", func() {
		e := &engine{
			quitChannel:     make(chan struct{}),
			tickRateChannel: make(chan time.Duration, 1),
		}
		e.engineTickRate.Store(int64(time.Millisecond))

		e.SetTickCallback(func(dt float32) {
			e.SetTickRate(120)
			e.EnableProfiler()
			e.DisableProfiler()
			e.SetRenderFrameLimit(30)
			e.SetTickCallback(func(float32) {})
		})

		e.wg.Add(1)
		go e.handleEngine()

		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			deadline := time.Now().Add(100 * time.Millisecond)
			for time.Now().Before(deadline) {
				_ = e.Snapshot()
				e.SetTickCallback(func(float32) {})
				e.EnableProfiler()
				e.SetRenderFrameLimit(60)
			}
		}()
		wg.Wait()

		e.signalQuit()

		done := make(chan struct{})
		go func() { e.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleEngine did not exit within timeout")
		}

		snap := e.Snapshot()
		suite.Equal(true, snap["hasTickCallback"])
		suite.Empty(snap["scenes"])
	})
}

func (suite *engineTest) TestQuit() {
	suite.Run("should signal all engine goroutines to stop", func() {
		engineImpl := suite.engine.(*engine)
		engineImpl.running.Store(true)
		suite.engine.Quit()
		suite.False(engineImpl.running.Load())
	})
}

func (suite *engineTest) TestHandleEngine() {
	suite.Run("should exit cleanly when quit channel is closed", func() {
		eImpl := suite.engine.(*engine)
		eImpl.wg.Add(1)
		go eImpl.handleEngine()

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleEngine did not exit within timeout")
		}
	})

	suite.Run("should invoke the tick callback on each tick", func() {
		eImpl := suite.engine.(*engine)
		eImpl.engineTickRate.Store(int64(10 * time.Millisecond))

		called := make(chan float32, 1)
		cb := func(dt float32) {
			select {
			case called <- dt:
			default:
			}
		}
		eImpl.tickCallback.Store(&cb)

		eImpl.wg.Add(1)
		go eImpl.handleEngine()

		select {
		case dt := <-called:
			suite.GreaterOrEqual(dt, float32(0))
		case <-time.After(2 * time.Second):
			suite.Fail("tick callback was not called within timeout")
		}

		eImpl.signalQuit()
		eImpl.wg.Wait()
	})

	suite.Run("should update engineTickRate when a new rate is received", func() {
		eImpl := suite.engine.(*engine)
		eImpl.engineTickRate.Store(int64(10 * time.Millisecond))
		newRate := 50 * time.Millisecond

		eImpl.tickRateChannel <- newRate // pre-fill before goroutine starts

		eImpl.wg.Add(1)
		go eImpl.handleEngine()

		time.Sleep(20 * time.Millisecond) // give goroutine time to drain the channel
		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
			suite.Equal(newRate, time.Duration(eImpl.engineTickRate.Load()))
		case <-time.After(2 * time.Second):
			suite.Fail("handleEngine did not exit within timeout")
		}
	})

	suite.Run("recovers from a panic in the tick callback and signals quit", func() {
		eImpl := suite.engine.(*engine)
		eImpl.running.Store(true)
		eImpl.engineTickRate.Store(int64(time.Millisecond))

		cb := func(dt float32) {
			panic("test engine panic")
		}
		eImpl.tickCallback.Store(&cb)

		eImpl.wg.Add(1)
		go eImpl.handleEngine()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleEngine did not exit within timeout")
		}

		suite.False(eImpl.running.Load())

		select {
		case _, ok := <-eImpl.quitChannel:
			suite.False(ok)
		default:
			suite.Fail("quit channel was not closed")
		}
	})
}

func (suite *engineTest) TestHandleRender() {
	suite.Run("should exit cleanly when quit channel is closed", func() {
		eImpl := suite.engine.(*engine)
		suite.configurePrimaryScene("stopped-scene", lifecycle.LifecycleStateStopped)

		eImpl.wg.Add(1)
		go eImpl.handleRender()

		time.Sleep(10 * time.Millisecond)
		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should execute the full HDR render path when renderer and scenes are available", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("running-scene", lifecycle.LifecycleStateRunning)

		rendered := make(chan struct{}, 1)
		var once sync.Once
		rendererMock.EXPECT().Present().RunAndReturn(func() {
			once.Do(func() { rendered <- struct{}{} })
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()
		rendererMock.EXPECT().BeginGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareShadows().Return().Maybe()
		sceneMock.EXPECT().PrepareLights().Return().Maybe()
		sceneMock.EXPECT().PrepareGBuffer().Return().Maybe()
		rendererMock.EXPECT().EndGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareLightCulling().Return().Maybe()
		sceneMock.EXPECT().PrepareSSAO().Return().Maybe()
		sceneMock.EXPECT().PrepareContactShadows().Return().Maybe()
		sceneMock.EXPECT().BeginHDRFrame().Return(nil).Maybe()
		sceneMock.EXPECT().DrawCalls().Return(nil).Maybe()
		rendererMock.EXPECT().EndFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareSSR().Return().Maybe()
		sceneMock.EXPECT().PrepareLuminance(mock.AnythingOfType("float32")).Return().Maybe()
		sceneMock.EXPECT().PrepareBloom().Return().Maybe()
		sceneMock.EXPECT().PrepareTAA().Return().Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		sceneMock.EXPECT().AcquireCompositionFrame().Return(nil).Maybe()
		sceneMock.EXPECT().PrepareComposition().Return().Maybe()
		rendererMock.EXPECT().FlushFrame().Return(wgpu.SubmissionIndex(0)).Maybe()

		suite.startRenderLoop()

		select {
		case <-rendered:
		case <-time.After(2 * time.Second):
			suite.Fail("HDR render path was not executed within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should execute compute-only path and flush for paused scenes", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("paused-scene", lifecycle.LifecycleStatePaused)

		flushed := make(chan struct{}, 1)
		var once sync.Once
		rendererMock.EXPECT().FlushFrame().RunAndReturn(func() wgpu.SubmissionIndex {
			once.Do(func() { flushed <- struct{}{} })
			return wgpu.SubmissionIndex(0)
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()

		suite.startRenderLoop()

		select {
		case <-flushed:
		case <-time.After(2 * time.Second):
			suite.Fail("paused compute-only render path was not executed within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}

		sceneMock.AssertNotCalled(suite.T(), "PrepareShadows")
		sceneMock.AssertNotCalled(suite.T(), "PrepareLights")
		sceneMock.AssertNotCalled(suite.T(), "PrepareGBuffer")
		sceneMock.AssertNotCalled(suite.T(), "PrepareLightCulling")
		sceneMock.AssertNotCalled(suite.T(), "PrepareSSAO")
		sceneMock.AssertNotCalled(suite.T(), "PrepareContactShadows")
		sceneMock.AssertNotCalled(suite.T(), "BeginHDRFrame")
		sceneMock.AssertNotCalled(suite.T(), "DrawCalls")
		sceneMock.AssertNotCalled(suite.T(), "PrepareComposition")
		rendererMock.AssertNotCalled(suite.T(), "Present")
	})

	suite.Run("should skip the renderer pipeline when the running scene has no renderer", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _ := suite.configurePrimaryScene("running-no-renderer-scene", lifecycle.LifecycleStateRunning)
		sceneMock.EXPECT().Renderer().Return(nil).Maybe()

		resized := make(chan struct{}, 1)
		var once sync.Once
		sceneMock.EXPECT().Resize(800, 600).RunAndReturn(func(width, height int) {
			once.Do(func() { resized <- struct{}{} })
		}).Once()
		eImpl.resizeEvents <- [2]int{800, 600}

		suite.startRenderLoop()

		select {
		case <-resized:
		case <-time.After(2 * time.Second):
			suite.Fail("render loop did not process a frame within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}

		sceneMock.AssertNotCalled(suite.T(), "PrepareCompute")
	})

	suite.Run("should recover from a panic in the render goroutine and signal quit", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("running-panic-scene", lifecycle.LifecycleStateRunning)

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()
		rendererMock.EXPECT().BeginGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareShadows().Return().Maybe()
		sceneMock.EXPECT().PrepareLights().Return().Maybe()
		sceneMock.EXPECT().PrepareGBuffer().Return().Maybe()
		rendererMock.EXPECT().EndGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareLightCulling().Return().Maybe()
		sceneMock.EXPECT().PrepareSSAO().Return().Maybe()
		sceneMock.EXPECT().PrepareContactShadows().Return().Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		sceneMock.EXPECT().BeginHDRFrame().Return(nil).Maybe()
		sceneMock.EXPECT().DrawCalls().RunAndReturn(func() error {
			panic("test render panic")
		}).Maybe()

		suite.startRenderLoop()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}

		suite.False(eImpl.running.Load())
	})

	suite.Run("should tick the profiler each frame when profiling is enabled", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _ := suite.configurePrimaryScene("stopped-profiler-scene", lifecycle.LifecycleStateStopped)

		eImpl.profilingEnabled.Store(true)
		eImpl.profiler = profiler.NewProfiler()

		resized := make(chan struct{}, 1)
		var once sync.Once
		sceneMock.EXPECT().Resize(800, 600).RunAndReturn(func(width, height int) {
			once.Do(func() { resized <- struct{}{} })
		}).Once()
		eImpl.resizeEvents <- [2]int{800, 600}

		suite.startRenderLoop()

		select {
		case <-resized:
		case <-time.After(2 * time.Second):
			suite.Fail("render loop did not process a frame within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should sleep to enforce the render frame limit when set", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("paused-frame-limit-scene", lifecycle.LifecycleStatePaused)
		eImpl.renderFrameLimit.Store(int64(1 * time.Millisecond))

		frames := 0
		secondFrame := make(chan struct{}, 1)
		rendererMock.EXPECT().FlushFrame().RunAndReturn(func() wgpu.SubmissionIndex {
			frames++
			if frames >= 2 {
				select {
				case secondFrame <- struct{}{}:
				default:
				}
			}
			return wgpu.SubmissionIndex(0)
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()

		suite.startRenderLoop()

		select {
		case <-secondFrame:
		case <-time.After(2 * time.Second):
			suite.Fail("render frame limit path was not exercised within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should invoke profiler sections through the full HDR render path", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("running-profiled-scene", lifecycle.LifecycleStateRunning)

		eImpl.profilingEnabled.Store(true)
		eImpl.profiler = profiler.NewProfiler()

		rendered := make(chan struct{}, 1)
		var once sync.Once
		rendererMock.EXPECT().Present().RunAndReturn(func() {
			once.Do(func() { rendered <- struct{}{} })
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()
		rendererMock.EXPECT().BeginGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareShadows().Return().Maybe()
		sceneMock.EXPECT().PrepareLights().Return().Maybe()
		sceneMock.EXPECT().PrepareGBuffer().Return().Maybe()
		rendererMock.EXPECT().EndGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareLightCulling().Return().Maybe()
		sceneMock.EXPECT().PrepareSSAO().Return().Maybe()
		sceneMock.EXPECT().PrepareContactShadows().Return().Maybe()
		sceneMock.EXPECT().BeginHDRFrame().Return(nil).Maybe()
		sceneMock.EXPECT().DrawCalls().Return(nil).Maybe()
		rendererMock.EXPECT().EndFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareSSR().Return().Maybe()
		sceneMock.EXPECT().PrepareLuminance(mock.AnythingOfType("float32")).Return().Maybe()
		sceneMock.EXPECT().PrepareBloom().Return().Maybe()
		sceneMock.EXPECT().PrepareTAA().Return().Maybe()
		sceneMock.EXPECT().AcquireCompositionFrame().Return(nil).Maybe()
		sceneMock.EXPECT().PrepareComposition().Return().Maybe()
		rendererMock.EXPECT().FlushFrame().Return(wgpu.SubmissionIndex(0)).Maybe()

		suite.startRenderLoop()

		select {
		case <-rendered:
		case <-time.After(2 * time.Second):
			suite.Fail("HDR render path with profiling was not executed within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should deliver resize event to all scenes within the render loop", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _ := suite.configurePrimaryScene("stopped-resize-scene", lifecycle.LifecycleStateStopped)

		resized := make(chan struct{}, 1)
		var once sync.Once
		sceneMock.EXPECT().Resize(800, 600).RunAndReturn(func(width, height int) {
			once.Do(func() { resized <- struct{}{} })
		}).Once()
		eImpl.resizeEvents <- [2]int{800, 600}

		suite.startRenderLoop()

		select {
		case <-resized:
		case <-time.After(2 * time.Second):
			suite.Fail("render loop did not deliver the resize event within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should skip PrepareComposition when AcquireCompositionFrame fails but still flush and present", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("running-acquire-fail-scene", lifecycle.LifecycleStateRunning)

		rendered := make(chan struct{}, 1)
		var once sync.Once
		rendererMock.EXPECT().Present().RunAndReturn(func() {
			once.Do(func() { rendered <- struct{}{} })
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()
		rendererMock.EXPECT().BeginGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareShadows().Return().Maybe()
		sceneMock.EXPECT().PrepareLights().Return().Maybe()
		sceneMock.EXPECT().PrepareGBuffer().Return().Maybe()
		rendererMock.EXPECT().EndGeometryFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareLightCulling().Return().Maybe()
		sceneMock.EXPECT().PrepareSSAO().Return().Maybe()
		sceneMock.EXPECT().PrepareContactShadows().Return().Maybe()
		sceneMock.EXPECT().BeginHDRFrame().Return(nil).Maybe()
		sceneMock.EXPECT().DrawCalls().Return(nil).Maybe()
		rendererMock.EXPECT().EndFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareSSR().Return().Maybe()
		sceneMock.EXPECT().PrepareLuminance(mock.AnythingOfType("float32")).Return().Maybe()
		sceneMock.EXPECT().PrepareBloom().Return().Maybe()
		sceneMock.EXPECT().PrepareTAA().Return().Maybe()
		sceneMock.EXPECT().AcquireCompositionFrame().Return(fmt.Errorf("surface lost")).Maybe()
		rendererMock.EXPECT().FlushFrame().Return(wgpu.SubmissionIndex(0)).Maybe()

		suite.startRenderLoop()

		select {
		case <-rendered:
		case <-time.After(2 * time.Second):
			suite.Fail("HDR render path was not executed within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}

		sceneMock.AssertNotCalled(suite.T(), "PrepareComposition")
	})

	suite.Run("should skip the rate-limit sleep when frame already exceeded the limit", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("paused-over-limit-scene", lifecycle.LifecycleStatePaused)
		eImpl.renderFrameLimit.Store(int64(1 * time.Nanosecond))

		flushed := make(chan struct{}, 1)
		var once sync.Once
		rendererMock.EXPECT().FlushFrame().RunAndReturn(func() wgpu.SubmissionIndex {
			once.Do(func() { flushed <- struct{}{} })
			return wgpu.SubmissionIndex(0)
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()

		suite.startRenderLoop()

		select {
		case <-flushed:
		case <-time.After(2 * time.Second):
			suite.Fail("render frame was not produced within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}
	})

	suite.Run("should exit from the rate-limit timer select when quit is signaled", func() {
		eImpl := suite.engine.(*engine)
		rendererMock := renderer_mocks.NewMockRenderer(suite.T())
		sceneMock, _ := suite.configurePrimaryScene("paused-rate-limit-scene", lifecycle.LifecycleStatePaused)
		eImpl.renderFrameLimit.Store(int64(1 * time.Second))

		firstFrame := make(chan struct{}, 1)
		var once sync.Once
		rendererMock.EXPECT().FlushFrame().RunAndReturn(func() wgpu.SubmissionIndex {
			once.Do(func() { firstFrame <- struct{}{} })
			return wgpu.SubmissionIndex(0)
		}).Maybe()

		sceneMock.EXPECT().Renderer().Return(rendererMock).Maybe()
		rendererMock.EXPECT().SyncGPUTimestamps().Return().Maybe()
		rendererMock.EXPECT().CurrentFrameSlot().Return(0).Maybe()
		sceneMock.EXPECT().SyncFrameSlot(mock.Anything).Maybe()
		rendererMock.EXPECT().BeginComputeFrame().Return().Maybe()
		sceneMock.EXPECT().PrepareCompute(mock.AnythingOfType("float32")).Return().Maybe()
		rendererMock.EXPECT().EndComputeFrame().Return().Maybe()

		suite.startRenderLoop()

		select {
		case <-firstFrame:
		case <-time.After(2 * time.Second):
			suite.Fail("first frame was not produced within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit from rate-limit sleep within timeout")
		}
	})
}

func (suite *engineTest) TestResizeCallback() {
	suite.Run("should send resize event to channel without calling Resize directly", func() {
		eImpl := suite.engine.(*engine)
		eImpl.resizeCallback(800, 600)
		suite.Len(eImpl.resizeEvents, 1)
	})

	suite.Run("should replace the stale event with the latest dimensions", func() {
		eImpl := suite.engine.(*engine)
		eImpl.resizeCallback(800, 600)
		eImpl.resizeCallback(1920, 1080)
		suite.Len(eImpl.resizeEvents, 1)
		dims := <-eImpl.resizeEvents
		suite.Equal([2]int{1920, 1080}, dims)
	})
}

func (suite *engineTest) TestStartSceneLifecycle() {
	suite.Run("nil scene is ignored", func() {
		eImpl := suite.engine.(*engine)
		suite.NotPanics(func() { eImpl.startSceneLifecycle(nil) })
	})

	suite.Run("scene with nil lifecycle is ignored", func() {
		eImpl := suite.engine.(*engine)
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().Lifecycle().Return(nil).Maybe()

		eImpl.startSceneLifecycle(sceneMock)

		sceneMock.AssertNotCalled(suite.T(), "Name")
	})

	suite.Run("non-startable state remains unchanged", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "paused-scene", lifecycle.LifecycleStatePaused)

		eImpl.startSceneLifecycle(sceneMock)

		suite.Equal(lifecycle.LifecycleStatePaused, lc.State())
	})

	suite.Run("registered startup failure stops before running", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "registered-fail-scene", lifecycle.LifecycleStateRegistered)
		lc.OnTransitionTo(lifecycle.LifecycleStateStarting, lifecycle.Hook(func() error {
			return fmt.Errorf("start failed")
		}))

		eImpl.startSceneLifecycle(sceneMock)

		suite.Equal(lifecycle.LifecycleStateStarting, lc.State())
	})

	suite.Run("starting to running hook failure still reaches running state", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "starting-fail-scene", lifecycle.LifecycleStateStarting)
		lc.OnTransitionTo(lifecycle.LifecycleStateRunning, lifecycle.Hook(func() error {
			return fmt.Errorf("running failed")
		}))

		eImpl.startSceneLifecycle(sceneMock)

		suite.Equal(lifecycle.LifecycleStateRunning, lc.State())
	})

	suite.Run("registered scene running transition failure after starting branch", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "registered-running-fail-scene", lifecycle.LifecycleStateRegistered)
		lc.OnTransitionTo(lifecycle.LifecycleStateRunning, lifecycle.Hook(func() error {
			return fmt.Errorf("running failed")
		}))

		eImpl.startSceneLifecycle(sceneMock)

		suite.Equal(lifecycle.LifecycleStateRunning, lc.State())
	})
}

func (suite *engineTest) TestShutdownSceneLifecycle() {
	suite.Run("nil scene returns false", func() {
		eImpl := suite.engine.(*engine)
		suite.False(eImpl.shutdownSceneLifecycle(nil))
	})

	suite.Run("scene with nil lifecycle returns false", func() {
		eImpl := suite.engine.(*engine)
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().Lifecycle().Return(nil).Maybe()
		sceneMock.EXPECT().Name().Return("nil-lifecycle-scene").Maybe()

		suite.False(eImpl.shutdownSceneLifecycle(sceneMock))
	})

	suite.Run("already removed scene returns true", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _ := newSceneMockWithLifecycle(suite.T(), "removed-scene", lifecycle.LifecycleStateRemoved)

		suite.True(eImpl.shutdownSceneLifecycle(sceneMock))
	})

	suite.Run("unsupported shutdown state returns false", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "starting-scene", lifecycle.LifecycleStateStarting)

		suite.False(eImpl.shutdownSceneLifecycle(sceneMock))
		suite.Equal(lifecycle.LifecycleStateStarting, lc.State())
	})

	suite.Run("transition failure returns false", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "running-fail-scene", lifecycle.LifecycleStateRunning)
		lc.OnTransitionTo(lifecycle.LifecycleStateDraining, lifecycle.Hook(func() error {
			return fmt.Errorf("draining failed")
		}))

		suite.False(eImpl.shutdownSceneLifecycle(sceneMock))
		suite.Equal(lifecycle.LifecycleStateDraining, lc.State())
	})

	suite.Run("running scene transitions to removed on success", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, lc := newSceneMockWithLifecycle(suite.T(), "running-scene", lifecycle.LifecycleStateRunning)

		suite.True(eImpl.shutdownSceneLifecycle(sceneMock))
		suite.Equal(lifecycle.LifecycleStateRemoved, lc.State())
	})

	suite.Run("continues when current state already equals target", func() {
		eImpl := suite.engine.(*engine)
		calls := 0
		lcStub := &lifecycleStub{state: lifecycle.LifecycleStateRunning}
		lcStub.setStateFn = func(target lifecycle.LifecycleState) error {
			calls++
			if calls == 1 {
				lcStub.state = lifecycle.LifecycleStateStopped
				return nil
			}
			lcStub.state = target
			return nil
		}

		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().Lifecycle().Return(lcStub).Maybe()
		sceneMock.EXPECT().Name().Return("continue-branch-scene").Maybe()

		suite.True(eImpl.shutdownSceneLifecycle(sceneMock))
		suite.Equal(lifecycle.LifecycleStateRemoved, lcStub.State())
	})

	suite.Run("returns false when lifecycle does not reach removed", func() {
		eImpl := suite.engine.(*engine)
		lcStub := &lifecycleStub{state: lifecycle.LifecycleStateStopped}
		lcStub.setStateFn = func(target lifecycle.LifecycleState) error {
			return nil
		}

		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().Lifecycle().Return(lcStub).Maybe()
		sceneMock.EXPECT().Name().Return("not-removed-scene").Maybe()

		suite.False(eImpl.shutdownSceneLifecycle(sceneMock))
		suite.Equal(lifecycle.LifecycleStateStopped, lcStub.State())
	})
}

func (suite *engineTest) TestRemoveSceneNoOpBranches() {
	suite.Run("missing scene key is ignored", func() {
		eImpl := suite.engine.(*engine)
		initialCount := len(eImpl.scenes)

		suite.engine.RemoveScene(999)

		suite.Equal(initialCount, len(eImpl.scenes))
	})

	suite.Run("nil scene map entry is ignored without deletion", func() {
		eImpl := suite.engine.(*engine)
		eImpl.scenes[77] = nil

		suite.engine.RemoveScene(77)

		_, exists := eImpl.scenes[77]
		suite.True(exists)
		suite.Nil(eImpl.scenes[77])
	})

	suite.Run("scene that cannot complete shutdown is not deleted", func() {
		eImpl := suite.engine.(*engine)
		sceneMock := scene_mocks.NewMockScene(suite.T())
		sceneMock.EXPECT().Lifecycle().Return(nil).Maybe()
		sceneMock.EXPECT().Name().Return("shutdown-false-scene").Maybe()
		eImpl.scenes[88] = sceneMock

		suite.engine.RemoveScene(88)

		_, exists := eImpl.scenes[88]
		suite.True(exists)
		suite.Equal(sceneMock, eImpl.scenes[88])
	})
}

func (suite *engineTest) TestHandleRenderLifecycleFilteringBranches() {
	suite.Run("skips nil scene entries and nil lifecycle scenes", func() {
		eImpl := suite.engine.(*engine)
		for key := range eImpl.scenes {
			delete(eImpl.scenes, key)
		}

		nilLifecycleScene := scene_mocks.NewMockScene(suite.T())
		nilLifecycleScene.EXPECT().Lifecycle().Return(nil).Maybe()
		eImpl.scenes[0] = nil
		eImpl.scenes[1] = nilLifecycleScene

		suite.NotPanics(func() { eImpl.renderFrame(0) })
	})

	suite.Run("paused driver scene with nil renderer skips render pipeline", func() {
		eImpl := suite.engine.(*engine)
		sceneMock, _ := suite.configurePrimaryScene("paused-no-renderer-scene", lifecycle.LifecycleStatePaused)
		sceneMock.EXPECT().Renderer().Return(nil).Maybe()

		resized := make(chan struct{}, 1)
		var once sync.Once
		sceneMock.EXPECT().Resize(800, 600).RunAndReturn(func(width, height int) {
			once.Do(func() { resized <- struct{}{} })
		}).Once()
		eImpl.resizeEvents <- [2]int{800, 600}

		suite.startRenderLoop()

		select {
		case <-resized:
		case <-time.After(2 * time.Second):
			suite.Fail("render loop did not process a frame within timeout")
		}

		eImpl.signalQuit()

		done := make(chan struct{})
		go func() { eImpl.wg.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			suite.Fail("handleRender did not exit within timeout")
		}

		sceneMock.AssertNotCalled(suite.T(), "PrepareCompute")
	})
}

func (suite *engineTest) TestSubmitCommand() {
	suite.Run("should delegate to the internal command queue without panicking", func() {
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(_ oxycontext.Context) error {
			return nil
		}))
		suite.NotPanics(func() {
			suite.engine.SubmitCommand(cmd)
		})
	})

	suite.Run("should accept a linear command", func() {
		cmd := command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(func(_ oxycontext.Context) error {
			return nil
		}))
		suite.NotPanics(func() {
			suite.engine.SubmitCommand(cmd)
		})
	})
}

func (suite *engineTest) TestCommandQueue() {
	suite.Run("should return the engine's command queue", func() {
		q := suite.engine.CommandQueue()
		suite.NotNil(q)
	})
}

func TestRunEngineSnapshotTests(t *testing.T) {
	suite.Run(t, new(engineSnapshotTest))
}

type engineSnapshotTest struct {
	suite.Suite
}

func (suite *engineSnapshotTest) TestSnapshot() {
	suite.Run("includes tick rate render limit window and sorted scenes", func() {
		windowMock := window_mocks.NewMockWindow(suite.T())
		windowMock.EXPECT().Snapshot().Return(map[string]any{"title": "win"}).Once()

		sceneA := scene_mocks.NewMockScene(suite.T())
		sceneA.EXPECT().Snapshot().Return(map[string]any{"name": "A"}).Once()
		sceneB := scene_mocks.NewMockScene(suite.T())
		sceneB.EXPECT().Snapshot().Return(map[string]any{"name": "B"}).Once()

		e := &engine{
			window: windowMock,
			scenes: map[int]scene.Scene{2: sceneB, 1: sceneA},
		}
		e.profilingEnabled.Store(true)
		e.engineTickRate.Store(int64(time.Second / 10))
		e.renderFrameLimit.Store(int64(time.Second / 100))
		cb := func(float32) {}
		e.tickCallback.Store(&cb)

		snap := e.Snapshot()
		suite.Equal(true, snap["profilingEnabled"])
		suite.InDelta(10.0, snap["tickRateFPS"].(float64), 1e-6)
		suite.InDelta(100.0, snap["renderFrameLimitFPS"].(float64), 1e-6)
		suite.Equal(map[string]any{"title": "win"}, snap["window"])
		suite.Equal(true, snap["hasTickCallback"])
		suite.NotContains(snap, "hasRenderCallback")

		scenes := snap["scenes"].([]map[string]any)
		suite.Len(scenes, 2)
		suite.Equal(1, scenes[0]["key"])
		suite.Equal(map[string]any{"name": "A"}, scenes[0]["scene"])
		suite.Equal(2, scenes[1]["key"])
		suite.Equal(map[string]any{"name": "B"}, scenes[1]["scene"])
	})

	suite.Run("zero tick rate and frame limit produce zero fps and no window", func() {
		e := &engine{scenes: map[int]scene.Scene{}}
		snap := e.Snapshot()
		suite.InDelta(0.0, snap["tickRateFPS"].(float64), 1e-6)
		suite.InDelta(0.0, snap["renderFrameLimitFPS"].(float64), 1e-6)
		suite.NotContains(snap, "window")
		suite.Empty(snap["scenes"])
		suite.Equal(false, snap["hasTickCallback"])
		suite.NotContains(snap, "hasRenderCallback")
	})

	suite.Run("nil scenes are skipped", func() {
		e := &engine{scenes: map[int]scene.Scene{1: nil, 2: nil}}
		snap := e.Snapshot()
		suite.Empty(snap["scenes"])
	})
}
