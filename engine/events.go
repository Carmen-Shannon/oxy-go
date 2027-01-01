package engine

import (
	"fmt"
	"log"
	"sync"

	"github.com/Carmen-Shannon/oxy-go/engine/collision"
	"github.com/Carmen-Shannon/oxy-go/engine/physics"
	"github.com/Carmen-Shannon/oxy-go/engine/scene"
)

// CollisionEventHandler is called with a physics contact enter/exit
// notification at the engine frame boundary.
type CollisionEventHandler func(scene.Scene, collision.CollisionEvent, collision.EventPhase)

// OverlapEventHandler is called with a CPU bounding-shape overlap enter/exit
// notification at the engine frame boundary.
type OverlapEventHandler func(scene.Scene, collision.OverlapEvent, collision.EventPhase)

// sceneEventKind identifies which event source produced a queued notification.
type sceneEventKind int

// sceneEventKind values identify the event source of a queued notification.
const (
	sceneEventKindOverlap sceneEventKind = iota + 1
	sceneEventKindCollision
)

// sceneEventNotification is a single queued edge notification awaiting
// frame-boundary dispatch.
type sceneEventNotification struct {
	sceneKey  int
	kind      sceneEventKind
	phase     collision.EventPhase
	overlap   collision.OverlapEvent
	collision collision.CollisionEvent
}

// eventHandlerEntry wraps a registered handler so it can be removed by pointer
// identity.
type eventHandlerEntry[T any] struct {
	fn T
}

// handlerRegistry holds the handlers for one scene and one event kind. It is
// protected by the engine's eventMu.
type handlerRegistry[T any] struct {
	entries []*eventHandlerEntry[T]
	unsub   func()
}

// add appends entry to the registry.
//
// Parameters:
//   - entry: the handler entry to append
func (r *handlerRegistry[T]) add(entry *eventHandlerEntry[T]) {
	r.entries = append(r.entries, entry)
}

// remove deletes entry by pointer identity and returns the unsubscribe closure
// to invoke when the last handler was removed (nil otherwise).
//
// Parameters:
//   - entry: the handler entry to remove
//
// Returns:
//   - func(): the unsubscribe closure when the last handler was removed, or nil
func (r *handlerRegistry[T]) remove(entry *eventHandlerEntry[T]) (unsub func()) {
	for i, h := range r.entries {
		if h == entry {
			r.entries = append(r.entries[:i], r.entries[i+1:]...)
			if len(r.entries) == 0 {
				unsub = r.unsub
				r.unsub = nil
			}
			return unsub
		}
	}
	return nil
}

// snapshot returns a copy of the registered handler functions in registration
// order.
//
// Returns:
//   - []T: a copy of the registered handler functions
func (r *handlerRegistry[T]) snapshot() []T {
	fns := make([]T, 0, len(r.entries))
	for _, entry := range r.entries {
		fns = append(fns, entry.fn)
	}
	return fns
}

// sceneEventSubscription holds the handler registries, their underlying handler
// unsubscribe closures, and the handler instances they are bound to for one
// scene key.
type sceneEventSubscription struct {
	overlap        handlerRegistry[OverlapEventHandler]
	collision      handlerRegistry[CollisionEventHandler]
	boundCollision collision.Collision
	boundPhysics   physics.Physics
}

// sceneEventHandlerKind groups the per-kind hooks of the engine's event
// registry: which registry and bound handler slot to use, how to read the
// scene's source handler, and how to attach the engine's internal callback to
// that handler. It is generic over the handler type T.
type sceneEventHandlerKind[T any] struct {
	name       string
	sourceName string
	registry   func(*sceneEventSubscription) *handlerRegistry[T]
	bound      func(*sceneEventSubscription) any
	setBound   func(*sceneEventSubscription, any)
	source     func(scene.Scene) any
	attach     func(scene.Scene) func()
}

// collisionEventKind returns the sceneEventHandlerKind hooks for physics
// collision events on the scene identified by sceneKey.
//
// Parameters:
//   - sceneKey: the z-index key of the target scene
//
// Returns:
//   - sceneEventHandlerKind[CollisionEventHandler]: the collision event kind hooks
func (e *engine) collisionEventKind(sceneKey int) sceneEventHandlerKind[CollisionEventHandler] {
	return sceneEventHandlerKind[CollisionEventHandler]{
		name:       "OnCollisionEvent",
		sourceName: "physics handler",
		registry: func(sub *sceneEventSubscription) *handlerRegistry[CollisionEventHandler] {
			return &sub.collision
		},
		bound: func(sub *sceneEventSubscription) any {
			return sub.boundPhysics
		},
		setBound: func(sub *sceneEventSubscription, src any) {
			if src == nil {
				sub.boundPhysics = nil
				return
			}
			sub.boundPhysics = src.(physics.Physics)
		},
		source: func(sc scene.Scene) any {
			return sc.PhysicsHandler()
		},
		attach: func(sc scene.Scene) func() {
			return sc.PhysicsHandler().OnCollisionEvent(func(n collision.CollisionNotification) {
				e.queueSceneEvent(sceneEventNotification{
					sceneKey:  sceneKey,
					kind:      sceneEventKindCollision,
					phase:     n.Phase,
					collision: n.Event,
				})
			})
		},
	}
}

// overlapEventKind returns the sceneEventHandlerKind hooks for CPU overlap
// events on the scene identified by sceneKey.
//
// Parameters:
//   - sceneKey: the z-index key of the target scene
//
// Returns:
//   - sceneEventHandlerKind[OverlapEventHandler]: the overlap event kind hooks
func (e *engine) overlapEventKind(sceneKey int) sceneEventHandlerKind[OverlapEventHandler] {
	return sceneEventHandlerKind[OverlapEventHandler]{
		name:       "OnOverlapEvent",
		sourceName: "collision handler",
		registry: func(sub *sceneEventSubscription) *handlerRegistry[OverlapEventHandler] {
			return &sub.overlap
		},
		bound: func(sub *sceneEventSubscription) any {
			return sub.boundCollision
		},
		setBound: func(sub *sceneEventSubscription, src any) {
			if src == nil {
				sub.boundCollision = nil
				return
			}
			sub.boundCollision = src.(collision.Collision)
		},
		source: func(sc scene.Scene) any {
			return sc.CollisionHandler()
		},
		attach: func(sc scene.Scene) func() {
			return sc.CollisionHandler().OnOverlapEvent(func(n collision.OverlapNotification) {
				e.queueSceneEvent(sceneEventNotification{
					sceneKey: sceneKey,
					kind:     sceneEventKindOverlap,
					phase:    n.Phase,
					overlap:  n.Event,
				})
			})
		},
	}
}

func (e *engine) OnCollisionEvent(sceneKey int, handler CollisionEventHandler) (unsubscribe func(), err error) {
	if handler == nil {
		return nil, fmt.Errorf("engine: OnCollisionEvent: handler is nil")
	}
	return registerSceneEventHandler(e, sceneKey, handler, e.collisionEventKind(sceneKey))
}

func (e *engine) OnOverlapEvent(sceneKey int, handler OverlapEventHandler) (unsubscribe func(), err error) {
	if handler == nil {
		return nil, fmt.Errorf("engine: OnOverlapEvent: handler is nil")
	}
	return registerSceneEventHandler(e, sceneKey, handler, e.overlapEventKind(sceneKey))
}

// registerSceneEventHandler registers handler against the scene's source
// handler for the event kind described by kind. It returns an idempotent
// cleanup closure.
//
// Parameters:
//   - e: the engine owning the subscription registry
//   - sceneKey: the z-index key of the target scene
//   - handler: the engine-side handler to register
//   - kind: the per-kind hooks for the event source
//
// Returns:
//   - func(): idempotent cleanup closure that unregisters handler, or nil on error
//   - error: error when the scene is missing or it has no source handler
func registerSceneEventHandler[T any](e *engine, sceneKey int, handler T, kind sceneEventHandlerKind[T]) (func(), error) {
	sc := e.Scene(sceneKey)
	if sc == nil {
		return nil, fmt.Errorf("engine: %s: scene %d is not registered", kind.name, sceneKey)
	}
	if kind.source(sc) == nil {
		return nil, fmt.Errorf("engine: %s: scene %d has no %s", kind.name, sceneKey, kind.sourceName)
	}

	entry := &eventHandlerEntry[T]{fn: handler}

	e.eventMu.Lock()
	src := kind.source(sc)
	if src == nil {
		e.eventMu.Unlock()
		return nil, fmt.Errorf("engine: %s: scene %d has no %s", kind.name, sceneKey, kind.sourceName)
	}

	sub := e.eventSubscriptions[sceneKey]
	if sub == nil {
		sub = &sceneEventSubscription{}
		e.eventSubscriptions[sceneKey] = sub
	}

	reg := kind.registry(sub)

	var unsubStale func()
	if kind.bound(sub) != nil && kind.bound(sub) != src {
		unsubStale = reg.unsub
		reg.unsub = nil
	}

	if reg.unsub == nil {
		reg.unsub = kind.attach(sc)
		kind.setBound(sub, src)
	}

	reg.add(entry)
	e.eventMu.Unlock()

	if unsubStale != nil {
		unsubStale()
	}

	var once sync.Once
	return func() {
		once.Do(func() {
			e.removeSceneEventHandler(sceneKey, entry, kind.registry)
		})
	}, nil
}

// rebindSceneEventHandler re-attaches the engine's internal callback when the
// scene's source handler for kind changed since the subscription was bound. It
// keeps the registered entries intact and returns without touching the
// subscription when the bound handler already matches the current source.
//
// Parameters:
//   - e: the engine owning the subscription registry
//   - sceneKey: the z-index key of the target scene
//   - sc: the scene whose source handler should be consulted
//   - kind: the per-kind hooks for the event source
func rebindSceneEventHandler[T any](e *engine, sceneKey int, sc scene.Scene, kind sceneEventHandlerKind[T]) {
	e.eventMu.Lock()
	sub := e.eventSubscriptions[sceneKey]
	if sub == nil {
		e.eventMu.Unlock()
		return
	}

	reg := kind.registry(sub)
	if reg.unsub == nil {
		e.eventMu.Unlock()
		return
	}

	src := kind.source(sc)
	if src == nil {
		unsub := reg.unsub
		reg.unsub = nil
		kind.setBound(sub, nil)
		e.eventMu.Unlock()
		unsub()
		return
	}

	if kind.bound(sub) == src {
		e.eventMu.Unlock()
		return
	}

	unsub := reg.unsub
	reg.unsub = kind.attach(sc)
	kind.setBound(sub, src)
	e.eventMu.Unlock()
	unsub()
}

// rebindSceneEventSubscriptions re-checks every subscribed scene for swapped
// physics or collision source handlers and rebinds the engine callbacks for
// both event kinds. It is invoked at the frame boundary before pending events
// are dispatched.
//
// Parameters:
//   - e: the engine owning the subscription registry
func rebindSceneEventSubscriptions(e *engine) {
	e.eventMu.Lock()
	keys := make([]int, 0, len(e.eventSubscriptions))
	for key := range e.eventSubscriptions {
		keys = append(keys, key)
	}
	e.eventMu.Unlock()

	for _, key := range keys {
		sc := e.Scene(key)
		if sc == nil {
			continue
		}
		rebindSceneEventHandler(e, key, sc, e.overlapEventKind(key))
		rebindSceneEventHandler(e, key, sc, e.collisionEventKind(key))
	}
}

// queueSceneEvent appends a queued notification to the engine's pending event
// queue. It takes only the event mutex and must never acquire a scene lock.
//
// Parameters:
//   - n: the notification to enqueue
func (e *engine) queueSceneEvent(n sceneEventNotification) {
	e.eventMu.Lock()
	e.pendingEvents = append(e.pendingEvents, n)
	e.eventMu.Unlock()
}

// dispatchSceneEvents rebinds swapped physics or collision source handlers,
// then drains the pending event queue and invokes each matching handler on the
// render goroutine at the frame boundary. Handlers run outside all scene locks
// and each invocation is protected by panic recovery.
func (e *engine) dispatchSceneEvents() {
	rebindSceneEventSubscriptions(e)

	e.eventMu.Lock()
	if len(e.pendingEvents) == 0 {
		e.eventMu.Unlock()
		return
	}
	events := e.pendingEvents
	e.pendingEvents = nil
	e.eventMu.Unlock()

	for _, n := range events {
		sc := e.Scene(n.sceneKey)
		if sc == nil {
			continue
		}

		switch n.kind {
		case sceneEventKindOverlap:
			for _, fn := range e.snapshotSceneHandlers(n.sceneKey, func(s *sceneEventSubscription) *handlerRegistry[OverlapEventHandler] {
				return &s.overlap
			}) {
				e.invokeSceneEventHandler(func() { fn(sc, n.overlap, n.phase) })
			}
		case sceneEventKindCollision:
			for _, fn := range e.snapshotSceneHandlers(n.sceneKey, func(s *sceneEventSubscription) *handlerRegistry[CollisionEventHandler] {
				return &s.collision
			}) {
				e.invokeSceneEventHandler(func() { fn(sc, n.collision, n.phase) })
			}
		}
	}
}

// invokeSceneEventHandler runs a queued event handler with panic recovery so a
// panicking handler cannot kill the render loop and later handlers still run.
//
// Parameters:
//   - fn: the handler invocation to run
func (e *engine) invokeSceneEventHandler(fn func()) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("engine: scene event handler panicked: %v", r)
		}
	}()
	fn()
}

// snapshotSceneHandlers returns a copy of the registered handler functions for
// the given scene key and event kind. It returns nil when no subscription
// exists.
//
// Parameters:
//   - sceneKey: the z-index key of the target scene
//   - registry: selector for the overlap or collision registry
//
// Returns:
//   - []T: a copy of the registered handler functions, or nil
func (e *engine) snapshotSceneHandlers[T any](sceneKey int, registry func(*sceneEventSubscription) *handlerRegistry[T]) []T {
	e.eventMu.Lock()
	defer e.eventMu.Unlock()

	sub := e.eventSubscriptions[sceneKey]
	if sub == nil {
		return nil
	}
	return registry(sub).snapshot()
}

// dropSceneEventSubscriptions removes and unsubscribes all event handlers for
// the given scene key and purges any queued notifications still pending for
// that scene key.
//
// Parameters:
//   - sceneKey: the z-index key of the target scene
func (e *engine) dropSceneEventSubscriptions(sceneKey int) {
	e.eventMu.Lock()
	sub := e.eventSubscriptions[sceneKey]
	if sub != nil {
		delete(e.eventSubscriptions, sceneKey)
	}

	kept := e.pendingEvents[:0]
	for _, n := range e.pendingEvents {
		if n.sceneKey != sceneKey {
			kept = append(kept, n)
		}
	}
	e.pendingEvents = kept

	e.eventMu.Unlock()

	if sub == nil {
		return
	}
	if sub.overlap.unsub != nil {
		sub.overlap.unsub()
	}
	if sub.collision.unsub != nil {
		sub.collision.unsub()
	}
}

// removeSceneEventHandler unregisters a single handler entry by pointer
// identity from the selected registry and unsubscribes the underlying handler
// subscription once the last handler of that kind is removed. It also deletes
// the scene subscription once both registries are empty and unsubscribed. It
// is a no-op when the entry or subscription is absent.
//
// Parameters:
//   - sceneKey: the z-index key of the target scene
//   - entry: the handler entry to remove
//   - registry: selector for the overlap or collision registry
func (e *engine) removeSceneEventHandler[T any](sceneKey int, entry *eventHandlerEntry[T], registry func(*sceneEventSubscription) *handlerRegistry[T]) {
	e.eventMu.Lock()
	sub := e.eventSubscriptions[sceneKey]
	if sub == nil {
		e.eventMu.Unlock()
		return
	}

	unsub := registry(sub).remove(entry)

	if len(sub.overlap.entries) == 0 && len(sub.collision.entries) == 0 && sub.overlap.unsub == nil && sub.collision.unsub == nil {
		delete(e.eventSubscriptions, sceneKey)
	}

	e.eventMu.Unlock()

	if unsub != nil {
		unsub()
	}
}
