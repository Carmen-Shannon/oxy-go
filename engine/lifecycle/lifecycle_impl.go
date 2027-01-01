package lifecycle

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/Carmen-Shannon/oxy-go/common"
)

type lifecycleImpl struct {
	transitionMu, stateMu, hooksMu *sync.Mutex

	state LifecycleState

	toHooks, fromHooks map[LifecycleState]*common.HandlerRegistry[Hook]
}

type lifecycleTransition struct {
	from LifecycleState
	to   LifecycleState
}

var (
	lifecycleTransitions = []lifecycleTransition{
		{from: LifecycleStateRegistered, to: LifecycleStateStarting},
		{from: LifecycleStateRegistered, to: LifecycleStateStopped},
		{from: LifecycleStateStarting, to: LifecycleStateRunning},
		{from: LifecycleStateStarting, to: LifecycleStateErrored},
		{from: LifecycleStateRunning, to: LifecycleStatePaused},
		{from: LifecycleStateRunning, to: LifecycleStateDraining},
		{from: LifecycleStateRunning, to: LifecycleStateErrored},
		{from: LifecycleStatePaused, to: LifecycleStateRunning},
		{from: LifecycleStatePaused, to: LifecycleStateStopped},
		{from: LifecycleStateDraining, to: LifecycleStateRunning},
		{from: LifecycleStateDraining, to: LifecycleStateStopped},
		{from: LifecycleStateDraining, to: LifecycleStateErrored},
		{from: LifecycleStateErrored, to: LifecycleStateDraining},
		{from: LifecycleStateStopped, to: LifecycleStateRemoved},
	}
)

// transitionTo manages the transition from a previous lifecycle state to a new lifecycle state.
// the validation governing the allowance of a transition depends on the unexported lifecycleTransitions slice.
//
// Parameters:
//   - state: the new lifecycle state to transition to
//
// Returns:
//   - error: an error if the transition is not allowed, otherwise nil
func (l *lifecycleImpl) transitionTo(state LifecycleState) error {
	l.transitionMu.Lock()
	defer l.transitionMu.Unlock()

	l.stateMu.Lock()
	oldState := l.state
	l.stateMu.Unlock()

	if !slices.ContainsFunc(lifecycleTransitions, func(t lifecycleTransition) bool {
		return t.from == oldState && t.to == state
	}) {
		return fmt.Errorf("cannot transition from %v to %v", oldState, state)
	}

	l.hooksMu.Lock()
	fromRegistry := l.fromHooks[oldState]
	l.hooksMu.Unlock()

	var froms []Hook
	if fromRegistry != nil {
		froms = fromRegistry.Snapshot()
	}

	var errs []error
	for _, hook := range froms {
		if hook == nil {
			continue
		}
		if err := hook(); err != nil {
			errs = append(errs, err)
		}
	}

	l.stateMu.Lock()
	l.state = state
	l.stateMu.Unlock()

	l.hooksMu.Lock()
	toRegistry := l.toHooks[state]
	l.hooksMu.Unlock()

	var tos []Hook
	if toRegistry != nil {
		tos = toRegistry.Snapshot()
	}

	for _, hook := range tos {
		if hook == nil {
			continue
		}
		if err := hook(); err != nil {
			errs = append(errs, err)
		}
	}

	return errors.Join(errs...)
}
