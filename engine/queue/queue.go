// Package queue provides a queue styled interface for submitting and handling custom engine commands
package queue

import (
	"fmt"
	"log"

	"github.com/Carmen-Shannon/oxy-go/engine/command"
	"github.com/Carmen-Shannon/oxy-go/engine/context"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
)

type Queue[T command.Command] interface {
	// Submit sends a command to the relevant queue based on the command type.
	// Submit will panic if the provided command has an underlying type that is not supported.
	//
	// Parameters:
	//   - cmd: The command to be submitted. The command's type will determine which queue it is sent to (async or linear).
	Submit(cmd T)

	// AsyncLifecycle returns the lifecycle associated with the async command queue.
	//
	// Returns:
	//   - The lifecycle instance that manages the async command queue, allowing for lifecycle hooks and management of async commands.
	AsyncLifecycle() lifecycle.Lifecycle

	// LinearLifecycle returns the lifecycle associated with the linear command queue.
	//
	// Returns:
	//   - The lifecycle instance that manages the linear command queue, allowing for lifecycle hooks and management of linear commands.
	LinearLifecycle() lifecycle.Lifecycle

	// Start begins draining both the async and linear command queues in background goroutines.
	// The provided engine context is passed to each command's Run method.
	// Command errors and panics are reported through the configured error handler,
	// or the standard logger when no handler is set.
	// When done is closed, each drain goroutine transitions its lane lifecycle to
	// Draining and then Stopped before exiting.
	//
	// Parameters:
	//   - ctx: the engine context passed to each command's Run method. The context is
	//     captured on the first call to Start; subsequent calls ignore the provided context.
	//   - done: channel that signals the drain goroutines to stop
	Start(ctx context.Context, done <-chan struct{})
}

func (q *queue[T]) Submit(cmd T) {
	switch cmd.Type() {
	case command.CommandTypeAsync:
		q.async <- cmd
	case command.CommandTypeLinear:
		q.linear <- cmd
	default:
		panic("invalid command type submitted to queue")
	}
}

func (q *queue[T]) AsyncLifecycle() lifecycle.Lifecycle {
	return q.asyncLC
}

func (q *queue[T]) LinearLifecycle() lifecycle.Lifecycle {
	return q.linearLC
}

func (q *queue[T]) Start(ctx context.Context, done <-chan struct{}) {
	q.startOnce.Do(func() {
		q.ctx = ctx
		_ = q.asyncLC.SetState(lifecycle.LifecycleStateStarting)
		_ = q.asyncLC.SetState(lifecycle.LifecycleStateRunning)
		go func() {
			defer q.stopLane(q.asyncLC)
			for {
				select {
				case cmd := <-q.async:
					q.run(cmd)
				case <-done:
					return
				}
			}
		}()
		_ = q.linearLC.SetState(lifecycle.LifecycleStateStarting)
		_ = q.linearLC.SetState(lifecycle.LifecycleStateRunning)
		go func() {
			defer q.stopLane(q.linearLC)
			for {
				select {
				case cmd := <-q.linear:
					q.run(cmd)
				case <-done:
					return
				}
			}
		}()
	})
}

// run executes cmd, translating any panic into an error and reporting failures.
//
// Parameters:
//   - cmd: the command to run.
func (q *queue[T]) run(cmd T) {
	var err error
	func() {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("queue command panic: %v", r)
			}
		}()
		err = cmd.Run(q.ctx)
	}()
	if err != nil {
		q.reportError(cmd, err)
	}
}

// reportError routes a command failure to the configured error handler, or to
// the standard logger when no handler is set.
//
// Parameters:
//   - cmd: the command that failed.
//   - err: the error returned by the command, or the recovered panic.
func (q *queue[T]) reportError(cmd T, err error) {
	if q.errHandler != nil {
		q.errHandler(cmd, err)
		return
	}
	log.Printf("queue command failed: %v", err)
}

// stopLane moves the given lane lifecycle through Draining to Stopped, ignoring
// state transition errors so lane shutdown can never fail.
//
// Parameters:
//   - lc: the lane lifecycle to stop.
func (q *queue[T]) stopLane(lc lifecycle.Lifecycle) {
	_ = lc.SetState(lifecycle.LifecycleStateDraining)
	_ = lc.SetState(lifecycle.LifecycleStateStopped)
}
