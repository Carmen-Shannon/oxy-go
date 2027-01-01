package queue_test

import (
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/command"
	"github.com/Carmen-Shannon/oxy-go/engine/context"
	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
	"github.com/Carmen-Shannon/oxy-go/engine/queue"
)

func TestRunQueueTests(t *testing.T) {
	suite.Run(t, new(queueTest))
}

type queueTest struct {
	suite.Suite
}

func (suite *queueTest) TestNewQueue() {
	suite.Run("should create a queue with defaults", func() {
		q := queue.NewQueue[command.Command]()
		suite.NotNil(q)
		suite.NotNil(q.AsyncLifecycle())
		suite.NotNil(q.LinearLifecycle())
	})

	suite.Run("should apply WithAsyncBufferSize", func() {
		q := queue.NewQueue(queue.WithAsyncBufferSize[command.Command](5))
		suite.NotNil(q)
	})

	suite.Run("should apply WithLinearBufferSize", func() {
		q := queue.NewQueue(queue.WithLinearBufferSize[command.Command](3))
		suite.NotNil(q)
	})
}

func (suite *queueTest) TestSubmit() {
	suite.Run("should route async command to the async queue", func() {
		q := queue.NewQueue[command.Command]()
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			return nil
		}))

		done := make(chan struct{})
		executed := make(chan struct{}, 1)
		cmd2 := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			executed <- struct{}{}
			return nil
		}))

		ctx := context.NewContext()
		q.Submit(cmd)
		q.Submit(cmd2)
		q.Start(ctx, done)

		select {
		case <-executed:
		case <-time.After(time.Second):
			suite.Fail("async command was not executed within timeout")
		}

		close(done)
	})

	suite.Run("should route linear command to the linear queue", func() {
		q := queue.NewQueue[command.Command]()
		executed := make(chan struct{}, 1)
		cmd := command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(func(ctx context.Context) error {
			executed <- struct{}{}
			return nil
		}))

		done := make(chan struct{})
		ctx := context.NewContext()
		q.Submit(cmd)
		q.Start(ctx, done)

		select {
		case <-executed:
		case <-time.After(time.Second):
			suite.Fail("linear command was not executed within timeout")
		}

		close(done)
	})

	suite.Run("should panic on invalid command type", func() {
		q := queue.NewQueue[command.Command]()
		cmd := command.NewCommand(command.CommandType("invalid"))
		suite.Panics(func() {
			q.Submit(cmd)
		})
	})
}

func (suite *queueTest) TestAsyncLifecycle() {
	suite.Run("should return a non-nil lifecycle in registered state", func() {
		q := queue.NewQueue[command.Command]()
		lc := q.AsyncLifecycle()
		suite.NotNil(lc)
		suite.Equal(lifecycle.LifecycleStateRegistered, lc.State())
	})
}

func (suite *queueTest) TestLinearLifecycle() {
	suite.Run("should return a non-nil lifecycle in registered state", func() {
		q := queue.NewQueue[command.Command]()
		lc := q.LinearLifecycle()
		suite.NotNil(lc)
		suite.Equal(lifecycle.LifecycleStateRegistered, lc.State())
	})
}

func (suite *queueTest) TestStart() {
	suite.Run("should transition lifecycles to running", func() {
		q := queue.NewQueue[command.Command]()
		done := make(chan struct{})
		ctx := context.NewContext()
		q.Start(ctx, done)

		suite.Equal(lifecycle.LifecycleStateRunning, q.AsyncLifecycle().State())
		suite.Equal(lifecycle.LifecycleStateRunning, q.LinearLifecycle().State())

		close(done)
	})

	suite.Run("should execute submitted async commands", func() {
		q := queue.NewQueue[command.Command]()
		executed := make(chan struct{}, 1)
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			executed <- struct{}{}
			return nil
		}))

		done := make(chan struct{})
		ctx := context.NewContext()
		q.Submit(cmd)
		q.Start(ctx, done)

		select {
		case <-executed:
		case <-time.After(time.Second):
			suite.Fail("command was not executed within timeout")
		}

		close(done)
	})

	suite.Run("calling start twice is idempotent for both lifecycles", func() {
		q := queue.NewQueue[command.Command]()
		done := make(chan struct{})
		ctx := context.NewContext()

		q.Start(ctx, done)
		suite.Equal(lifecycle.LifecycleStateRunning, q.AsyncLifecycle().State())
		suite.Equal(lifecycle.LifecycleStateRunning, q.LinearLifecycle().State())

		q.Start(ctx, done)
		suite.Equal(lifecycle.LifecycleStateRunning, q.AsyncLifecycle().State())
		suite.Equal(lifecycle.LifecycleStateRunning, q.LinearLifecycle().State())

		close(done)
	})

	suite.Run("start with nil context does not panic and linear lifecycle still runs", func() {
		q := queue.NewQueue[command.Command]()
		done := make(chan struct{})

		suite.NotPanics(func() {
			q.Start(nil, done)
		})

		suite.Equal(lifecycle.LifecycleStateRunning, q.AsyncLifecycle().State())
		suite.Equal(lifecycle.LifecycleStateRunning, q.LinearLifecycle().State())

		close(done)
	})
}

func (suite *queueTest) TestErrorHandler() {
	suite.Run("should receive async command error", func() {
		failures := make(chan commandFailure, 1)
		q := queue.NewQueue(queue.WithErrorHandler[command.Command](func(cmd command.Command, err error) {
			failures <- commandFailure{cmd: cmd, err: err}
		}))

		expected := errors.New("async command failure")
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			return expected
		}))

		done := make(chan struct{})
		defer close(done)
		q.Submit(cmd)
		q.Start(context.NewContext(), done)

		select {
		case failure := <-failures:
			suite.Equal(cmd, failure.cmd)
			suite.Error(failure.err)
			suite.Equal(expected, failure.err)
		case <-time.After(time.Second):
			suite.Fail("error handler was not called for async command error")
		}
	})

	suite.Run("should receive linear command error", func() {
		failures := make(chan commandFailure, 1)
		q := queue.NewQueue(queue.WithErrorHandler[command.Command](func(cmd command.Command, err error) {
			failures <- commandFailure{cmd: cmd, err: err}
		}))

		expected := errors.New("linear command failure")
		cmd := command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(func(ctx context.Context) error {
			return expected
		}))

		done := make(chan struct{})
		defer close(done)
		q.Submit(cmd)
		q.Start(context.NewContext(), done)

		select {
		case failure := <-failures:
			suite.Equal(cmd, failure.cmd)
			suite.Error(failure.err)
			suite.Equal(expected, failure.err)
		case <-time.After(time.Second):
			suite.Fail("error handler was not called for linear command error")
		}
	})
}

func (suite *queueTest) TestPanicRecovery() {
	suite.Run("should recover async command panic and continue processing", func() {
		failures := make(chan commandFailure, 1)
		q := queue.NewQueue(queue.WithErrorHandler[command.Command](func(cmd command.Command, err error) {
			failures <- commandFailure{cmd: cmd, err: err}
		}))

		panicking := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			panic("async panic")
		}))

		executed := make(chan struct{}, 1)
		subsequent := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			executed <- struct{}{}
			return nil
		}))

		done := make(chan struct{})
		defer close(done)
		q.Submit(panicking)
		q.Submit(subsequent)
		q.Start(context.NewContext(), done)

		select {
		case failure := <-failures:
			suite.Equal(panicking, failure.cmd)
			suite.Error(failure.err)
			suite.Contains(failure.err.Error(), "queue command panic")
			suite.Contains(failure.err.Error(), "async panic")
		case <-time.After(time.Second):
			suite.Fail("error handler was not called for panicking async command")
		}

		select {
		case <-executed:
		case <-time.After(time.Second):
			suite.Fail("subsequent async command was not executed after panic")
		}
	})

	suite.Run("should recover linear command panic and continue processing", func() {
		failures := make(chan commandFailure, 1)
		q := queue.NewQueue(queue.WithErrorHandler[command.Command](func(cmd command.Command, err error) {
			failures <- commandFailure{cmd: cmd, err: err}
		}))

		panicking := command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(func(ctx context.Context) error {
			panic("linear panic")
		}))

		executed := make(chan struct{}, 1)
		subsequent := command.NewCommand(command.CommandTypeLinear, command.WithCommandFunc(func(ctx context.Context) error {
			executed <- struct{}{}
			return nil
		}))

		done := make(chan struct{})
		defer close(done)
		q.Submit(panicking)
		q.Submit(subsequent)
		q.Start(context.NewContext(), done)

		select {
		case failure := <-failures:
			suite.Equal(panicking, failure.cmd)
			suite.Error(failure.err)
			suite.Contains(failure.err.Error(), "queue command panic")
			suite.Contains(failure.err.Error(), "linear panic")
		case <-time.After(time.Second):
			suite.Fail("error handler was not called for panicking linear command")
		}

		select {
		case <-executed:
		case <-time.After(time.Second):
			suite.Fail("subsequent linear command was not executed after panic")
		}
	})
}

func (suite *queueTest) TestNoErrorHandler() {
	suite.Run("should continue processing after async command error", func() {
		suite.assertFailureDoesNotKillQueue(command.CommandTypeAsync, func(ctx context.Context) error {
			return errors.New("async error")
		})
	})

	suite.Run("should continue processing after linear command error", func() {
		suite.assertFailureDoesNotKillQueue(command.CommandTypeLinear, func(ctx context.Context) error {
			return errors.New("linear error")
		})
	})

	suite.Run("should continue processing after async command panic", func() {
		suite.assertFailureDoesNotKillQueue(command.CommandTypeAsync, func(ctx context.Context) error {
			panic("async panic")
		})
	})

	suite.Run("should continue processing after linear command panic", func() {
		suite.assertFailureDoesNotKillQueue(command.CommandTypeLinear, func(ctx context.Context) error {
			panic("linear panic")
		})
	})
}

func (suite *queueTest) TestStop() {
	suite.Run("closing done transitions both lane lifecycles to stopped", func() {
		q := queue.NewQueue[command.Command]()
		done := make(chan struct{})
		q.Start(context.NewContext(), done)

		suite.Equal(lifecycle.LifecycleStateRunning, q.AsyncLifecycle().State())
		suite.Equal(lifecycle.LifecycleStateRunning, q.LinearLifecycle().State())

		// Closing done makes each lane goroutine return; its deferred stopLane
		// then moves the lane lifecycle Running -> Draining -> Stopped.
		close(done)

		stopped := waitForStopped(q.AsyncLifecycle(), q.LinearLifecycle())
		suite.True(stopped)
		suite.Equal(lifecycle.LifecycleStateStopped, q.AsyncLifecycle().State())
		suite.Equal(lifecycle.LifecycleStateStopped, q.LinearLifecycle().State())
	})
}

// commandFailure pairs a command with the error reported by the queue's error
// handler for that command.
type commandFailure struct {
	cmd command.Command
	err error
}

// assertFailureDoesNotKillQueue submits a failing command followed by a
// succeeding command on the given lane and verifies the succeeding command
// still executes when no error handler is configured.
func (suite *queueTest) assertFailureDoesNotKillQueue(cmdType command.CommandType, fail func(context.Context) error) {
	q := queue.NewQueue[command.Command]()

	failing := command.NewCommand(cmdType, command.WithCommandFunc(fail))
	executed := make(chan struct{}, 1)
	subsequent := command.NewCommand(cmdType, command.WithCommandFunc(func(ctx context.Context) error {
		executed <- struct{}{}
		return nil
	}))

	done := make(chan struct{})
	defer close(done)
	q.Submit(failing)
	q.Submit(subsequent)
	q.Start(context.NewContext(), done)

	select {
	case <-executed:
	case <-time.After(time.Second):
		suite.Fail("subsequent command was not executed after unhandled failure")
	}
}

// waitForStopped polls the given lifecycles until every one reports
// LifecycleStateStopped or the one-second timeout elapses.
func waitForStopped(lifecycles ...lifecycle.Lifecycle) bool {
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		allStopped := true
		for _, lc := range lifecycles {
			if lc.State() != lifecycle.LifecycleStateStopped {
				allStopped = false
				break
			}
		}
		if allStopped {
			return true
		}
		time.Sleep(time.Millisecond)
	}
	return false
}
