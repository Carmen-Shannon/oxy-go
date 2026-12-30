// Package command provides an interface for defining commands to send and receive from the Engine
package command

import (
	"errors"

	"github.com/Carmen-Shannon/oxy-go/engine/context"
)

// ErrNilCommandFunc is returned when a command is run without a CommandFunc set via WithCommandFunc.
//
// A nil CommandFunc indicates a programming error when constructing the command;
// Run surfaces this error instead of panicking so callers can handle it like any
// other execution failure.
var ErrNilCommandFunc = errors.New("command callback is nil")

// Command defines an executable command that can be submitted to the engine's command queues.
type Command interface {
	// Type returns the CommandType of this command, which determines how the command will be processed by the engine's command queues.
	//
	// Returns:
	//   - The CommandType of this command, which can be used to determine which queue the command will be submitted to (async or linear).
	Type() CommandType

	// Name returns the name of this command.
	//
	// Returns:
	//   - The name of the command, falling back to the string form of its CommandType when no explicit name was provided via WithCommandName.
	Name() string

	// Run executes the command's logic using the provided context. The context provides access to engine resources and state that may be needed to execute the command.
	//
	// Parameters:
	//   - ctx: The context that will be passed to the command's Run method, providing access to engine resources and state.
	//
	// Returns:
	//   - An error if the command execution fails, or nil if the command executes successfully.
	Run(ctx context.Context) error
}

// CommandFunc is a command callback that receives the engine context and returns an error if execution fails.
type CommandFunc func(ctx context.Context) error

// CommandType identifies the engine queue lane that processes a command.
type CommandType string

const (
	// CommandTypeAsync marks a command for the engine's asynchronous command queue.
	CommandTypeAsync CommandType = "async"

	// CommandTypeLinear marks a command for the engine's linear command queue.
	CommandTypeLinear CommandType = "linear"
)

var _ Command = &command{}

func (c *command) Type() CommandType {
	return c.cmdType
}

func (c *command) Name() string {
	if c.name != "" {
		return c.name
	}
	return string(c.cmdType)
}

func (c *command) Run(ctx context.Context) error {
	if c.cb == nil {
		return ErrNilCommandFunc
	}
	return c.cb(ctx)
}
