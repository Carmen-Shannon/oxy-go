package command_test

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/command"
	"github.com/Carmen-Shannon/oxy-go/engine/context"
)

func TestRunCommandTests(t *testing.T) {
	suite.Run(t, new(commandTest))
}

type commandTest struct {
	suite.Suite
}

func (suite *commandTest) TestNewCommand() {
	suite.Run("should create an async command", func() {
		cmd := command.NewCommand(command.CommandTypeAsync)
		suite.NotNil(cmd)
		suite.Equal(command.CommandTypeAsync, cmd.Type())
	})

	suite.Run("should create a linear command", func() {
		cmd := command.NewCommand(command.CommandTypeLinear)
		suite.NotNil(cmd)
		suite.Equal(command.CommandTypeLinear, cmd.Type())
	})
}

func (suite *commandTest) TestWithCommandFunc() {
	suite.Run("should set the callback function on the command", func() {
		called := false
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			called = true
			return nil
		}))
		suite.NotNil(cmd)
		_ = cmd.Run(context.NewContext())
		suite.True(called)
	})
}

func (suite *commandTest) TestName() {
	suite.Run("should fall back to the command type string for an async command", func() {
		cmd := command.NewCommand(command.CommandTypeAsync)
		suite.Equal(string(command.CommandTypeAsync), cmd.Name())
	})

	suite.Run("should fall back to the command type string for a linear command", func() {
		cmd := command.NewCommand(command.CommandTypeLinear)
		suite.Equal(string(command.CommandTypeLinear), cmd.Name())
	})

	suite.Run("should return the custom name set via WithCommandName", func() {
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandName("custom-name"))
		suite.Equal("custom-name", cmd.Name())
	})

	suite.Run("should fall back to the command type when the custom name is empty", func() {
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandName(""))
		suite.Equal(string(command.CommandTypeAsync), cmd.Name())
	})
}

func (suite *commandTest) TestType() {
	suite.Run("should return CommandTypeAsync for an async command", func() {
		cmd := command.NewCommand(command.CommandTypeAsync)
		suite.Equal(command.CommandTypeAsync, cmd.Type())
	})

	suite.Run("should return CommandTypeLinear for a linear command", func() {
		cmd := command.NewCommand(command.CommandTypeLinear)
		suite.Equal(command.CommandTypeLinear, cmd.Type())
	})
}

func (suite *commandTest) TestRun() {
	suite.Run("should execute the callback with the provided context", func() {
		ctx := context.NewContext()
		receivedCtx := false
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(c context.Context) error {
			receivedCtx = (c == ctx)
			return nil
		}))
		err := cmd.Run(ctx)
		suite.NoError(err)
		suite.True(receivedCtx)
	})

	suite.Run("should return ErrNilCommandFunc when the callback is nil", func() {
		cmd := command.NewCommand(command.CommandTypeAsync)
		err := cmd.Run(context.NewContext())
		suite.ErrorIs(err, command.ErrNilCommandFunc)
	})

	suite.Run("should propagate the callback error", func() {
		expectedErr := errors.New("callback failed")
		cmd := command.NewCommand(command.CommandTypeAsync, command.WithCommandFunc(func(ctx context.Context) error {
			return expectedErr
		}))
		err := cmd.Run(context.NewContext())
		suite.ErrorIs(err, expectedErr)
	})
}
