package lifecycle_test

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/Carmen-Shannon/oxy-go/engine/lifecycle"
)

func TestRunLifecycleTests(t *testing.T) {
	suite.Run(t, new(lifecycleTest))
}

type lifecycleTest struct {
	suite.Suite
	lifecycle lifecycle.Lifecycle
}

func (suite *lifecycleTest) SetupSubTest() {
	suite.lifecycle = lifecycle.NewLifecycle()
}

func (suite *lifecycleTest) TestWithState() {
	suite.Run("should set the initial lifecycle state when using WithState", func() {
		lc := lifecycle.NewLifecycle(lifecycle.WithState(lifecycle.LifecycleStateRunning))
		suite.Equal(lifecycle.LifecycleStateRunning, lc.State())
	})
}

func (suite *lifecycleTest) TestSetState() {
	suite.Run("should transition to a valid lifecycle state", func() {
		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal(lifecycle.LifecycleStateStarting, suite.lifecycle.State())
	})

	suite.Run("should skip nil hooks", func() {
		cleanupTo := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateRunning, nil)
		cleanupFrom := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateStarting, nil)
		defer cleanupTo()
		defer cleanupFrom()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal(lifecycle.LifecycleStateStarting, suite.lifecycle.State())

		err = suite.lifecycle.SetState(lifecycle.LifecycleStateRunning)
		suite.NoError(err)
		suite.Equal(lifecycle.LifecycleStateRunning, suite.lifecycle.State())
	})

	suite.Run("should return an error when transitioning to an invalid lifecycle state", func() {
		err := suite.lifecycle.SetState(lifecycle.LifecycleStateRunning)
		suite.Error(err)
		suite.Equal(lifecycle.LifecycleStateRegistered, suite.lifecycle.State())
	})

	suite.Run("should return an error when a lifecycle hook returns an error during a transition", func() {
		errorFunc := func() error {
			return errors.New("error")
		}
		cleanupTo := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, errorFunc)
		cleanupFrom := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, errorFunc)
		defer cleanupTo()
		defer cleanupFrom()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.Error(err)
		suite.Equal(lifecycle.LifecycleStateStarting, suite.lifecycle.State())
	})
}

func (suite *lifecycleTest) TestOnTransitionTo() {
	suite.Run("hooks run in registration order", func() {
		var order []string
		cleanupA := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "A")
			return nil
		})
		cleanupB := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "B")
			return nil
		})
		cleanupC := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "C")
			return nil
		})
		defer cleanupA()
		defer cleanupB()
		defer cleanupC()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal([]string{"A", "B", "C"}, order)
	})

	suite.Run("removing a middle hook does not reorder the remaining hooks", func() {
		var order []string
		cleanupA := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "A")
			return nil
		})
		cleanupB := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "B")
			return nil
		})
		cleanupC := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "C")
			return nil
		})
		cleanupD := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			order = append(order, "D")
			return nil
		})
		defer cleanupA()
		defer cleanupC()
		defer cleanupD()

		cleanupB()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal([]string{"A", "C", "D"}, order)
	})

	suite.Run("calling the cleanup closure twice is a no-op", func() {
		calls := 0
		cleanup := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
			calls++
			return nil
		})

		suite.NotPanics(func() {
			cleanup()
			cleanup()
		})

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal(0, calls)
	})

	suite.Run("a nil hook is skipped without panicking", func() {
		cleanup := suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, nil)
		defer cleanup()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal(lifecycle.LifecycleStateStarting, suite.lifecycle.State())
	})
}

func (suite *lifecycleTest) TestOnTransitionFrom() {
	suite.Run("hooks run in registration order", func() {
		var order []string
		cleanupA := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "A")
			return nil
		})
		cleanupB := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "B")
			return nil
		})
		cleanupC := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "C")
			return nil
		})
		defer cleanupA()
		defer cleanupB()
		defer cleanupC()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal([]string{"A", "B", "C"}, order)
	})

	suite.Run("removing a middle hook does not reorder the remaining hooks", func() {
		var order []string
		cleanupA := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "A")
			return nil
		})
		cleanupB := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "B")
			return nil
		})
		cleanupC := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "C")
			return nil
		})
		cleanupD := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "D")
			return nil
		})
		defer cleanupA()
		defer cleanupC()
		defer cleanupD()

		cleanupB()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal([]string{"A", "C", "D"}, order)
	})

	suite.Run("calling the cleanup closure twice is a no-op", func() {
		calls := 0
		cleanup := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			calls++
			return nil
		})

		suite.NotPanics(func() {
			cleanup()
			cleanup()
		})

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal(0, calls)
	})
}

func (suite *lifecycleTest) TestToHookRegisteredByFromHook() {
	suite.Run("a to hook registered by a from hook fires in the same transition", func() {
		var order []string
		cleanupFrom := suite.lifecycle.OnTransitionFrom(lifecycle.LifecycleStateRegistered, func() error {
			order = append(order, "from")
			suite.lifecycle.OnTransitionTo(lifecycle.LifecycleStateStarting, func() error {
				order = append(order, "to")
				return nil
			})
			return nil
		})
		defer cleanupFrom()

		err := suite.lifecycle.SetState(lifecycle.LifecycleStateStarting)
		suite.NoError(err)
		suite.Equal([]string{"from", "to"}, order)
	})
}
