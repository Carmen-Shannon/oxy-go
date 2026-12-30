package command

// command is the default implementation of the [Command] interface.
type command struct {
	// cmdType is the route type that determines which engine queue processes this command.
	cmdType CommandType

	// name is an optional name override; empty falls back to the string form of cmdType.
	name string

	// cb is the callback invoked by Run when the command executes.
	cb CommandFunc
}
