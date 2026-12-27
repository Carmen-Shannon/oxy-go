package physics

// RigidBodyOption is a functional option for configuring a rigidBody during construction.
type RigidBodyOption func(*rigidBody)

// WithVelocity sets the linear velocity of the rigid body.
//
// Parameters:
//   - velocity: A 3D vector representing the linear velocity of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the velocity of a rigid body.
func WithVelocity(velocity [3]float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.velocity = velocity
	}
}

// WithAngularVelocity sets the angular velocity of the rigid body.
//
// Parameters:
//   - angularVelocity: A 3D vector representing the angular velocity of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the angular velocity of a rigid body.
func WithAngularVelocity(angularVelocity [3]float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.angularVelocity = angularVelocity
	}
}

// WithMass sets the mass of the rigid body.
//
// Parameters:
//   - mass: The mass of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the mass of a rigid body.
func WithMass(mass float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.mass = mass
	}
}

// WithInverseMass sets the inverse of the mass of the rigid body.
//
// Parameters:
//   - inverseMass: The inverse of the mass of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the inverse mass of a rigid body.
func WithInverseMass(inverseMass float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.inverseMass = inverseMass
	}
}

// WithBounce sets the bounce factor of the rigid body.
//
// Parameters:
//   - bounce: The bounce factor of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the bounce factor of a rigid body.
func WithBounce(bounce float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.bounce = bounce
	}
}

// WithFriction sets the friction factor of the rigid body.
//
// Parameters:
//   - friction: The friction factor of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the friction factor of a rigid body.
func WithFriction(friction float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.friction = friction
	}
}

// WithRollingResistance sets the rolling-resistance coefficient of the rigid body.
//
// Parameters:
//   - rollingResistance: The rolling-resistance coefficient of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the rolling-resistance coefficient of a rigid body.
func WithRollingResistance(rollingResistance float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.rollingResistance = rollingResistance
	}
}

// WithActive sets whether the rigid body is active in the simulation.
//
// Parameters:
//   - active: True if the rigid body is active, false otherwise.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the active state of a rigid body.
func WithActive(active bool) RigidBodyOption {
	return func(r *rigidBody) {
		r.active = active
	}
}

// WithStatic sets whether the rigid body is static (immovable) in the simulation.
//
// Parameters:
//   - static: True if the rigid body is static, false otherwise.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the static state of a rigid body.
func WithStatic(static bool) RigidBodyOption {
	return func(r *rigidBody) {
		r.static = static
	}
}

// WithKinematic sets whether the rigid body is kinematic (moves according to animation or script) in the simulation.
//
// Parameters:
//   - kinematic: True if the rigid body is kinematic, false otherwise.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the kinematic state of a rigid body.
func WithKinematic(kinematic bool) RigidBodyOption {
	return func(r *rigidBody) {
		r.kinematic = kinematic
	}
}

// WithParticles sets the collision particles of the rigid body.
//
// Parameters:
//   - particles: A slice of Particle structs representing the collision elements of the rigid body.
//
// Returns:
//   - RigidBodyOption: A function that can be used to set the collision particles of a rigid body.
func WithParticles(particles []Particle) RigidBodyOption {
	return func(r *rigidBody) {
		r.particles = particles
	}
}

// WithParticleRadius sets the radius of each spherical collision particle for the rigid body.
// This value is used by the physics controller to derive the global particle diameter.
//
// Parameters:
//   - radius: The radius of each particle.
//
// Returns:
//   - RigidBodyOption: A function that applies the particle radius option to a rigidBody.
func WithParticleRadius(radius float32) RigidBodyOption {
	return func(r *rigidBody) {
		r.particleRadius = radius
	}
}

// WithMeshCollider opts the rigid body into GPU mesh collider collision using the
// model's exact BVH triangle mesh instead of voxelized particles. The scene
// registers the collider from the object's model when this flag is enabled.
//
// Parameters:
//   - enabled: true to register a mesh collider for this body, false otherwise.
//
// Returns:
//   - RigidBodyOption: A function that applies the mesh collider option to a rigidBody.
func WithMeshCollider(enabled bool) RigidBodyOption {
	return func(r *rigidBody) {
		r.meshCollider = enabled
	}
}

// NewRigidBody creates a new RigidBody with default physical properties. Defaults are:
// mass=1, bounce=0.5, friction=0.5, rollingResistance=0.05, surfaceOnly=true. If mass
// is zero and the body is not kinematic it is automatically marked static. The inverse
// inertia tensor is computed from the particle layout when particles are provided.
//
// Parameters:
//   - options: variadic list of RigidBodyOption functions to configure the rigid body
//
// Returns:
//   - RigidBody: a new RigidBody instance
func NewRigidBody(options ...RigidBodyOption) RigidBody {
	r := &rigidBody{
		surfaceOnly:       true,
		mass:              1.0,
		bounce:            0.5,
		friction:          0.5,
		rollingResistance: 0.05,
	}
	for _, option := range options {
		option(r)
	}

	if r.inverseMass == 0 && r.mass > 0 {
		r.inverseMass = 1.0 / r.mass
	}

	if r.mass == 0 && !r.kinematic {
		r.static = true
	}

	if len(r.particles) > 0 {
		r.computeInverseInertiaTensor()
	}

	r.Delegate = r
	return r
}
