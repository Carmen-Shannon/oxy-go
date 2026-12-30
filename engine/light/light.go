// Package light provides the lighting subsystem interfaces for the rendering engine.
//
// This package defines the core types for scene illumination and deferred shading,
// including [Light] sources, [ShadowHandler] cascade and atlas management,
// [SSAOHandler] and [SSRHandler] screen-space effects, [GBufferHandler] geometry
// buffer management, [CompositionHandler] tone mapping, and [ContactShadowHandler]
// ray-marched contact shadows. GPU type definitions and standalone utilities live
// alongside these interfaces.
package light

import (
	"math"

	"github.com/Carmen-Shannon/oxy-go/common"
)

// LightType identifies the kind of light source.
type LightType int

const (
	// LightTypeDirectional represents a light with no position, only direction.
	// Used for large distant sources like the sun or moon. Affects all fragments
	// uniformly with no distance attenuation.
	LightTypeDirectional LightType = iota

	// LightTypePoint represents a light that emits in all directions from a position.
	// Used for bare bulbs, lanterns, candle flames, and particle-emitted lights.
	// Attenuates with distance up to a configurable range.
	LightTypePoint

	// LightTypeSpot represents a light that emits in a cone from a position along a direction.
	// Used for flashlights, desk lamps, and wall sconces. Attenuates with both
	// distance and angle from the cone axis, controlled by inner and outer cone angles.
	LightTypeSpot
)

// Light defines the interface for a light source in the scene.
//
// Lights are scene-level entities that contribute to the final pixel color
// during the lit forward rendering pass. All light types (directional, point,
// spot) share this interface; type-specific properties (e.g. cone angles for
// spot lights) return zero values when not applicable.
//
// Lights are managed by the scene and marshaled into a GPU storage buffer
// each frame via the gpu_types helpers.
type Light interface {
	// ID returns the light's unique identifier. Stable editor/identity metadata;
	// a value of 0 means the ID is unassigned.
	//
	// Returns:
	//   - uint64: the light ID
	ID() uint64

	// SetID sets the light's unique identifier. Stable editor/identity metadata;
	// a value of 0 means the ID is unassigned.
	//
	// Parameters:
	//   - id: the ID to assign
	SetID(id uint64)

	// Name returns the light's name. Stable editor/identity metadata.
	//
	// Returns:
	//   - string: the light name
	Name() string

	// SetName sets the light's name. Stable editor/identity metadata.
	//
	// Parameters:
	//   - name: the name to assign
	SetName(name string)

	// Type returns the kind of light source.
	//
	// Returns:
	//   - LightType: the light type (directional, point, or spot)
	Type() LightType

	// Position returns the world-space position of the light.
	// Meaningless for directional lights.
	//
	// Returns:
	//   - [3]float32: position as (x, y, z)
	Position() [3]float32

	// Direction returns the normalized direction of the light.
	// For directional lights this is the light direction. For spot lights this
	// is the cone axis. Meaningless for point lights.
	//
	// Returns:
	//   - [3]float32: normalized direction as (x, y, z)
	Direction() [3]float32

	// Color returns the RGB color of the light.
	//
	// Returns:
	//   - [3]float32: color as (r, g, b)
	Color() [3]float32

	// Intensity returns the scalar intensity multiplier for the light.
	//
	// Returns:
	//   - float32: the intensity value
	Intensity() float32

	// Range returns the maximum attenuation distance for point and spot lights.
	// Beyond this distance the light contributes zero energy. Meaningless for
	// directional lights.
	//
	// Returns:
	//   - float32: the range value
	Range() float32

	// InnerCone returns the cosine of the inner cone half-angle for spot lights.
	// Fragments within this angle receive full intensity. Meaningless for
	// directional and point lights.
	//
	// Returns:
	//   - float32: cos(inner half-angle)
	InnerCone() float32

	// OuterCone returns the cosine of the outer cone half-angle for spot lights.
	// Fragments outside this angle receive zero intensity from the spot cone
	// falloff. Meaningless for directional and point lights.
	//
	// Returns:
	//   - float32: cos(outer half-angle)
	OuterCone() float32

	// Enabled returns whether this light is active for rendering.
	// Disabled lights are skipped during GPU buffer marshaling.
	//
	// Returns:
	//   - bool: true if the light is enabled
	Enabled() bool

	// Ephemeral returns whether this light is a short-lived particle-emitted light.
	// Ephemeral lights are not persisted in the scene's light registry and are
	// managed by their owning particle system.
	//
	// Returns:
	//   - bool: true if ephemeral
	Ephemeral() bool

	// CastsShadows returns whether this light is eligible for shadow map generation.
	// Shadow-casting lights have their depth pass rendered each frame, which is
	// expensive. Most ephemeral and distant lights should have this disabled.
	//
	// Returns:
	//   - bool: true if the light casts shadows
	CastsShadows() bool

	// SetPosition sets the world-space position of the light.
	//
	// Parameters:
	//   - x, y, z: position components
	SetPosition(x, y, z float32)

	// SetDirection sets the direction of the light and normalizes it.
	//
	// Parameters:
	//   - x, y, z: direction components (will be normalized)
	SetDirection(x, y, z float32)

	// SetColor sets the RGB color of the light.
	//
	// Parameters:
	//   - r, g, b: color components
	SetColor(r, g, b float32)

	// SetIntensity sets the scalar intensity multiplier.
	//
	// Parameters:
	//   - intensity: the intensity value
	SetIntensity(intensity float32)

	// SetRange sets the maximum attenuation distance.
	//
	// Parameters:
	//   - lightRange: the range value
	SetRange(lightRange float32)

	// SetSpotCone sets the inner and outer cone half-angles for spot lights.
	// Angles are specified in degrees and stored internally as cosines.
	//
	// Parameters:
	//   - innerDeg: inner cone half-angle in degrees
	//   - outerDeg: outer cone half-angle in degrees
	SetSpotCone(innerDeg, outerDeg float32)

	// SetEnabled enables or disables the light for rendering.
	//
	// Parameters:
	//   - enabled: true to enable
	SetEnabled(enabled bool)

	// SetEphemeral marks the light as ephemeral (particle-emitted).
	//
	// Parameters:
	//   - ephemeral: true if ephemeral
	SetEphemeral(ephemeral bool)

	// SetCastsShadows sets whether the light is eligible for shadow mapping.
	//
	// Parameters:
	//   - castsShadows: true to enable shadow casting
	SetCastsShadows(castsShadows bool)

	// ShadowBias returns the depth comparison bias for this light's shadow map.
	//
	// Returns:
	//   - float32: the shadow bias
	ShadowBias() float32

	// SetShadowBias sets the depth comparison bias for this light's shadow map.
	//
	// Parameters:
	//   - bias: the depth bias value
	SetShadowBias(bias float32)

	// Snapshot returns a JSON-serializable editor view of this Light.
	// It exposes all editable light properties, including spot-cone angles in
	// both cosine and degree form, using plain value types suitable for JSON
	// marshaling.
	//
	// Returns:
	//   - map[string]any: a JSON-ready map of the light's editable fields
	Snapshot() map[string]any
}

var _ Light = &light{}

func (l *light) ID() uint64                        { return l.id }
func (l *light) SetID(id uint64)                   { l.id = id }
func (l *light) Name() string                      { return l.name }
func (l *light) SetName(name string)               { l.name = name }
func (l *light) Type() LightType                   { return l.lightType }
func (l *light) Position() [3]float32              { return l.position }
func (l *light) Direction() [3]float32             { return l.direction }
func (l *light) Color() [3]float32                 { return l.color }
func (l *light) Intensity() float32                { return l.intensity }
func (l *light) Range() float32                    { return l.lightRange }
func (l *light) InnerCone() float32                { return l.innerCone }
func (l *light) OuterCone() float32                { return l.outerCone }
func (l *light) Enabled() bool                     { return l.enabled }
func (l *light) Ephemeral() bool                   { return l.ephemeral }
func (l *light) CastsShadows() bool                { return l.castsShadows }
func (l *light) SetPosition(x, y, z float32)       { l.position = [3]float32{x, y, z} }
func (l *light) SetDirection(x, y, z float32)      { l.direction = common.Normalize3([3]float32{x, y, z}) }
func (l *light) SetColor(r, g, b float32)          { l.color = [3]float32{r, g, b} }
func (l *light) SetIntensity(intensity float32)    { l.intensity = intensity }
func (l *light) SetRange(lightRange float32)       { l.lightRange = lightRange }
func (l *light) SetEnabled(enabled bool)           { l.enabled = enabled }
func (l *light) SetEphemeral(ephemeral bool)       { l.ephemeral = ephemeral }
func (l *light) SetCastsShadows(castsShadows bool) { l.castsShadows = castsShadows }
func (l *light) ShadowBias() float32               { return l.shadowBias }
func (l *light) SetShadowBias(bias float32)        { l.shadowBias = bias }

// degFromCos converts a cone half-angle cosine back to degrees, clamping the
// cosine to [-1, 1] before applying the inverse cosine. It is the inverse of
// cosDeg.
//
// Parameters:
//   - cosine: the cone half-angle cosine to convert
//
// Returns:
//   - float32: the cone half-angle in degrees
func degFromCos(cosine float32) float32 {
	if cosine < -1 {
		cosine = -1
	} else if cosine > 1 {
		cosine = 1
	}
	return float32(math.Acos(float64(cosine)) * (180 / math.Pi))
}

func (l *light) SetSpotCone(innerDeg, outerDeg float32) {
	l.innerCone = cosDeg(innerDeg)
	l.outerCone = cosDeg(outerDeg)
}

// Snapshot returns a JSON-serializable editor view of this Light.
// It exposes all editable light properties, including spot-cone angles in
// both cosine and degree form, using plain value types suitable for JSON
// marshaling.
//
// Returns:
//   - map[string]any: a JSON-ready map of the light's editable fields
func (l *light) Snapshot() map[string]any {
	return map[string]any{
		"id":               l.ID(),
		"name":             l.Name(),
		"type":             l.Type(),
		"position":         l.Position(),
		"direction":        l.Direction(),
		"color":            l.Color(),
		"intensity":        l.Intensity(),
		"range":            l.Range(),
		"innerCone":        l.InnerCone(),
		"outerCone":        l.OuterCone(),
		"innerConeDegrees": degFromCos(l.InnerCone()),
		"outerConeDegrees": degFromCos(l.OuterCone()),
		"enabled":          l.Enabled(),
		"ephemeral":        l.Ephemeral(),
		"castsShadows":     l.CastsShadows(),
		"shadowBias":       l.ShadowBias(),
	}
}
