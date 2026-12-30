# Collision System

The `engine/collision` package provides a CPU-side bounding-shape ("hitbox") system for overlap detection between scene objects. It owns a set of registered bounding shapes — spheres and boxes — and computes per-frame overlap pairs entirely on the CPU: no GPU buffers, no shaders, no broadphase. Shapes may be authored as scene-owned fixtures (invisible boundaries, triggers, hurtboxes) or bound to a GameObject so they follow its transform each frame. Collision detection is opt-in: a Scene performs no detection unless a handler is attached via `scene.WithCollisionHandler`.

**Package path:** `github.com/Carmen-Shannon/oxy-go/engine/collision`

---

## Table of Contents

- [Overview](#overview)
- [Collision Interface](#collision-interface)
- [Shape Types](#shape-types)
- [The BoundingShape Struct](#the-boundingshape-struct)
- [Builder Options](#builder-options)
- [Overlap Events](#overlap-events)
- [CollisionEvent](#collisionevent)
- [Detection](#detection)
- [GameObject Binding](#gameobject-binding)
- [Scene Wiring](#scene-wiring)
- [Scripting Example](#scripting-example)
- [Limitations](#limitations)

---

## Overview

The collision system is a flat, per-frame pair generator rather than a physics simulation. Each frame, `Collision.Prepare`:

1. Resolves every enabled bounding shape into world space — bound shapes read their GameObject's current position/rotation/scale via the transform lookup, unbound shapes use their stored fields.
2. Runs pairwise overlap tests with a world-space AABB pre-reject.
3. Emits one `OverlapEvent` per overlapping pair, normalised and sorted, replacing the previous frame's pending events.

There are no enter/stay/exit phases and no contact persistence: an event means "these two bounding shapes overlap this frame" and nothing more.

---

## Collision Interface

```go
func NewCollision() Collision
```

| Method                                                    | Description                                                                                                                                     |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `AddBoundingShape(options ...BoundingShapeOption) uint64` | Registers a new bounding shape and returns its unique ID. IDs start at 1, increase monotonically, and are never reused. `Enabled` defaults to `true`. |
| `RemoveBoundingShape(id uint64)`                          | Unregisters the bounding shape with the given ID. Unknown IDs are ignored.                                                                      |
| `BoundingShape(id uint64) (BoundingShape, bool)`          | Returns an immutable snapshot of the bounding shape (the zero value when not found).                                                             |
| `UpdateBoundingShape(id uint64, options ...BoundingShapeOption)` | Applies the given options to an existing bounding shape. Unknown IDs are ignored.                                                        |
| `BoundingShapes() []BoundingShape`                        | Returns copies of all registered bounding shapes sorted by ascending ID.                                                                         |
| `Prepare(lookup func(uint64) (Transform, bool))`           | Resolves bound transforms and computes this frame's overlap pairs, replacing any events pending from the previous frame. Shapes whose lookup returns `false` are skipped. |
| `TakeOverlapEvents() []OverlapEvent`                       | Returns and clears the pending overlap events. Returns `nil` when no events are pending.                                                         |
| `Snapshot() map[string]any`                                | Returns a JSON-serializable editor view of the handler's configuration (`boundingShapeCount`, `pendingEventCount`).                              |

---

## Shape Types

`ShapeType` identifies the geometric primitive backing a bounding shape:

| Value            | Active field  | Description                                                    |
| ---------------- | ------------- | -------------------------------------------------------------- |
| `ShapeTypeSphere` | `Radius`      | A sphere centred on the shape's resolved position.             |
| `ShapeTypeBox`    | `HalfExtents` | An oriented box (OBB): half-size per local axis plus rotation. |

---

## The BoundingShape Struct

`BoundingShape` is an immutable snapshot of a registered bounding shape:

| Field          | Type          | Description                                                                                            |
| -------------- | ------------- | ------------------------------------------------------------------------------------------------------ |
| `ID`           | `uint64`      | Unique shape ID (starts at 1, never reused).                                                           |
| `Shape`        | `ShapeType`   | `ShapeTypeSphere` or `ShapeTypeBox`.                                                                   |
| `Position`     | `[3]float32`  | Local position. Ignored for shapes bound via `WithGameObject`.                                          |
| `Rotation`     | `[3]float32`  | Local Euler rotation in radians, same Y*X*Z convention as `common.BuildModelMatrix`. Ignored for bound shapes. |
| `Radius`       | `float32`     | Sphere radius (sphere shapes only).                                                                    |
| `HalfExtents`  | `[3]float32`  | Box half-size per local axis (box shapes only).                                                        |
| `Tag`          | `string`      | Arbitrary user tag.                                                                                    |
| `GameObjectID` | `uint64`      | Bound GameObject ID, or `0` when unbound.                                                              |
| `Enabled`      | `bool`        | Whether the shape participates in detection (default `true`).                                          |

---

## Builder Options

`NewCollision` takes no options. Bounding shapes are configured through the `BoundingShapeOption` functions passed to `AddBoundingShape` and `UpdateBoundingShape`:

| Option                               | Description                                                           |
| ------------------------------------ | --------------------------------------------------------------------- |
| `WithShapeType(shape ShapeType)`     | Sets the shape (`ShapeTypeSphere` or `ShapeTypeBox`).                 |
| `WithPosition(x, y, z float32)`      | Sets the local position. Ignored for bound shapes.                    |
| `WithRotation(rx, ry, rz float32)`   | Sets the local Euler rotation in radians (Y*X*Z). Ignored for bound shapes. |
| `WithRadius(r float32)`              | Sets the sphere radius. Ignored for box shapes.                       |
| `WithHalfExtents(x, y, z float32)`   | Sets the box half-size per local axis. Ignored for sphere shapes.     |
| `WithTag(tag string)`                | Attaches an arbitrary string tag.                                     |
| `WithGameObject(id uint64)`          | Binds the shape to a GameObject (`0` leaves it unbound).              |
| `WithEnabled(enabled bool)`          | Enables or disables the shape (default `true`).                       |

---

## Overlap Events

```go
type OverlapEvent struct {
    BoundingShapeA uint64
    BoundingShapeB uint64
    Depth          float32
    Point          [3]float32
    Normal         [3]float32
}
```

| Field                              | Description                                                                                  |
| ---------------------------------- | -------------------------------------------------------------------------------------------- |
| `BoundingShapeA`, `BoundingShapeB` | The two overlapping bounding-shape IDs, normalised so `BoundingShapeA < BoundingShapeB`.     |
| `Depth`                            | Penetration depth along `Normal`.                                                            |
| `Point`                            | Best-effort contact point.                                                                   |
| `Normal`                           | Separation direction, pointing from `BoundingShapeA` toward `BoundingShapeB`.                |

Semantics:

- **Flat per-frame pairs** — no enter/stay/exit classification and no contact persistence.
- **Normal direction** — `Normal` points from `BoundingShapeA` toward `BoundingShapeB`; moving `BoundingShapeA` by `-Normal * Depth` separates it from `BoundingShapeB`.
- **Normalised and sorted** — pairs are normalised (`BoundingShapeA < BoundingShapeB`) and sorted by `(BoundingShapeA, BoundingShapeB)`.
- **Replaced each frame** — `Prepare` replaces the pending event list each frame; `TakeOverlapEvents` drains it and returns `nil` when no events are pending.

---

## CollisionEvent

`CollisionEvent` is the physics-side contact event, defined in this package and produced by the GPU physics contact readback (see `README_PHYSICS.md`). It is drained from the physics handler via `Physics.TakeCollisionEvents() []collision.CollisionEvent` — not from `Collision`:

```go
type CollisionEvent struct {
    ObjectA uint64     // GameObject ID of the first body (normalised to the lower of the pair)
    ObjectB uint64     // GameObject ID of the second body (normalised to the higher of the pair)
    Depth   float32    // penetration depth
    Point   [3]float32 // contact point in world space
    Normal  [3]float32 // contact normal
}
```

Unlike `OverlapEvent` (CPU hitbox pairs computed the same frame, no readback latency), `CollisionEvent` comes from the GPU particle-contact buffer and is visible one frame after the collision. The two types are distinct: `OverlapEvent` carries bounding-shape IDs, while `CollisionEvent` carries GameObject IDs.

---

## Detection

`Prepare` resolves enabled bounding shapes into world space and tests every pair:

1. **World-AABB pre-reject** — pairs whose world-space axis-aligned bounding boxes do not intersect are skipped.
2. **Shape dispatch** —
   - sphere/sphere: centre distance vs. summed radii;
   - sphere/OBB: the sphere centre is transformed into the box frame and clamped to the extents;
   - OBB/OBB: separating-axis theorem over 15 axes (6 face normals + 9 edge cross products).
3. **Skipped shapes** — shapes whose bound lookup returns `false`, disabled shapes, and shapes with invalid sizes (non-positive radius or half-extents) are skipped.

Detection is O(n²) over registered bounding shapes — there is no broadphase acceleration yet.

---

## GameObject Binding

Bounding shapes follow a hybrid model:

- **Scene-owned (unbound)** — `GameObjectID == 0`. The shape uses its stored `Position`/`Rotation`; ideal for invisible boundaries, triggers, or hurtboxes that have no corresponding rendered object.
- **Bound** — set via `WithGameObject(id)`. Each frame `Prepare` resolves the GameObject's current transform through the lookup function (`func(uint64) (Transform, bool)`, position + rotation + scale): box half-extents are multiplied by the absolute scale per axis, and the sphere radius by the maximum absolute scale axis. The shape's own `Position`/`Rotation` are ignored while bound.

`collision` has no dependency on `game_object`: the scene adapts object transforms into `collision.Transform` and passes them through the lookup (see [Scene Wiring](#scene-wiring)). A bound shape whose lookup returns `false` (unknown or removed object) is skipped for that frame.

---

## Scene Wiring

Collision detection is opt-in. A Scene's collision handler is `nil` unless configured:

```go
s := scene.NewScene("main", cam, renderer,
    scene.WithCollisionHandler(collision.NewCollision()),
)
```

| API                                                   | Description                                                                            |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `scene.WithCollisionHandler(handler collision.Collision)` | Attaches a collision handler (builder option). The scene's handler stays `nil` unless provided. |
| `Scene.CollisionHandler() collision.Collision`           | Returns the attached handler, or `nil` when unconfigured.                              |

When a handler is configured, `Scene.PrepareCompute` calls `handler.Prepare` every frame — independent of whether a physics handler exists or its lifecycle state — passing a lookup closure that resolves `s.objectByIDLocked(id)` and adapts the object's `TransformData()` (position, scale, rotation) into a `collision.Transform`. Because the overlap pairs are computed on the CPU during the same frame's prepare, polling `TakeOverlapEvents` has no GPU readback latency. The scene's `Snapshot()` includes a `"collision"` key only when a handler is configured.

---

## Scripting Example

Poll overlap events from a tick callback, then mutate bounding shapes from a submitted linear command:

```go
s := scene.NewScene("main", cam, renderer,
    scene.WithCollisionHandler(collision.NewCollision()),
)

// Register bounding shapes on the handler (IDs start at 1).
s.CollisionHandler().AddBoundingShape(
    collision.WithShapeType(collision.ShapeTypeBox),
    collision.WithHalfExtents(1, 1, 1),
    collision.WithTag("trigger"),
)
s.CollisionHandler().AddBoundingShape(
    collision.WithShapeType(collision.ShapeTypeSphere),
    collision.WithRadius(0.5),
    collision.WithGameObject(playerID), // follows the player each frame
)

eng.SetTickCallback(func(deltaTime float32) {
    for _, s := range eng.Scenes() {
        ch := s.CollisionHandler()
        if ch == nil {
            continue
        }
        for _, ev := range ch.TakeOverlapEvents() {
            go eng.SubmitCommand(command.NewCommand(
                command.CommandTypeLinear,
                command.WithCommandName("on-overlap"),
                command.WithCommandFunc(func(ctx context.Context) error {
                    log.Printf("overlap %d <-> %d depth=%.4f point=%v normal=%v",
                        ev.BoundingShapeA, ev.BoundingShapeB, ev.Depth, ev.Point, ev.Normal)
                    if sc, ok := ctx.Scene(0); ok && sc != nil && sc.CollisionHandler() != nil {
                        sc.CollisionHandler().AddBoundingShape(
                            collision.WithShapeType(collision.ShapeTypeSphere),
                            collision.WithRadius(0.25),
                        )
                    }
                    return nil
                }),
            ))
        }
    }
})
```

(`ctx` is the engine context package — see the Scripting section of `README_ENGINE.md`.)

---

## Limitations

- **No enter/stay/exit** — events are flat per-frame pairs with no stateful phase tracking.
- **No broadphase** — O(n²) pairwise tests over all enabled bounding shapes.
- **Per-frame replace** — `Prepare` replaces the pending list each frame, so frames where `TakeOverlapEvents` is not polled are dropped.
- **Opt-in only** — a Scene performs no collision detection unless `scene.WithCollisionHandler` is provided.
