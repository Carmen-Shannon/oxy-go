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
- [Overlap Notifications](#overlap-notifications)
- [CollisionEvent](#collisionevent)
- [Detection](#detection)
- [GameObject Binding](#gameobject-binding)
- [Scene Wiring](#scene-wiring)
- [Scripting Example](#scripting-example)
- [Limitations](#limitations)

---

## Overview

The collision system is a flat, per-frame pair generator rather than a physics simulation. Each frame, `Collision.Prepare`:

1. Resolves every enabled bounding shape into world space — bound shapes read their GameObject's current position/rotation/scale via the transform lookup (and, for bone-attached shapes, their bone's world matrix via the bone lookup), unbound shapes use their stored fields.
2. Runs pairwise overlap tests with a world-space AABB pre-reject.
3. Emits one `OverlapEvent` per overlapping pair, normalised and sorted, replacing the previous frame's pending events.

Polling via `TakeOverlapEvents` still reports flat per-frame pairs with no enter/stay/exit phases and no contact persistence: an event means "these two bounding shapes overlap this frame" and nothing more. On top of that, `OnOverlapEvent` provides edge-triggered Enter/Exit notifications when a pair starts or stops overlapping (see [Overlap Notifications](#overlap-notifications)).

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
| `Prepare(lookup func(uint64) (Transform, bool), boneLookup BoneLookup)` | Resolves bound transforms (and bone matrices) and computes this frame's overlap pairs, replacing any events pending from the previous frame. Shapes whose lookup returns `false` are skipped, as are bone-attached shapes whose bone lookup is nil or returns `false`. |
| `OnOverlapEvent(handler func(OverlapNotification)) (unsubscribe func())` | Registers an edge-triggered callback invoked with Enter/Exit notifications (see [Overlap Notifications](#overlap-notifications)). The returned unsubscribe is idempotent and safe to call from inside a handler. |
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
| `Position`     | `[3]float32`  | Local position offset. Relative to the bound object's transform (or the bound bone frame when `BoneIndex >= 0`) for object-bound shapes; world-space placement for unbound shapes. |
| `Rotation`     | `[3]float32`  | Local Euler rotation offset in radians, same Y*X*Z convention as `common.BuildModelMatrix`. Applied relative to the bound object's transform (or bound bone frame) for object-bound shapes; world-space orientation for unbound shapes. |
| `Radius`       | `float32`     | Sphere radius (sphere shapes only).                                                                    |
| `HalfExtents`  | `[3]float32`  | Box half-size per local axis (box shapes only).                                                        |
| `Tag`          | `string`      | Arbitrary user tag.                                                                                    |
| `GameObjectID` | `uint64`      | Bound GameObject ID, or `0` when unbound.                                                              |
| `BoneIndex`    | `int32`       | Bone index on the bound object's skinned model (`>= 0`), or `-1` for object-space attachment (default). Bone attachment requires `WithGameObject`; an unbound shape with a bone index is skipped (disabled) each frame. |
| `Enabled`      | `bool`        | Whether the shape participates in detection (default `true`).                                          |

---

## Builder Options

`NewCollision` takes no options. Bounding shapes are configured through the `BoundingShapeOption` functions passed to `AddBoundingShape` and `UpdateBoundingShape`:

| Option                               | Description                                                           |
| ------------------------------------ | --------------------------------------------------------------------- |
| `WithShapeType(shape ShapeType)`     | Sets the shape (`ShapeTypeSphere` or `ShapeTypeBox`).                 |
| `WithPosition(x, y, z float32)`      | Sets the local position offset — relative to the bound object's transform (or bound bone frame) for bound shapes; world-space for unbound shapes. |
| `WithRotation(rx, ry, rz float32)`   | Sets the local Euler rotation offset in radians (Y*X*Z) — relative to the bound object's transform (or bound bone frame) for bound shapes; world-space for unbound shapes. |
| `WithBone(boneIndex int32)`          | Binds the shape to a bone of the bound object's skinned model (`>= 0`); `-1` restores object-space attachment (default). Bone attachment requires `WithGameObject`; an unbound shape with a bone index is skipped (disabled) each frame. |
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

- **Flat per-frame pairs (polling)** — `TakeOverlapEvents` returns flat per-frame pairs with no enter/stay/exit classification and no contact persistence. Edge-triggered Enter/Exit notification is available through `OnOverlapEvent` (see [Overlap Notifications](#overlap-notifications)).
- **Normal direction** — `Normal` points from `BoundingShapeA` toward `BoundingShapeB`; moving `BoundingShapeA` by `-Normal * Depth` separates it from `BoundingShapeB`.
- **Normalised and sorted** — pairs are normalised (`BoundingShapeA < BoundingShapeB`) and sorted by `(BoundingShapeA, BoundingShapeB)`.
- **Replaced each frame** — `Prepare` replaces the pending event list each frame; `TakeOverlapEvents` drains it and returns `nil` when no events are pending.

---

## Overlap Notifications

`OnOverlapEvent` provides edge-triggered Enter/Exit notifications derived from the same per-frame overlap pairs, so scripts can react to transitions instead of polling every frame.

```go
type EventPhase int

const (
    EventPhaseEnter EventPhase = 1
    EventPhaseExit  EventPhase = 2
)

type OverlapNotification struct {
    Event OverlapEvent
    Phase EventPhase
}
```

| Method                                                             | Description                                                          |
| ------------------------------------------------------------------ | -------------------------------------------------------------------- |
| `OnOverlapEvent(handler func(OverlapNotification)) (unsubscribe func())` | Registers a callback invoked once per Enter/Exit transition. The returned unsubscribe is idempotent and safe to call from inside a handler. |

Semantics:

- **Enter** — fired once when a pair starts overlapping (it did not overlap last frame).
- **Exit** — fired when a pair stops overlapping, carrying the **previous frame's** `OverlapEvent` data.
- **Ordering** — exits are emitted before enters; within each group notifications are sorted by the normalised `(min, max)` shape-ID pair.
- **No lock held** — handlers are invoked without the collision handler's internal lock, so they must not assume exclusive access to handler state.
- **Polling unchanged** — `TakeOverlapEvents()` continues to return the flat per-frame pair set exactly as before.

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
3. **Skipped shapes** — shapes whose bound lookup returns `false`, bone-attached shapes whose bone lookup is nil or returns `false` (including `WithBone` on an unbound shape), disabled shapes, and shapes with invalid sizes (non-positive radius or half-extents) are skipped.

Detection is O(n²) over registered bounding shapes — there is no broadphase acceleration yet.

---

## GameObject Binding

Bounding shapes follow a hybrid model:

- **Scene-owned (unbound)** — `GameObjectID == 0`. The shape uses its stored `Position`/`Rotation` as world-space placement; ideal for invisible boundaries, triggers, or hurtboxes that have no corresponding rendered object.
- **Bound** — set via `WithGameObject(id)`. Each frame `Prepare` resolves the GameObject's current transform through the lookup function (`func(uint64) (Transform, bool)`, position + rotation + scale): box half-extents are multiplied by the absolute scale per axis, and the sphere radius by the maximum absolute scale axis. The shape's own `Position`/`Rotation` are **local offsets** applied on top of the bound transform — they are no longer ignored while bound.
- **Bone-attached** — a bound shape may additionally set `WithBone(boneIndex)` (`BoneIndex >= 0`) to attach to a specific bone of the bound object's skinned model. `Prepare` resolves the bone's world matrix through the `BoneLookup` (`func(objectID uint64, boneIndex int32) ([16]float32, bool)` — a column-major world bone matrix including the object's model transform) and applies `Position`/`Rotation` in that bone frame. `BoneIndex == -1` (the default) keeps object-space attachment. Bone attachment on an unbound shape is skipped.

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

When a handler is configured, `Scene.PrepareCompute` calls `handler.Prepare` every frame — independent of whether a physics handler exists or its lifecycle state — passing a transform lookup closure that resolves `s.objectByIDLocked(id)` and adapts the object's `TransformData()` (position, scale, rotation) into a `collision.Transform`, plus a lock-free bone lookup closure that resolves `obj.Animator().BoneWorldMatrix(uint32(obj.AnimatorInstanceID()), boneIndex)` (returning `false` when the object or animator is nil, or when the backend needs a rebuild). Because the overlap pairs are computed on the CPU during the same frame's prepare, polling `TakeOverlapEvents` has no GPU readback latency. The scene's `Snapshot()` includes a `"collision"` key only when a handler is configured.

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

Alternatively, register an edge-triggered callback so code runs only on Enter/Exit transitions instead of polling every frame:

```go
s := scene.NewScene("main", cam, renderer,
    scene.WithCollisionHandler(collision.NewCollision()),
)

s.CollisionHandler().AddBoundingShape(
    collision.WithShapeType(collision.ShapeTypeBox),
    collision.WithHalfExtents(1, 1, 1),
    collision.WithTag("trigger"),
)

unsubscribe := s.CollisionHandler().OnOverlapEvent(func(n collision.OverlapNotification) {
    switch n.Phase {
    case collision.EventPhaseEnter:
        log.Printf("enter %d <-> %d depth=%.4f", n.Event.BoundingShapeA, n.Event.BoundingShapeB, n.Event.Depth)
    case collision.EventPhaseExit:
        log.Printf("exit  %d <-> %d", n.Event.BoundingShapeA, n.Event.BoundingShapeB)
    }
})
defer unsubscribe() // idempotent; also safe to call from inside the handler
```

`Prepare` is called from `Scene.PrepareCompute` each frame (see [Scene Wiring](#scene-wiring)), so `OnOverlapEvent` handlers fire during that prepare phase; they are invoked without the collision handler's internal lock held and should not block. For callbacks that must run at the frame boundary after the render completes, prefer the engine-level `Engine.OnOverlapEvent(sceneKey, handler)` from `README_ENGINE.md` — it dispatches queued Enter/Exit notifications on the render goroutine after `Present`, outside all scene locks.

---

## Limitations

- **Polling is stateless** — `TakeOverlapEvents` returns flat per-frame pairs with no stateful phase tracking; Enter/Exit classification is available only through the `OnOverlapEvent` callback (which still derives from the same per-frame pair set).
- **No broadphase** — O(n²) pairwise tests over all enabled bounding shapes.
- **Per-frame replace** — `Prepare` replaces the pending list each frame, so frames where `TakeOverlapEvents` is not polled are dropped.
- **Opt-in only** — a Scene performs no collision detection unless `scene.WithCollisionHandler` is provided.
