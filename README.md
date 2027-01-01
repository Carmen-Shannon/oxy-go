# Oxy Engine

A 3D game engine written in pure Go, powered by WebGPU via [Carmen-Shannon/webgpu](https://github.com/Carmen-Shannon/webgpu).

<p align="center">
  <a href="https://pkg.go.dev/github.com/Carmen-Shannon/oxy-go"><img src="https://pkg.go.dev/badge/github.com/Carmen-Shannon/oxy-go.svg" alt="Go Reference"></a>
  <a href="https://codecov.io/gh/Carmen-Shannon/oxy-go"><img src="https://codecov.io/gh/Carmen-Shannon/oxy-go/graph/badge.svg?token=FR6XS6ZMOD"/></a>
  <a href="https://github.com/Carmen-Shannon/oxy-go/actions/workflows/lint.yml"><img src="https://github.com/Carmen-Shannon/oxy-go/actions/workflows/lint.yml/badge.svg" alt="Lint"></a>
</p>

```
go get github.com/Carmen-Shannon/oxy-go
```

> **Go 1.27+** required.

---

## Overview

Oxy is a forward-rendering 3D engine built from scratch in Go. It uses WebGPU for GPU access and GLFW for windowing, with no CGo wrappers beyond those two dependencies. The engine is designed around a modular, interface-first architecture using the option-builder pattern throughout.

### Key Features

- **Forward+ Rendering** — Tiled light culling compute pass followed by a lit forward render pass.
- **Skeletal Animation** — GPU-driven skeletal animation via compute shaders with bone blending, channel interpolation, and indirect draw.
- **Shadow Mapping** — Depth-only shadow passes with PCF sampling and configurable shadow uniforms.
- **Post-Processing** — SSAO, screen-space reflections (SSR), contact shadows, auto-exposure, and bloom.
- **glTF Loader** — Full glTF 2.0 import pipeline: meshes, materials, skeletons, and animations.
- **WGSL Shader Annotations** — A custom pre-processor that embeds resource metadata directly in WGSL source files, enabling declarative GPU resource wiring with zero string-based lookups at runtime. See the [Annotation System Documentation](README_ANNOTATIONS.md).
- **Scene Graph** — Scenes manage cameras, lights, game objects, pipelines, shaders, and bind group providers in a single composable unit.
- **Profiler** — Built-in frame timing profiler for render-frame timing and per-phase metrics.

---

## Architecture

```
engine/
├── camera/          Camera, CameraController, GPU uniform types
├── game_object/     GameObject with transform, model, and animation state
├── light/           Point/directional lights, shadow maps, forward+ tile culling
├── loader/          glTF 2.0 importer (meshes, materials, skeletons, animations)
├── model/           Model, Mesh, GPU vertex types, instance data
├── physics/         GPU-accelerated rigid body physics (DEM)
├── profiler/        Frame timing profiler
├── renderer/
│   ├── animator/    GPU compute animation backends (simple + skeletal)
│   ├── bind_group_provider/  Bind group creation and buffer writes
│   ├── gbuffer/     G-Buffer pre-pass handler and texture resources
│   ├── material/    Material GPU types (overlay, effect params)
│   ├── pipeline/    Render and compute pipeline management
│   ├── postprocessing/  SSAO, SSR, TAA, and composition handlers
│   └── shader/      Shader loading, WGSL parsing, annotation pre-processor
├── scene/           Scene graph, draw calls, compute dispatch, resource wiring
└── window/          GLFW window abstraction

common/              Shared types, math utilities, key codes, frustum culling
```

---

## Quick Start

The repository includes several runnable example scenes in the `examples` directory:

| File               | Description                                              |
| ------------------ | -------------------------------------------------------- |
| `scene.go`         | Basic unlit scene with a rotating cube                   |
| `scene_fox.go`     | Animated fox model with skeletal animation               |
| `scene_lit.go`     | Full forward+ lit scene with shadows and multiple lights |
| `scene_sponza.go`  | Sponza showcase scene with full renderer feature stack   |
| `scene_physics.go` | Physics simulation with rigid bodies and lighting        |
| `scene_collision.go` | Rigid-body collision (dynamic voxel-particle fox vs static mesh-collider platform) combined with CPU bounding-shape collision (box shapes bound to a skinned fox's leg bones vs a platform shape), driven by event-driven scripting hooks with a red contact-tint overlay and a 2-second grounded jump loop |

Run any example with:

```bash
go run examples/scene_lit.go
```

### Minimal Example

```go
package main

import (
    "github.com/Carmen-Shannon/oxy-go/engine"
    "github.com/Carmen-Shannon/oxy-go/engine/window"
)

func main() {
    eng := engine.NewEngine(
        engine.WithProfiling(true), // profiler option
        engine.WithTickRate(60), // engine tick rate in hz
        engine.WithWindow(window.NewWindow(
            window.WithTitle("Oxy Engine"),
            window.WithWidth(1280),
            window.WithHeight(720),
        )),
    )

    eng.SetTickCallback(func(dt float32) {
        // game logic here
    })

    eng.Run()
}
```

---

## Design Principles

### Option-Builder Pattern

All constructors use variadic functional options instead of config structs:

```go
ctrl := camera.NewCameraController(
    camera.WithTarget(0, 0, 0),
    camera.WithRadius(5),
    camera.WithElevation(0.4),
)

cam := camera.NewCamera(
    camera.WithFov(45.0 * (math.Pi / 180.0)),
    camera.WithAspect(16.0 / 9.0),
    camera.WithController(ctrl),
)
```

### Interface-First

Every major system exposes an interface backed by an unexported struct. Compile-time checks enforce implementation compliance:

```go
var _ Renderer = &renderer{}
```

### Shader Annotations

WGSL shaders use `@oxy:` annotations to declare their resource requirements directly in the shader source. The engine's Scene reads these declarations at load time to wire GPU bind groups automatically. See [README_ANNOTATIONS.md](README_ANNOTATIONS.md) for the full specification.

---

## Testing

### Running Tests

Run the full test suite with coverage across the `common` and `engine` packages:

```bash
# Linux / macOS / CI
PKGS=$(go list ./common/... ./engine/... | grep -v '/mocks$' | tr '\n' ',' | sed 's/,$//'); \
go test ./common/... ./engine/... -coverpkg="${PKGS}" -coverprofile="coverage.out"
```

```powershell
# Windows (PowerShell)
$pkgs = (go list ./common/... ./engine/... | Where-Object { $_ -notmatch '/mocks$' }) -join ','; `
go test ./common/... ./engine/... -coverpkg="$pkgs" -coverprofile="coverage.out"
```

Then view the per-function coverage report:

```bash
go tool cover -func="coverage.out"
```

### Generating Mocks

Test mocks are generated with [vektra/mockery](https://github.com/vektra/mockery) (v3.9.2). The configuration lives in [.mockery.yaml](.mockery.yaml) at the project root.

Install mockery:

```bash
go install github.com/vektra/mockery/v3@v3.9.2
```

Then regenerate all mocks from the project root:

```bash
mockery
```

For a clean regeneration that first removes all existing `mocks/` directories (run from the project root):

```powershell
Get-ChildItem -Path . -Directory -Recurse -Filter mocks | Remove-Item -Recurse -Force; mockery
```

```bash
find . -type d -name mocks -prune -exec rm -rf {} + && mockery
```

Mockery reads `.mockery.yaml` automatically and writes generated mocks into each package's own `mocks/` subdirectory (e.g., `engine/mocks/`, `common/mocks/`).

---

## Documentation

The [`engine`](README_ENGINE.md) package is the **main entrypoint** of oxy-go. It represents the highest-level instance of the engine itself — the single object that owns the window, manages scenes by z-index, and drives all render and game logic through its concurrent tick and render loops.

- [Common](README_COMMON.md) — Shared types, math utilities (matrix ops, projection, byte conversions), frustum culling, virtual key codes, and generic helpers.
- [Engine](README_ENGINE.md) — Engine interface, tick/render loops, scene management, profiling, builder options, and shutdown lifecycle.
- [Camera System](README_CAMERA.md) — Camera and CameraController interfaces, builder options, orbit/planar controls, and GPU uniform types.
- [Collision System](README_COLLISION.md) — CPU bounding-shape ("hitbox") overlap detection: sphere and box bounding shapes, per-frame `OverlapEvent` pairs, and opt-in scene wiring.
- [GameObject System](README_GAME_OBJECT.md) — GameObject interface, builder options, transform lifecycle, and light attachment.
- [Light System](README_LIGHT.md) — Light types, Forward+ tile culling, shadow mapping, GPU types, and builder options.
- [Loader System](README_LOADER.md) — Model loading and caching, glTF/GLB support, mesh/material/skeleton/animation extraction, and shader-driven GPU resource initialization.
- [Model System](README_MODEL.md) — Model interface, GPU vertex types, skeleton and animation data structures, import types, and WGSL assets.
- [Physics System](README_PHYSICS.md) — GPU-accelerated rigid body simulation (DEM), particle voxelization, spatial grid collision, fixed-timestep integration, and GPU readback.
- [Renderer System](README_RENDERER.md) — Renderer interface, pipeline cache, frame lifecycle (compute → shadow → render → present), backend types, builder options, and sub-package index.
  - [Animator](README_ANIMATOR.md) — GPU compute animation backends (simple + skeletal), per-instance transform staging, frustum culling, skeletal clip blending, and GPU type definitions.
  - [Bind Group Provider](README_BGP.md) — GPU bind group abstraction, per-entity resource storage (buffers, textures, samplers), batched buffer writes, and release lifecycle.
  - [G-Buffer](README_GBUFFER.md) — G-Buffer handler package for normal/albedo/depth pre-pass textures and geometry-pass resource wiring.
  - [Material](README_MATERIAL.md) — Material interface, surface properties, texture references, GPU uniform types (overlay/effect params), and builder options.
  - [Pipeline](README_PIPELINE.md) — Render and compute pipeline configuration, depth/blend/cull state, shader attachment, and builder options.
  - [Post-Processing](README_POSTPROCESSOR.md) — SSAO, composition (tone mapping, exposure, bloom), SSR, and TAA handlers.
  - [Shader](README_SHADER.md) — WGSL shader loading, annotation pre-processor, bind group layout extraction, vertex layout parsing, and workgroup size resolution.
- [Scene System](README_SCENE.md) — Scene interface, object management, animator pool, lighting/shadow/Forward+ initialization, frame lifecycle, parallel compute prep, and annotation-driven draw calls.
- [Window System](README_WINDOW.md) — GLFW-based windowing, input callbacks, high-DPI handling, WebGPU surface creation, and builder options.
- [Shader Annotation System](README_ANNOTATIONS.md) — Full syntax reference, placement rules, and examples for the `@oxy:include`, `@oxy:group`, and `@oxy:provider` annotations.

---

## License

[MIT](LICENSE)
