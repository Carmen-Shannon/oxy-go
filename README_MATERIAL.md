# Material

The `engine/renderer/material` package defines the render material abstraction for the oxy-go engine. A material encapsulates surface properties (color, metallic, roughness), texture references (diffuse, normal, metallic-roughness), and GPU resource bindings (pipeline key, bind group provider) needed for draw calls. Materials are created at model load time by the Loader and wired to GPU resources during the scene initialization phase.

**Package path:** `github.com/Carmen-Shannon/oxy-go/engine/renderer/material`

---

## Architecture

```
Material (public interface)
 └─ material (unexported struct in material_impl.go, implements Material)
```

The package follows the standard oxy-go 3-file layout: the public `Material` interface with its exported forwarding implementations in `material.go`, an unexported `material` struct holding fields in `material_impl.go`, and all builder functions in `material_builder.go`.

---

## Material Interface

### Surface Properties

Scalar surface properties (base color, metallic, roughness, alpha cutoff) are set at creation time via builder options and may be updated live through the setters. `SetBaseColor` copies the supplied array; `SetMetallic`, `SetRoughness`, and `SetAlphaCutoff` clamp their values to `[0,1]` (NaN maps to 0). Texture references (diffuse, normal, metallic-roughness) are set at construction time via builder options and may be replaced live through `SetDiffuseTexture`, `SetNormalTexture`, and `SetMetallicRoughnessTexture`; a nil texture selects the scene's fallback texture. Texture setters update CPU-side state only and require `Scene.UpdateMaterialTextures(mat)` to upload/rebuild the GPU bindings.

| Method                                               | Description                                                      |
| ---------------------------------------------------- | ---------------------------------------------------------------- |
| `Name() string`                                      | Material identifier (from glTF or manually assigned)             |
| `BaseColor() [4]float32`                             | Albedo/diffuse RGBA color (default `{1,1,1,1}`)                  |
| `SetBaseColor(color [4]float32)`                     | Updates the base color; the supplied array is copied             |
| `Metallic() float32`                                 | Metallic factor: `0.0` = dielectric, `1.0` = metal (default 0)   |
| `SetMetallic(metallic float32)`                      | Updates the metallic factor, clamped to `[0,1]` (NaN → 0)        |
| `Roughness() float32`                                | Roughness factor: `0.0` = smooth, `1.0` = rough (default 1)      |
| `SetRoughness(roughness float32)`                    | Updates the roughness factor, clamped to `[0,1]` (NaN → 0)       |
| `AlphaCutoff() float32`                              | Alpha discard threshold (`0.0`–`1.0`), used in MASK alpha mode   |
| `SetAlphaCutoff(cutoff float32)`                     | Updates the alpha discard threshold, clamped to `[0,1]` (NaN → 0) |
| `DiffuseTexture() *common.ImportedTexture`           | Diffuse/albedo texture reference, or nil                         |
| `SetDiffuseTexture(tex *common.ImportedTexture)`     | Replaces the diffuse texture; nil selects the fallback           |
| `NormalTexture() *common.ImportedTexture`            | Normal map texture reference, or nil                             |
| `SetNormalTexture(tex *common.ImportedTexture)`      | Replaces the normal texture; nil selects the fallback            |
| `MetallicRoughnessTexture() *common.ImportedTexture` | Metallic-roughness map reference, or nil                         |
| `SetMetallicRoughnessTexture(tex *common.ImportedTexture)` | Replaces the MR texture; nil selects the fallback          |

### Mutable GPU Bindings

Set during the scene's GPU-init phase after construction.

| Method                                                                   | Description                                             |
| ------------------------------------------------------------------------ | ------------------------------------------------------- |
| `PipelineKey() string`                                                   | Key identifying the render pipeline this material uses  |
| `BindGroupProvider() bind_group_provider.BindGroupProvider`              | Bind group provider holding GPU resources               |
| `SetPipelineKey(key string)`                                             | Updates the pipeline key                                |
| `SetBindGroupProvider(provider bind_group_provider.BindGroupProvider)`   | Updates the bind group provider                         |
| `Provider(group int) bind_group_provider.BindGroupProvider`              | Per-group bind group provider lookup                    |
| `SetProvider(group int, provider bind_group_provider.BindGroupProvider)` | Sets the bind group provider for a specific group index |
| `PipelineConfig() pipelineconfig.PipelineConfig`                        | Pipeline configuration, or the zero value when unset   |

### Material Params Target

The `Material` interface directly includes the params-uniform write methods, which let the scene stage GPU writes for the `GPUMaterialParams` uniform buffer:

| Method                                                                      | Description                                                                                                                                                                                                                |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `InitializeParamsTarget(provider, binding) bind_group_provider.BufferWrite` | Records the `GPUMaterialParams` uniform target (provider + binding) and returns the full initial 64-byte write for the material's current scalar properties.                                                               |
| `ParamsWrites() []bind_group_provider.BufferWrite`                          | Returns three partial writes: alpha cutoff at offset 0, base color + metallic + roughness at offset 32, and `UseMRTexture` at offset 56 (1 when `MetallicRoughnessTexture` is non-nil, else 0). Preserves renderer flags at offsets 4–31. Returns nil when no params target is recorded. `Scene.UpdateMaterialTextures` uses it after rebuilding bind groups. |

Live scalar updates are applied through `Scene.UpdateMaterial(mat)`, which calls `ParamsWrites` and uploads the resulting writes via the renderer.

### Live Texture Refresh

`Scene.UpdateMaterialTextures(mat)` refreshes the texture bindings of a material at runtime. It pre-decodes each non-nil material texture before mutating any GPU state, rebuilds the texture/sampler bindings and bind groups in place for every material group, and releases the old bind group, texture views, and samplers on success. Params buffers and renderer flags are preserved, and the same provider objects are reused so forward draw caches remain valid. It must be called at a frame boundary.

### G-Buffer Excluded

`GBufferExcluded()` reports and `SetGBufferExcluded(excluded bool)` controls whether the scene's `PrepareGBuffer` pre-pass skips this material. Excluded materials are skipped before any G-Buffer bind-group work, so they never bind into the fixed `gbuffer_static` / `gbuffer_skinned` pipeline layouts.

The flag exists for materials with a non-standard group-2 bind group layout — overlay/decal shaders that bind a uniform at group 2 instead of the surface textures. The G-Buffer pipelines require the standard 7-entry material layout, so binding such a material previously failed pipeline validation. Mark those materials excluded (or pass `WithGBufferExcluded(true)` at construction) and render them only in the main draw pass.

`Material.Snapshot()` includes the state under the `"gbufferExcluded"` key.

---

## Builder Options

The `NewMaterial` constructor accepts variadic `MaterialBuilderOption` functions:

| Option                              | Description                                     |
| ----------------------------------- | ----------------------------------------------- |
| `WithName(name)`                    | Sets the material identifier                    |
| `WithBaseColor(color)`              | Sets the albedo/diffuse RGBA color              |
| `WithMetallic(metallic)`            | Sets the metallic factor                        |
| `WithRoughness(roughness)`          | Sets the roughness factor                       |
| `WithDiffuseTexture(tex)`           | Sets the diffuse/albedo texture reference       |
| `WithNormalTexture(tex)`            | Sets the normal map texture reference           |
| `WithMetallicRoughnessTexture(tex)` | Sets the metallic-roughness texture reference   |
| `WithPipelineKey(key)`              | Sets the render pipeline key                    |
| `WithBindGroupProvider(provider)`   | Sets the bind group provider                    |
| `WithAlphaCutoff(cutoff)`           | Sets the alpha discard threshold                |
| `WithGBufferExcluded(excluded)`      | Excludes the material from the G-Buffer pre-pass (see [G-Buffer Excluded](#g-buffer-excluded)) |
| `WithPipelineOptions(opts ...pipelineconfig.Option)` | Sets the typed pipeline configuration (render state, shaders, etc.) |

---

## Constructor

```go
func NewMaterial(options ...MaterialBuilderOption) Material
```

Creates a new `Material` with sensible defaults: white base color `{1,1,1,1}`, metallic `0.0`, roughness `1.0`, alpha cutoff `0.01`, and an empty `providers` map. Builder options are applied after defaults.

---

## GPU Types

The package defines three GPU-aligned uniform structs for fragment shader parameters:

| Type                | Size | WGSL Asset            | Description                                                                                                        |
| ------------------- | ---- | --------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `GPUMaterialParams` | 64 B | —                     | Per-material uniform: alpha cutoff + shadow/SSR/fluid flags (offsets 0–28), base color, metallic, roughness, MR texture flag |
| `GPUOverlayParams`  | 16 B | `overlay-params.wgsl` | RGBA overlay color written to all fragments                                                                        |
| `GPUEffectParams`   | 16 B | `effect-params.wgsl`  | RGB tint color + alpha blend intensity for textures                                                                |

Each type implements `Size() int` and `Marshal() []byte` for GPU buffer upload.

`GPUMaterialParams` lays out as: alpha cutoff at offset 0, shadow/SSR/fluid flags at offsets 4–28, `BaseColor` at 32, `Metallic` at 48, `Roughness` at 52, and `UseMRTexture` at 56. In the WGSL material params, `BaseColor` multiplies the diffuse/vertex color, alpha cutoff uses `diffuse alpha * base alpha`, and the `Metallic`/`Roughness` factors multiply the sampled MR texture when `UseMRTexture >= 0.5` or are used directly otherwise.

The package also exports the embedded WGSL source strings for each type:

| Variable                 | Description                              |
| ------------------------ | ---------------------------------------- |
| `GPUOverlayParamsSource` | Embedded WGSL source for `OverlayParams` |
| `GPUEffectParamsSource`  | Embedded WGSL source for `EffectParams`  |

---

## Files

| File                  | Purpose                                                             |
| --------------------- | ------------------------------------------------------------------- |
| `material.go`         | `Material` interface and exported forwarding method implementations                              |
| `material_impl.go`    | Unexported `material` struct and internal field definitions                                      |
| `material_builder.go` | `MaterialBuilderOption` type and 12 builder functions                                            |
| `gpu_types.go`        | `GPUMaterialParams`, `GPUOverlayParams`, `GPUEffectParams` with Size/Marshal + WGSL              |

### Assets

| File                  | Description                                |
| --------------------- | ------------------------------------------ |
| `overlay-params.wgsl` | WGSL `OverlayParams` struct (16 B, 1 vec4) |
| `effect-params.wgsl`  | WGSL `EffectParams` struct (16 B, 1 vec4)  |
