// Lit fragment shader — CSM variant (Forward+ Blinn-Phong with cascaded shadow maps)
//
// Uses a dual-cascade shadow map system:
//   - Cascade 0 (inner): fixed-radius sphere centered on the camera providing
//     high-fidelity shadows regardless of zoom level.
//   - Cascade 1 (outer): frustum-fit projection covering the remaining depth
//     range at lower resolution.
//   - Cascade selection uses 3D world-space distance from the camera position
//     to the fragment, compared against csm_data.inner_radius.
//   - Atlas layout: cascade i occupies column i of 2 columns.
//   - Shadow sampling uses hardware depth comparison with PCF (Percentage
//     Closer Filtering) via a 16-tap Poisson disk kernel for soft edges.
//
// Bind group layout:
//   @group(0) camera     — CameraUniform (view_proj + camera_position)
//   @group(2) material   — diffuse texture + sampler, normal map, metallic-roughness map
//   @group(3) lights     — LightHeader + Light array (storage buffer)
//   @group(4) shadow     — CSM depth atlas, spot/point atlas, comparison sampler, CSMData uniform, light shadow entries
//   @group(5) tiles      — TileUniforms + per-tile light counts + per-tile light indices
//   @group(6) ssao       — blurred SSAO occlusion texture + sampler (fallback: 1×1 white); fluid surface gradients storage + params uniform at bindings 2-3; fluid scene color/depth snapshot + refraction params uniform at bindings 4-6
//   @group(4) shadow     — (cont.) contact shadow texture + sampler at bindings 5–6

struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @builtin(front_facing) front_facing: bool,
    @location(0) uv:             vec2<f32>,
    @location(1) world_normal:   vec3<f32>,
    @location(2) color:          vec4<f32>,
    @location(3) world_position: vec3<f32>,
    @location(4) world_tangent:  vec4<f32>,
};

//@oxy:include camera
//@oxy:include light
//@oxy:include light_header
//@oxy:include csm_data
//@oxy:include tile_uniforms
//@oxy:include light_shadow_entry
//@oxy:include fluid_surface_params

struct MaterialParams {
    alpha_cutoff: f32,
    shadow_normal_bias_scale: f32,
    contact_shadow_excluded: f32,
    shadow_normal_bias_floor: f32,
    ssr_excluded: f32,
    fluid_surface: f32,
    fluid_clip_min: f32,
    fluid_clip_max: f32,
    base_color: vec4<f32>,
    metallic: f32,
    roughness: f32,
    use_mr_texture: f32,
}

// ── Bind groups ────────────────────────────────────────────────────
//@oxy:group 0 0 storage_uniform camera camera
//@oxy:provider 2 0 material diffuse_texture
@group(2) @binding(0) var diffuse_texture: texture_2d<f32>;
//@oxy:provider 2 1 material diffuse_sampler
@group(2) @binding(1) var diffuse_sampler: sampler;
//@oxy:provider 2 2 material normal_texture
@group(2) @binding(2) var normal_texture: texture_2d<f32>;
//@oxy:provider 2 3 material normal_sampler
@group(2) @binding(3) var normal_sampler: sampler;
//@oxy:provider 2 4 material metallic_roughness_texture
@group(2) @binding(4) var metallic_roughness_texture: texture_2d<f32>;
//@oxy:provider 2 5 material metallic_roughness_sampler
@group(2) @binding(5) var metallic_roughness_sampler: sampler;
//@oxy:provider 2 6 material material_params
@group(2) @binding(6) var<uniform> material_params: MaterialParams;

//@oxy:group 3 0 storage_uniform light_header light_header
//@oxy:group 3 1 storage_read lights array<light>

//@oxy:provider 4 0 shadow
@group(4) @binding(0) var shadow_texture: texture_depth_2d;
//@oxy:provider 4 1 shadow
@group(4) @binding(1) var shadow_sampler: sampler_comparison;
//@oxy:group 4 2 storage_uniform csm_data csm_data
//@oxy:provider 4 3 shadow spot_shadow_texture
@group(4) @binding(3) var spot_shadow_texture: texture_depth_2d;
//@oxy:group 4 4 storage_read light_shadow_entries array<light_shadow_entry>

//@oxy:group 5 0 storage_uniform tile_uniforms tile_uniforms
//@oxy:provider 5 1 tiles
@group(5) @binding(1) var<storage, read> tile_counts: array<u32>;
@group(5) @binding(2) var<storage, read> tile_indices: array<u32>;

//@oxy:provider 6 0 ssao ssao_texture
@group(6) @binding(0) var ssao_texture: texture_2d<f32>;
//@oxy:provider 6 1 ssao ssao_sampler
@group(6) @binding(1) var ssao_sampler: sampler;
//@oxy:provider 6 2 ssao fluid_surface_gradients
@group(6) @binding(2) var<storage, read> fluid_surface_gradients: array<vec4<f32>>;
//@oxy:provider 6 3 ssao fluid_surface_params
@group(6) @binding(3) var<uniform> fluid_surface_params: FluidSurfaceParams;

@group(6) @binding(4) var fluid_scene_color: texture_2d<f32>;
@group(6) @binding(5) var fluid_scene_depth: texture_depth_2d;

struct FluidRefractionParams {
    inv_view_proj: mat4x4<f32>,
    screen_size: vec2<f32>,
    refraction_strength: f32,
    absorption_strength: f32,
    soft_distance: f32,
    max_thickness: f32,
    enabled: f32,
    min_thickness: f32,
};

@group(6) @binding(6) var<uniform> fluid_refraction_params: FluidRefractionParams;

//@oxy:provider 4 5 shadow contact_shadow_texture
@group(4) @binding(5) var contact_shadow_texture: texture_2d<f32>;
//@oxy:provider 4 6 shadow contact_shadow_sampler
@group(4) @binding(6) var contact_shadow_sampler: sampler;

// ── Constants ──────────────────────────────────────────────────────
//@oxy:inject LIGHT_TYPE_DIRECTIONAL u32 light_type_directional
//@oxy:inject LIGHT_TYPE_POINT u32 light_type_point
//@oxy:inject LIGHT_TYPE_SPOT u32 light_type_spot
//@oxy:inject TILE_SIZE u32 tile_size
const SPECULAR_AA_STRENGTH: f32 = 0.25;
const FLUID_F0: f32 = 0.02;
const FLUID_ABSORPTION: vec3<f32> = vec3<f32>(0.35, 0.12, 0.06);
const FLUID_IOR: f32 = 1.333;
const FLUID_REFRACTION_ABSORPTION: vec3<f32> = vec3<f32>(0.45, 0.18, 0.09);
const FAR_SHORE_FADE_DISTANCE: f32 = 0.6;

fn fluid_gradient_node(gx: i32, gy: i32, gz: i32, nx: i32, ny: i32, nz: i32) -> vec3<f32> {
    let cx = clamp(gx, 0, nx - 1);
    let cy = clamp(gy, 0, ny - 1);
    let cz = clamp(gz, 0, nz - 1);
    let idx = u32(cx + cy * nx + cz * nx * ny);
    return fluid_surface_gradients[idx].xyz;
}

fn fluid_catmull_weights(t: f32) -> array<f32, 4> {
    let t2 = t * t;
    let t3 = t2 * t;
    return array<f32, 4>(
        -0.5 * t3 + t2 - 0.5 * t,
         1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
         0.5 * t3 - 0.5 * t2,
    );
}

fn fluid_smooth_normal(world_pos: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let cell = max(fluid_surface_params.origin.w, 1e-6);
    let dims = vec3<i32>(
        i32(fluid_surface_params.dims.x),
        i32(fluid_surface_params.dims.y),
        i32(fluid_surface_params.dims.z),
    );
    let grid = (world_pos - fluid_surface_params.origin.xyz) / cell;

    // Outside the surface grid domain, keep the interpolated vertex normal.
    if (grid.x < -1.0 || grid.y < -1.0 || grid.z < -1.0 ||
        grid.x > f32(dims.x) + 1.0 || grid.y > f32(dims.y) + 1.0 || grid.z > f32(dims.z) + 1.0) {
        return fallback;
    }

    let clamped_grid = clamp(grid, vec3<f32>(0.0), vec3<f32>(f32(dims.x), f32(dims.y), f32(dims.z)));
    let base = min(
        vec3<i32>(floor(clamped_grid)),
        max(dims - vec3<i32>(1, 1, 1), vec3<i32>(0, 0, 0)),
    );
    let t = clamped_grid - vec3<f32>(base);

    let wx = fluid_catmull_weights(t.x);
    let wy = fluid_catmull_weights(t.y);
    let wz = fluid_catmull_weights(t.z);

    let nx = dims.x + 1;
    let ny = dims.y + 1;
    let nz = dims.z + 1;

    var sum = vec3<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        for (var j = 0; j < 4; j++) {
            for (var i = 0; i < 4; i++) {
                let g = fluid_gradient_node(base.x + i - 1, base.y + j - 1, base.z + k - 1, nx, ny, nz);
                sum += g * (wx[i] * wy[j] * wz[k]);
            }
        }
    }

    let gl = length(sum);
    if (gl > 1e-8) {
        return -sum / gl;
    }
    return fallback;
}

// ── Attenuation ────────────────────────────────────────────────────
fn attenuation(distance: f32, light_range: f32) -> f32 {
    if light_range <= 0.0 {
        return 0.0;
    }
    let ratio = saturate(distance / light_range);
    let window = pow(saturate(1.0 - pow(ratio, 4.0)), 2.0);
    let norm_d2 = ratio * ratio;
    return window / (norm_d2 + 1.0);
}

// ── Spot cone falloff ──────────────────────────────────────────────
fn spot_falloff(cos_angle: f32, inner_cone: f32, outer_cone: f32) -> f32 {
    return saturate((cos_angle - outer_cone) / max(inner_cone - outer_cone, 0.0001));
}

// PCF Poisson disk offsets — 16-tap with good distribution for shadow PCF.
//@oxy:inject PCF_SAMPLES u32 pcf_samples
//@oxy:inject PCF_SAMPLES_SPOT u32 pcf_samples_spot
var<private> POISSON_DISK: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.94201624, -0.39906216),
    vec2<f32>( 0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870),
    vec2<f32>( 0.34495938,  0.29387760),
    vec2<f32>(-0.91588581,  0.45771432),
    vec2<f32>(-0.81544232, -0.87912464),
    vec2<f32>(-0.38277543,  0.27676845),
    vec2<f32>( 0.97484398,  0.75648379),
    vec2<f32>( 0.44323325, -0.97511554),
    vec2<f32>( 0.53742981, -0.47373420),
    vec2<f32>(-0.26496911, -0.41893023),
    vec2<f32>( 0.79197514,  0.19090188),
    vec2<f32>(-0.24188840,  0.99706507),
    vec2<f32>(-0.81409955,  0.91437590),
    vec2<f32>( 0.19984126,  0.78641367),
    vec2<f32>( 0.14383161, -0.14100790),
);

// sample_single_cascade projects offset_pos into cascade idx and returns the
// PCF shadow factor. Returns 1.0 (fully lit) if the point falls outside the
// cascade's ortho frustum or depth range.
fn sample_single_cascade(idx: u32, offset_pos: vec3<f32>) -> f32 {
    let c = csm_data.cascades[idx];

    let clip     = c.light_vp * vec4<f32>(offset_pos, 1.0);
    let ndc      = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);

    if local_uv.x < 0.0 || local_uv.x > 1.0 ||
       local_uv.y < 0.0 || local_uv.y > 1.0 {
        return 1.0;
    }

    // Projective depth for comparison against the hardware depth buffer.
    // The depth buffer stores clip.z/clip.w values written by the shadow pass.
    let ref_depth = saturate(ndc.z);

    // PCF: Poisson disk sampling with configurable radius.
    // Offsets are applied in cascade-local UV space (where texel_size is correct),
    // then each sample point is converted to atlas UV individually to avoid 2:1
    // horizontal asymmetry and cross-cascade bleeding.
    let depth_range = c.shadow_far - c.shadow_near;
    let ndc_bias = csm_data.bias / depth_range;
    let texel_scale = csm_data.texel_size * csm_data.pcf_radius;
    var shadow = 0.0;
    for (var i = 0u; i < PCF_SAMPLES; i = i + 1u) {
        let offset = POISSON_DISK[i] * texel_scale;
        let sample_uv = local_uv + offset;
        let sample_atlas_u = (sample_uv.x + f32(idx)) / 2.0;
        shadow += textureSampleCompareLevel(
            shadow_texture, shadow_sampler,
            vec2<f32>(sample_atlas_u, sample_uv.y),
            ref_depth - ndc_bias,
        );
    }
    shadow /= f32(PCF_SAMPLES);

    return shadow;
}

fn sample_shadow_csm(world_pos: vec3<f32>, normal: vec3<f32>, light_dir: vec3<f32>,
                     camera_depth: f32, bias_scale: f32, bias_floor: f32) -> f32 {
    // Select cascade based on 3D world-space distance from camera.
    let dist = length(world_pos - camera.camera_position);

    var cascade_idx: u32 = 1u;
    if dist < csm_data.inner_radius {
        cascade_idx = 0u;
    }

    let c          = csm_data.cascades[cascade_idx];
    let n_dot_l    = dot(normal, -light_dir);
    let offset_pos = world_pos + normal * (c.normal_bias * bias_scale * max(1.0 - n_dot_l, bias_floor));

    var shadow = sample_single_cascade(cascade_idx, offset_pos);

    // Smooth blend from cascade 0 to cascade 1 over the final 15% of the
    // inner radius, eliminating hard transition lines.
    if cascade_idx == 0u {
        let blend_start = csm_data.inner_radius * 0.85;
        if dist > blend_start {
            let blend_factor = saturate((dist - blend_start) / (csm_data.inner_radius - blend_start));
            let next_c      = csm_data.cascades[1u];
            let next_offset = world_pos + normal * (next_c.normal_bias * bias_scale * max(1.0 - n_dot_l, bias_floor));
            let shadow_next = sample_single_cascade(1u, next_offset);
            shadow = mix(shadow, shadow_next, blend_factor);
        }
    }

    // Distance fade: blend shadow to 1.0 (fully lit) over the last 10% of max distance.
    if csm_data.shadow_max_distance > 0.0 {
        let fade_start = csm_data.shadow_max_distance * 0.9;
        let fade = saturate((camera_depth - fade_start) / (csm_data.shadow_max_distance - fade_start));
        shadow = mix(shadow, 1.0, fade);
    }

    return shadow;
}

// sample_shadow_spot projects the fragment into the spot light's shadow map and
// returns the PCF shadow factor (0.0 = fully shadowed, 1.0 = fully lit).
fn sample_shadow_spot(frag_pos: vec3<f32>, entry: LightShadowEntry, normal: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    let light_clip = entry.light_vp * vec4<f32>(frag_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;

    // NDC → tile-local UV. WebGPU: y=-1 at bottom, UV y=0 at top.
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));

    // Outside light frustum → fully lit.
    if (local_uv.x < 0.0 || local_uv.x > 1.0 ||
        local_uv.y < 0.0 || local_uv.y > 1.0 ||
        ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    let NdotL = max(dot(normal, light_dir), 0.0);
    let ref_depth = ndc.z - entry.bias * (1.0 + 1.0 * (1.0 - NdotL));

    // Tile pixel width from atlas rect: atlas_width_px * atlas_rect.z.
    let atlas_w = f32(textureDimensions(spot_shadow_texture).x);
    let tile_pixels = atlas_w * entry.atlas_rect.z;
    let texel_size = 1.0 / tile_pixels;

    // PCF in tile-local UV space, then convert each sample to atlas UV.
    let pcf_scale = texel_size * 1.5;
    var shadow = 0.0;
    for (var i = 0u; i < PCF_SAMPLES_SPOT; i = i + 1u) {
        let offset = POISSON_DISK[i] * pcf_scale;
        let sample_local = clamp(local_uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
        let atlas_uv = vec2<f32>(
            entry.atlas_rect.x + sample_local.x * entry.atlas_rect.z,
            entry.atlas_rect.y + sample_local.y * entry.atlas_rect.w,
        );
        shadow += textureSampleCompareLevel(
            spot_shadow_texture, shadow_sampler,
            atlas_uv,
            ref_depth,
        );
    }
    shadow /= f32(PCF_SAMPLES_SPOT);

    return shadow;
}

fn sample_shadow_point(frag_pos: vec3<f32>, light_pos: vec3<f32>, shadow_index: u32, normal: vec3<f32>) -> f32 {
    let dir = frag_pos - light_pos;
    let abs_dir = abs(dir);

    // Select cube face by dominant axis.
    var face_index: u32;
    if abs_dir.x >= abs_dir.y && abs_dir.x >= abs_dir.z {
        if dir.x >= 0.0 { face_index = 0u; } else { face_index = 1u; } // +X / -X
    } else if abs_dir.y >= abs_dir.x && abs_dir.y >= abs_dir.z {
        if dir.y >= 0.0 { face_index = 2u; } else { face_index = 3u; } // +Y / -Y
    } else {
        if dir.z >= 0.0 { face_index = 4u; } else { face_index = 5u; } // +Z / -Z
    }

    let entry = light_shadow_entries[shadow_index + face_index];
    let point_light_dir = normalize(light_pos - frag_pos);
    return sample_shadow_spot(frag_pos, entry, normal, point_light_dir);
}

// ── PBR BRDF ───────────────────────────────────────────────────────
const PI: f32 = 3.14159265359;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a  = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(saturate(1.0 - cos_theta), 5.0);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    return n_dot_v / (n_dot_v * (1.0 - k) + k);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

// ── Per-light contribution ─────────────────────────────────────────
fn evaluate_light(
    light: Light,
    surface_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    roughness: f32,
    metallic: f32,
    albedo: vec3<f32>,
) -> vec3<f32> {
    var light_dir: vec3<f32>;
    var atten: f32 = 1.0;

    switch light.light_type {
        case LIGHT_TYPE_DIRECTIONAL: {
            light_dir = normalize(-light.direction);
        }
        case LIGHT_TYPE_POINT: {
            let to_light = light.position - surface_pos;
            let dist = length(to_light);
            light_dir = to_light / max(dist, 0.0001);
            atten = attenuation(dist, light.light_range);
        }
        case LIGHT_TYPE_SPOT: {
            let to_light = light.position - surface_pos;
            let dist = length(to_light);
            light_dir = to_light / max(dist, 0.0001);
            atten = attenuation(dist, light.light_range);

            let cos_angle = dot(-light_dir, normalize(light.direction));
            atten *= spot_falloff(cos_angle, light.inner_cone, light.outer_cone);
        }
        default: {
            return vec3<f32>(0.0);
        }
    }

    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }

    let half_dir = normalize(light_dir + view_dir);
    let n_dot_h = max(dot(normal, half_dir), 0.0);
    let n_dot_v = max(dot(normal, view_dir), 0.001);
    let h_dot_v = max(dot(half_dir, view_dir), 0.0);

    // F0: 0.04 for dielectrics, albedo for metals.
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    let D = distribution_ggx(n_dot_h, roughness);
    let F = fresnel_schlick(h_dot_v, f0);
    let G = geometry_smith(n_dot_v, n_dot_l, roughness);

    // Specular: Cook-Torrance
    let specular = (D * G) * F / (4.0 * n_dot_v * n_dot_l);

    // Diffuse: energy-conserving Lambertian
    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    let diffuse = kD * albedo / PI;

    let radiance = light.color * light.intensity * atten;
    return (diffuse + specular) * radiance * n_dot_l;
}

// ── Entry point ────────────────────────────────────────────────────
@fragment
fn fs_main(in: FragmentInput) -> @location(0) vec4<f32> {
    let tex_color = textureSample(diffuse_texture, diffuse_sampler, in.uv);

    let normal_sample = textureSample(normal_texture, normal_sampler, in.uv).rgb;
    let mapped_normal = normal_sample * 2.0 - 1.0;
    let mapped_normal_dx = dpdx(mapped_normal);
    let mapped_normal_dy = dpdy(mapped_normal);
    let normal_variance = max(dot(mapped_normal_dx, mapped_normal_dx), dot(mapped_normal_dy, mapped_normal_dy));

    if (tex_color.a * material_params.base_color.a < material_params.alpha_cutoff) {
        discard;
    }

    let albedo = tex_color.rgb * in.color.rgb * material_params.base_color.rgb;

    var N = normalize(in.world_normal);
    if !in.front_facing {
        N = -N;
    }
    let T = normalize(in.world_tangent.xyz);
    let B = cross(N, T) * in.world_tangent.w;
    let TBN = mat3x3<f32>(T, B, N);
    var normal = normalize(TBN * mapped_normal);

    // Fluid material opts into per-pixel smooth normals via the FluidSurface
    // flag. Local PBF fluid (0.5 <= fluid_surface < 2.5) samples the surface
    // gradient field for a smooth per-pixel normal; far-field water (>= 2.5)
    // keeps the interpolated vertex normal and only applies front-face handling.
    var fluid_normal_variance: f32 = 0.0;
    if (material_params.fluid_surface >= 0.5 && material_params.fluid_surface < 2.5) {
        normal = fluid_smooth_normal(in.world_position, normal);
        if !in.front_facing {
            normal = -normal;
        }
        N = normal;
        let fluid_normal_dx = dpdx(normal);
        let fluid_normal_dy = dpdy(normal);
        fluid_normal_variance = max(dot(fluid_normal_dx, fluid_normal_dx),
                                    dot(fluid_normal_dy, fluid_normal_dy));
    }

    let mr_sample = textureSample(metallic_roughness_texture, metallic_roughness_sampler, in.uv);
    let base_roughness = select(material_params.roughness,
        mr_sample.g * material_params.roughness, material_params.use_mr_texture >= 0.5);
    let roughness = saturate(sqrt(base_roughness * base_roughness
        + (normal_variance + fluid_normal_variance) * SPECULAR_AA_STRENGTH));
    let metallic = saturate(select(material_params.metallic,
        mr_sample.b * material_params.metallic, material_params.use_mr_texture >= 0.5));

    let view_dir = normalize(camera.camera_position - in.world_position);

    // Camera-space depth for CSM cascade selection.
    let cam_depth = -( camera.view * vec4<f32>(in.world_position, 1.0) ).z;

    // ── Forward+ tiled light loop ──────────────────────────────────
    let frag_coord = vec2<u32>(in.position.xy);
    let tile_x = frag_coord.x / TILE_SIZE;
    let tile_y = frag_coord.y / TILE_SIZE;
    let tile_index = tile_y * tile_uniforms.tile_count_x + tile_x;

    let num_tile_lights = tile_counts[tile_index];
    let tile_base = tile_index * tile_uniforms.max_lights_per_tile;

    // Sample screen-space ambient occlusion from the blurred SSAO texture.
    let screen_uv = in.position.xy / vec2<f32>(f32(tile_uniforms.screen_width), f32(tile_uniforms.screen_height));
    let contact_shadow = textureSample(contact_shadow_texture, contact_shadow_sampler, screen_uv).r;
    let ao = textureSample(ssao_texture, ssao_sampler, screen_uv).r;
    let shadow_bias_scale = select(1.0, material_params.shadow_normal_bias_scale,
                                   material_params.shadow_normal_bias_scale > 0.0);
    let shadow_bias_floor = max(material_params.shadow_normal_bias_floor, 0.0);
    let contact_shadow_factor = select(1.0, contact_shadow,
                                       material_params.contact_shadow_excluded < 0.5);

    var total_light = albedo * (light_header.ambient_color * ao);
    for (var i = 0u; i < num_tile_lights; i++) {
        let light_idx = tile_indices[tile_base + i];
        let light = lights[light_idx];

        var contribution = evaluate_light(light, in.world_position, normal, view_dir, roughness, metallic, albedo);
        if (all(contribution < vec3<f32>(0.001))) { continue; }

        if light.light_type == LIGHT_TYPE_DIRECTIONAL && light.casts_shadows == 1u {
            contribution *= sample_shadow_csm(in.world_position, N, light.direction, cam_depth, shadow_bias_scale, shadow_bias_floor);
            contribution *= contact_shadow_factor;
        }

        if light.light_type == LIGHT_TYPE_SPOT && light.shadow_index != 0xFFFFFFFFu {
            let entry = light_shadow_entries[light.shadow_index];
            let spot_light_dir = normalize(light.position - in.world_position);
            contribution *= sample_shadow_spot(in.world_position, entry, N, spot_light_dir);
        }

        if light.light_type == LIGHT_TYPE_POINT && light.shadow_index != 0xFFFFFFFFu {
            contribution *= sample_shadow_point(in.world_position, light.position, light.shadow_index, N);
        }

        total_light += contribution;
    }

    if (material_params.fluid_surface >= 0.5) {
        // Local clip bounds apply only to local PBF fluid; far-field water is
        // never globally clipped by local wave-level splits.
        let is_local_fluid = material_params.fluid_surface < 2.5;
        if (is_local_fluid && (in.world_position.y < material_params.fluid_clip_min ||
            in.world_position.y >= material_params.fluid_clip_max)) {
            discard;
        }
        let n_dot_v = saturate(dot(normal, view_dir));
        let fresnel = FLUID_F0 + (1.0 - FLUID_F0) * pow(1.0 - n_dot_v, 5.0);
        var surface_tint: vec3<f32>;
        var base_opacity: f32;
        if (is_local_fluid) {
            surface_tint = fluid_surface_params.color.rgb;
            base_opacity = clamp(fluid_surface_params.color.a, 0.0, 1.0);
        } else {
            surface_tint = in.color.rgb;
            base_opacity = clamp(in.color.a, 0.0, 1.0);
            if (base_opacity <= 0.001) {
                discard;
            }
        }

        // Far water fades toward the opaque scene near the shoreline. Where the
        // background geometry is close to the surface in world space, the water
        // column is thin, so base_opacity rolls off smoothly over a short
        // distance and the distant water melds into the beach without a hard
        // alpha edge. Local PBF fluid handles its own shoreline and is skipped.
        if (!is_local_fluid && fluid_refraction_params.enabled >= 0.5) {
            let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0),
                           vec2<i32>(textureDimensions(fluid_scene_depth)) - vec2<i32>(1));
            let base_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / fluid_refraction_params.screen_size;
            let bg_depth = textureLoad(fluid_scene_depth, px, 0);
            if (bg_depth < 0.99999) {
                let ndc = vec4<f32>(base_uv.x * 2.0 - 1.0, 1.0 - base_uv.y * 2.0, bg_depth, 1.0);
                let bg_clip = fluid_refraction_params.inv_view_proj * ndc;
                let bg_world = bg_clip.xyz / bg_clip.w;
                let shore_dist = length(bg_world - in.world_position);
                base_opacity *= smoothstep(0.0, FAR_SHORE_FADE_DISTANCE, shore_dist);
                if (base_opacity <= 0.001) {
                    discard;
                }
            }
        }
        let path_scale = 1.0 + (1.0 - n_dot_v) * 2.0;
        let transmittance = exp(-FLUID_ABSORPTION * path_scale);
        let fluid_color = total_light * transmittance;
        let fresnel_weight = saturate(fresnel * 1.6);
        var fluid_alpha: f32;
        if (is_local_fluid) {
            fluid_alpha = clamp(mix(base_opacity, 1.0, fresnel_weight), 0.0, 1.0);
        } else {
            fluid_alpha = clamp(base_opacity * (1.0 + fresnel_weight * 1.25), 0.0, 1.0);
        }

        // Pool-layer and airborne fragments composite against the opaque HDR
        // snapshot using screen-space refraction and depth-based absorption.
        if (fluid_refraction_params.enabled >= 0.5) {
            let px = clamp(vec2<i32>(in.position.xy), vec2<i32>(0),
                           vec2<i32>(textureDimensions(fluid_scene_color)) - vec2<i32>(1));
            let base_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / fluid_refraction_params.screen_size;

            let bg_depth = textureLoad(fluid_scene_depth, px, 0);

            var thickness = fluid_refraction_params.max_thickness;
            var intersection = 1.0;
            if (bg_depth < 0.99999) {
                let ndc = vec4<f32>(base_uv.x * 2.0 - 1.0, 1.0 - base_uv.y * 2.0, bg_depth, 1.0);
                let bg_clip = fluid_refraction_params.inv_view_proj * ndc;
                let bg_world = bg_clip.xyz / bg_clip.w;
                let dist = length(bg_world - in.world_position);
                thickness = clamp(dist, max(fluid_refraction_params.min_thickness, 0.0), fluid_refraction_params.max_thickness);
                intersection = smoothstep(0.0, max(fluid_refraction_params.soft_distance, 1e-4), dist);
            }

            let incident = normalize(in.world_position - camera.camera_position);
            var refr_dir = refract(incident, normal, 1.0 / FLUID_IOR);
            if (dot(refr_dir, refr_dir) < 1e-6) {
                refr_dir = incident;
            }

            let probe_world = in.world_position + refr_dir *
                clamp(thickness * 0.5, 0.1, 1.5) * mix(0.25, 1.0, intersection);
            let clip = camera.view_proj * vec4<f32>(probe_world, 1.0);
            var probe_uv = base_uv;
            if (clip.w > 1e-5) {
                probe_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            }

            var offset = (probe_uv - base_uv) * fluid_refraction_params.refraction_strength * intersection;
            let offset_len = length(offset);
            if (offset_len > 0.03) {
                offset = offset / offset_len * 0.03;
            }
            let refr_uv = clamp(base_uv + offset, vec2<f32>(0.001), vec2<f32>(0.999));

            let bg_color = textureSampleLevel(fluid_scene_color, ssao_sampler, refr_uv, 0.0).rgb;
            let dst_color = textureSampleLevel(fluid_scene_color, ssao_sampler, base_uv, 0.0).rgb;

            let depth_transmittance = exp(-FLUID_REFRACTION_ABSORPTION *
                fluid_refraction_params.absorption_strength * thickness);

            // Flatten the refracted background's brightness into a consistent
            // water-tinted color so bright walls/floor behind shallow or sloped
            // fluid cannot wash the surface lighter.
            let bg_luma = clamp(dot(bg_color, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
            let refracted_tint = surface_tint * (0.50 + 0.20 * bg_luma);
            let refracted_bg = refracted_tint * depth_transmittance;

            let soft_alpha = fluid_alpha;
            let background_weight = (1.0 - soft_alpha) * 0.6;

            // The pool blends SrcAlpha/OneMinusSrcAlpha over the opaque snapshot
            // (dst_color at base_uv), so solve for the source color to produce
            // the desired composite P = src * out_alpha + dst * (1 - out_alpha).
            let refracted_P = fluid_color * (1.0 - background_weight) + refracted_bg * background_weight;
            // In the far-water shoreline fade, low opacity cannot reproduce a
            // fully tinted inverse-alpha color without negative source values.
            // Blend to a direct alpha composite there; open water retains the
            // refraction composite, and local fluid always uses it.
            let direct_P = mix(dst_color, fluid_color, soft_alpha);
            let refraction_weight = select(smoothstep(0.55, 0.80, soft_alpha), 1.0, is_local_fluid);
            let P = mix(direct_P, refracted_P, refraction_weight);
            // Local fluid keeps a higher minimum alpha for its opaque scene
            // composite; far water uses a lower floor so the shoreline fade
            // stays smooth instead of snapping to the refraction minimum.
            let out_alpha = select(max(soft_alpha, 0.01), max(soft_alpha, 0.08), is_local_fluid);
            let src = max((P - dst_color * (1.0 - out_alpha)) / out_alpha, vec3<f32>(0.0));
            return vec4<f32>(src, out_alpha);
        }
        return vec4<f32>(fluid_color, fluid_alpha);
    }
    return vec4<f32>(total_light, tex_color.a);
}
