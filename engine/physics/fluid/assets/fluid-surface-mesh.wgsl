// Surface Mesh — Stage 2 of GPU fluid surface extraction
//
// Runs one invocation per surface-grid cell. Samples the trilinear density
// field, classifies the cell's eight corners against the surface threshold, and
// emits marching-tetrahedra triangles (with edge crossings root-solved against
// the trilinear density field) into the surface vertex buffer. The mesh stage
// classifies cells against the smoothed density field for geometry (the raw
// field is no longer blended in), while vertex normals are trilinearly
// interpolated from the per-node gradient field built by the surface_gradient
// stage, so the normal field is continuous across cell boundaries.
//
// When the surface wave overlay is active, each displaced triangle is split
// into two draw buckets so the two-pass transparent forward draw never
// re-processes vertices: bucket 0 (pool) grows forward from vertex index 0 and
// bucket 1 (air) grows backward from maxVertices-1. surface_indirect acts as an
// atomic counter array during this stage:
//   [0] pool vertex count, [1] air vertex count, [2] total reserved vertices,
//   [3] maxVertices (written by the scene reset before the mesh dispatch).
// The surface_mesh_finalize stage converts those counters into the pool and
// air DrawIndexedIndirect argument blocks (bindings 23 and 36).
//
// Bindings (group 0):
//   binding 1  uniform              — FluidGlobals
//   binding 9  storage, read        — static SDF samples array<f32>
//   binding 10 uniform              — FluidSDFParams
//   binding 20 uniform              — FluidSurfaceParams
//   binding 22 storage, read_write  — surface_vertices array<vec4<f32>>
//   binding 23 storage, read_write  — surface_indirect array<atomic<u32>> (counter storage)
//   binding 28 storage, read        — surface_gradients array<vec4<f32>>
//   binding 29 storage, read        — surface_smoothed_density array<f32>
//   binding 30 storage, read        — wave_state array<f32>
//   binding 31 uniform              — WaveParams
//   binding 33 storage, read        — surface_bounds array<u32> (active surface AABB keys)

//@oxy:include fluid_globals
//@oxy:include fluid_surface_params
//@oxy:include fluid_sdf_params

//@oxy:group 0 1 storage_uniform globals fluid_globals
//@oxy:group 0 10 storage_uniform sdf_params fluid_sdf_params
//@oxy:group 0 20 storage_uniform surface_params fluid_surface_params

// Static SDF samples, vertex buffer, indirect buffer, gradient field, and
// smoothed density field are declared manually.
@group(0) @binding(9) var<storage, read> static_sdf: array<f32>;
@group(0) @binding(22) var<storage, read_write> surface_vertices: array<vec4<f32>>;
@group(0) @binding(23) var<storage, read_write> surface_indirect: array<atomic<u32>>;
@group(0) @binding(28) var<storage, read> surface_gradients: array<vec4<f32>>;
@group(0) @binding(29) var<storage, read> surface_smoothed_density: array<f32>;
@group(0) @binding(33) var<storage, read> surface_bounds: array<u32>;

// bounds_key_to_float decodes an order-preserving u32 float key back to a float.
fn bounds_key_to_float(k: u32) -> f32 {
    var b: u32;
    if ((k & 0x80000000u) != 0u) {
        b = k ^ 0x80000000u;
    } else {
        b = ~k;
    }
    return bitcast<f32>(b);
}

// inside_active_bounds reports whether p falls inside the live-particle AABB
// expanded by margin on every axis.
fn inside_active_bounds(p: vec3<f32>, margin: f32) -> bool {
    if (surface_bounds[0] == 0xFFFFFFFFu) {
        return false;
    }
    let mn = vec3<f32>(bounds_key_to_float(surface_bounds[0]),
                       bounds_key_to_float(surface_bounds[1]),
                       bounds_key_to_float(surface_bounds[2]));
    let mx = vec3<f32>(bounds_key_to_float(surface_bounds[3]),
                       bounds_key_to_float(surface_bounds[4]),
                       bounds_key_to_float(surface_bounds[5]));
    return p.x >= mn.x - margin && p.y >= mn.y - margin && p.z >= mn.z - margin &&
           p.x <= mx.x + margin && p.y <= mx.y + margin && p.z <= mx.z + margin;
}

struct WaveParams {
    origin: vec4<f32>, // minX, minZ, cellSize, levelY
    dims: vec4<u32>,   // nx, nz, curSlice, prevSlice
    params: vec4<f32>, // waveSpeed, damping, dt, active
    inject: vec4<f32>, // injectionHeight, minImpactSpeed, sigmaCells, unused
};

@group(0) @binding(30) var<storage, read> wave_state: array<f32>;
@group(0) @binding(31) var<uniform> wave_params: WaveParams;

// wave_height_at bilinearly samples the current wave slice at world-space
// position (x, z). Returns 0 when the wave overlay is inactive, the wave grid
// has zero dimensions, or the sample falls outside the wave grid. The sampled
// height is edge-tapered so displacement fades smoothly to zero at the
// wave-grid bounds (the pool walls).
fn wave_height_at(x: f32, z: f32) -> f32 {
    if (wave_params.params.w < 0.5) {
        return 0.0;
    }
    let nx = wave_params.dims.x;
    let nz = wave_params.dims.y;
    if (nx == 0u || nz == 0u) {
        return 0.0;
    }
    let cell = max(wave_params.origin.z, 1e-6);
    let gx = (x - wave_params.origin.x) / cell;
    let gz = (z - wave_params.origin.y) / cell;
    if (gx < 0.0 || gz < 0.0 || gx > f32(nx) - 1.0 || gz > f32(nz) - 1.0) {
        return 0.0;
    }
    let x0 = i32(floor(gx));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(nx - 1u));
    let z1 = min(z0 + 1, i32(nz - 1u));
    let tx = gx - floor(gx);
    let tz = gz - floor(gz);
    let new_slice = 3u - wave_params.dims.z - wave_params.dims.w;
    let base = new_slice * (wave_params.dims.x * wave_params.dims.y);
    let h00 = wave_state[base + u32(x0) + u32(z0) * nx];
    let h10 = wave_state[base + u32(x1) + u32(z0) * nx];
    let h01 = wave_state[base + u32(x0) + u32(z1) * nx];
    let h11 = wave_state[base + u32(x1) + u32(z1) * nx];
    let h0 = mix(h00, h10, tx);
    let h1 = mix(h01, h11, tx);
    let sampled = mix(h0, h1, tz);

    // Edge taper: fade the sampled height to zero near all four wave-grid
    // bounds so the displaced surface meets the pool walls at its base level.
    let min_x = wave_params.origin.x;
    let min_z = wave_params.origin.y;
    let max_x = min_x + f32(wave_params.dims.x) * wave_params.origin.z;
    let max_z = min_z + f32(wave_params.dims.y) * wave_params.origin.z;
    let fade_width = max(wave_params.origin.z * 4.0, 1e-4);
    let dist_x = min(x - min_x, max_x - x);
    let dist_z = min(z - min_z, max_z - z);
    let edge_t = clamp(min(dist_x, dist_z) / fade_width, 0.0, 1.0);
    let edge_fade = edge_t * edge_t * (3.0 - 2.0 * edge_t);
    return sampled * edge_fade;
}

// sdf_index flattens a static SDF grid coordinate into its row-major index.
fn sdf_index(x: i32, y: i32, z: i32) -> i32 {
    return x + i32(sdf_params.dims.x) * (y + i32(sdf_params.dims.y) * z);
}

// sdf_sample trilinearly samples the baked static SDF at a world-space position
// using the cell-center convention (p - origin) / cell - 0.5.
fn sdf_sample(p: vec3<f32>) -> f32 {
    let cell = sdf_params.origin.w;
    let g = (p - sdf_params.origin.xyz) / cell - vec3<f32>(0.5);
    let gx = clamp(g.x, 0.0, f32(sdf_params.dims.x - 1u));
    let gy = clamp(g.y, 0.0, f32(sdf_params.dims.y - 1u));
    let gz = clamp(g.z, 0.0, f32(sdf_params.dims.z - 1u));
    let x0 = i32(floor(gx));
    let y0 = i32(floor(gy));
    let z0 = i32(floor(gz));
    let x1 = min(x0 + 1, i32(sdf_params.dims.x - 1u));
    let y1 = min(y0 + 1, i32(sdf_params.dims.y - 1u));
    let z1 = min(z0 + 1, i32(sdf_params.dims.z - 1u));
    let tx = gx - floor(gx);
    let ty = gy - floor(gy);
    let tz = gz - floor(gz);

    let c000 = static_sdf[sdf_index(x0, y0, z0)];
    let c100 = static_sdf[sdf_index(x1, y0, z0)];
    let c010 = static_sdf[sdf_index(x0, y1, z0)];
    let c110 = static_sdf[sdf_index(x1, y1, z0)];
    let c001 = static_sdf[sdf_index(x0, y0, z1)];
    let c101 = static_sdf[sdf_index(x1, y0, z1)];
    let c011 = static_sdf[sdf_index(x0, y1, z1)];
    let c111 = static_sdf[sdf_index(x1, y1, z1)];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

// cell_gradient_at trilinearly interpolates the per-node density gradient at
// world-space position p within a surface cell. Because adjacent cells read
// the same node gradients, the resulting normal field is continuous across
// cell boundaries.
fn cell_gradient_at(corner_gradient: array<vec3<f32>, 8>,
                    cell_origin: vec3<f32>,
                    cell_size: f32,
                    p: vec3<f32>) -> vec3<f32> {
    let inv = 1.0 / max(cell_size, 1e-6);
    let t = clamp((p - cell_origin) * inv,
                  vec3<f32>(0.0, 0.0, 0.0),
                  vec3<f32>(1.0, 1.0, 1.0));
    let c00 = mix(corner_gradient[0], corner_gradient[1], t.x);
    let c10 = mix(corner_gradient[2], corner_gradient[3], t.x);
    let c01 = mix(corner_gradient[4], corner_gradient[5], t.x);
    let c11 = mix(corner_gradient[6], corner_gradient[7], t.x);
    let c0 = mix(c00, c10, t.y);
    let c1 = mix(c01, c11, t.y);
    return mix(c0, c1, t.z);
}

// trilinear_density evaluates the cell's trilinear density field at local
// coordinates p_local in [0,1]^3 using the eight corner densities.
fn trilinear_density(corner_density: array<f32, 8>, p_local: vec3<f32>) -> f32 {
    let x = p_local.x;
    let y = p_local.y;
    let z = p_local.z;
    let c00 = mix(corner_density[0], corner_density[1], x);
    let c10 = mix(corner_density[2], corner_density[3], x);
    let c01 = mix(corner_density[4], corner_density[5], x);
    let c11 = mix(corner_density[6], corner_density[7], x);
    let c0 = mix(c00, c10, y);
    let c1 = mix(c01, c11, y);
    return mix(c0, c1, z);
}

// edge_point intersects the threshold iso-surface between two tetrahedron
// corners by bisecting the cell's trilinear density field along the edge.
fn edge_point(pa: vec3<f32>, da: f32, pb: vec3<f32>, db: f32,
              corner_density: array<f32, 8>,
              cell_origin: vec3<f32>,
              cell_size: f32,
              threshold: f32) -> vec3<f32> {
    if (abs(da - threshold) < 1e-8) {
        return pa;
    }
    if (abs(db - threshold) < 1e-8) {
        return pb;
    }
    let inv = 1.0 / max(cell_size, 1e-6);
    let la = clamp((pa - cell_origin) * inv,
                   vec3<f32>(0.0, 0.0, 0.0),
                   vec3<f32>(1.0, 1.0, 1.0));
    let lb = clamp((pb - cell_origin) * inv,
                   vec3<f32>(0.0, 0.0, 0.0),
                   vec3<f32>(1.0, 1.0, 1.0));
    let fa_positive = (da - threshold) >= 0.0;
    var lo: f32 = 0.0;
    var hi: f32 = 1.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let mid = (lo + hi) * 0.5;
        let q = mix(la, lb, mid);
        let fmid = trilinear_density(corner_density, q) - threshold;
        if ((fmid >= 0.0) == fa_positive) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return mix(pa, pb, (lo + hi) * 0.5);
}

// tangent_for_normal builds a stable tangent basis vector for a normal.
fn tangent_for_normal(n: vec3<f32>) -> vec3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = cross(up, n);
    if (length(t) < 1e-5) {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    return normalize(t);
}

// surface_position applies the surface wave displacement to a vertex position
// when the wave overlay is active and the vertex sits near the configured wave
// level on upward-facing fluid. The displacement fades to zero at the
// wave-grid bounds (the pool walls).
fn surface_position(p: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    var out_p = p;
    if (wave_params.params.w >= 0.5 &&
        out_p.x >= wave_params.origin.x && out_p.x <= wave_params.origin.x + f32(wave_params.dims.x) * wave_params.origin.z &&
        out_p.z >= wave_params.origin.y && out_p.z <= wave_params.origin.y + f32(wave_params.dims.y) * wave_params.origin.z &&
        out_p.y > wave_params.origin.w - 0.8 && out_p.y < wave_params.origin.w + 0.8 && normal.y > 0.15) {
        out_p.y = out_p.y + wave_height_at(out_p.x, out_p.z);
    }
    return out_p;
}

// write_surface_vertex writes one 64-byte vertex as four vec4 blocks. The
// position is expected to already be wave-displaced by surface_position.
fn write_surface_vertex(vi: u32, pos: vec3<f32>, normal: vec3<f32>, tangent: vec3<f32>) {
    let off = vi * 4u;
    surface_vertices[off + 0u] = vec4<f32>(pos.x, pos.y, pos.z, normal.x);
    surface_vertices[off + 1u] = vec4<f32>(normal.y, normal.z, 0.0, 0.0);
    surface_vertices[off + 2u] = surface_params.color;
    surface_vertices[off + 3u] = vec4<f32>(tangent.x, tangent.y, tangent.z, 1.0);
}

// gradient_normal normalizes an outward (-gradient) normal, falling back to
// fallback when the gradient is degenerate.
fn gradient_normal(grad: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let gl = length(grad);
    if (gl > 1e-8) {
        return -grad / gl;
    }
    return fallback;
}

// emit_triangle orients and wave-displaces a triangle, splits it into pool/air
// draw buckets when the wave overlay is active, then writes its vertices into
// each bucket via emit_bucket.
fn emit_triangle(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>,
                 corner_gradient: array<vec3<f32>, 8>,
                 cell_origin: vec3<f32>,
                 cell_size: f32) {
    if (sdf_params.dims.w != 0u &&
        sdf_sample(p0) < 0.0 && sdf_sample(p1) < 0.0 && sdf_sample(p2) < 0.0) {
        return;
    }
    let face = cross(p1 - p0, p2 - p0);
    let face_len = length(face);
    let centroid = (p0 + p1 + p2) / 3.0;
    let grad_center = cell_gradient_at(corner_gradient, cell_origin, cell_size, centroid);
    var n_center = vec3<f32>(0.0, 0.0, 0.0);
    let grad_center_len = length(grad_center);
    if (grad_center_len > 1e-8) {
        n_center = -grad_center / grad_center_len;
    }
    if (length(n_center) < 0.5) {
        if (face_len < 1e-5) {
            return;
        }
        n_center = face / face_len;
    }

    var q1 = p1;
    var q2 = p2;
    if (dot(face, n_center) < 0.0) {
        q1 = p2;
        q2 = p1;
    }

    let n0 = gradient_normal(cell_gradient_at(corner_gradient, cell_origin, cell_size, p0), n_center);
    let n1 = gradient_normal(cell_gradient_at(corner_gradient, cell_origin, cell_size, q1), n_center);
    let n2 = gradient_normal(cell_gradient_at(corner_gradient, cell_origin, cell_size, q2), n_center);

    let p0d = surface_position(p0, n0);
    let p1d = surface_position(q1, n1);
    let p2d = surface_position(q2, n2);

    let split_active = wave_params.origin.w > 0.0;
    let split_y = wave_params.origin.w + 0.5;
    let min_y = min(p0d.y, min(p1d.y, p2d.y));
    let max_y = max(p0d.y, max(p1d.y, p2d.y));
    var emit_pool = true;
    var emit_air = false;
    if (split_active) {
        if (min_y >= split_y) {
            emit_pool = false;
            emit_air = true;
        } else if (max_y < split_y) {
            emit_pool = true;
            emit_air = false;
        } else {
            emit_pool = true;
            emit_air = true;
        }
    }

    let max_vertices = arrayLength(&surface_vertices) / 4u;
    if (emit_pool) {
        emit_bucket(0u, p0d, p1d, p2d, n0, n1, n2, max_vertices);
    }
    if (emit_air) {
        emit_bucket(1u, p0d, p1d, p2d, n0, n1, n2, max_vertices);
    }
}

// emit_bucket reserves and writes a triangle into the pool (bucket 0) or air
// (bucket 1) vertex range. Pool vertices grow forward from index 0; air
// vertices grow backward from max_vertices-1. Both consume from the shared
// total-reserved counter in surface_indirect[2].
fn emit_bucket(bucket: u32, p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>,
               n0: vec3<f32>, n1: vec3<f32>, n2: vec3<f32>, max_vertices: u32) {
    let reserved = atomicAdd(&surface_indirect[2], 3u);
    if (reserved + 3u > max_vertices) {
        atomicSub(&surface_indirect[2], 3u);
        return;
    }

    var vi: u32;
    if (bucket == 0u) {
        vi = atomicAdd(&surface_indirect[0], 3u);
    } else {
        let air_base = atomicAdd(&surface_indirect[1], 3u);
        vi = max_vertices - 3u - air_base;
    }

    let t0 = tangent_for_normal(n0);
    let t1 = tangent_for_normal(n1);
    let t2 = tangent_for_normal(n2);
    write_surface_vertex(vi + 0u, p0, n0, t0);
    write_surface_vertex(vi + 1u, p1, n1, t1);
    write_surface_vertex(vi + 2u, p2, n2, t2);
}

// process_tetra emits the marching-tetrahedra triangles for one tetrahedron.
fn process_tetra(c0: u32, c1: u32, c2: u32, c3: u32,
                 pos: array<vec3<f32>, 8>,
                 dens: array<f32, 8>,
                 corner_gradient: array<vec3<f32>, 8>,
                 inside: array<u32, 8>,
                 threshold: f32,
                 cell_origin: vec3<f32>,
                 cell_size: f32) {
    var ins: array<u32, 4>;
    var outs: array<u32, 4>;
    var ni: u32 = 0u;
    var no: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var c: u32 = c0;
        if (k == 1u) { c = c1; }
        if (k == 2u) { c = c2; }
        if (k == 3u) { c = c3; }
        if (inside[c] == 1u) {
            ins[ni] = c;
            ni = ni + 1u;
        } else {
            outs[no] = c;
            no = no + 1u;
        }
    }

    if (ni == 1u) {
        let i0 = pos[ins[0]];
        let di0 = dens[ins[0]];
        let o0 = pos[outs[0]];
        let o1 = pos[outs[1]];
        let o2 = pos[outs[2]];
        let do0 = dens[outs[0]];
        let do1 = dens[outs[1]];
        let do2 = dens[outs[2]];
        emit_triangle(
            edge_point(i0, di0, o0, do0, dens, cell_origin, cell_size, threshold),
            edge_point(i0, di0, o1, do1, dens, cell_origin, cell_size, threshold),
            edge_point(i0, di0, o2, do2, dens, cell_origin, cell_size, threshold),
            corner_gradient, cell_origin, cell_size);
    } else if (ni == 3u) {
        let o0 = pos[outs[0]];
        let do0 = dens[outs[0]];
        let i0 = pos[ins[0]];
        let i1 = pos[ins[1]];
        let i2 = pos[ins[2]];
        let di0 = dens[ins[0]];
        let di1 = dens[ins[1]];
        let di2 = dens[ins[2]];
        emit_triangle(
            edge_point(i0, di0, o0, do0, dens, cell_origin, cell_size, threshold),
            edge_point(i1, di1, o0, do0, dens, cell_origin, cell_size, threshold),
            edge_point(i2, di2, o0, do0, dens, cell_origin, cell_size, threshold),
            corner_gradient, cell_origin, cell_size);
    } else if (ni == 2u) {
        let i0 = pos[ins[0]];
        let i1 = pos[ins[1]];
        let o0 = pos[outs[0]];
        let o1 = pos[outs[1]];
        let di0 = dens[ins[0]];
        let di1 = dens[ins[1]];
        let do0 = dens[outs[0]];
        let do1 = dens[outs[1]];
        let p0 = edge_point(i0, di0, o0, do0, dens, cell_origin, cell_size, threshold);
        let p1 = edge_point(i0, di0, o1, do1, dens, cell_origin, cell_size, threshold);
        let p2 = edge_point(i1, di1, o1, do1, dens, cell_origin, cell_size, threshold);
        let p3 = edge_point(i1, di1, o0, do0, dens, cell_origin, cell_size, threshold);
        emit_triangle(p0, p1, p2, corner_gradient, cell_origin, cell_size);
        emit_triangle(p0, p2, p3, corner_gradient, cell_origin, cell_size);
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= surface_params.dims.w) {
        return;
    }

    let gx = surface_params.dims.x;
    let gy = surface_params.dims.y;
    let gz = surface_params.dims.z;
    let nx = gx + 1u;
    let ny = gy + 1u;
    let cell_size = surface_params.origin.w;

    let cz = idx / (gx * gy);
    let rem = idx % (gx * gy);
    let cy = rem / gx;
    let cx = rem % gx;

    let cell_p = surface_params.origin.xyz + (vec3<f32>(f32(cx), f32(cy), f32(cz)) + vec3<f32>(0.5)) * cell_size;
    if (!inside_active_bounds(cell_p, 6.0 * cell_size)) {
        return;
    }

    let threshold = max(globals.surface_threshold, 1e-5) * max(globals.rest_density, 1e-6);

    var corner_pos: array<vec3<f32>, 8>;
    var corner_density: array<f32, 8>;
    var inside: array<u32, 8>;

    var all_inside: bool = true;
    var all_outside: bool = true;

    for (var ci: u32 = 0u; ci < 8u; ci = ci + 1u) {
        let dx = ci & 1u;
        let dy = (ci >> 1u) & 1u;
        let dz = (ci >> 2u) & 1u;
        let wx = cx + dx;
        let wy = cy + dy;
        let wz = cz + dz;
        corner_pos[ci] = surface_params.origin.xyz + vec3<f32>(f32(wx), f32(wy), f32(wz)) * cell_size;
        let node_idx = wx + nx * (wy + ny * wz);
        corner_density[ci] = surface_smoothed_density[node_idx];
        if (corner_density[ci] >= threshold) {
            inside[ci] = 1u;
            all_outside = false;
        } else {
            inside[ci] = 0u;
            all_inside = false;
        }
    }

    if (all_inside || all_outside) {
        return;
    }

    var corner_gradient: array<vec3<f32>, 8>;
    for (var ci: u32 = 0u; ci < 8u; ci = ci + 1u) {
        let dx = ci & 1u;
        let dy = (ci >> 1u) & 1u;
        let dz = (ci >> 2u) & 1u;
        let wx = cx + dx;
        let wy = cy + dy;
        let wz = cz + dz;
        corner_gradient[ci] = surface_gradients[wx + nx * (wy + ny * wz)].xyz;
    }

    process_tetra(0u, 1u, 3u, 7u, corner_pos, corner_density, corner_gradient, inside, threshold, corner_pos[0], cell_size);
    process_tetra(0u, 3u, 2u, 7u, corner_pos, corner_density, corner_gradient, inside, threshold, corner_pos[0], cell_size);
    process_tetra(0u, 2u, 6u, 7u, corner_pos, corner_density, corner_gradient, inside, threshold, corner_pos[0], cell_size);
    process_tetra(0u, 6u, 4u, 7u, corner_pos, corner_density, corner_gradient, inside, threshold, corner_pos[0], cell_size);
    process_tetra(0u, 4u, 5u, 7u, corner_pos, corner_density, corner_gradient, inside, threshold, corner_pos[0], cell_size);
    process_tetra(0u, 5u, 1u, 7u, corner_pos, corner_density, corner_gradient, inside, threshold, corner_pos[0], cell_size);
}
