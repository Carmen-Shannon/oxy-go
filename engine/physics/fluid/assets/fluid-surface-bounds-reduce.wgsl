// Surface Bounds Reduce — Stage of GPU fluid surface extraction
//
// Runs one invocation per live particle. Folds each live particle position
// into six order-preserving float keys (minX, minY, minZ, maxX, maxY, maxZ)
// using a hierarchical shared-memory tree reduction: each 256-invocation
// workgroup seeds one reduction lane per invocation for its live particles,
// combines those lanes with a strided in-workgroup tree, then thread 0
// publishes the workgroup result with six global atomics on the surface
// bounds scratch buffer. This avoids both the severe contention of every
// particle updating the same six global addresses and the slower 256-way
// workgroup atomic contention. The active AABB lets the surface density,
// smoothing, gradient, and mesh stages early-out away from the live fluid.
//
// Bindings (group 0):
//   binding 0  storage, read       — FluidParticle array
//   binding 33 storage, read_write — surface_bounds array<atomic<u32>>

//@oxy:include fluid_particle
//@oxy:group 0 0 storage_read particles array<fluid_particle>

// Surface bounds buffer is declared manually — requires atomic<u32> access.
@group(0) @binding(33) var<storage, read_write> surface_bounds: array<atomic<u32>>;

// Workgroup-local reduction lanes: each invocation seeds its own lane with
// its particle's keys (or the neutral sentinels), then lanes are folded
// together through a strided tree before a single global publish.
var<workgroup> wg_min_x: array<u32, 256>;
var<workgroup> wg_min_y: array<u32, 256>;
var<workgroup> wg_min_z: array<u32, 256>;
var<workgroup> wg_max_x: array<u32, 256>;
var<workgroup> wg_max_y: array<u32, 256>;
var<workgroup> wg_max_z: array<u32, 256>;

// float_to_key maps a float to an order-preserving u32 key so atomicMin and
// atomicMax can be used on floating-point positions.
fn float_to_key(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x80000000u) != 0u) {
        return ~b;
    }
    return b ^ 0x80000000u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    if (gid.x < arrayLength(&particles)) {
        if (particles[gid.x].prev_position.w > 0.0) {
            let p = particles[gid.x].position.xyz;
            let kx = float_to_key(p.x);
            let ky = float_to_key(p.y);
            let kz = float_to_key(p.z);
            wg_min_x[lid.x] = kx;
            wg_min_y[lid.x] = ky;
            wg_min_z[lid.x] = kz;
            wg_max_x[lid.x] = kx;
            wg_max_y[lid.x] = ky;
            wg_max_z[lid.x] = kz;
        } else {
            wg_min_x[lid.x] = 0xFFFFFFFFu;
            wg_min_y[lid.x] = 0xFFFFFFFFu;
            wg_min_z[lid.x] = 0xFFFFFFFFu;
            wg_max_x[lid.x] = 0u;
            wg_max_y[lid.x] = 0u;
            wg_max_z[lid.x] = 0u;
        }
    } else {
        wg_min_x[lid.x] = 0xFFFFFFFFu;
        wg_min_y[lid.x] = 0xFFFFFFFFu;
        wg_min_z[lid.x] = 0xFFFFFFFFu;
        wg_max_x[lid.x] = 0u;
        wg_max_y[lid.x] = 0u;
        wg_max_z[lid.x] = 0u;
    }
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            let other = lid.x + stride;
            wg_min_x[lid.x] = min(wg_min_x[lid.x], wg_min_x[other]);
            wg_min_y[lid.x] = min(wg_min_y[lid.x], wg_min_y[other]);
            wg_min_z[lid.x] = min(wg_min_z[lid.x], wg_min_z[other]);
            wg_max_x[lid.x] = max(wg_max_x[lid.x], wg_max_x[other]);
            wg_max_y[lid.x] = max(wg_max_y[lid.x], wg_max_y[other]);
            wg_max_z[lid.x] = max(wg_max_z[lid.x], wg_max_z[other]);
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        atomicMin(&surface_bounds[0], wg_min_x[0]);
        atomicMin(&surface_bounds[1], wg_min_y[0]);
        atomicMin(&surface_bounds[2], wg_min_z[0]);
        atomicMax(&surface_bounds[3], wg_max_x[0]);
        atomicMax(&surface_bounds[4], wg_max_y[0]);
        atomicMax(&surface_bounds[5], wg_max_z[0]);
    }
}
