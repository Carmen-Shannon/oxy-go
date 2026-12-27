// Dispatch Args — computes compute-dispatch workgroup counts from the live
// fresh-slot frontier.
//
// Runs once per substep after the spawn stage. Every live particle index is
// below the fresh frontier (lifecycle[1]), so particle-range stages can be
// dispatched indirectly over ceil(frontier / 256) workgroups instead of the
// full particle pool.
//
// Binding layout (2 bindings):
//   @binding(15) storage, read_write — lifecycle counters array<atomic<u32>>
//   @binding(25) storage, read_write — dispatch_args array<u32>

@group(0) @binding(15) var<storage, read_write> lifecycle: array<atomic<u32>>;
@group(0) @binding(25) var<storage, read_write> dispatch_args: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let frontier = atomicLoad(&lifecycle[1]);
    let groups = (frontier + 255u) / 256u;
    dispatch_args[0] = groups;
    dispatch_args[1] = 1u;
    dispatch_args[2] = 1u;
}
