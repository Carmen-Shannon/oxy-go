// GridCell is a single spatial-grid cell. `head` is the head particle index of
// this cell's linked list; 0xFFFFFFFF (EMPTY) marks an empty list.
struct GridCell {
    head: u32,
};
